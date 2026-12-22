#!/usr/bin/env python
"""Live microphone demo: "When should Bob answer?"

The browser captures the mic and streams PCM over a WebSocket; this server runs the same pipeline as Bob's
brain (Silero VAD v6 on 32 ms frames, DC removal, speech threshold 0.5, 160 ms of speech to start an
utterance) and, at every pause, races two policies:

* Bob today: answer after a fixed 700 ms of silence (``ListenerSettings.end_silence_ms``).
* With the model: at 200 ms of silence run the fine-tuned Smart Turn; if P(turn finished) >= theta answer
  now, otherwise wait and answer at the fallback (950 ms) unless speech resumes first.

A pause is judged afterwards: speech again within 3 s = the speaker was only pausing (any policy that had
already answered "interrupted you"); 3 s of silence = the turn was finished (answer time counts).

Privacy: audio only lives in an in-memory ring buffer (the last 10 s) for the model's 8 s window. Nothing
is written to disk or logged except event metadata (times, probabilities).

Standard library only for HTTP + WebSocket (RFC 6455), so it runs in the project venv as is:

    uv run --no-sync python demo/live/server.py            # then open http://localhost:8765
    uv run --no-sync python demo/live/server.py --selftest # headless: a WAV/FLAC through the same pipeline
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import hashlib
import json
import logging
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]  # ml/turn-taking
sys.path.insert(0, str(PROJECT / "src"))

log = logging.getLogger("live-demo")

# ------------------------------------------------------------------ constants mirrored from Bob's brain
# src/stackchan_agent/listener.py (StreamingVAD, ListenerSettings)
RATE = 16_000
FRAME = 512  # 32 ms: Silero's frame at 16 kHz
CONTEXT = 64  # samples of the previous frame Silero wants in front of each frame
FRAME_MS = FRAME * 1000 / RATE
VAD_THRESHOLD = 0.5
START_MS = 160  # this much speech starts an utterance
BOB_TIMER_MS = 700  # Bob today: this much silence ends the utterance -> answer

# the end-of-turn policy (turntaking project)
DECISION_MS = 200  # the model sees the audio up to 200 ms into the silence
JUDGE_MS = 3000  # speech again within 3 s = hold (only pausing); otherwise the turn was finished
RING_S = 10  # in-memory audio kept (the model reads the last 8 s)

FT_ONNX = PROJECT / "runs/smartturn_ft/main_s0/model_int8dyn.onnx"
FT_NAME = "smartturn_ft_main_s0"
OPERATING_POINT_CSV = PROJECT / "runs/fusion/fallback_ami_headset_bobsim.csv"
ORIG_ONNX = PROJECT / "data/raw/smartturn/model/smart-turn-v3.2-cpu.onnx"
DEFAULT_SELFTEST = PROJECT / "data/raw/ami/audio/ES2004b/ES2004b.Headset-1.flac"  # an AMI *test* meeting


# ------------------------------------------------------------------ models


def read_operating_point(path: Path = OPERATING_POINT_CSV, model: str = FT_NAME) -> tuple[float, int]:
    """(theta, fallback_ms) picked on validation for the Bob-simulated mic."""
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] == model:
                return float(row["theta"]), int(round(float(row["fallback_ms"])))
    raise SystemExit(f"no row model == {model} in {path}")


@dataclass
class TurnModel:
    key: str  # "ft" | "orig"
    label: str
    short: str
    theta: float
    fallback_ms: int
    note: str
    onnx: Path
    _m: object = field(default=None, repr=False)

    def load(self, threads: int) -> None:
        from turntaking.models.smartturn import SmartTurnV3

        self._m = SmartTurnV3(onnx_path=self.onnx, intra_threads=threads)
        self._m.predict_proba(np.zeros(RATE, np.float32))  # warm-up (first ORT run is slow)

    def predict(self, audio: np.ndarray) -> tuple[float, float]:
        t0 = time.perf_counter()
        p = self._m.predict_proba(audio)
        return p, (time.perf_counter() - t0) * 1000

    def info(self) -> dict:
        return {"key": self.key, "label": self.label, "short": self.short, "theta": self.theta,
                "fallback_ms": self.fallback_ms, "note": self.note}


def load_models(threads: int, want_orig: bool = True) -> dict[str, TurnModel]:
    theta, fallback = read_operating_point()
    models = {"ft": TurnModel("ft", "Fine-tuned Smart Turn", "fine-tuned", theta, fallback,
                              "fine-tuned on AMI meetings through the Bob mic simulator; "
                              "θ and fallback picked on validation", FT_ONNX)}
    if want_orig and ORIG_ONNX.exists():  # never download from here: only use the cached copy
        models["orig"] = TurnModel("orig", "Original Smart Turn v3.2", "original", 0.5, fallback,
                                   "Pipecat's public model, not fine-tuned; its default θ = 0.5", ORIG_ONNX)
    for m in models.values():
        m.load(threads)
    return models


class StreamingVAD:
    """Silero VAD v6 frame by frame with its state kept: the same ONNX file and calls as Bob's listener."""

    def __init__(self) -> None:
        import onnxruntime
        from faster_whisper.vad import get_assets_path

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            os.path.join(get_assets_path(), "silero_vad_v6.onnx"),
            providers=["CPUExecutionProvider"], sess_options=opts)
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.context = np.zeros(CONTEXT, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame])[None, :]
        prob, self.h, self.c = self.session.run(None, {"input": x, "h": self.h, "c": self.c})
        self.context = frame[-CONTEXT:]
        return float(np.asarray(prob).reshape(-1)[0])


# ------------------------------------------------------------------ the pipeline


class Ring:
    """The last RING_S seconds of (DC-removed) audio, addressed by absolute sample index. Memory only."""

    def __init__(self, seconds: int = RING_S) -> None:
        self.buf = np.zeros(seconds * RATE, np.float32)
        self.end = 0  # absolute index one past the newest sample

    def push(self, x: np.ndarray) -> None:
        n = len(x)
        self.buf = np.roll(self.buf, -n)
        self.buf[-n:] = x
        self.end += n

    def upto(self, end: int) -> np.ndarray:
        """Everything kept that comes before absolute index `end`."""
        cut = self.end - end
        return self.buf[: len(self.buf) - cut] if cut > 0 else self.buf.copy()

    def clear(self) -> None:
        self.buf[:] = 0


@dataclass
class Pause:
    id: int
    onset: int  # absolute sample index of the first silent frame
    t_onset: float  # ms of stream time
    armed: bool = False  # reached DECISION_MS (only then it counts as a pause)
    p: float | None = None
    answer_now: bool = False
    latency_ms: float = 0.0
    fired: dict = field(default_factory=lambda: {"bob": None, "model": None})  # silence ms when it answered


@dataclass
class Score:
    pauses: int = 0
    finished: int = 0
    holds: int = 0
    int_bob: int = 0
    int_model: int = 0
    sum_bob: float = 0.0
    sum_model: float = 0.0
    early: int = 0  # finished turns the model answered at 200 ms

    def as_dict(self) -> dict:
        f = self.finished
        return {"pauses": self.pauses, "finished": f, "holds": self.holds,
                "int_bob": self.int_bob, "int_model": self.int_model,
                "avg_bob": self.sum_bob / f if f else None, "avg_model": self.sum_model / f if f else None,
                "early": self.early}


class Engine:
    """Frame-by-frame: VAD -> utterance/pause logic -> model at 200 ms -> events (plain dicts)."""

    def __init__(self, models: dict[str, TurnModel], model_key: str = "ft", vad_threshold: float = VAD_THRESHOLD):
        self.models = models
        self.model = models[model_key]
        self.vad = StreamingVAD()
        self.vad_threshold = vad_threshold
        self.ring = Ring()
        self._buf = np.zeros(0, np.float32)
        self.frames = 0
        self.in_utt = False
        self.speech_run = 0
        self.silence_run = 0
        self.pause: Pause | None = None
        self.next_id = 1
        self.score = Score()
        self.latencies: list[float] = []

    # stream time (ms) at the end of the frames seen so far
    @property
    def t_ms(self) -> float:
        return self.frames * FRAME_MS

    def set_model(self, key: str) -> list[dict]:
        if key not in self.models:
            return [{"type": "error", "msg": f"model '{key}' not available"}]
        self.model = self.models[key]
        self.pause = None  # a pending pause belongs to the old model
        self.score = Score()
        return [{"type": "model", "model": self.model.info()}, self._score_event()]

    def reset_score(self) -> list[dict]:
        self.score = Score()
        return [self._score_event()]

    def feed(self, samples: np.ndarray) -> list[dict]:
        """16 kHz mono float32 in [-1, 1], any length."""
        self._buf = np.concatenate([self._buf, samples.astype(np.float32, copy=False)])
        out: list[dict] = []
        while len(self._buf) >= FRAME:
            frame, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            out += self._frame(frame - frame.mean())  # drop DC offset, as Listener.feed does
        return out

    def _score_event(self) -> dict:
        return {"type": "score", "model": self.model.key, **self.score.as_dict()}

    def _frame(self, frame: np.ndarray) -> list[dict]:
        ev: list[dict] = []
        start = self.ring.end
        self.ring.push(frame)
        self.frames += 1
        t = self.t_ms
        prob = self.vad(frame)
        speech = prob >= self.vad_threshold
        rms = float(np.sqrt(np.mean(frame**2)) + 1e-9)

        if speech:
            self.speech_run += 1
            self.silence_run = 0
            if self.pause is not None:
                if self.pause.armed:
                    ev += self._resolve(resumed=True)
                self.pause = None
        else:
            self.speech_run = 0
            if self.in_utt:
                self.silence_run += 1

        if not self.in_utt:
            if self.speech_run * FRAME_MS >= START_MS:
                self.in_utt = True
                ev.append({"type": "utt_start", "t": t - self.speech_run * FRAME_MS})
        elif not speech:
            sil = self.silence_run * FRAME_MS
            if self.silence_run == 1:
                self.pause = Pause(self.next_id, onset=start, t_onset=t - FRAME_MS)
            p = self.pause
            if p is not None:
                if not p.armed and sil >= DECISION_MS:
                    ev += self._decide(p)
                if p.armed:
                    if p.fired["bob"] is None and sil >= BOB_TIMER_MS:
                        p.fired["bob"] = BOB_TIMER_MS
                        ev.append({"type": "fire", "id": p.id, "lane": "bob", "at": BOB_TIMER_MS})
                    if p.fired["model"] is None and sil >= self.model.fallback_ms:
                        p.fired["model"] = self.model.fallback_ms
                        ev.append({"type": "fire", "id": p.id, "lane": "model", "at": self.model.fallback_ms,
                                   "fallback": True})
                    if sil >= JUDGE_MS:
                        ev += self._resolve(resumed=False)
                        self.pause = None
                        self.in_utt = False  # the utterance is over; 160 ms of speech starts the next

        ev.insert(0, {"type": "f", "t": round(t, 1), "db": round(20 * np.log10(rms), 1), "vad": round(prob, 3),
                      "sp": int(speech), "utt": int(self.in_utt),
                      "sil": round(self.silence_run * FRAME_MS) if self.in_utt else 0})
        return ev

    def _decide(self, p: Pause) -> list[dict]:
        p.armed = True
        self.next_id += 1
        # exactly DECISION_MS of silence after the onset, as in training (frames make it 224 ms in real time)
        audio = self.ring.upto(p.onset + DECISION_MS * RATE // 1000)
        p.p, p.latency_ms = self.model.predict(audio)
        self.latencies.append(p.latency_ms)
        p.answer_now = p.p >= self.model.theta
        ev = [{"type": "pause", "id": p.id, "t_onset": round(p.t_onset, 1)},
              {"type": "decision", "id": p.id, "p": round(p.p, 4), "theta": self.model.theta,
               "answer_now": p.answer_now, "latency_ms": round(p.latency_ms, 1), "model": self.model.key}]
        if p.answer_now:
            p.fired["model"] = DECISION_MS
            ev.append({"type": "fire", "id": p.id, "lane": "model", "at": DECISION_MS, "fallback": False})
        return ev

    def _resolve(self, resumed: bool) -> list[dict]:
        p, s = self.pause, self.score
        assert p is not None
        s.pauses += 1
        resumed_at = round(self.silence_run * FRAME_MS) if not resumed else None
        if resumed:
            sil = round((self.ring.end - FRAME - p.onset) * 1000 / RATE)  # silence length before the speech
            s.holds += 1
            ib, im = p.fired["bob"] is not None, p.fired["model"] is not None
            s.int_bob += ib
            s.int_model += im
            ev = {"type": "verdict", "id": p.id, "kind": "hold", "silence_ms": sil,
                  "bob": "interrupted" if ib else "waited", "model": "interrupted" if im else "waited"}
        else:
            s.finished += 1
            s.sum_bob += p.fired["bob"]
            s.sum_model += p.fired["model"]
            s.early += p.fired["model"] == DECISION_MS
            ev = {"type": "verdict", "id": p.id, "kind": "finished", "silence_ms": resumed_at,
                  "bob": "answered", "model": "answered", "bob_ms": p.fired["bob"], "model_ms": p.fired["model"]}
        return [ev, self._score_event()]


class Session:
    """One client: resamples its mic rate to 16 kHz, feeds the engine. Used by the WebSocket and the selftest."""

    def __init__(self, models: dict[str, TurnModel], model_key: str = "ft", vad_threshold: float = VAD_THRESHOLD):
        self.engine = Engine(models, model_key, vad_threshold)
        self.rate = RATE
        self.rs = None

    def hello(self) -> dict:
        e = self.engine
        return {"type": "hello", "model": e.model.info(), "models": [m.info() for m in e.models.values()],
                "bob_ms": BOB_TIMER_MS, "decision_ms": DECISION_MS, "judge_ms": JUDGE_MS,
                "frame_ms": FRAME_MS, "vad_threshold": e.vad_threshold}

    def on_text(self, msg: dict) -> list[dict]:
        kind = msg.get("type")
        if kind == "start":
            import soxr

            self.rate = int(msg.get("rate", RATE))
            self.rs = None if self.rate == RATE else soxr.ResampleStream(self.rate, RATE, 1, dtype="float32")
            log.info("client mic at %d Hz%s", self.rate, " (resampled to 16 kHz)" if self.rs else "")
            return [{"type": "started", "rate": self.rate}, self.engine._score_event()]
        if kind == "reset":
            return self.engine.reset_score()
        if kind == "model":
            return self.engine.set_model(str(msg.get("key")))
        return []

    def on_audio(self, pcm16: bytes) -> list[dict]:
        x = np.frombuffer(pcm16[: len(pcm16) // 2 * 2], np.int16).astype(np.float32) / 32768.0
        if self.rs is not None:
            x = self.rs.resample_chunk(x)
        return self.engine.feed(x)


# ------------------------------------------------------------------ minimal HTTP + WebSocket (RFC 6455)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_MSG = 1 << 20
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/worklet.js": ("worklet.js", "text/javascript; charset=utf-8")}


class WSClosed(Exception):
    pass


async def ws_recv(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """One whole message (continuation frames joined) -> (opcode, payload). Control frames come alone."""
    op0, parts = None, []
    while True:
        b1, b2 = await reader.readexactly(2)
        fin, op, masked, n = b1 & 0x80, b1 & 0x0F, b2 & 0x80, b2 & 0x7F
        if n == 126:
            n = struct.unpack(">H", await reader.readexactly(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", await reader.readexactly(8))[0]
        if n > MAX_MSG:
            raise WSClosed("frame too big")
        mask = await reader.readexactly(4) if masked else b""
        data = await reader.readexactly(n)
        if masked and n:
            m = np.frombuffer(mask, np.uint8)
            data = (np.frombuffer(data, np.uint8) ^ np.resize(m, n)).tobytes()
        if op >= 0x8:  # close / ping / pong
            return op, data
        if op != 0:
            op0, parts = op, [data]
        else:
            parts.append(data)
        if fin:
            return (op0 or 0x2), b"".join(parts)


def ws_frame(op: int, payload: bytes) -> bytes:
    n = len(payload)
    if n < 126:
        head = struct.pack(">BB", 0x80 | op, n)
    elif n < 1 << 16:
        head = struct.pack(">BBH", 0x80 | op, 126, n)
    else:
        head = struct.pack(">BBQ", 0x80 | op, 127, n)
    return head + payload


class Server:
    def __init__(self, models: dict[str, TurnModel], vad_threshold: float, verbose: bool):
        self.models = models
        self.vad_threshold = vad_threshold
        self.verbose = verbose
        self.clients = 0

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
            writer.close()
            return
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, _ = lines[0].split(" ", 2)
        except ValueError:
            writer.close()
            return
        headers = {k.strip().lower(): v.strip() for k, _, v in (ln.partition(":") for ln in lines[1:] if ln)}
        path = target.split("?", 1)[0]
        try:
            if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
                await self.websocket(reader, writer, headers)
            elif method == "GET" and path in STATIC:
                name, ctype = STATIC[path]
                self.respond(writer, 200, ctype, (HERE / name).read_bytes())
            elif method == "GET" and path == "/health":
                body = {"ok": True, "models": [m.info() for m in self.models.values()], "clients": self.clients}
                self.respond(writer, 200, "application/json", json.dumps(body).encode())
            elif method == "GET" and path == "/favicon.ico":
                self.respond(writer, 204, "text/plain", b"")
            else:
                self.respond(writer, 404, "text/plain", b"not found")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    @staticmethod
    def respond(writer: asyncio.StreamWriter, code: int, ctype: str, body: bytes) -> None:
        reason = {200: "OK", 204: "No Content", 404: "Not Found"}.get(code, "OK")
        writer.write(f"HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                     "Cache-Control: no-store\r\nConnection: close\r\n\r\n".encode() + body)

    async def websocket(self, reader, writer, headers) -> None:
        key = headers.get("sec-websocket-key", "")
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())
        await writer.drain()
        session = Session(self.models, "ft", self.vad_threshold)
        self.clients += 1
        log.info("client connected (%d open)", self.clients)

        async def send(events: list[dict]) -> None:
            for e in events:
                writer.write(ws_frame(0x1, json.dumps(e, separators=(",", ":")).encode()))
                if self.verbose and e["type"] not in ("f",):
                    log.info("event %s", e)
            await writer.drain()

        try:
            await send([session.hello()])
            while True:
                op, data = await ws_recv(reader)
                if op == 0x8:
                    writer.write(ws_frame(0x8, data[:2]))
                    break
                if op == 0x9:
                    writer.write(ws_frame(0xA, data))
                    continue
                if op == 0xA:
                    continue
                if op == 0x1:
                    try:
                        msg = json.loads(data.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        continue
                    await send(session.on_text(msg))
                elif op == 0x2 and data:
                    # VAD + model off the event loop (the model takes ~40 ms once per pause)
                    await send(await asyncio.to_thread(session.on_audio, data))
        except (asyncio.IncompleteReadError, ConnectionError, WSClosed):
            pass
        finally:
            self.clients -= 1
            log.info("client left (%d open)", self.clients)


async def serve(args, models) -> None:
    srv = Server(models, args.vad_threshold, args.verbose)
    # the default port may be taken (e.g. another demo): then try the next few, unless --port was given
    ports = [args.port] if args.port_given else list(range(args.port, args.port + 6))
    for i, port in enumerate(ports):
        try:
            server = await asyncio.start_server(srv.handle, args.host, port, limit=1 << 16)
            break
        except OSError:
            if i == len(ports) - 1:
                raise
            log.warning("port %d is busy, trying %d", port, port + 1)
    m = models["ft"]
    print(f"\n  Turn-taking live demo   ->   http://localhost:{port}\n", flush=True)
    print(f"  model: {m.label} ({m.onnx.name}), θ = {m.theta:.3f}, fallback = {m.fallback_ms} ms"
          f"{'   [+ original Smart Turn v3.2: press M in the page]' if 'orig' in models else ''}")
    print("  audio stays in memory (last 10 s); nothing is recorded. Ctrl+C to stop.\n", flush=True)
    async with server:
        await server.serve_forever()


# ------------------------------------------------------------------ selftest (headless)


def load_audio(path: Path, start: float, seconds: float) -> tuple[np.ndarray, int]:
    import soundfile as sf

    info = sf.info(str(path))
    a, sr = sf.read(str(path), start=int(start * info.samplerate),
                    frames=int(seconds * info.samplerate) if seconds > 0 else -1, dtype="float32", always_2d=True)
    return a.mean(axis=1), sr


def selftest(args, models) -> int:
    path = Path(args.selftest) if args.selftest != "default" else DEFAULT_SELFTEST
    if not path.exists():
        clips = sorted((PROJECT / "data/clips/ami_headset_bobsim").glob("*.wav"))[:6]
        if not clips:
            print(f"no audio for the selftest: {path} missing", file=sys.stderr)
            return 2
        import soundfile as sf

        print(f"{path} missing: using {len(clips)} Bob-sim clips with 3.5 s of silence between them")
        parts, sr = [], RATE
        for c in clips:
            a, sr = sf.read(str(c), dtype="float32", always_2d=True)
            parts += [a.mean(axis=1), np.zeros(int(3.5 * sr), np.float32)]
        audio = np.concatenate(parts)
    else:
        audio, sr = load_audio(path, args.start, args.seconds)
        print(f"selftest: {path.relative_to(PROJECT) if path.is_relative_to(PROJECT) else path} "
              f"[{args.start:.0f}s +{len(audio) / sr:.0f}s] at {sr} Hz")
    session = Session(models, args.model, args.vad_threshold)
    print(f"model: {session.engine.model.label}  θ = {session.engine.model.theta:.3f}  "
          f"fallback = {session.engine.model.fallback_ms} ms  (Bob today: {BOB_TIMER_MS} ms)\n")
    session.on_text({"type": "start", "rate": sr})
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    chunk = int(sr * 0.02)  # 20 ms, like the browser worklet
    counts: dict[str, int] = {}
    t0 = time.perf_counter()
    frame_times: list[float] = []
    for i in range(0, len(pcm), chunk):
        ts = time.perf_counter()
        events = session.on_audio(pcm[i: i + chunk].tobytes())
        frame_times.append((time.perf_counter() - ts) * 1000)
        if args.realtime:
            time.sleep(max(0.0, (i + chunk) / sr - (time.perf_counter() - t0)))
        for e in events:
            counts[e["type"]] = counts.get(e["type"], 0) + 1
            if e["type"] == "f":
                continue
            t = session.engine.t_ms / 1000
            if e["type"] == "decision":
                verdict = "ANSWER NOW" if e["answer_now"] else "wait..."
                print(f"  {t:7.2f}s  pause #{e['id']:<3d} model p={e['p']:.3f} vs θ={e['theta']:.3f} -> "
                      f"{verdict:<10s} ({e['latency_ms']:.1f} ms compute)")
            elif e["type"] == "fire":
                who = "Bob today (700 ms timer)" if e["lane"] == "bob" else "model" + (" (fallback)" if e.get("fallback") else "")
                print(f"  {t:7.2f}s  pause #{e['id']:<3d}   {who} answers at {e['at']} ms")
            elif e["type"] == "verdict":
                if e["kind"] == "hold":
                    print(f"  {t:7.2f}s  pause #{e['id']:<3d}   speech resumed after {e['silence_ms']} ms -> "
                          f"Bob today {e['bob'].upper()}, model {e['model'].upper()}")
                else:
                    print(f"  {t:7.2f}s  pause #{e['id']:<3d}   3 s silence: turn FINISHED -> "
                          f"Bob answered at {e['bob_ms']} ms, model at {e['model_ms']} ms")
            elif e["type"] == "score":
                pass
            elif e["type"] == "utt_start":
                print(f"  {e['t'] / 1000:7.2f}s  speech starts")
            elif e["type"] != "pause":
                print(f"  {t:7.2f}s  {e}")
    wall = time.perf_counter() - t0
    s = session.engine.score.as_dict()
    lat = np.array(session.engine.latencies) if session.engine.latencies else np.zeros(1)
    ft = np.array(frame_times)
    print("\nscoreboard:", json.dumps(s))
    print(f"events: {counts}")
    print(f"model latency (ms): mean {lat.mean():.1f}  p50 {np.median(lat):.1f}  p95 {np.percentile(lat, 95):.1f}"
          f"  max {lat.max():.1f}  (n={len(session.engine.latencies)})")
    print(f"per 20 ms chunk (VAD + logic, incl. model when it runs): p50 {np.median(ft):.2f} ms, "
          f"max {ft.max():.1f} ms")
    print(f"processed {len(audio) / sr:.1f} s of audio in {wall:.2f} s ({len(audio) / sr / wall:.0f}x real time)")
    ok = counts.get("f", 0) > 0 and counts.get("decision", 0) > 0 and counts.get("verdict", 0) > 0
    print("SELFTEST", "OK" if ok else "FAILED (no pause decided/judged)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: this machine only)")
    ap.add_argument("--port", type=int, default=None, help="default 8765 (or the next free one)")
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads for the turn model")
    ap.add_argument("--vad-threshold", type=float, default=VAD_THRESHOLD,
                    help="Silero P(speech) threshold (Bob: 0.5); raise it in a noisy room")
    ap.add_argument("--no-original", action="store_true", help="don't load the original Smart Turn v3.2")
    ap.add_argument("--verbose", action="store_true", help="log every event (metadata only, never audio)")
    ap.add_argument("--selftest", nargs="?", const="default", metavar="AUDIO",
                    help="feed an audio file (default: 90 s of an AMI test-meeting headset) through the pipeline")
    ap.add_argument("--start", type=float, default=1020.0, help="selftest: start offset in seconds")
    ap.add_argument("--seconds", type=float, default=90.0, help="selftest: how much to feed (<=0: all)")
    ap.add_argument("--model", default="ft", choices=["ft", "orig"], help="selftest: which model")
    ap.add_argument("--realtime", action="store_true", help="selftest: pace the feed in real time")
    args = ap.parse_args()
    args.port_given = args.port is not None
    args.port = args.port or 8765
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    t = time.perf_counter()
    models = load_models(args.threads, want_orig=not args.no_original or args.model == "orig")
    print(f"models loaded in {time.perf_counter() - t:.1f} s: {', '.join(m.label for m in models.values())}")
    if args.selftest:
        if args.model not in models:
            print("original Smart Turn v3.2 not cached; not downloading it", file=sys.stderr)
            return 2
        return selftest(args, models)
    try:
        asyncio.run(serve(args, models))
    except KeyboardInterrupt:
        pass
    except OSError as e:
        print(f"cannot listen on {args.host}:{args.port}: {e}\n(is the demo already running? try another --port)",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
