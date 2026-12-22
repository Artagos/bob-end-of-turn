"""Dry run of Bob's turn capture: AMI audio through the brain's real Listener + TurnCapture.

No robot, no network, no LLM, no brain process, nobody recorded. Long, continuous AMI audio is fed
frame by frame (32 ms) to the brain's own `stackchan_agent.listener.Listener` (Silero VAD, the
`listening:` settings of the repo's config.yaml) with `stackchan_agent.hearing.turn_capture.TurnCapture`
on its `tap`, writing to a temp folder, on a simulated clock. The recorder's pauses and hold/shift
labels are then compared with the AMI ground truth (`turntaking.replay`), turned into a manifest with
the real builder (`turntaking.data_bob`), scored by pretrained Smart Turn and the phase-1 classical
models, and evaluated with `turntaking.eval`.

    W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 16-19"
    $W .venv/bin/python scripts/replay_capture.py --tmp /path/to/tmp            # both set-ups, AMI test
    $W .venv/bin/python scripts/replay_capture.py --tmp /tmp/x --conditions array --meetings ES2004b

Set-ups (see `turntaking.replay`): ``array`` = the far-field table mic of a whole meeting, Bob never
talks; ``headset_sim`` = each participant's headset through the Bob channel simulator, the other
participants playing Bob (half duplex). Speech-to-text is mocked with AMI's own words (an oracle:
early-hearing text at 300 ms of silence, and a ``heard`` event with the majority speaker per utterance).

Two interpreters: this file runs in this project's venv, and re-runs itself as ``brain`` in the brain's
venv (``<repo>/.venv``, it has `stackchan_agent`, Silero and onnxruntime). The ``brain`` half only
imports the standard library, numpy and the brain. Clips are scored and deleted run by run (~250 kB
per pause), so the temp folder stays under ~300 MB; ``--keep-clips`` keeps them.

Outputs: ``reports/replay_capture.md`` (the numbers), ``reports/eval_bob_replay_<set-up>[_gt].md/.png``
(turntaking.eval on the recorder's labels / on the AMI labels of the same clips), and in ``--tmp``
the capture folders (JSONL), manifests, predictions and ``compare_<set-up>.parquet``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[1]          # ml/turn-taking
REPO = HERE.parents[3]             # the brain repo
TEST_MEETINGS = ["ES2004b", "IS1009b", "TS3003c"]
RATE = 16000


# ======================================================================= brain half (brain venv)


class _DoneTask:
    """Stands in for the early-hearing asyncio task, already finished (mock speech-to-text)."""

    def __init__(self, result: str) -> None:
        self._result = result

    def done(self) -> bool:
        return True

    def cancelled(self) -> bool:
        return False

    def exception(self) -> None:
        return None

    def result(self) -> str:
        return self._result

    def add_done_callback(self, fn) -> None:
        fn(self)


class _Early:
    def __init__(self, text: str) -> None:
        self.task = _DoneTask(text)


def brain(args: argparse.Namespace) -> None:
    from stackchan_agent.config import load_config
    from stackchan_agent.hearing.turn_capture import TurnCapture
    from stackchan_agent.listener import FRAME, Listener, ListenerSettings

    plan = json.loads(Path(args.plan).read_text())
    cfg = load_config(Path(args.config) if args.config else None)
    lc = cfg.listening
    out = Path(args.out)
    tc = cfg.turn_capture.model_copy(update={"enabled": True, "dir": str(out), "max_mb_per_day": 0.0})
    t0 = float(plan["t0"])
    pos = 0  # first sample of the frame being processed

    def wall() -> float:
        return t0 + pos / RATE

    robot = [tuple(x) for x in plan["robot"]]
    w_mid = np.array([(w[0] + w[1]) / 2 for w in plan["words"]], float)
    order = np.argsort(w_mid)
    w_mid = w_mid[order]
    words = [plan["words"][i] for i in order]

    def transcript(dur_s: float) -> tuple[str, str]:
        """Mock speech-to-text: AMI's words said in the last dur_s, and the speaker of most of them."""
        t1 = pos / RATE + FRAME / RATE
        lo, hi = np.searchsorted(w_mid, t1 - dur_s), np.searchsorted(w_mid, t1)
        ws = words[lo:hi]
        by: dict[str, float] = {}
        for s, e, _, spk in ws:
            by[spk] = by.get(spk, 0.0) + (e - s)
        return " ".join(w[2] for w in ws), (max(by, key=by.get) if by else "")

    cap = TurnCapture(tc, out, lc.end_silence_ms, session=lambda: plan.get("session") or None, wall=wall, clock=wall)
    state = {"speaking": False, "utts": 0, "early": 0}

    def on_utterance(pcm: bytes) -> None:
        state["utts"] += 1
        text, spk = transcript(len(pcm) / 2 / RATE)
        cap.on_event({"kind": "heard", "t": wall() + 0.3, "text": text, "speaker": spk})

    def on_pause(pcm: bytes) -> None:
        state["early"] += 1
        cap.attach_early(_Early(transcript(len(pcm) / 2 / RATE)[0]))

    listener = Listener(
        ListenerSettings(threshold=lc.vad_threshold, end_silence_ms=lc.end_silence_ms, barge_in=lc.barge_in,
                         barge_in_ms=lc.barge_in_ms, early_stt_ms=lc.early_stt_ms if plan["early_text"] else 0),
        is_robot_speaking=lambda: state["speaking"],
        on_utterance=on_utterance,
        on_barge_in=lambda: None,
        on_pause=on_pause if plan["early_text"] else None,
    )
    listener.half_duplex = bool(plan["half_duplex"])
    listener.tap = cap.observe

    ri, n_frames, t_start = 0, 0, time.monotonic()
    with wave.open(str(args.wav), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono PCM16"
        while True:
            pcm = w.readframes(FRAME)
            if len(pcm) < FRAME * 2:
                break
            mid = (pos + FRAME / 2) / RATE
            while ri < len(robot) and robot[ri][1] <= mid:
                ri += 1
            state["speaking"] = ri < len(robot) and robot[ri][0] <= mid
            listener.feed(pcm)
            cap.poll(state["speaking"])  # the brain's watch() every 100 ms; cheap, so every frame here
            pos += FRAME
            n_frames += 1
            if n_frames % 50 == 0 and cap._writer is not None:  # replay runs ~100x real time:
                while cap._writer.q.qsize() > 64:                 # let the writer keep up (never drops)
                    time.sleep(0.005)
    pos += int(5 * RATE)  # the stream stops: a pause still waiting gets its label ("gap")
    cap.poll(False)
    cap.close()
    stats = {**cap.stats, "frames": n_frames, "utterances": state["utts"], "early": state["early"],
             "dropped": cap._writer.dropped if cap._writer else 0, "seconds": round(time.monotonic() - t_start, 1),
             "settings": {"vad_threshold": lc.vad_threshold, "end_silence_ms": lc.end_silence_ms,
                          "early_stt_ms": lc.early_stt_ms, "decision_ms": tc.decision_ms,
                          "resume_window_s": tc.resume_window_s, "max_clip_s": tc.max_clip_s}}
    print("REPLAY_STATS " + json.dumps(stats))


# ======================================================================= this venv


def _write_wav(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def _audio(meeting: str, channel: str) -> np.ndarray:
    import soundfile as sf

    x, sr = sf.read(str(PROJECT / f"data/raw/ami/audio/{meeting}/{meeting}.{channel}.flac"), dtype="float32")
    assert sr == RATE
    return x if x.ndim == 1 else x.mean(axis=1)


def _bob_sim(x: np.ndarray, key: str, speech: list[tuple[float, float]]) -> tuple[np.ndarray, dict]:
    """The Bob channel (turntaking.bob_channel, its stages and its draw) for a whole 40-minute recording:
    one draw (one person at one distance in one room), levels set once over the whole recording, and
    memory kept low (float32, overlap-add room convolution, a 60 s noise loop). `BobChannel.__call__`
    is written for 8 s clips: on 40 minutes its full-length FFTs need > 4 GB, and running it chunk by
    chunk would re-level each chunk (a chunk of crosstalk only would be raised to speech level).
    The talker's level is measured over their own speech (``speech``: AMI's talk spurts of the headset's
    owner), not with `active_rms`: over 40 minutes of a headset whose owner talks 10-30 % of the time,
    the loudest frames are often bumps or crosstalk, and the SNR would be set against those (a first try
    left speech and noise at the same level). No babble (that needs other clips), no warm-up (the file
    is long), no DC stage (the listener's is real)."""
    import soxr
    from scipy import signal

    from turntaking import bob_channel as BC

    stages = ("room", "noise", "mic", "resample", "opus")
    p, rng = BC.BobChannel(noise=("pink", "hvac"), stages=stages).draw(key)
    sr = BC.DEVICE_SR
    y = soxr.resample(np.asarray(x, np.float32), BC.SR, sr, "HQ").astype(np.float32)
    mask = np.zeros(len(y), bool)
    for a, b in speech:
        mask[int(a * sr): int(b * sr)] = True

    def speech_rms(z: np.ndarray) -> float:
        return float(np.sqrt(np.mean(z[mask].astype(np.float64) ** 2)) + 1e-12)

    level = speech_rms(y)
    h = BC.synthetic_rir(sr, p.distance_m, p.rt60_s, p.room_volume_m3, rng).astype(np.float32)
    y = signal.oaconvolve(y, h)[: len(y)].astype(np.float32)
    y *= level / speech_rms(y)  # the talker's level; distance acts through the DRR
    loop = BC.pink_noise(60 * sr, rng) if p.noise == "pink" else BC.hvac_noise(60 * sr, sr, rng)
    gain = speech_rms(y) / (np.sqrt(np.mean(loop**2)) + 1e-12) * 10 ** (-p.snr_db / 20)
    y += (BC.fit(loop, len(y), rng) * gain).astype(np.float32)
    y = BC.mic_colour(y, sr, p.hpf_hz, p.presence_db).astype(np.float32)
    y *= 10 ** (p.level_dbfs / 20) / speech_rms(y)
    y += (rng.standard_normal(len(y)) * 10 ** (p.adc_noise_dbfs / 20)).astype(np.float32)
    y = np.round(np.clip(y, -1, 32767 / 32768) * 32768) / 32768  # ADC full scale, 16 bit
    y = soxr.resample(y.astype(np.float32), sr, BC.SR, "LQ")
    y = np.concatenate([y, np.zeros(max(0, len(x) - len(y)), np.float32)])[: len(x)]
    y, stats = BC.opus_round_trip(y)
    p.extra.update(stats)
    p.extra["clipped"] = float(np.mean(np.abs(y) >= 0.999))
    return y.astype(np.float32), p.columns()


def _jobs(condition: str, meetings: list[str]) -> list[tuple[str, str]]:
    from turntaking import data_ami as A

    if condition == "array":
        return [(m, "") for m in meetings]
    out = []
    for m in meetings:
        spk = A.read_speakers(PROJECT / "data/raw/ami/annotations/corpusResources/meetings.xml", m)
        out += [(m, letter) for letter in sorted(spk)]
    return out


def _t0(k: int) -> float:
    """Each replay is its own 'day' (one capture folder) and brain run (09:kk:00 local: the run id is the
    start time, and data_bob joins `heard` rows by (run, utt)), from 2030-01-01."""
    return time.mktime((2030, 1, 1 + k, 9, k, 0, 0, 0, -1))


def replay_one(args, condition: str, k: int, meeting: str, human: str, cap_root: Path, meetings: dict) -> dict:
    from turntaking import replay as R

    m = meetings.setdefault(meeting, None) or R.load_meeting(meeting)
    meetings[meeting] = m
    tmp = Path(args.tmp)
    wav, sim = tmp / "input.wav", {}
    if condition == "array":
        x = _audio(meeting, "Array1-01")
        plan = {"robot": [], "words": R.word_list(m), "half_duplex": False}
    else:
        x, sim = _bob_sim(_audio(meeting, f"Headset-{m.speakers[human].channel}"), f"{meeting}:{human}",
                          [(s.start, s.end) for s in m.spurts[human]])
        plan = {"robot": R.robot_intervals(m, human), "words": R.word_list(m, [human]), "half_duplex": True}
    _write_wav(wav, x)
    plan.update(t0=_t0(k), early_text=not args.no_text, session="")
    (tmp / "plan.json").write_text(json.dumps(plan))
    cmd = [args.brain_python, str(HERE), "brain", "--wav", str(wav), "--out", str(cap_root), "--plan", str(tmp / "plan.json")]
    if args.config:
        cmd += ["--config", args.config]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False)
    wav.unlink(missing_ok=True)
    if res.returncode:
        sys.exit(f"brain replay failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    stats = json.loads(next(line for line in res.stdout.splitlines() if line.startswith("REPLAY_STATS "))[13:])
    day = time.strftime("%Y-%m-%d", time.localtime(plan["t0"]))
    info = {"condition": condition, "meeting": meeting, "human": human, "day": day, "t0": plan["t0"],
            "audio_min": round(len(x) / RATE / 60, 1), **stats, **sim}
    print(f"[{condition}] {meeting} {human or 'array'}: {stats['pauses']} pauses ({stats['holds']} holds), "
          f"{stats['frames']} frames in {stats['seconds']} s, dropped {stats['dropped']}", flush=True)
    return info


def score_day(man, condition: str, tmp: Path, workers: int, st) -> None:
    """Smart Turn + the phase-1 classical models on one replay's clips; predictions appended in tmp."""
    import joblib
    import pandas as pd

    from turntaking import features as F
    from turntaking.manifest import load_audio

    if man.empty:  # the VAD never heard this person (e.g. a far, noisy, reverberant draw): nothing to score
        return
    paths = [str(PROJECT / a) if not Path(a).is_absolute() else a for a in man["audio_path"]]
    # batch 1, as scripts/predict_smartturn.py: the int8 model quantises activations per batch
    preds = {"smartturn_v3": np.array([st.predict_proba(load_audio(p)) for p in paths])}
    feats = F.compute(man, workers=workers, root=PROJECT)
    df = man[["id"]].merge(feats, on="id")
    train = "ami_array" if condition == "array" else "ami_headset"
    run_dir = PROJECT / "runs/classical" / train
    summary = json.loads((run_dir / "summary.json").read_text())
    for name in ("lr", "lgbm", "lr_text", "lgbm_text"):
        if name in summary:
            model = joblib.load(run_dir / f"{name}.joblib")
            preds[f"{name}-{train}"] = model.predict_proba(df[summary[name]["features"]])[:, 1]
    for name, p in preds.items():
        f = tmp / condition / "preds" / f"{name}__bob_replay_{condition}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame({"id": man["id"].to_numpy(), "p_shift": p})
        old = pd.read_parquet(f) if f.exists() else None
        (new if old is None else pd.concat([old[~old["id"].isin(new["id"])], new])).to_parquet(f, index=False)


def run(args: argparse.Namespace) -> None:
    from turntaking import data_bob as B
    from turntaking.models.smartturn import SmartTurnV3

    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    st = SmartTurnV3(intra_threads=args.workers)
    meetings: dict = {}
    for condition in args.conditions.split(","):
        cap_root = tmp / condition / "capture"
        if cap_root.exists() and not args.resume:
            shutil.rmtree(cap_root)
            shutil.rmtree(tmp / condition / "preds", ignore_errors=True)
        info_f = tmp / condition / "runs.json"
        infos = json.loads(info_f.read_text()) if args.resume and info_f.exists() else []
        done = {(i["meeting"], i["human"]) for i in infos}
        for k, (meeting, human) in enumerate(_jobs(condition, args.meetings.split(","))):
            if (meeting, human) in done:
                continue
            info = replay_one(args, condition, k, meeting, human, cap_root, meetings)
            man = B.build(cap_root, PROJECT)
            day_man = man[man["day"] == info["day"]] if not man.empty else man
            score_day(day_man, condition, tmp, args.workers, st)
            if not args.keep_clips:
                shutil.rmtree(cap_root / info["day"] / "clips", ignore_errors=True)
            infos.append(info)
            info_f.write_text(json.dumps(infos, indent=1))

        compare_condition(tmp, condition, meetings)


def compare_condition(tmp: Path, condition: str, meetings: dict | None = None) -> None:
    """The replay manifest (exactly as build_bob_manifest.py makes it, + where each replay came from)
    against the AMI ground truth -> compare_<set-up>.parquet (per recorder pause) and gt_<set-up>.parquet
    (per AMI pause, ``found`` = detected)."""
    import pandas as pd

    from turntaking import data_bob as B
    from turntaking import replay as R

    meetings = {} if meetings is None else meetings
    d = Path(tmp) / condition
    infos = json.loads((d / "runs.json").read_text())
    man = B.build(d / "capture", PROJECT)
    by_day = {i["day"]: i for i in infos}
    man["meeting"] = man["day"].map(lambda x: by_day[x]["meeting"])
    man["human"] = man["day"].map(lambda x: by_day[x]["human"])
    man["t"] = man["t_onset"] - man["day"].map(lambda x: by_day[x]["t0"])
    man.to_parquet(d / f"bob_replay_{condition}.parquet", index=False)

    cmp, gts = [], []
    for i in infos:  # every replay, also those where the recorder wrote nothing
        meeting, human = i["meeting"], i["human"]
        part = man[(man["meeting"] == meeting) & (man["human"] == human)]
        m = meetings.get(meeting) or R.load_meeting(meeting)
        meetings[meeting] = m
        gt = R.ground_truth(m, condition, human)
        gt["found"] = R.recall(gt, part)
        gt["found200"] = R.recall(gt, part, 0.2)
        gt["meeting_"], gt["human"] = meeting, human
        gts.append(gt)
        if len(part):
            cmp.append(R.compare(part, gt, m))
    cmp_df, gt_df = pd.concat(cmp, ignore_index=True), pd.concat(gts, ignore_index=True)
    for c in cmp_df.columns:
        if cmp_df[c].dtype == object and c.startswith("gt_"):
            cmp_df[c] = cmp_df[c].astype(str)
    cmp_df.to_parquet(d / f"compare_{condition}.parquet", index=False)
    gt_df.to_parquet(d / f"gt_{condition}.parquet", index=False)


# ======================================================================= reports


def _md(df, floatfmt: str = "{:.1f}") -> str:
    import pandas as pd

    def cell(v):
        if isinstance(v, (bool, np.bool_)):
            return str(v)
        if isinstance(v, (int, np.integer)):
            return str(v)
        if isinstance(v, (float, np.floating)):
            return "–" if pd.isna(v) else floatfmt.format(v)
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.astype(object).itertuples(index=False)]
    return "\n".join(lines)


def _pct(x) -> float:
    return 100.0 * float(np.mean(x)) if len(x) else float("nan")


def _agreement(name: str, truth, pred) -> dict:
    from turntaking import replay as R

    truth, pred = np.asarray(truth, int), np.asarray(pred, int)
    return {"comparison": name, "pauses": len(truth), "truth shift %": _pct(truth == 1),
            "recorder/other shift %": _pct(pred == 1), "agree %": _pct(truth == pred), "kappa": R.kappa(truth, pred),
            "hold→hold": int(((truth == 0) & (pred == 0)).sum()), "hold→shift": int(((truth == 0) & (pred == 1)).sum()),
            "shift→hold": int(((truth == 1) & (pred == 0)).sum()), "shift→shift": int(((truth == 1) & (pred == 1)).sum()),
            "recorder holds that are true holds %": _pct(truth[pred == 0] == 0), "recorder shifts that are true shifts %": _pct(truth[pred == 1] == 1)}


def _auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, int)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def condition_report(tmp: Path, condition: str) -> tuple[str, dict]:
    import pandas as pd

    from turntaking import data_bob as B

    d = tmp / condition
    infos = json.loads((d / "runs.json").read_text())
    cmp = pd.read_parquet(d / f"compare_{condition}.parquet")
    gt = pd.read_parquet(d / f"gt_{condition}.parquet")
    for c in ("gt_eligible", "gt_detectable", "gt_backchannel_in_pause", "gt_own_backchannel"):
        cmp[c] = cmp[c].map({"True": True, "False": False}).fillna(False).astype(bool)
    out, key = [f"## `{condition}`", ""], {}
    minutes = sum(i["audio_min"] for i in infos)
    key["minutes"] = minutes

    # ---- what the recorder wrote
    rec = pd.DataFrame([{
        "replays": len(infos), "audio min": minutes, "recorder pauses": len(cmp),
        "per 10 min": 10 * len(cmp) / minutes, "holds": int((cmp.label == 0).sum()), "shifts": int((cmp.label == 1).sum()),
        "shift %": _pct(cmp.label == 1), "Bob answered": int(cmp.bob_answered.sum()),
        "timer ended %": _pct(cmp.timer_ended), "with text %": _pct(cmp.text != ""),
        "speaker known %": _pct(cmp.speaker != ""), "dropped": sum(i["dropped"] for i in infos),
        "replay s": sum(i["seconds"] for i in infos)}])
    out += ["**What the recorder wrote** (`resolved_by`: " + ", ".join(f"{k} {v}" for k, v in cmp.resolved_by.value_counts().items()) + ")", "", _md(rec), ""]

    # ---- detection
    ed = gt[gt.eligible & gt.detectable]
    m = cmp[cmp.matched]
    off = (m.t - m.gt_t) * 1000
    miss = cmp[~cmp.matched].miss_kind.value_counts()
    det = pd.DataFrame([{
        "AMI pauses": len(gt), "eligible": int(gt.eligible.sum()), "eligible + detectable": len(ed),
        "recall ±100 ms": _pct(ed.found), "recall ±200 ms": _pct(ed.found200),
        "recall, AMI holds": _pct(ed[ed.label == 0].found), "recall, AMI shifts": _pct(ed[ed.label == 1].found),
        "recall, all eligible": _pct(gt[gt.eligible].found),
        "precision ±100 ms": _pct(cmp.matched),
        "onset offset ms, median (IQR)": f"{off.median():+.0f} ({off.quantile(.25):+.0f}…{off.quantile(.75):+.0f})"}])
    out += ["**Pause detection** (recall over AMI pauses with nobody else talking at the onset or in the decision "
            "window, the manifest's examples; *detectable* = the room / the human and Bob silent for the 200 ms "
            "after the onset; precision = recorder pauses with an AMI pause onset within ±100 ms; offset = "
            "recorder − AMI)", "", _md(det), ""]
    un = pd.DataFrame([{"unmatched recorder pauses": int((~cmp.matched).sum()),
                        **{k: f"{v} ({100 * v / len(cmp):.0f}%)" for k, v in miss.items()}}])
    out += ["Unmatched recorder pauses (share of all recorder pauses): `early`/`late` = an AMI onset 100–300 ms "
            "away; `in_speech` = AMI's headset VAD says someone is talking there (the recorder's VAD dropped out, "
            "or AMI merged a gap under 200 ms); `in_silence` = AMI hears nobody (noise, a laugh, a breath, "
            "untranscribed sound).", "", _md(un), ""]
    key.update(recall=_pct(ed.found), recall200=_pct(ed.found200), precision=_pct(cmp.matched), offset=off.median())

    # ---- labels
    me = m[m.gt_eligible]
    rows = [_agreement("AMI label vs recorder", me.gt_label, me.label),
            _agreement("ideal recorder vs recorder (VAD's share)", me.gt_ideal_label, me.label),
            _agreement("AMI label vs ideal recorder (the rule's share)", me.gt_label, me.gt_ideal_label)]
    agr = pd.DataFrame(rows)
    out += ["**Labels** on matched, eligible pauses (truth → recorder; *ideal recorder* = the recorder's rule with "
            "a perfect VAD, from AMI's activity)", "", _md(agr), ""]
    key["agree"] = rows[0]
    reason = pd.crosstab(me.gt_reason, me.label.map({0: "recorder hold", 1: "recorder shift"}))
    out += ["By AMI reason (matched, eligible):", "", _md(reason.reset_index()), ""]

    # ---- hold lengths
    hh = m[(m.label == 0) & (m.gt_label == 0)]
    err = hh.pause_ms - hh.gt_pause_ms
    cut_rec, cut_gt = hh.pause_ms > hh.timer_ms, hh.gt_pause_ms > hh.timer_ms
    hold = pd.DataFrame([{
        "holds (both)": len(hh), "error median ms": err.median(), "|error| median ms": err.abs().median(),
        "|error| p90 ms": err.abs().quantile(.9), "within ±100 ms %": _pct(err.abs() <= 100),
        "within ±250 ms %": _pct(err.abs() <= 250), "AMI > 700 ms %": _pct(cut_gt), "recorder > 700 ms %": _pct(cut_rec),
        "timer_ended %": _pct(hh.timer_ended), "> 700 ms agree %": _pct(cut_rec == cut_gt)}])
    out += ["**Hold lengths** (`pause_ms`, pauses both call a hold; error = recorder − AMI; > 700 ms = Bob's "
            "timer would have cut in)", "", _md(hold), ""]
    key["hold_err"] = float(err.abs().median())
    key["hold700"] = _pct(cut_rec == cut_gt)

    # ---- speaker flag (array: other people resume)
    if condition == "array":
        rows_ = B.read_rows(d / "capture")
        heard = B.match_heard(rows_)
        spk = {k: h.get("speaker", "") for k, h in heard.items()}
        nxt = cmp.apply(lambda r: spk.get((r.run, r.utt + 1), ""), axis=1)
        flag = (cmp.label == 0) & cmp.timer_ended & (cmp.speaker != "") & (nxt != "") & (nxt != cmp.speaker)
        cmp["flag_other"] = flag
        mf = cmp[cmp.matched & cmp.gt_eligible]
        fixed = mf.label.where(~mf.flag_other, 1)
        r2 = _agreement("AMI label vs recorder + speaker flag", mf.gt_label, fixed)
        out += ["**Speaker flag** (relabel a recorder hold as a shift when the talk resumed in a new utterance whose "
                f"`heard` speaker differs; mock STT = AMI's majority speaker): flags {int(flag.sum())} of "
                f"{int((cmp.label == 0).sum())} recorder holds; on matched eligible pauses it flips "
                f"{int(mf.flag_other.sum())}, of which {int((mf.flag_other & (mf.gt_label == 1)).sum())} are AMI shifts.",
                "", _md(pd.DataFrame([r2])), ""]
        key["flag"] = r2

    # ---- models
    preds = {f.stem.split("__")[0]: pd.read_parquet(f) for f in sorted((d / "preds").glob("*.parquet"))}
    mrows = []
    for name, p in preds.items():
        a = cmp.merge(p, on="id")
        ae = a[a.matched & a.gt_eligible]
        mrows.append({"model": name, "AUC, recorder labels (all)": _auc(a.label, a.p_shift),
                      "AUC, recorder labels (matched eligible)": _auc(ae.label, ae.p_shift),
                      "AUC, AMI labels (same clips)": _auc(ae.gt_label.astype(int), ae.p_shift), "clips": len(a)})
    mt = pd.DataFrame(mrows)
    out += ["**Models on the replayed clips** (brain capture → `data_bob` manifest → predictions; same clips scored "
            "against the recorder's labels and against AMI's)", "", _md(mt, "{:.3f}"), ""]
    key["models"] = mt

    if condition == "headset_sim":
        per = []
        for i in infos:
            g = gt[(gt.meeting_ == i["meeting"]) & (gt.human == i["human"])]
            g = g[g.eligible & g.detectable]
            c = cmp[(cmp.meeting == i["meeting"]) & (cmp.human == i["human"])]
            per.append({"meeting": i["meeting"], "human": i["human"], "distance m": i["sim_distance_m"],
                        "RT60 s": i["sim_rt60_s"], "SNR dB": i["sim_snr_db"], "noise": i["sim_noise"],
                        "recorder pauses": len(c), "AMI detectable": len(g), "recall %": _pct(g.found),
                        "precision %": _pct(c.matched),
                        "label agree %": _pct(c[c.matched & c.gt_eligible].label == c[c.matched & c.gt_eligible].gt_label)})
        out += ["Per simulated person (one Bob-channel draw each):", "", _md(pd.DataFrame(per)), ""]
    return "\n".join(out), key


def eval_reports(tmp: Path, condition: str) -> None:
    """turntaking.eval on the replay manifest (recorder labels) and on the same clips with AMI labels."""
    import pandas as pd

    from turntaking.eval.__main__ import main as eval_main

    d = tmp / condition
    man = pd.read_parquet(d / f"bob_replay_{condition}.parquet")
    cmp = pd.read_parquet(d / f"compare_{condition}.parquet")
    preds = [str(f) for f in sorted((d / "preds").glob("*.parquet"))]
    pred_args = [a for f in preds for a in ("--preds", f)]
    base = ["--bootstrap", "1000", "--bootstrap-by", "session"]
    with contextlib.redirect_stdout(io.StringIO()):
        eval_main(["--manifest", str(d / f"bob_replay_{condition}.parquet"), *pred_args,
                   "--out", str(PROJECT / f"reports/eval_bob_replay_{condition}.md"), *base])
        ok = cmp[cmp.matched & (cmp.gt_eligible == "True")][["id", "gt_label", "gt_pause_ms"]]
        g = man.merge(ok, on="id")
        g["label"], g["pause_ms"] = g["gt_label"].astype(int), np.where(g["gt_label"].astype(int) == 0, g["gt_pause_ms"], np.nan)
        f = d / f"bob_replay_{condition}_gt.parquet"
        g.drop(columns=["gt_label", "gt_pause_ms"]).to_parquet(f, index=False)
        eval_main(["--manifest", str(f), *pred_args,
                   "--out", str(PROJECT / f"reports/eval_bob_replay_{condition}_gt.md"), *base])
    for name in (f"eval_bob_replay_{condition}.md", f"eval_bob_replay_{condition}_gt.md"):  # no temp paths
        r = PROJECT / "reports" / name
        r.write_text(r.read_text().replace(str(d), f"<tmp>/{condition}"))


def write_reports(tmp: Path, conditions: list[str]) -> None:
    tmp = Path(tmp)
    parts = ["# Turn capture dry run: the recorder on AMI audio vs AMI's ground truth", "",
             "Generated by `scripts/replay_capture.py` (everything below is overwritten). What it means and what to "
             "do about it: `reports/bob_collection.md`.", ""]
    settings = None
    for c in conditions:
        if not (tmp / c / f"compare_{c}.parquet").exists():
            continue
        text, _ = condition_report(tmp, c)
        settings = settings or json.loads((tmp / c / "runs.json").read_text())[0]["settings"]
        parts += [text, f"turntaking.eval: `reports/eval_bob_replay_{c}.md` (recorder labels), "
                        f"`reports/eval_bob_replay_{c}_gt.md` (AMI labels, matched eligible clips).", ""]
        eval_reports(tmp, c)
    parts.insert(4, f"Brain settings used (repo `config.yaml`): `{json.dumps(settings)}`.\n")
    out = PROJECT / "reports/replay_capture.md"
    out.write_text("\n".join(parts))
    print(out.read_text())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("brain", help="(internal) the replay itself, in the brain's venv")
    b.add_argument("--wav", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--plan", required=True)
    b.add_argument("--config")
    ap.add_argument("--tmp", type=Path, help="work folder (capture, manifests, predictions)")
    ap.add_argument("--conditions", default="array,headset_sim")
    ap.add_argument("--meetings", default=",".join(TEST_MEETINGS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--brain-python", default=str(REPO / ".venv/bin/python"))
    ap.add_argument("--config", help="brain config.yaml (default: the repo's)")
    ap.add_argument("--no-text", action="store_true", help="no mock early-hearing transcript")
    ap.add_argument("--keep-clips", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip replays already in <tmp>/<set-up>/runs.json")
    ap.add_argument("--report-only", action="store_true", help="only write the reports from --tmp")
    args = ap.parse_args(argv)
    if args.cmd == "brain":
        brain(args)
        return
    if args.tmp is None:
        ap.error("--tmp is required")
    sys.path.insert(0, str(PROJECT / "src"))
    sys.path.insert(0, str(PROJECT / "scripts"))
    if not args.report_only:
        run(args)
    else:
        for c in args.conditions.split(","):
            compare_condition(args.tmp, c)
    write_reports(args.tmp, args.conditions.split(","))


if __name__ == "__main__":
    main()
