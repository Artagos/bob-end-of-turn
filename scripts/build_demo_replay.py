"""Offline "replay" demo for the presentation: real AMI test pauses, Bob's 700 ms timer vs the model.

    uv run --no-sync python scripts/build_demo_replay.py        # -> demo/replay/index.html (one self-contained file)

Open demo/replay/index.html in any browser: no network, no microphone. Keys: <- / -> navigate, space play/pause,
R reveal (press again to show everything at once), S slow motion, B what Bob's microphone heard, 1 / 2 audience guess.

What it shows. When someone stops talking, Bob must decide whether they FINISHED ("shift": answer) or are only
PAUSING ("hold": wait). Bob today answers after a fixed 700 ms of silence. With the model, Bob decides at 200 ms
of silence: p_shift >= theta -> answer at 200 ms, else answer at the fallback time unless the speaker resumes
first. theta and the fallback are the operating point of runs/fusion/fallback_ami_headset_bobsim.csv (picked on
val, so that the model interrupts about as often as the 700 ms timer). A hold whose pause is longer than the
answer time = Bob interrupted (same rule as turntaking.eval.metrics.policy).

Examples are picked by explicit rules (printed when the script runs, and stated on the page) from the AMI
test split after the leak filter (drop_leak); they illustrate, the last slide gives the overall test numbers.
The scores are the fine-tuned model's on the Bob-simulated audio (what Bob's microphone would hear); the page
plays the clear original headset recordings so the room can follow (B plays the simulated audio).

Audio: AMI Meeting Corpus, CC BY 4.0. Clip = 3 s before to 3.5 s after the pause onset (as label_audit.py),
the speaker's own headset mixed with the other participants' headsets so replies are audible.
"""

from __future__ import annotations

import base64
import functools
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from turntaking.eval import metrics as M
from turntaking.manifest import ROOT, drop_leak

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_audit import AFTER, BEFORE, RAW, SR, read  # noqa: E402  (same clip window and reader)

SRC = "ami_headset_bobsim"
MODEL = "smartturn_ft_main_s0"
ORIG = "smartturn_v3"
TIMER_MS = 700.0
DECISION_MS = 200.0
OUT = ROOT / "demo" / "replay" / "index.html"
BINS = 520  # waveform columns over the 6.5 s clip (12.5 ms each)
FILLERS = {"uh", "um", "mm", "hmm", "mm-hmm", "uh-huh", "eh", "er", "ah", "oh", "erm", "hm"}
TAIL_WORDS = 11  # words of the caption (the turn so far, cut from the left)
FUNCTION_WORDS = set("""a an the and or but so because if then than that this these those to of in on at by for with from
about as into like through over under up i you he she it we they me him her us them my your his its our their is are was
were be been being am do does did have has had will would can could should shall may might must not no just get got
gonna wanna kind sort what which who where when how there here um uh""".split())

# ---------------------------------------------------------------- data


def load() -> tuple[pd.DataFrame, float, float, dict]:
    man = pd.read_parquet(ROOT / "data" / "manifests" / f"{SRC}.parquet")
    p = pd.read_parquet(ROOT / "data" / "preds" / f"{MODEL}__{SRC}.parquet")[["id", "p_shift"]]
    po = pd.read_parquet(ROOT / "data" / "preds" / f"{ORIG}__{SRC}.parquet")[["id", "p_shift"]]
    df = drop_leak(man.merge(p, on="id").merge(po.rename(columns={"p_shift": "p_orig"}), on="id", how="left"))
    te = df[df.split == "test"].copy()
    op = pd.read_csv(ROOT / "runs" / "fusion" / f"fallback_{SRC}.csv")
    op = op[op.model == MODEL].iloc[0]
    theta, fb = float(op.theta), float(op.fallback_ms)

    # Overall numbers: the same manifest/leak filter as fallback_tuning.py (data/fusion/manifest_<src>).
    fman = pd.read_parquet(ROOT / "data" / "fusion" / f"manifest_{SRC}.parquet")
    ft = drop_leak(fman.merge(p, on="id"))
    ft = ft[ft.split == "test"]
    tim = M.timer(ft, TIMER_MS)
    pol = M.policy(ft, theta, fb)
    shifts = ft[ft.label == 1]
    summary = {
        "n": int(len(ft)), "n_shift": int((ft.label == 1).sum()), "n_hold": int((ft.label == 0).sum()),
        "n_meetings": int(ft.session.nunique()),
        "theta": theta, "fallback_ms": fb,
        "timer_int": float(tim["interruption_rate"]),
        "model_lat": float(op.latency_mean), "lat_lo": float(op.lat_lo), "lat_hi": float(op.lat_hi),
        "model_int": float(op.interruption_rate), "int_lo": float(op.int_lo), "int_hi": float(op.int_hi),
        "saved": float(op.saved_ms), "saved_lo": float(op.saved_lo), "saved_hi": float(op.saved_hi),
        "eq_timer_ms": float(M.timer_latency_at(ft, op.interruption_rate)),
        "shift_now": float((shifts.p_shift >= theta).mean()),
        "hold_now": float(pol["early_answer_holds"]),
        "check_lat": float(pol["latency_mean"]), "check_int": float(pol["interruption_rate"]),
    }
    assert abs(summary["check_lat"] - summary["model_lat"]) < 1e-6, "policy latency does not match the CSV"
    assert abs(summary["check_int"] - summary["model_int"]) < 1e-6, "policy interruptions do not match the CSV"
    return te, theta, fb, summary


def words(t) -> list[str]:
    return (t or "").split()


def readable(ws: list[str], max_fillers: int = 1) -> bool:
    """Easy to read on a slide: at most one filler, no stutter ("we we", "if we if we"), no word fragments."""
    low = [w.lower() for w in ws]
    fill = sum(w in FILLERS for w in low)
    rep = sum(a == b for a, b in zip(low, low[1:])) + sum(low[i:i + 2] == low[i + 2:i + 4] for i in range(len(low) - 3))
    frag = any(len(w) == 1 and w not in ("i", "a") for w in low)
    return fill <= max_fillers and rep == 0 and not frag and all(w.replace("'", "").replace("-", "").isalpha() for w in ws)


def ends_on_content_word(ws: list[str]) -> bool:
    return bool(ws) and ws[-1].lower() not in FUNCTION_WORDS


def candidates(te: pd.DataFrame, theta: float, fb: float) -> list[tuple[str, str, pd.DataFrame]]:
    """(category, rule in words, ranked candidates) for each kind of example."""
    nw = te.text.map(lambda t: len(words(t)))
    tail = te.text.map(lambda t: words(t)[-TAIL_WORDS:])
    clean_tail = tail.map(readable)
    base = ~te.backchannel_in_pause & ~te.own_backchannel
    shift_ok = (te.label == 1) & (te.reason == "floor_taken") & te.next_other_ms.between(300, 1500)
    out = []

    c = te[base & shift_ok & (te.p_shift >= 0.75) & nw.between(3, 12) & clean_tail & te.spurt_ms.between(500, 3000)]
    out.append(("caught", "FINISHED turns the model catches at 200 ms: someone else took the floor 0.3-1.5 s "
                "later, p >= 0.75, 3-12 words, last stretch of speech 0.5-3 s, no back-channel in the pause; "
                "highest p first", c.sort_values("p_shift", ascending=False)))

    c = te[base & (te.label == 0) & te.pause_ms.between(760, 900) & (te.p_shift < theta) & (nw >= 3) & clean_tail
           & (te.next_other_ms > te.pause_ms + 1500)]
    out.append(("saved", f"PAUSES of 760-900 ms (the timer talks over them at 700 ms; the model, waiting until "
                f"{fb:.0f} ms, does not): p < theta, >= 3 words, nobody else talks until 1.5 s after the speaker "
                "goes on; lowest p first", c.sort_values("p_shift")))

    c = te[base & (te.label == 0) & nw.between(1, 2) & (te.p_shift >= theta) & te.pause_ms.between(300, 650)
           & tail.map(lambda w: readable(w, 0)) & (te.next_other_ms > te.pause_ms + 1000)]
    out.append(("fail_hold", "Known weakness: a 1-2-word start of a turn (no filler, not a back-channel), then a "
                "300-650 ms pause, scored p >= theta, so Bob would cut in at 200 ms (the timer would have "
                "waited); highest p first", c.sort_values("p_shift", ascending=False)))

    c = te[base & shift_ok & (te.p_shift < theta) & (nw >= 20) & (te.spurt_ms >= 2500) & clean_tail
           & tail.map(ends_on_content_word)]
    out.append(("fail_shift", f"Missed ending of a LONG turn (>= 20 words, last stretch >= 2.5 s, last word not a "
                f"function word such as 'the' or 'and', so it sounds finished): p < theta, so "
                f"the model waits until {fb:.0f} ms, later than today's 700 ms; lowest p first",
                c.sort_values("p_shift")))
    return out


# ---------------------------------------------------------------- audio


def headsets(meeting: str) -> list[str]:
    return sorted(p.name.split(".")[1] for p in (RAW / meeting).glob(f"{meeting}.Headset-*.flac"))


@functools.lru_cache(maxsize=None)
def gain(meeting: str, ch: str) -> float:
    """Level each headset on its wearer's own speech over the whole meeting (so a person who is silent around the
    pause is not blown up to full scale, which would turn their microphone's hiss and bleed into 'speech')."""
    x, _ = sf.read(RAW / meeting / f"{meeting}.{ch}.flac", dtype="float32", frames=-1)
    x = np.abs(x if x.ndim == 1 else x.mean(axis=1))[::4]
    ref = np.percentile(x, 99.9)
    return float(min(0.3 / ref, 60.0)) if ref > 0 else 1.0


def frame_peaks(x: np.ndarray, n: int) -> np.ndarray:
    k = len(x) // n
    return np.abs(x[: k * n]).reshape(n, k).max(axis=1)


def clip_audio(r) -> dict:
    t0, t1 = r.onset_s - BEFORE, r.onset_s + AFTER
    chans = headsets(r.session)
    sig = {ch: gain(r.session, ch) * read(r.session, ch, t0, t1) for ch in chans}
    k = min(len(v) for v in sig.values())
    sig = {ch: v[:k] for ch, v in sig.items()}
    own = sig[r.channel]
    others = [v for ch, v in sig.items() if ch != r.channel]
    mix = own + sum(others)
    mix = np.tanh(1.2 * mix / max(np.abs(mix).max(), 1e-6)) * 0.85  # gentle limiter, peak ~0.85

    # Waveform lanes: show a channel only where it dominates (headsets also pick up their neighbours).
    eo = frame_peaks(own, BINS)
    ek = np.stack([frame_peaks(v, BINS) for v in others]) if others else np.zeros((1, BINS))
    # and only above -20 dB of the wearer's speech level (0.3 after gain): below that it is hiss, breath, bleed.
    gate = lambda e, ok: np.where(ok & (e >= 0.03), e, 0.15 * e)
    own_d = gate(eo, eo >= 0.6 * ek.max(axis=0))
    oth_d = gate(ek, ek >= 0.6 * eo).max(axis=0)
    top = max(own_d.max(), oth_d.max(), 1e-6)
    q = lambda a: [int(v) for v in np.clip((a / top) ** 0.7 * 100, 0, 100).round()]  # ^0.7: quiet speech visible

    # Activity checks used to prefer clean examples (others talking before the pause = crosstalk).
    b = int(BINS * (BEFORE - 2.5) / (BEFORE + AFTER)), int(BINS * BEFORE / (BEFORE + AFTER))
    cross = float((oth_d[b[0] : b[1]] > 0.25 * top).mean())
    return {"mix": mix.astype("float32"), "own": q(own_d), "oth": q(oth_d), "cross": cross}


def b64(x: np.ndarray, fmt: str) -> str:
    buf = io.BytesIO()
    if fmt == "ogg":
        sf.write(buf, x, SR, format="OGG", subtype="OPUS")
    else:
        sf.write(buf, x, SR, format="MP3", subtype="MPEG_LAYER_III")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- policy per example


def outcomes(r, theta: float, fb: float) -> dict:
    """Same rule as metrics.policy / metrics.timer, for one pause (times in ms after the speaker stopped)."""
    shift = r.label == 1
    now = r.p_shift >= theta
    m_t = DECISION_MS if now else fb

    def lane(t: float) -> dict:
        if shift:
            return {"kind": "answer", "t": round(t, 1)}
        if r.pause_ms > t:
            return {"kind": "interrupt", "t": round(t, 1)}
        return {"kind": "wait", "t": round(float(r.pause_ms), 1)}

    return {"timer": lane(TIMER_MS), "model": lane(m_t), "now": bool(now)}


def main() -> None:
    te, theta, fb, summary = load()
    print(f"test pauses after drop_leak: {len(te)}  theta={theta:.4f}  fallback={fb:.0f} ms")
    want = {"caught": 3, "saved": 3, "fail_hold": 1, "fail_shift": 1}
    used_sessions: set[str] = set()
    picked: dict[str, list] = {}
    rules = {}
    for cat, rule, cands in candidates(te, theta, fb):
        rules[cat] = rule
        print(f"\n[{cat}] {rule}\n  candidates: {len(cands)}")
        got = []
        for r in cands.head(40).itertuples():
            if len(got) == want[cat]:
                break
            if r.session in used_sessions:  # spread over meetings
                continue
            a = clip_audio(r)
            if a["cross"] > 0.15:  # others talking over the 2.5 s before the pause
                print(f"  skip {r.id}: crosstalk {a['cross']:.2f}")
                continue
            got.append((r, a))
            used_sessions.add(r.session)
        assert len(got) == want[cat], f"not enough clean examples for {cat}"
        picked[cat] = got

    order = [("caught", 0), ("saved", 0), ("caught", 1), ("saved", 1), ("caught", 2), ("saved", 2),
             ("fail_hold", 0), ("fail_shift", 0)]
    bob = pd.read_parquet(ROOT / "data" / "manifests" / f"{SRC}.parquet").set_index("id")["audio_path"]
    cards = []
    print("\nselected (in page order):")
    for cat, i in order:
        r, a = picked[cat][i]
        o = outcomes(r, theta, fb)
        bx, bsr = sf.read(ROOT / bob[r.id], dtype="float32")
        assert bsr == SR
        bx = bx * (0.85 / max(np.abs(bx).max(), 1e-6))
        ws = words(r.text)
        card = {
            "id": r.id, "cat": cat, "rule": rules[cat].replace(">=", "\u2265").replace("theta", "\u03b8"), "label": int(r.label), "session": r.session,
            "spk": r.speaker_letter, "taker": r.floor_taker or "", "words": " ".join(ws[-TAIL_WORDS:]),
            "cut": len(ws) > TAIL_WORDS, "p": float(r.p_shift), "p_orig": float(r.p_orig),
            "pause_ms": None if np.isnan(r.pause_ms) else round(float(r.pause_ms), 1),
            "next_ms": None if np.isnan(r.next_other_ms) else round(float(r.next_other_ms), 1),
            "timer": o["timer"], "model": o["model"], "now": o["now"],
            "t0": -BEFORE, "t1": AFTER, "own": a["own"], "oth": a["oth"],
            "ogg": b64(a["mix"], "ogg"), "mp3": b64(a["mix"], "mp3"), "bob": b64(bx, "ogg"),
            "bob_mp3": b64(bx, "mp3"), "bob_s": round(len(bx) / SR, 2),
        }
        cards.append(card)
        ev = f"pause {r.pause_ms:.0f} ms" if r.label == 0 else f"next speaker {r.floor_taker} at {r.next_other_ms:.0f} ms"
        print(f"  {cat:10s} {r.id}  label={'shift' if r.label else 'hold '}  p={r.p_shift:.3f} "
              f"(theta {theta:.3f}, v3 {r.p_orig:.3f})  {ev}  timer={o['timer']}  model={o['model']}  "
              f"\"{' '.join(ws[-10:])}\"")

    # Consistency checks against the policy rule.
    for c in cards:
        if c["label"] == 1:
            assert c["timer"] == {"kind": "answer", "t": TIMER_MS}
            assert c["model"]["t"] == (DECISION_MS if c["p"] >= theta else fb)
        else:
            assert (c["timer"]["kind"] == "interrupt") == (c["pause_ms"] > TIMER_MS)
        if c["cat"] == "caught":
            assert c["label"] == 1 and c["model"]["t"] == DECISION_MS
        if c["cat"] == "saved":
            assert c["timer"]["kind"] == "interrupt" and c["model"]["kind"] == "wait"
        if c["cat"] == "fail_hold":
            assert c["model"]["kind"] == "interrupt" and c["timer"]["kind"] == "wait"
        if c["cat"] == "fail_shift":
            assert c["label"] == 1 and c["model"]["t"] == fb

    page = TEMPLATE.replace("__DATA__", json.dumps({"cards": cards, "summary": summary, "timer_ms": TIMER_MS,
                                                    "decision_ms": DECISION_MS}).replace("</", "<\\/"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    print(f"\n{len(cards)} examples -> {OUT}  ({OUT.stat().st_size / 1e6:.2f} MB)")
    print("summary:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finished or pausing? Replay of real meeting pauses</title>
<style>
:root{
  --bg:#f7f6f2; --card:#ffffff; --ink:#151515; --ink2:#4a4a4a; --line:#d4d2cc; --grid:#e8e6e0;
  --spk:#1d6fcf; --oth:#e0601f;            /* speaker / others: blue + orange (CVD-safe pair) */
  --good:#0b7a1e; --good-bg:#e3f4e5; --bad:#c22a2a; --bad-bg:#fbe5e5; --warn:#9a5b00; --warn-bg:#fdf0d8;
  --pause:#efe9d6; --accent:#151515;
  font-size:clamp(14px, min(1.35vw, 2.45vh), 40px);
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;line-height:1.3}
button{font:inherit;color:inherit;cursor:pointer}
.slide{display:none;height:100vh;padding:1.3rem 2.6rem 3rem;flex-direction:column;gap:.75rem;overflow:hidden}
.slide.on{display:flex}
h1{font-size:2.6rem;margin:0;letter-spacing:-.01em}
h2{font-size:2rem;margin:0}
.top{display:flex;align-items:baseline;gap:1rem}
.count{font-size:1.1rem;color:var(--ink2);font-weight:600;white-space:nowrap}
.chip{font-size:1rem;font-weight:700;padding:.2em .7em;border-radius:99px;border:2px solid currentColor;white-space:nowrap}
.chip.hidden{visibility:hidden}
.quote{font-size:1.8rem;font-weight:600;line-height:1.25}
.quote .who{display:inline-block;font-size:1rem;font-weight:700;color:#fff;background:var(--spk);border-radius:.3em;
  padding:.1em .5em;vertical-align:.35em;margin-right:.5em}
.quote .stop{color:var(--ink2);font-weight:500;white-space:nowrap}
/* timeline grid: label column + plot column, rows share the same x scale */
.tl{display:grid;grid-template-columns:11rem 1fr;row-gap:.35rem;align-items:stretch;margin-top:1.3rem}
.lab{display:flex;flex-direction:column;justify-content:center;font-weight:700;font-size:1.05rem;padding-right:.8rem;text-align:right}
.lab small{font-weight:500;color:var(--ink2);font-size:.85rem}
.lab .sw{display:inline-block;width:.8em;height:.8em;border-radius:.15em;margin-right:.35em;vertical-align:-.05em}
.plot{position:relative}
.wave{height:4.6rem;background:var(--card);border:1px solid var(--line);border-radius:.4rem;overflow:hidden}
.wave canvas{width:100%;height:100%;display:block}
.axis{height:1.5rem;font-size:.9rem;color:var(--ink2)}
.axis span{position:absolute;top:.05rem;transform:translateX(-50%);white-space:nowrap;background:var(--bg);padding:0 .25em;z-index:6}
.lane{height:3.3rem;background:var(--card);border:1px solid var(--line);border-radius:.4rem}
.overlay{position:absolute;left:11rem;right:0;top:0;bottom:0;pointer-events:none}
.shade{position:absolute;top:0;height:calc(9.2rem + .35rem);background:var(--pause);opacity:.85;mix-blend-mode:multiply}
.vline{position:absolute;top:0;bottom:0;width:0;border-left:3px solid var(--ink)}
.vline.dec{border-left:3px dashed var(--ink)}
.vline.play{border-left:3px solid #7b2cbf;z-index:5}
.vtag{position:absolute;top:-1.55rem;transform:translateX(-50%);font-size:.85rem;font-weight:700;white-space:nowrap;
  background:var(--bg);padding:0 .3em}
.mask{position:absolute;top:0;height:calc(9.2rem + .35rem);right:0;border-radius:0 .4rem .4rem 0;
  background:repeating-linear-gradient(45deg,#cfcdc6 0 10px,#e2e0da 10px 20px);display:flex;align-items:center;
  justify-content:center;font-size:2.6rem;font-weight:800;color:#555;z-index:4}
.bar{position:absolute;top:.65rem;height:1.9rem;border-radius:.3rem;background:#cfcdc6}
.ev{position:absolute;top:.2rem;display:flex;align-items:center;gap:.4rem;transform:translateX(-1.45rem);
  white-space:nowrap;font-weight:700;font-size:1.05rem;padding:.3rem .7rem .3rem .4rem;border-radius:.5rem;border:2px solid;
  animation:pop .25s ease-out;z-index:3}
.ev.left{transform:translateX(calc(-100% + 1.45rem));flex-direction:row-reverse;padding:.35rem .4rem .35rem .7rem}
.ev svg{width:1.9rem;height:1.9rem;flex:none}
.good{color:var(--good);background:var(--good-bg);border-color:var(--good)}
.bad{color:var(--bad);background:var(--bad-bg);border-color:var(--bad)}
.warn{color:var(--warn);background:var(--warn-bg);border-color:var(--warn)}
.neutral{color:var(--ink);background:#ecebe6;border-color:#8a8882}
@keyframes pop{from{transform:translateX(-1.45rem) scale(.6);opacity:0}to{opacity:1}}
.ev.left{animation:popl .25s ease-out}
@keyframes popl{from{transform:translateX(calc(-100% + 1.45rem)) scale(.6);opacity:0}to{opacity:1}}
.controls{display:flex;gap:.55rem;align-items:center;flex-wrap:nowrap}
.controls .sp{flex:1}
.btn{white-space:nowrap;border:2px solid var(--ink);background:var(--card);border-radius:.6rem;padding:.45em 1em;font-weight:700;font-size:1.1rem;
  display:inline-flex;align-items:center;gap:.45em}
.btn:hover{background:#eeede8}
.btn kbd{font:inherit;font-size:.75em;border:1.5px solid currentColor;border-radius:.3em;padding:0 .35em;opacity:.7}
.btn.big{font-size:1.2rem;padding:.45em .85em}
.btn.primary{background:var(--ink);color:#fff}
.btn.primary:hover{background:#333}
.btn.sel{outline:4px solid #7b2cbf;outline-offset:2px}
.btn svg{width:1.3em;height:1.3em}
.btn.small{font-size:.95rem;padding:.3em .8em;border-width:1.5px}
.ask{font-size:1.2rem;font-weight:700;margin-left:.3rem;white-space:nowrap}
.result{display:flex;gap:1rem;align-items:stretch}
.truth{flex:1;border-radius:.7rem;padding:.5rem 1rem;font-size:1.2rem;border:3px solid var(--ink);background:var(--card);
  display:flex;flex-direction:column;justify-content:center;animation:fade .35s}
.truth b{font-size:1.5rem}
.truth .sub{color:var(--ink2);font-size:1.05rem;margin-top:.2rem}
.verdict{flex:1.3;border-radius:.7rem;padding:.5rem 1rem;font-size:1.3rem;font-weight:800;display:flex;align-items:center;gap:.7rem;
  border:3px solid;animation:fade .35s}
.verdict svg{width:2.6rem;height:2.6rem;flex:none}
.verdict .sub{display:block;font-size:1rem;font-weight:500;color:var(--ink2)}
@keyframes fade{from{opacity:0;transform:translateY(.4rem)}to{opacity:1}}
.score{font-size:1.1rem;color:var(--ink)}
.score b{font-variant-numeric:tabular-nums}
.foot{position:fixed;left:0;right:0;bottom:0;height:2.4rem;white-space:nowrap;display:flex;align-items:center;gap:1rem;padding:0 2.6rem;
  font-size:.85rem;color:var(--ink2);background:var(--bg);border-top:1px solid var(--line)}
.foot .sp{flex:1}
.foot .nav{font-size:.95rem;padding:.1em .8em}
.foot .txt{overflow:hidden;text-overflow:ellipsis}
.dots{display:flex;gap:.35rem}
.dots i{width:.7rem;height:.7rem;border-radius:50%;background:#cfcdc6;display:block}
.dots i.on{background:var(--ink)}
/* intro + summary */
.lead{font-size:1.6rem;max-width:58rem;margin:0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:1.4rem}
.box{background:var(--card);border:1px solid var(--line);border-radius:.8rem;padding:1rem 1.3rem;font-size:1.2rem}
.box h3{margin:0 0 .4rem;font-size:1.35rem}
.box p{margin:.3rem 0}
.keys{font-size:1.05rem;color:var(--ink2)}
.keys kbd{font:inherit;font-weight:700;color:var(--ink);border:1.5px solid var(--ink2);border-radius:.3em;padding:0 .35em;margin:0 .1em}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:1.2rem}
.tile{background:var(--card);border:1px solid var(--line);border-radius:.8rem;padding:1rem 1.3rem;display:flex;flex-direction:column;gap:.3rem}
.tile .k{font-size:1.15rem;font-weight:700;color:var(--ink2)}
.tile .v{font-size:3.2rem;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums;line-height:1.05}
.tile .v small{font-size:1.4rem;font-weight:700}
.tile .d{font-size:1.05rem;color:var(--ink2)}
.tile.hero{border:3px solid var(--good)}
.tile.hero .v{color:var(--good)}
.fine{font-size:.95rem;color:var(--ink2);margin:0}
.rules{font-size:.95rem;color:var(--ink2);margin:0;padding-left:1.2rem}
.rules li{margin:.15rem 0}
.mini{display:inline-flex;align-items:center;gap:.3em;font-weight:700;border:2px solid;border-radius:.4em;padding:0 .4em}
.mini svg{width:1.2em;height:1.2em}
</style></head>
<body>
<div id="deck"></div>
<div class="foot">
  <span class="txt">Audio: AMI Meeting Corpus (CC BY 4.0) &middot; examples selected to illustrate; overall numbers are in the report</span>
  <span class="sp"></span>
  <span class="dots" id="dots"></span>
  <button class="btn nav" id="prev" aria-label="Previous">&larr; Prev</button>
  <button class="btn nav" id="next" aria-label="Next">Next &rarr;</button>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const S = D.summary, TIMER = D.timer_ms / 1000, DEC = D.decision_ms / 1000, FB = S.fallback_ms / 1000;
const ICON = {
  check: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="11" fill="currentColor"/><path d="M6.5 12.5l3.5 3.5 7.5-8" stroke="#fff" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  cross: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="11" fill="currentColor"/><path d="M8 8l8 8M16 8l-8 8" stroke="#fff" stroke-width="2.6" stroke-linecap="round"/></svg>',
  talk: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="11" fill="currentColor"/><path d="M7 8.5h10a1 1 0 0 1 1 1v4.5a1 1 0 0 1-1 1h-5l-3.2 2.6V15H7a1 1 0 0 1-1-1V9.5a1 1 0 0 1 1-1z" fill="#fff"/></svg>',
  clock: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="11" fill="currentColor"/><circle cx="12" cy="12" r="6.5" stroke="#fff" stroke-width="2" fill="none"/><path d="M12 8.5V12l2.5 1.6" stroke="#fff" stroke-width="2" fill="none" stroke-linecap="round"/></svg>',
  play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5l12 7-12 7z" fill="currentColor"/></svg>',
  pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z" fill="currentColor"/></svg>',
  eye: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M1.5 12S5.5 5 12 5s10.5 7 10.5 7-4 7-10.5 7S1.5 12 1.5 12z" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="3.2" fill="currentColor"/></svg>',
};
const CAT = {
  caught: {txt: "Model answers sooner", cls: "good"},
  saved: {txt: "Model avoids an interruption", cls: "good"},
  fail_hold: {txt: "Honest failure: short start of a turn", cls: "bad"},
  fail_shift: {txt: "Honest failure: end of a long turn", cls: "warn"},
};
const s2 = t => t.toFixed(2) + " s";
const ms = t => Math.round(t * 1000) + " ms";
const pct = x => (100 * x).toFixed(1) + "%";
const esc = s => s.replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const canOgg = !!document.createElement("audio").canPlayType('audio/ogg; codecs="opus"');
const src = (ogg, mp3) => canOgg ? "data:audio/ogg;base64," + ogg : "data:audio/mpeg;base64," + mp3;

/* ------------------------------------------------------------ slides */
const deck = document.getElementById("deck");
const slides = [];
let cur = 0, slow = false;

function introSlide() {
  const el = document.createElement("section");
  el.className = "slide";
  el.innerHTML = `
  <h1>Finished, or just pausing?</h1>
  <p class="lead">Real pauses from recorded meetings the model never saw. For each one: listen up to the moment
  the speaker stops, let the room guess, then reveal what Bob would do &mdash; today, and with the model.</p>
  <div class="two">
    <div class="box"><h3>${ICON.clock.replace('<svg', '<svg style="width:1.1em;height:1.1em;vertical-align:-.2em;color:var(--ink2)"')} Bob today</h3>
      <p>Waits for <b>700 ms</b> of silence, then answers. Every time.</p>
      <p>If the speaker was only pausing for longer than that, Bob <b>talks over them</b>.</p></div>
    <div class="box"><h3>${ICON.talk.replace('<svg', '<svg style="width:1.1em;height:1.1em;vertical-align:-.2em;color:var(--ink2)"')} Bob with the model</h3>
      <p>At <b>200 ms</b> of silence the model scores &ldquo;finished?&rdquo; (0 to 1).</p>
      <p>Score &ge; <b>${S.theta.toFixed(2)}</b>: answer right away. Otherwise wait, and answer at
      <b>${ms(FB)}</b> unless the speaker goes on first.</p></div>
  </div>
  <div class="box" style="font-size:1.1rem">
    <span class="mini" style="color:var(--spk)">blue</span> = the person who just spoke &nbsp;
    <span class="mini" style="color:var(--oth)">orange</span> = everyone else &nbsp;
    <span class="mini" style="color:var(--ink2);background:var(--pause)">beige</span> = the silence &nbsp;
    <span class="mini" style="color:var(--ink)">- - -</span> = the model decides (200 ms)
  </div>
  <p class="keys"><kbd>&rarr;</kbd>/<kbd>&larr;</kbd> next / previous &nbsp; <kbd>Space</kbd> play / pause &nbsp;
  <kbd>1</kbd>/<kbd>2</kbd> audience guess &nbsp; <kbd>R</kbd> reveal (again: show all) &nbsp;
  <kbd>S</kbd> slow motion &nbsp; <kbd>B</kbd> what Bob&rsquo;s microphone heard &nbsp; <kbd>0</kbd> reset the pause</p>`;
  return {el, enter() {}, leave() {}, key() { return false; }};
}

function summarySlide() {
  const el = document.createElement("section");
  el.className = "slide";
    el.innerHTML = `
  <div class="top"><h1>Over the whole test set</h1></div>
  <p class="lead" style="font-size:1.35rem">${S.n.toLocaleString("en")} pauses from ${S.n_meetings} held-out meetings
  (${S.n_shift.toLocaleString("en")} finished, ${S.n_hold.toLocaleString("en")} pausing), scored on the audio as
  Bob&rsquo;s microphone would hear it.</p>
  <div class="tiles">
    <div class="tile"><span class="k">Bob today (700 ms timer)</span>
      <span class="v">700 <small>ms</small></span><span class="d">to answer, every time</span>
      <span class="v" style="font-size:2.2rem">${pct(S.timer_int)}</span><span class="d">of mid-turn pauses: Bob talks over the speaker</span></div>
    <div class="tile"><span class="k">With the model</span>
      <span class="v">${Math.round(S.model_lat)} <small>ms</small></span>
      <span class="d">average time to answer (95% CI ${Math.round(S.lat_lo)}&ndash;${Math.round(S.lat_hi)});
      ${pct(S.shift_now)} of finished turns answered at 200 ms</span>
      <span class="v" style="font-size:2.2rem">${pct(S.model_int)}</span>
      <span class="d">of mid-turn pauses interrupted (95% CI ${pct(S.int_lo)}&ndash;${pct(S.int_hi)})</span></div>
    <div class="tile hero"><span class="k">Fair comparison</span>
      <span class="v">${Math.round(S.saved)} <small>ms faster</small></span>
      <span class="d">than a timer that interrupts just as often (it would wait ${Math.round(S.eq_timer_ms)} ms).
      95% CI ${Math.round(S.saved_lo)}&ndash;${Math.round(S.saved_hi)} ms, resampling speakers.</span></div>
  </div>
  <p class="fine">Model: Smart Turn v3 fine-tuned on AMI meetings. Threshold ${S.theta.toFixed(3)} and ${ms(FB)} fallback chosen
  on the validation meetings, then scored once on test. 95% confidence intervals from 1,000 resamples of speakers.
  Mid-turn pause = the same person goes on within 3 s and nobody else takes the floor.</p>`;
  return {el, enter() {}, leave() {}, key() { return false; }};
}

function rulesSlide() {
  const el = document.createElement("section");
  el.className = "slide";
  const cats = D.cards.map(c => c.cat).filter((c, i, a) => a.indexOf(c) === i);
  el.innerHTML = `<h2>How the examples were picked</h2>
  <p class="lead" style="font-size:1.25rem">Selected to illustrate, by fixed rules applied to the test meetings
  (no hand-picking): the first matches in the order given, at most one per meeting, skipping clips where others
  talk over the 2.5 s before the pause. Two of the eight are failures on purpose.</p>
  <div class="box" style="font-size:1.1rem">${cats.map(c => `<p><span class="mini ${CAT[c].cls}">${CAT[c].txt}</span>
    ${esc(D.cards.find(x => x.cat === c).rule)}</p>`).join("")}</div>
  <p class="fine">Waveforms: each person&rsquo;s own headset microphone. Sound: the speaker&rsquo;s headset mixed with
  everyone else&rsquo;s, so replies are audible. The model scored the same moment as re-recorded through a simulated
  Bob microphone in a room (button &ldquo;Bob&rsquo;s mic&rdquo;). Audio: AMI Meeting Corpus, CC BY 4.0.</p>`;
  return {el, enter() {}, leave() {}, key() { return false; }};
}

function cardSlide(c, idx, total) {
  const el = document.createElement("section");
  el.className = "slide";
  const T0 = c.t0, T1 = c.t1, X = t => (100 * (t - T0) / (T1 - T0)).toFixed(3) + "%";
  const quote = (c.cut ? "&hellip;" : "") + esc(c.words);
  const tick = [];
  for (let t = Math.ceil(T0); t <= Math.floor(T1); t++)
    tick.push(t === 0 ? `<span style="left:${X(t)};transform:translateX(calc(-100% - .3rem))">stops talking &#9656;</span>`
      : `<span style="left:${X(t)}">${(t > 0 ? "+" : "") + t} s</span>`);
  el.innerHTML = `
  <div class="top"><span class="count">Pause ${idx} of ${total}</span>
    <span class="chip hidden ${CAT[c.cat].cls}" data-r="chip">${CAT[c.cat].txt}</span></div>
  <div class="quote"><span class="who">Speaker ${esc(c.spk)}</span>&ldquo;${quote}&rdquo; <span class="stop">&hellip;then silence</span></div>
  <div class="tl">
    <div class="lab" style="grid-row:1"><span><span class="sw" style="background:var(--spk)"></span>Speaker ${esc(c.spk)}</span></div>
    <div class="plot wave" style="grid-row:1"><canvas data-r="cOwn"></canvas></div>
    <div class="lab" style="grid-row:2"><span><span class="sw" style="background:var(--oth)"></span>Everyone else</span></div>
    <div class="plot wave" style="grid-row:2"><canvas data-r="cOth"></canvas></div>
    <div class="lab" style="grid-row:3"></div>
    <div class="plot axis" style="grid-row:3">${tick.join("")}</div>
    <div class="lab" style="grid-row:4">Bob today<small>700 ms timer</small></div>
    <div class="plot lane" style="grid-row:4" data-r="lTimer"></div>
    <div class="lab" style="grid-row:5">With the model<small data-r="pinfo">decides at 200 ms</small></div>
    <div class="plot lane" style="grid-row:5" data-r="lModel"></div>
    <div class="overlay" style="grid-row:1 / 6;grid-column:1 / 3">
      <div class="shade" data-r="shade" style="left:${X(0)};width:0"></div>
      <div class="vline" style="left:${X(0)}"></div>
      <div class="vline dec" style="left:${X(DEC)}"><span class="vtag" style="left:0">200 ms</span></div>
      <div class="mask" data-r="mask" style="left:${X(DEC)}">?</div>
      <div class="vline play" data-r="play" style="left:${X(T0)}"></div>
    </div>
  </div>
  <div class="controls" data-r="pre">
    <button class="btn big" data-r="bPlay">${ICON.play}<span>Play to the pause</span> <kbd>Space</kbd></button>
    <span class="ask">Audience guess:</span>
    <button class="btn big" data-r="g1">Finished <kbd>1</kbd></button>
    <button class="btn big" data-r="g2">Pausing <kbd>2</kbd></button>
    <button class="btn big primary" data-r="bRev">${ICON.eye}<span>Reveal</span> <kbd>R</kbd></button>
    <span class="sp"></span>
  </div>
  <div class="result" data-r="res"></div>`;
  // the overlay spans the whole grid: put it in the grid's first row, absolutely sized to the plot column
  const q = k => el.querySelector(`[data-r="${k}"]`);
  const ov = el.querySelector(".overlay");
  const tl = el.querySelector(".tl");
  tl.style.position = "relative";
  ov.style.position = "absolute";

  let audio = null, bobAudio = null, revealed = false, showAll = false, stopAt = Infinity, raf = 0, guess = 0;
  // Clock: the audio element's position; if the browser cannot play sound, a wall clock stands in so the
  // timeline still animates (noAudio). Positions are seconds into the clip.
  let noAudio = false, run = null, held = 0;
  const DUR = T1 - T0, speed = () => slow ? 0.5 : 1;
  const pos = () => noAudio ? (run ? Math.min(run.pos + (performance.now() - run.t0) / 1000 * speed(), DUR) : held)
                            : (audio ? audio.currentTime : 0);
  const playing = () => noAudio ? !!run : !!(audio && !audio.paused && !audio.ended);
  const rel = () => pos() + T0;
  function seek(p) {
    if (noAudio) { if (run) run = {pos: p, t0: performance.now()}; else held = p; }
    else if (audio) audio.currentTime = p;
  }
  function halt() {
    if (noAudio) { held = pos(); run = null; } else if (audio) audio.pause();
  }
  const shown = new Set();

  function draw(cv, peaks, color) {
    const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr));
    const g = cv.getContext("2d"), w = cv.width, h = cv.height, n = peaks.length, bw = w / n;
    g.clearRect(0, 0, w, h);
    g.fillStyle = "#e8e6e0"; g.fillRect(0, h / 2 - dpr * .5, w, dpr);
    g.fillStyle = color;
    for (let i = 0; i < n; i++) {
      const a = Math.max(peaks[i] / 100 * (h * .46), dpr * .5);
      g.fillRect(i * bw, h / 2 - a, Math.max(bw - dpr * .4, dpr * .6), 2 * a);
    }
  }
  function redraw() {
    const cs = getComputedStyle(document.documentElement);
    draw(q("cOwn"), c.own, cs.getPropertyValue("--spk").trim());
    draw(q("cOth"), c.oth, cs.getPropertyValue("--oth").trim());
  }

  // When each lane "acts" (seconds after the speaker stopped) and how it is shown.
  function laneEvents(l, who) {
    const t = l.t / 1000;
    if (l.kind === "answer") {
      let cls = "neutral", txt = `Answers at ${s2(t)}`;
      if (who === "model") {
        const d = TIMER - t;
        if (d > 0.001) { cls = "good"; txt = `Answers at ${s2(t)}: ${ms(d)} sooner`; }
        else if (d < -0.001) { cls = "warn"; txt = `Answers at ${s2(t)}: ${ms(-d)} later`; }
      }
      return {t, cls, icon: cls === "good" ? "check" : (cls === "warn" ? "clock" : "talk"), txt};
    }
    if (l.kind === "interrupt") return {t, cls: "bad", icon: "cross", txt: `Talks over them at ${s2(t)}`};
    return {t, cls: "good", icon: "check", txt: `Waits: they went on at ${s2(t)}`};
  }
  const evT = laneEvents(c.timer, "timer"), evM = laneEvents(c.model, "model");
  const truthT = c.label === 1 ? c.next_ms / 1000 : c.pause_ms / 1000;
  const endT = Math.max(evT.t, evM.t, truthT) + 0.15;

  function lane(box, ev, now, key) {
    const t = showAll ? ev.t : Math.min(now, ev.t);
    let bar = box.querySelector(".bar");
    if (!bar) { bar = document.createElement("div"); bar.className = "bar"; box.appendChild(bar); }
    bar.style.left = X(0);
    bar.style.width = Math.max(0, 100 * Math.max(0, t) / (T1 - T0)).toFixed(3) + "%";
    if ((showAll || now >= ev.t) && !shown.has(key)) {
      shown.add(key);
      const e = document.createElement("div");
      e.className = "ev " + ev.cls + (ev.t > 2.2 ? " left" : "");
      e.style.left = X(ev.t);
      e.innerHTML = ICON[ev.icon] + "<span>" + ev.txt + "</span>";
      box.appendChild(e);
    }
  }

  function update() {
    const t = rel();
    q("play").style.left = X(Math.min(Math.max(t, T0), T1));
    if (!revealed) return;
    const vis = showAll ? T1 : Math.max(DEC, t);
    q("mask").style.left = X(Math.min(vis, T1));
    q("mask").style.display = vis >= T1 - 0.01 ? "none" : "flex";
    q("mask").textContent = "";
    const shadeEnd = showAll ? truthT : Math.min(Math.max(t, DEC), truthT);
    q("shade").style.width = (100 * shadeEnd / (T1 - T0)).toFixed(3) + "%";
    if (showAll || t >= DEC) {
      q("pinfo").innerHTML = `score <b>${c.p.toFixed(2)}</b> ${c.now ? "&ge;" : "&lt;"} ${S.theta.toFixed(2)}`;
    }
    lane(q("lTimer"), evT, t, "T");
    lane(q("lModel"), evM, t, "M");
    if ((showAll || t >= endT || t >= T1 - 0.05) && !shown.has("V")) { shown.add("V"); verdict(); }
  }

  function verdict() {
    q("chip").classList.remove("hidden");
    const finished = c.label === 1;
    const truth = finished
      ? `<b>Finished.</b><span>Speaker ${esc(c.taker)} took over after ${s2(c.next_ms / 1000)}.</span>`
      : `<b>Just pausing.</b><span>Speaker ${esc(c.spk)} went on after ${s2(c.pause_ms / 1000)}.</span>`;
    const g = guess ? `<span class="sub">Audience guessed: ${guess === 1 ? "finished" : "pausing"}
      (${(guess === 1) === finished ? "right" : "wrong"}).</span>` : "";
    let v;
    if (c.cat === "caught") v = {cls: "good", icon: "check", t: `Answers ${ms(TIMER - DEC)} sooner than Bob today`,
      s: `Model score ${c.p.toFixed(2)}: sure the turn is over at 200 ms.`};
    else if (c.cat === "saved") v = {cls: "good", icon: "check", t: "No interruption: today Bob would have cut in",
      s: `Model score ${c.p.toFixed(2)}: not finished, so it keeps waiting.`};
    else if (c.cat === "fail_hold") v = {cls: "bad", icon: "cross", t: "Model cuts in; the timer would have waited",
      s: `Score ${c.p.toFixed(2)} after just ${c.words.split(" ").length === 1 ? "one word" : "two words"}: short starts look finished to it.`};
    else v = {cls: "warn", icon: "clock", t: `Model is ${ms(FB - TIMER)} slower than Bob today`,
      s: `Score ${c.p.toFixed(2)}: it missed the end of a long turn and fell back to ${ms(FB)}.`};
    q("res").innerHTML = `<div class="truth">${truth}${g}</div>
      <div class="verdict ${v.cls}">${ICON[v.icon]}<span>${v.t}<span class="sub">${v.s}</span></span></div>`;
  }

  function loop() {
    if (playing() && rel() >= stopAt) { halt(); seek(stopAt - T0); }
    if (noAudio && run && pos() >= DUR) halt();
    update();
    if (playing()) raf = requestAnimationFrame(loop);
    else { raf = 0; setPlayIcon(); }
  }
  function setPlayIcon() {
    const on = playing();
    q("bPlay").innerHTML = (on ? ICON.pause : ICON.play) + `<span>${on ? "Pause" : (revealed ? "Play" : "Play to the pause")}</span>` +
      (noAudio ? " <small>(no sound)</small>" : "") + " <kbd>Space</kbd>";
  }
  function ensureAudio() {
    if (!audio) {
      audio = new Audio(src(c.ogg, c.mp3));
      audio.preservesPitch = true;
      audio.addEventListener("ended", () => { update(); setPlayIcon(); });
    }
    audio.playbackRate = slow ? 0.5 : 1;
  }
  function kick() { if (!raf) raf = requestAnimationFrame(loop); setPlayIcon(); }
  function start() {
    ensureAudio();
    if (bobAudio) bobAudio.pause();
    if (noAudio) { run = {pos: held, t0: performance.now()}; kick(); return; }
    audio.play().then(kick).catch(() => {  // no sound available: keep the show going on the wall clock
      noAudio = true; held = audio.currentTime || 0; run = {pos: held, t0: performance.now()}; kick();
    });
    kick();
  }
  function toggle() {
    ensureAudio();
    if (playing()) { halt(); setPlayIcon(); return; }
    if (!revealed) {
      stopAt = DEC;
      if (rel() >= DEC - 0.02) seek(0);
    } else {
      stopAt = Infinity;
      if (rel() >= T1 - 0.05) seek(0);
    }
    start();
  }
  function reveal() {
    if (revealed) { showAll = true; update(); return; }
    revealed = true;
    ensureAudio();
    stopAt = Infinity;
    q("mask").textContent = "";
    // never listened yet: replay the last 1.5 s before the pause for context; otherwise carry on from here
    if (rel() < DEC - 0.05) seek(Math.max(0, -1.5 - T0));
    q("bRev").innerHTML = ICON.eye + "<span>Show all</span> <kbd>R</kbd>";
    if (!playing()) start();
  }
  function setGuess(k) {
    guess = guess === k ? 0 : k;
    q("g1").classList.toggle("sel", guess === 1); q("g2").classList.toggle("sel", guess === 2);
    if (shown.has("V")) { shown.delete("V"); verdict(); shown.add("V"); }
  }
  function bob() {
    halt(); setPlayIcon();
    if (!bobAudio) bobAudio = new Audio(src(c.bob, c.bob_mp3));
    bobAudio.currentTime = 0; bobAudio.play().catch(() => {});
  }
  function reset() {
    halt(); seek(0);
    if (bobAudio) bobAudio.pause();
    revealed = false; showAll = false; shown.clear(); guess = 0; stopAt = Infinity;
    q("mask").style.display = "flex"; q("mask").style.left = X(DEC); q("mask").textContent = "?";
    q("shade").style.width = "0"; q("res").innerHTML = ""; q("chip").classList.add("hidden");
    q("pinfo").textContent = "decides at 200 ms";
    q("lTimer").innerHTML = ""; q("lModel").innerHTML = "";
    q("g1").classList.remove("sel"); q("g2").classList.remove("sel");
    q("bRev").innerHTML = ICON.eye + "<span>Reveal</span> <kbd>R</kbd>";
    setPlayIcon(); update();
  }
  q("bPlay").onclick = toggle; q("bRev").onclick = reveal;
  q("g1").onclick = () => setGuess(1); q("g2").onclick = () => setGuess(2);
  const bb = document.createElement("button");
  bb.className = "btn small"; bb.title = `The ${c.bob_s.toFixed(1)} s the model scored, as Bob\u2019s microphone would hear it`;
  bb.innerHTML = `Bob&rsquo;s mic <kbd>B</kbd>`;
  bb.onclick = bob; q("pre").appendChild(bb);

  return {
    el,
    enter() { redraw(); update(); setPlayIcon(); },
    leave() { halt(); if (bobAudio) bobAudio.pause(); },
    resize() { redraw(); },
    key(e) {
      const k = e.key.toLowerCase();
      if (e.key === " ") { toggle(); return true; }
      if (k === "r") { reveal(); return true; }
      if (k === "1" || k === "f") { setGuess(1); return true; }
      if (k === "2" || k === "p") { setGuess(2); return true; }
      if (k === "b") { bob(); return true; }
      if (k === "0") { reset(); return true; }
      return false;
    },
    rate() {
      if (audio) audio.playbackRate = speed();
      if (run) {  // re-anchor the wall clock at the old speed (slow was just toggled)
        const now = performance.now();
        run = {pos: Math.min(run.pos + (now - run.t0) / 1000 * (slow ? 1 : 0.5), DUR), t0: now};
      }
    },
  };
}

slides.push(introSlide());
D.cards.forEach((c, i) => slides.push(cardSlide(c, i + 1, D.cards.length)));
slides.push(summarySlide());
slides.push(rulesSlide());
slides.forEach(s => deck.appendChild(s.el));
const dots = document.getElementById("dots");
dots.innerHTML = slides.map(() => "<i></i>").join("");

function go(i) {
  i = Math.max(0, Math.min(slides.length - 1, i));
  slides[cur].leave(); slides[cur].el.classList.remove("on");
  cur = i;
  slides[cur].el.classList.add("on"); slides[cur].enter();
  [...dots.children].forEach((d, k) => d.classList.toggle("on", k === cur));
  history.replaceState(null, "", "#" + (cur + 1));
}
document.getElementById("prev").onclick = () => go(cur - 1);
document.getElementById("next").onclick = () => go(cur + 1);
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "ArrowRight" || e.key === "PageDown") { go(cur + 1); e.preventDefault(); return; }
  if (e.key === "ArrowLeft" || e.key === "PageUp") { go(cur - 1); e.preventDefault(); return; }
  if (e.key === "Home") { go(0); e.preventDefault(); return; }
  if (e.key === "End") { go(slides.length - 1); e.preventDefault(); return; }
  if (e.key.toLowerCase() === "s") {
    slow = !slow; slides.forEach(s => s.rate && s.rate());
    document.title = (slow ? "[0.5x] " : "") + document.title.replace(/^\[0\.5x\] /, ""); e.preventDefault(); return;
  }
  if (slides[cur].key(e)) e.preventDefault();
});
window.addEventListener("resize", () => slides[cur].resize && slides[cur].resize());
document.querySelectorAll("button").forEach(b => b.addEventListener("keydown", e => { if (e.key === " ") e.preventDefault(); }));
document.querySelectorAll("button").forEach(b => b.addEventListener("keyup", e => { if (e.key === " ") e.preventDefault(); }));
go(Math.max(0, Math.min(slides.length - 1, (parseInt(location.hash.slice(1)) || 1) - 1)));
// ?demo=N&reveal=1 : jump to a slide already revealed (used for screenshots)
const qs = new URLSearchParams(location.search);
if (qs.get("reveal")) setTimeout(() => { const s = slides[cur]; s.key({key: "r"}); s.key({key: "r"}); }, 50);
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
