"""Listening check of the automatic hold/shift labels (AMI test pauses).

    uv run --no-sync python scripts/label_audit.py make            # -> data/audit/index.html + 100 clips
    (open data/audit/index.html in a browser, answer, press "Download answers" -> label_audit_answers.json)
    uv run --no-sync python scripts/label_audit.py score ~/Downloads/label_audit_answers.json

Sample: 50 holds + 50 shifts drawn at random (seed 0) from the AMI test split (pauses without someone else
talking at the onset, the ones every model is scored on). Each clip is stereo: LEFT = the speaker's own
headset, RIGHT = the table microphone (everyone), from 3 s before the pause onset to 3.5 s after, with a short
beep at the onset. The question is the label's definition: after the beep, does the SAME person go on talking
within about 3 s, before anyone else takes over? The page never shows the automatic label.
`score` writes runs/analysis/label_audit.json: agreement, Cohen's kappa, and both error directions.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from turntaking.manifest import ROOT, load_manifest

RAW = ROOT / "data" / "raw" / "ami" / "audio"
OUT = ROOT / "data" / "audit"
SR = 16000
BEFORE, AFTER = 3.0, 3.5


def read(meeting: str, channel: str, t0: float, t1: float) -> np.ndarray:
    with sf.SoundFile(RAW / meeting / f"{meeting}.{channel}.flac") as f:
        sr = f.samplerate
        f.seek(max(0, int(t0 * sr)))
        x = f.read(int((t1 - t0) * sr), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import soxr
        x = soxr.resample(x, sr, SR)
    return x


def norm(x: np.ndarray, peak: float = 0.8) -> np.ndarray:
    m = np.abs(x).max()
    return x * (peak / m) if m > 0 else x


def make(n: int = 100, seed: int = 0) -> None:
    man = load_manifest(ROOT / "data" / "manifests" / "ami_headset.parquet")
    t = man[(man.split == "test") & ~man.overlap_at_onset]
    pick = pd.concat([t[t.label == k].sample(n // 2, random_state=seed) for k in (0, 1)]).sample(frac=1, random_state=seed)
    OUT.mkdir(parents=True, exist_ok=True)
    beep_t = np.arange(int(0.08 * SR)) / SR
    beep = 0.25 * np.sin(2 * np.pi * 1000 * beep_t) * np.hanning(len(beep_t))
    rows, items = [], []
    for i, r in enumerate(pick.itertuples(), 1):
        t0, t1 = r.onset_s - BEFORE, r.onset_s + AFTER
        own = norm(read(r.session, r.channel, t0, t1))
        room = norm(read(r.session, "Array1-01", t0, t1))
        k = min(len(own), len(room))
        st = np.stack([own[:k], room[:k]], axis=1)
        b = int(BEFORE * SR)
        st[b : b + len(beep)] += beep[: max(0, min(len(beep), k - b))][:, None]
        name = f"clip{i:03d}.wav"
        sf.write(OUT / name, np.clip(st, -1, 1), SR, subtype="PCM_16")
        rows.append({"n": i, "id": r.id, "label": int(r.label), "reason": r.reason, "pause_ms": r.pause_ms,
                     "session": r.session, "speaker": r.speaker})
        words = " ".join((r.text or "").split()[-12:])
        items.append(f"""<div class="it" id="q{i}"><b>{i}.</b> <audio controls preload="none" src="{name}"></audio>
<span class="w">…{html.escape(words)}</span><br>
<label><input type="radio" name="q{i}" value="same"> same person continues</label>
<label><input type="radio" name="q{i}" value="other"> someone else takes over / nobody continues</label>
<label><input type="radio" name="q{i}" value="unsure"> can't tell</label></div>""")
    pd.DataFrame(rows).to_csv(OUT / "key.csv", index=False)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Label check: hold or shift?</title>
<style>body{{font:15px system-ui,sans-serif;max-width:900px;margin:2em auto;line-height:1.5}}
.it{{padding:.6em 0;border-bottom:1px solid #ddd}} .w{{color:#555;font-style:italic}} label{{margin-right:1.2em}}
#bar{{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:2px solid #333}}</style></head><body>
<h2>Label check: after the beep, who talks?</h2>
<p>Each clip: <b>left ear</b> = the speaker's own headset, <b>right ear</b> = the table microphone (everyone).
The <b>beep</b> marks where the speaker stopped. Answer <b>same person continues</b> if that same speaker
carries on within about 3 seconds before anyone else takes over. A quick "yeah" / "mm-hmm" from someone else
does not count as taking over. The grey text is what the speaker said just before the beep (to recognise them).
About 30 minutes; answers are saved in this browser, so you can stop and come back.</p>
<div id="bar"><span id="cnt"></span> &nbsp; <button onclick="dl()">Download answers</button></div>
{''.join(items)}
<script>
const K='label_audit_answers', N={len(rows)};
const A=JSON.parse(localStorage.getItem(K)||'{{}}');
function upd(){{document.getElementById('cnt').textContent=Object.keys(A).length+' / '+N+' answered';}}
document.querySelectorAll('input[type=radio]').forEach(e=>{{ if(A[e.name]===e.value) e.checked=true;
  e.addEventListener('change',()=>{{A[e.name]=e.value; localStorage.setItem(K,JSON.stringify(A)); upd();}});}});
function dl(){{const b=new Blob([JSON.stringify(A,null,1)],{{type:'application/json'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='label_audit_answers.json'; a.click();}}
upd();
</script></body></html>"""
    (OUT / "index.html").write_text(page)
    print(f"{len(rows)} clips -> {OUT / 'index.html'}")


def score(answers: Path) -> None:
    key = pd.read_csv(OUT / "key.csv")
    ans = json.loads(Path(answers).read_text())
    key["answer"] = key["n"].map(lambda n: ans.get(f"q{n}", ""))
    sure = key[key.answer.isin(["same", "other"])].copy()
    sure["human"] = (sure.answer == "other").astype(int)  # 1 = shift
    agree = float((sure.human == sure.label).mean())
    po, p1, h1 = agree, sure.label.mean(), sure.human.mean()
    pe = p1 * h1 + (1 - p1) * (1 - h1)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    res = {
        "answered": int((key.answer != "").sum()), "unsure": int((key.answer == "unsure").sum()),
        "scored": len(sure), "agreement": agree, "cohen_kappa": kappa,
        "auto_hold_but_human_shift": int(((sure.label == 0) & (sure.human == 1)).sum()),
        "auto_shift_but_human_hold": int(((sure.label == 1) & (sure.human == 0)).sum()),
        "holds_confirmed_%": 100 * float((sure[sure.label == 0].human == 0).mean()),
        "shifts_confirmed_%": 100 * float((sure[sure.label == 1].human == 1).mean()),
        "disagreements": sure[sure.human != sure.label][["n", "id", "label", "reason", "pause_ms"]].to_dict("records"),
    }
    out = ROOT / "runs" / "analysis" / "label_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("answers", nargs="?")
    a = ap.parse_args()
    if a.cmd == "make":
        make()
    elif not a.answers:
        sys.exit("score needs the answers file")
    else:
        score(Path(a.answers))


if __name__ == "__main__":
    main()
