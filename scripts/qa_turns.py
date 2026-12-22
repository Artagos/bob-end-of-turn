"""Q5 follow-up: per-turn interruption share, model vs a timer matched on the per-turn share. Writes runs/qa/q5_turns.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from qa_common import OUT, ROOT, M, load, pick  # noqa: E402
from qa_analyses import turn_ids  # noqa: E402

res = {}
for model in ["smartturn_ft_main_s0", "smartturn_ft_main_s1"]:
    src = "ami_headset_bobsim"
    df = load(src, model)
    va, te = df[df.split == "val"], df[df.split == "test"]
    th, f = pick(va)
    man = pd.read_parquet(ROOT / "data" / "fusion" / f"manifest_{src}.parquet")
    full = man[man.split == "test"].copy()
    full["turn"] = turn_ids(full)
    d = te.merge(full[["id", "turn"]], on="id")
    known = (d.label == 0) & d.pause_ms.notna()
    m_int = known & np.where(d.p_shift >= th, d.pause_ms > 200, d.pause_ms > f)
    model_share = d.assign(x=m_int).groupby("turn").x.any().mean()
    ts = np.arange(200, 1501, 10)
    shares = np.array([d.assign(x=known & (d.pause_ms > t)).groupby("turn").x.any().mean() for t in ts])
    t_match = float(np.interp(model_share, shares[::-1], ts[::-1]))
    lat = M.policy(te, th, f)["latency_mean"]
    # bootstrap over speakers of (t_match - lat)
    rng = np.random.default_rng(0)
    spk = d.speaker.unique()
    vals = []
    for _ in range(300):
        pick_s = rng.choice(spk, len(spk))
        dd = pd.concat([d[d.speaker == s].assign(turn=d[d.speaker == s].turn + f"#{i}") for i, s in enumerate(pick_s)])
        kn = (dd.label == 0) & dd.pause_ms.notna()
        ms = dd.assign(x=kn & np.where(dd.p_shift >= th, dd.pause_ms > 200, dd.pause_ms > f)).groupby("turn").x.any().mean()
        sh = np.array([dd.assign(x=kn & (dd.pause_ms > t)).groupby("turn").x.any().mean() for t in ts])
        tm = float(np.interp(ms, sh[::-1], ts[::-1]))
        lt = np.where(dd.p_shift >= th, 200, f)[dd.label == 1].mean()
        vals.append(tm - lt)
    res[model] = {"theta": th, "F": f, "model_turn_share": model_share, "model_latency": lat,
                  "timer_same_turn_share_ms": t_match, "per_turn_saved": t_match - lat,
                  "per_turn_saved_ci_300_speaker_resamples": list(np.percentile(vals, [2.5, 97.5])),
                  "timer_turn_share": {int(t): float(s) for t, s in zip(ts, shares) if t in (500, 600, 660, 700, 800, 950)}}
(OUT / "q5_turns.json").write_text(json.dumps(res, indent=2, default=float))
print(json.dumps(res, indent=2, default=float))
