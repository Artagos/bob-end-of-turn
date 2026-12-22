"""AMI analysis -> reports/ami.md (numbers only; the prose around them is in the report itself).

    uv run python scripts/analyze_ami.py            # prints markdown tables, writes reports/ami_*.png

Inputs: data/raw/ami/derived/pauses.parquet (every pause, uncapped) and the two manifests.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
TIMERS = [300, 500, 700, 1000, 1500]
SPLITS = ["train", "val", "test"]


def _cell(v, floatfmt: str) -> str:
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and v == v and v.is_integer() and abs(v) >= 100):
        return str(int(v))
    if isinstance(v, float):
        return floatfmt.format(v)
    return str(v)


def md(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.astype(object).itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v, floatfmt) for v in r) + " |")
    return "\n".join(lines)


def counts(df: pd.DataFrame, name: str) -> str:
    g = df.groupby("split").agg(meetings=("session" if "session" in df else "meeting", "nunique"),
                                speakers=("speaker", "nunique"), examples=("label", "size"),
                                shift=("label", "sum"))
    g["hold"] = g["examples"] - g["shift"]
    g["shift_%"] = 100.0 * g["shift"] / g["examples"]
    g = g.reindex(SPLITS)
    tot = pd.DataFrame([{"meetings": g.meetings.sum(), "speakers": g.speakers.sum(), "examples": g.examples.sum(),
                         "shift": g["shift"].sum(), "hold": g.hold.sum(),
                         "shift_%": 100.0 * g["shift"].sum() / g.examples.sum()}], index=["all"])
    g = pd.concat([g, tot]).reset_index(names="split")
    return f"**{name}**\n\n" + md(g)


def timer_table(p: pd.DataFrame) -> pd.DataFrame:
    holds = p[p.label == 0]
    shifts = p[p.label == 1]
    taken = shifts[(shifts.reason == "floor_taken") & ~shifts.overlap_at_onset]
    talk_min = p.drop_duplicates(["meeting", "speaker"]).speaker_talk_s.sum() / 60.0
    rows = []
    for t in TIMERS:
        intr = holds.pause_ms > t
        rows.append({
            "timer ms": t,
            "holds interrupted %": 100.0 * intr.mean(),
            "interruptions / 10 min of talk": 10.0 * intr.sum() / talk_min,
            "shift latency ms (mean = median)": float(t),
            "shifts where a human already took the floor %": 100.0 * (taken.next_other_ms < t).mean(),
        })
    return pd.DataFrame(rows)


def visibility(man: pd.DataFrame, n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Level drop (dB) from the last 500 ms of speech before the onset to the 200 ms decision window."""
    rng = np.random.default_rng(seed)
    ids = man.id.str.split(":", n=1).str[1]
    pick = rng.choice(len(man), min(n, len(man)), replace=False)
    out = []
    for i in pick:
        row = {"key": ids.iloc[i], "overlap_at_onset": man.overlap_at_onset.iloc[i]}
        for src in ("ami_headset", "ami_array"):
            x, sr = sf.read(ROOT / "data/clips" / src / man.session.iloc[i] / f"{ids.iloc[i]}.wav", dtype="float32")
            d = int(man.decision_ms.iloc[i] / 1000 * sr)
            if len(x) < d + sr // 2:
                break
            sil = x[-d:]
            sp = x[-d - sr // 2 : -d]
            row[src] = 10 * np.log10((sp**2).mean() + 1e-10) - 10 * np.log10((sil**2).mean() + 1e-10)
        else:
            out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    p = pd.read_parquet(ROOT / "data/raw/ami/derived/pauses.parquet")
    arr = pd.read_parquet(ROOT / "data/manifests/ami_array.parquet")
    p["session"] = p["meeting"]
    clean = p[~p.overlap_at_onset]
    print("## Counts\n")
    print(counts(p, "All derived pauses (natural distribution, before filtering)"), "\n")
    print(counts(clean, "Pauses with nobody else talking at the onset"), "\n")
    print(counts(arr, "Manifest examples (ami_array = ami_headset, same ids)"), "\n")
    r = p.groupby(["split", "reason"]).size().unstack(fill_value=0).reindex(SPLITS)
    print("**Reasons**\n\n" + md(r.reset_index()), "\n")
    pm = p.groupby(["split", "meeting"]).agg(pauses=("label", "size"), shift_pct=("label", lambda x: 100 * x.mean()))
    pm["examples"] = arr.groupby("session").size().reindex(pm.index.get_level_values(1)).fillna(0).astype(int).values
    pm["example_shift_pct"] = (100 * arr.groupby("session").label.mean()).reindex(pm.index.get_level_values(1)).values
    pm = pm.reindex(SPLITS, level=0)
    print("**Per meeting** (pauses = all derived; examples = in the manifests)\n\n" + md(pm.reset_index()), "\n")
    print("Flags in manifest: own_backchannel %.1f%%, backchannel_in_pause %.1f%%\n" % (
        100 * arr.own_backchannel.mean(), 100 * arr.backchannel_in_pause.mean()))

    print("## Hold pause lengths (ms)\n")
    print("![hold pauses](ami_hold_pauses.png)\n")
    qs = [10, 25, 50, 75, 90, 95, 99]
    rows = []
    for name, d in [("all pauses", p), ("no overlap at onset", clean), ("manifest", arr)]:
        for sp in SPLITS + ["all"]:
            h = d[(d.label == 0) & ((d.split == sp) if sp != "all" else True)].pause_ms
            if h.empty:
                continue
            rows.append({"set": name, "split": sp, "holds": len(h), "mean": h.mean(),
                         **{f"p{q}": np.percentile(h, q) for q in qs}})
    print(md(pd.DataFrame(rows), "{:.0f}"), "\n")

    print("## Fixed-timer baseline\n")
    for name, d in [("all pauses", p), ("no overlap at onset (= manifest population, uncapped)", clean)]:
        print(f"**{name}** ({(d.label == 0).sum()} holds, {(d.label == 1).sum()} shifts)\n")
        print(md(timer_table(d)), "\n")
    rows = []
    for sp in [s for s in SPLITS if (clean.split == s).any()]:
        t = timer_table(clean[clean.split == sp])
        rows.append({"split": sp, **{f"{int(tm)} ms": v for tm, v in zip(t["timer ms"], t["holds interrupted %"])}})
    print("**Holds interrupted % per split (no overlap at onset)**\n\n" + md(pd.DataFrame(rows)), "\n")
    taken = clean[(clean.reason == "floor_taken")]
    print("Human floor-transfer gap (next speaker's start - onset) on floor_taken shifts with no overlap at onset: "
          "median %.0f ms, p25 %.0f, p75 %.0f\n" % tuple(np.percentile(taken.next_other_ms, [50, 25, 75])))

    # histogram + survival curve of hold pauses
    h = clean[clean.label == 0].pause_ms.to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(h, bins=np.arange(200, 3001, 50), color="#4a7bb7")
    ax[0].set_xlabel("hold pause length (ms)")
    ax[0].set_ylabel("holds")
    ax[0].set_title(f"AMI hold pauses (n={len(h)}, nobody else talking at onset)")
    xs = np.arange(200, 3001, 10)
    ax[1].plot(xs, [100 * (h > x).mean() for x in xs], color="#4a7bb7")
    for t in TIMERS:
        ax[1].axvline(t, color="#999", lw=0.8, ls="--")
        ax[1].annotate(f"{t}: {100 * (h > t).mean():.0f}%", (t, 100 * (h > t).mean()), fontsize=8,
                       xytext=(4, 4), textcoords="offset points")
    ax[1].set_xlabel("fixed timer (ms)")
    ax[1].set_ylabel("holds interrupted (%)")
    ax[1].set_title("Interruption rate of a fixed timer on holds")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "ami_hold_pauses.png", dpi=120)

    print("## Pause visibility, headset vs array\n")
    man = arr.copy()
    v = visibility(man)
    rows = []
    for name, d in [("manifest sample", v)]:
        rows.append({"clips": name, "n": len(d), "headset median drop dB": d.ami_headset.median(),
                     "array median drop dB": d.ami_array.median(),
                     "array drop < 3 dB %": 100.0 * (d.ami_array < 3).mean(),
                     "headset drop < 3 dB %": 100.0 * (d.ami_headset < 3).mean()})
    print(md(pd.DataFrame(rows)), "\n")


if __name__ == "__main__":
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text)
    report = REPORTS / "ami.md"
    marker = "<!-- NUMBERS: generated by scripts/analyze_ami.py, everything below is overwritten -->"
    head = report.read_text().split(marker)[0] if report.exists() else "# AMI\n\n"
    report.write_text(head.rstrip() + "\n\n" + marker + "\n\n" + text)
    sys.exit(0)
