"""Step 7: where does the model go wrong? Error rates by kind of pause, per speaker, and the most confident mistakes.

    uv run --no-sync python scripts/error_analysis.py                      # fine-tuned Smart Turn, 3 AMI sources
    uv run --no-sync python scripts/error_analysis.py --model lgbm --source ami_headset

Operating point: the same as everywhere else. θ picked on val (next-speaker leak dropped) so the model interrupts
no more holds than the 700 ms timer does on val; fallback 1500 ms. On test, every pause gets one outcome:
  shift answered early   p >= θ on a finished turn (Bob answers at 200 ms)
  shift missed           p <  θ on a finished turn (Bob waits for the 1500 ms fallback)
  hold interrupted       p >= θ on a mid-turn pause (Bob talks over the speaker)
  hold kept              p <  θ on a mid-turn pause (and the speaker resumes before the fallback)
Slices use only facts known from the annotation (pause length, backchannels, who took the floor, words so far),
never the model's inputs. Writes runs/analysis/errors_<model>__<source>.{json,md} and confident_<...>.csv (the 20
most confident mistakes of each kind, with clip paths to listen to).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from turntaking.eval import metrics as M
from turntaking.manifest import ROOT, drop_leak, load_manifest

OUT = ROOT / "runs" / "analysis"


def load(source: str, model: str) -> pd.DataFrame:
    man = load_manifest(ROOT / "data" / "manifests" / f"{source}.parquet")
    path = ROOT / "data" / "preds" / f"{model}__{source}.parquet"
    if not path.exists():  # classic models score Bob-sim with the headset-trained model (no retraining)
        path = ROOT / "data" / "preds" / f"{model}-ami_headset__{source}.parquet"
    pred = pd.read_parquet(path)
    df = man.merge(pred[["id", "p_shift"]], on="id", how="inner")
    return drop_leak(df[df["split"].isin(["val", "test"])])


def words(text: str) -> int:
    return len((text or "").split())


def outcome(df: pd.DataFrame, theta: float) -> pd.Series:
    now = df["p_shift"] >= theta
    shift = df["label"] == 1
    return pd.Series(np.select([shift & now, shift & ~now, ~shift & now], ["answered early", "missed", "interrupted"],
                               "kept"), index=df.index)


def rate_table(df: pd.DataFrame, by: str, kind: str) -> pd.DataFrame:
    """kind 'hold': share of holds interrupted; kind 'shift': share of shifts missed. Plus AUC within the slice."""
    sub = df[df["label"] == (0 if kind == "hold" else 1)]
    bad = "interrupted" if kind == "hold" else "missed"
    g = sub.groupby(by, observed=True)
    t = pd.DataFrame({"n": g.size(), f"{bad} %": 100 * g["outcome"].apply(lambda s: (s == bad).mean()),
                      "mean p_shift": g["p_shift"].mean()})
    return t.reset_index()


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def analyse(source: str, model: str, fallback: float = 1500.0) -> dict:
    df = load(source, model)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"].copy()
    budget = M.timer(val, 700)["interruption_rate"]
    theta = M.theta_for_budget(val, fallback, budget)
    test["outcome"] = outcome(test, theta)
    test["n_words"] = test["text"].map(words)
    test["pause_bin"] = pd.cut(test["pause_ms"], [200, 500, 1000, 1500, 3001],
                               labels=["200-500", "500-1000", "1000-1500", "1500-3000"], right=False)
    test["spurt_bin"] = pd.cut(test["spurt_ms"], [0, 500, 1000, 2000, 5000, np.inf],
                               labels=["<0.5 s", "0.5-1 s", "1-2 s", "2-5 s", ">5 s"], right=False)
    test["words_bin"] = pd.cut(test["n_words"], [0, 1, 3, 6, 11, 31], labels=["0", "1-2", "3-5", "6-10", "11-30"],
                               right=False)
    test["next_other_bin"] = pd.cut(test["next_other_ms"], [0, 500, 1000, 3000, np.inf],
                                    labels=["<0.5 s", "0.5-1 s", "1-3 s", ">3 s / none"], right=False)
    test.loc[test["next_other_ms"].isna(), "next_other_bin"] = ">3 s / none"
    pol = M.policy(test, theta, fallback)

    tables = {
        "holds by pause length (interrupting a long pause costs less: the speaker was slow to resume)":
            rate_table(test, "pause_bin", "hold"),
        "holds by length of the stretch of speech before the pause": rate_table(test, "spurt_bin", "hold"),
        "holds by words said so far in the turn": rate_table(test, "words_bin", "hold"),
        "holds where the speaker's last bit was itself a backchannel ('yeah', 'okay')":
            rate_table(test, "own_backchannel", "hold"),
        "holds with someone else's backchannel inside the pause": rate_table(test, "backchannel_in_pause", "hold"),
        "shifts by how the turn ended (floor_taken: someone else spoke; timeout: silence > 3 s; end: never "
        "spoke again)": rate_table(test, "reason", "shift"),
        "shifts by when the next speaker started": rate_table(test, "next_other_bin", "shift"),
        "shifts by words said so far in the turn": rate_table(test, "words_bin", "shift"),
        "shifts where the speaker's turn was only a backchannel": rate_table(test, "own_backchannel", "shift"),
    }

    per_spk = []
    for spk, g in test.groupby("speaker"):
        if g["label"].nunique() == 2 and len(g) >= 30:
            per_spk.append({"speaker": spk, "meeting(s)": ",".join(sorted(g["session"].unique())), "n": len(g),
                            "shift %": 100 * g["label"].mean(), "AUC": M.safe_auc(g),
                            "interrupted %": 100 * (g.loc[g.label == 0, "outcome"] == "interrupted").mean(),
                            "missed %": 100 * (g.loc[g.label == 1, "outcome"] == "missed").mean()})
    per_spk = pd.DataFrame(per_spk).sort_values("AUC")
    per_meeting = (test.groupby("session").apply(lambda g: pd.Series({"n": len(g), "AUC": M.safe_auc(g)}),
                                                 include_groups=False).reset_index())

    cols = ["id", "session", "speaker", "label", "p_shift", "reason", "pause_ms", "next_other_ms", "spurt_ms",
            "own_backchannel", "backchannel_in_pause", "text", "audio_path"]
    conf = pd.concat([
        test[test.outcome == "interrupted"].nlargest(20, "p_shift").assign(mistake="hold interrupted, confident"),
        test[test.outcome == "missed"].nsmallest(20, "p_shift").assign(mistake="shift missed, confident"),
    ])[["mistake"] + cols]
    conf["text"] = conf["text"].str.split().str[-15:].str.join(" ")

    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{model}__{source}"
    conf.to_csv(OUT / f"confident_{stem}.csv", index=False)
    summary = {
        "source": source, "model": model, "theta": theta, "fallback_ms": fallback, "val_budget": budget,
        "test": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in pol.items()},
        "outcomes": test["outcome"].value_counts().to_dict(),
        "auc_test": M.safe_auc(test),
        "speaker_auc_range": [float(per_spk["AUC"].min()), float(per_spk["AUC"].max())] if len(per_spk) else None,
        "meeting_auc_range": [float(per_meeting["AUC"].min()), float(per_meeting["AUC"].max())],
        "tables": {k: v.to_dict(orient="records") for k, v in tables.items()},
        "per_speaker": per_spk.to_dict(orient="records"),
        "per_meeting": per_meeting.to_dict(orient="records"),
    }
    (OUT / f"errors_{stem}.json").write_text(json.dumps(summary, indent=1, default=str))
    lines = [f"# Error analysis: {model} on {source} (test)", "",
             f"θ = {theta:.3f} (picked on val for ≤ {budget:.1%} interruptions, fallback {fallback:.0f} ms). "
             f"Test: {pol['interruption_rate']:.1%} of holds interrupted, mean wait on shifts "
             f"{pol['latency_mean']:.0f} ms, AUC {summary['auc_test']:.3f}.", "",
             "Outcomes: " + ", ".join(f"{k} {v}" for k, v in summary["outcomes"].items()), ""]
    for k, v in tables.items():
        lines += [f"## {k}", "", md(v), ""]
    lines += ["## Per speaker (≥ 30 pauses)", "", md(per_spk), "", "## Per meeting", "", md(per_meeting), ""]
    (OUT / f"errors_{stem}.md").write_text("\n".join(lines))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append")
    ap.add_argument("--source", action="append")
    a = ap.parse_args()
    for model in a.model or ["smartturn_ft_main_s0"]:
        for source in a.source or ["ami_array", "ami_headset", "ami_headset_bobsim"]:
            s = analyse(source, model)
            print(f"{model} {source}: θ {s['theta']:.3f} AUC {s['auc_test']:.3f} "
                  f"interrupted {s['test']['interruption_rate']:.1%} wait {s['test']['latency_mean']:.0f} ms "
                  f"speaker AUC {s['speaker_auc_range']}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
