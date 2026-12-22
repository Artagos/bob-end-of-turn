"""Open-question analyses Q1-Q7 on saved manifests + predictions. Read-only; writes runs/qa/q*.json/csv.

    uv run --no-sync python scripts/qa_analyses.py [q1 q2 ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qa_common import OUT, ROOT, M, boot_saved, headline, load, pick, saved  # noqa: E402

SRC, MODEL = "ami_headset_bobsim", "smartturn_ft_main_s0"


def dump(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
    print(name, json.dumps(obj, indent=2, default=float))


def base():
    df = load(SRC, MODEL)
    va, te = df[df.split == "val"], df[df.split == "test"]
    th, f = pick(va)
    return df, va, te, th, f


# ------------------------------------------------------------------ Q1 random model
def q1():
    df, va, te, th, f = base()
    r = saved(te, th, f)
    target = r["interruption_rate"]
    h = te[(te.label == 0) & te.pause_ms.notna()]
    a = float((h.pause_ms > 200).mean())  # interrupted if answered early
    b = float((h.pause_ms > f).mean())  # interrupted by the fallback
    rate = (target - b) / (a - b)
    lat = 200 * rate + f * (1 - rate)
    timer_same = M.timer_latency_at(te, target)
    # simulate draws for the spread
    rng = np.random.default_rng(0)
    sims = []
    for _ in range(1000):
        p = rng.random(len(te))
        q = M.policy(te.assign(p_shift=p), 1 - rate, f)
        sims.append([q["latency_mean"], q["interruption_rate"],
                     M.timer_latency_at(te, q["interruption_rate"]) - q["latency_mean"]])
    sims = np.array(sims)
    out = {"model": {"theta": th, "F": f, "lat": r["latency_mean"], "int": target, "saved": r["saved_ms"]},
           "random_expected": {"early_rate": rate, "lat": lat, "int": target, "timer_same": timer_same,
                               "saved": timer_same - lat, "p_hold_gt200": a, "p_hold_gt_F": b},
           "random_sim": {"lat_mean": sims[:, 0].mean(), "int_mean": sims[:, 1].mean(),
                          "saved_mean": sims[:, 2].mean(), "saved_p2.5": np.percentile(sims[:, 2], 2.5),
                          "saved_p97.5": np.percentile(sims[:, 2], 97.5)}}
    # shuffled p_shift, full protocol (theta/F picked on val), 50 shuffles
    rows = []
    for s in range(50):
        rng = np.random.default_rng(100 + s)
        d = df.copy()
        for sp in ("val", "test"):
            m = d.split == sp
            d.loc[m, "p_shift"] = rng.permutation(d.loc[m, "p_shift"].to_numpy())
        rows.append(headline(SRC, MODEL + "_shuffled", df=d, boot=False))
    sh = pd.DataFrame(rows)
    sh.to_csv(OUT / "q1_shuffled.csv", index=False)
    out["shuffled_50"] = {"auc_mean": sh.auc_test.mean(), "F_counts": sh.fallback_ms.value_counts().to_dict(),
                          "never_early_share": float((sh.theta > 1).mean()),
                          "lat_mean": sh.latency_mean.mean(), "int_mean": sh.interruption_rate.mean(),
                          "saved_mean": sh.saved_ms.mean(), "saved_min": sh.saved_ms.min(),
                          "saved_max": sh.saved_ms.max(), "saved_p2.5": sh.saved_ms.quantile(0.025),
                          "saved_p97.5": sh.saved_ms.quantile(0.975)}
    # where the timer curve lies around the model's point
    grid = M.timers(te, [200, 300, 400, 500, 600, 650, 700, 800, 950, 1000, 1500])
    out["timer_curve"] = grid[["fallback_ms", "interruption_rate"]].to_dict("records")
    dump("q1", out)


# ------------------------------------------------------------------ Q2 label slice
def q2():
    df, va, te, th, f = base()
    rows = []
    for reason in ["all", "floor_taken", "timeout", "end"]:
        d = te if reason == "all" else te[(te.label == 0) | (te.reason == reason)]
        r = saved(d, th, f)
        sh = d[d.label == 1]
        rows.append({"shifts": reason, "n_shift": int(len(sh)), "n_hold": int((d.label == 0).sum()),
                     "auc": M.safe_auc(d), "early_answer_share_shifts": float((sh.p_shift >= th).mean()),
                     "lat_mean": r["latency_mean"], "int": r["interruption_rate"], "timer_same": r["timer_same"],
                     "saved": r["saved_ms"]})
    # val too, for the record
    for reason in ["floor_taken", "timeout"]:
        d = va[(va.label == 0) | (va.reason == reason)]
        rows.append({"shifts": f"VAL {reason}", "n_shift": int((d.label == 1).sum()), "n_hold": int((d.label == 0).sum()),
                     "auc": M.safe_auc(d)})
    # speaker-bootstrap CI for the floor_taken / timeout slices
    for reason in ["floor_taken", "timeout"]:
        d = te[(te.label == 0) | (te.reason == reason)]
        lo, hi = boot_saved(d, th, f, d["speaker"], n=1000)
        next(x for x in rows if x["shifts"] == reason).update(saved_lo=lo[2], saved_hi=hi[2])
    pd.DataFrame(rows).to_csv(OUT / "q2.csv", index=False)
    dump("q2", rows)


# ------------------------------------------------------------------ Q3 clustered CIs
def q3():
    df, va, te, th, f = base()
    te = te.assign(group=te.session.str[:6])
    out = {}
    for name, g in [("speaker", te.speaker), ("session", te.session), ("group", te.group)]:
        lo, hi = boot_saved(te, th, f, g, n=1000)
        out[f"boot_{name}"] = {"n_clusters": int(g.nunique()), "lat": [lo[0], hi[0]], "int": [lo[1], hi[1]],
                               "saved": [lo[2], hi[2]]}
    per = []
    for gname, d in te.groupby("group"):
        r = saved(d, th, f)
        per.append({"group": gname, "n": len(d), "n_shift": int((d.label == 1).sum()), "auc": M.safe_auc(d),
                    "lat": r["latency_mean"], "int": r["interruption_rate"], "timer_same": r["timer_same"],
                    "saved": r["saved_ms"]})
    out["per_group"] = per
    # leave one group out
    out["leave_one_group_out"] = {g: saved(te[te.group != g], th, f)["saved_ms"] for g in te.group.unique()}
    per_s = [{"session": s, "n": len(d), "saved": saved(d, th, f)["saved_ms"]} for s, d in te.groupby("session")]
    out["per_session"] = per_s
    out["per_session_positive"] = int(sum(x["saved"] > 0 for x in per_s))
    dump("q3", out)


# ------------------------------------------------------------------ Q4 seed variance
def q4():
    rows = []
    for model in ["smartturn_ft_main_s0", "smartturn_ft_main_s1"]:
        for src in ["ami_headset_bobsim", "ami_headset", "ami_array"]:
            rows.append(headline(src, model))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "q4.csv", index=False)
    dump("q4", rows)
    print(t.groupby("source")[["saved_ms", "auc_test", "latency_mean", "interruption_rate"]].mean())


# ------------------------------------------------------------------ Q5 what users feel
def turn_ids(full: pd.DataFrame) -> pd.Series:
    full = full.sort_values(["session", "speaker", "onset_s"])
    prev_shift = full.groupby(["session", "speaker"]).label.transform(lambda s: s.shift(fill_value=0).cumsum())
    return (full.session + "|" + full.speaker + "|" + prev_shift.astype(str)).reindex(full.index)


def q5():
    df, va, te, th, f = base()
    r = saved(te, th, f)
    same = r["timer_same"]
    sh = te[te.label == 1]
    early = sh.p_shift >= th
    wait = np.where(early, 200, f)
    dist = {"policy": {"share_200": float(early.mean()), "share_F": float(1 - early.mean()), "mean": wait.mean(),
                       "median": float(np.median(wait)), "p75": float(np.percentile(wait, 75)),
                       "p90": float(np.percentile(wait, 90))},
            "timer_same": {"ms": same}, "timer_700": {"ms": 700}}
    h = te[(te.label == 0) & te.pause_ms.notna()]
    he = h.p_shift >= th
    int_early = he & (h.pause_ms > 200)
    int_fb = ~he & (h.pause_ms > f)
    inter = {"n_holds": len(h), "interrupted_total": int((int_early | int_fb).sum()),
             "at_200": int(int_early.sum()), "at_F": int(int_fb.sum()),
             "share_holds_at_200": float(int_early.mean()), "share_holds_at_F": float(int_fb.mean()),
             "timer_same_interrupted": int((h.pause_ms > same).sum()), "timer_700_interrupted": int((h.pause_ms > 700).sum()),
             "holds_answered_early_but_resumed_by_200": int((he & (h.pause_ms <= 200)).sum())}
    # when the cut happens vs when the speaker would have resumed: how long the speaker's pause actually was
    inter["pause_ms_of_cut_at_200_median"] = float(h.pause_ms[int_early].median())
    # per turn: consecutive pauses of one speaker up to and including their shift (grouped on the full test
    # manifest, before the leak filter, then scored on the rows the headline keeps)
    man = pd.read_parquet(ROOT / "data" / "fusion" / f"manifest_{SRC}.parquet")
    full = man[man.split == "test"].copy()
    full["turn"] = turn_ids(full)
    d = te.merge(full[["id", "turn"]], on="id")
    d["hold_known"] = (d.label == 0) & d.pause_ms.notna()
    d["int_model"] = d.hold_known & np.where(d.p_shift >= th, d.pause_ms > 200, d.pause_ms > f)
    d["int_700"] = d.hold_known & (d.pause_ms > 700)
    d["int_same"] = d.hold_known & (d.pause_ms > same)
    g = d.groupby("turn").agg(n=("id", "size"), holds=("hold_known", "sum"), m=("int_model", "any"),
                              t700=("int_700", "any"), tsame=("int_same", "any"))
    turns = {"n_turns": len(g), "n_turns_with_hold": int((g.holds > 0).sum()), "mean_pauses_per_turn": g.n.mean(),
             "share_turns_interrupted": {"model": g.m.mean(), "timer_700": g.t700.mean(), "timer_same": g.tsame.mean()},
             "share_of_turns_with_a_hold_interrupted": {k: float(g.loc[g.holds > 0, c].mean())
                                                        for k, c in [("model", "m"), ("timer_700", "t700"),
                                                                     ("timer_same", "tsame")]}}
    # matched per-turn: timer whose per-turn interruption share equals the model's
    for t in range(500, 1001, 10):
        share = d.assign(x=d.hold_known & (d.pause_ms > t)).groupby("turn").x.any().mean()
        if share <= g.m.mean():
            turns["timer_matching_model_turn_share_ms"] = t
            break
    dump("q5", {"wait_on_shifts": dist, "interruptions": inter, "turns": turns})


# ------------------------------------------------------------------ Q6 compute time
def q6():
    df, va, te, th, f = base()
    rows = []
    for c in [0, 37, 69]:
        dec = 200 + c
        sh = te.label == 1
        now = te.p_shift >= th
        lat = np.where(now, dec, f)[sh].mean()
        h = (te.label == 0) & te.pause_ms.notna()
        # A: decision taken at 200 ms (counts the same holds as interrupted); B: only holds still silent at dec
        intA = np.where(now, te.pause_ms > 200, te.pause_ms > f)[h].mean()
        intB = np.where(now, te.pause_ms > dec, te.pause_ms > f)[h].mean()
        rows.append({"compute_ms": c, "early_answer_at": dec, "lat": lat, "int_A": intA,
                     "saved_A": M.timer_latency_at(te, intA) - lat, "int_B": intB,
                     "saved_B": M.timer_latency_at(te, intB) - lat})
    # CI for the 37 / 69 ms case (A), speaker bootstrap
    for row in rows[1:]:
        c = row["compute_ms"]

        def stat(d, c=c):
            sh, now = d.label == 1, d.p_shift >= th
            lat = np.where(now, 200 + c, f)[sh].mean()
            h = (d.label == 0) & d.pause_ms.notna()
            i = np.where(now, d.pause_ms > 200, d.pause_ms > f)[h].mean()
            return [M.timer_latency_at(d, i) - lat]
        lo, hi = M.bootstrap(te, stat, te.speaker, n=1000)
        row.update(saved_A_lo=lo[0], saved_A_hi=hi[0])
    pd.DataFrame(rows).to_csv(OUT / "q6.csv", index=False)
    dump("q6", rows)


# ------------------------------------------------------------------ Q7 resume window
def relabel(df: pd.DataFrame, window_ms: float) -> pd.DataFrame:
    d = df.copy()
    if window_ms < 3000:
        m = (d.label == 0) & (d.gap_ms > window_ms)
        d.loc[m, "label"] = 1
        d.loc[m, "reason"] = "timeout"
        d.loc[m, "pause_ms"] = np.nan
    else:
        # timeouts that resume within the longer window and where no other non-backchannel spurt started at
        # least 100 ms before the resume (approximation of the floor-taken rule; next_other_ms is the start of
        # the next non-backchannel spurt of someone else).
        nxt = d.next_other_ms.fillna(np.inf)
        m = (d.reason == "timeout") & (d.gap_ms <= window_ms) & ~(nxt + 100 <= d.gap_ms)
        d.loc[m, "label"] = 0
        d.loc[m, "reason"] = "resume"
        d.loc[m, "pause_ms"] = d.loc[m, "gap_ms"]
    d.attrs["changed"] = int(m.sum())
    d.attrs["changed_test"] = int((m & (d.split == "test")).sum())
    return d


def q7():
    df, va, te, th, f = base()
    rows = []
    for w in [3000, 2000, 2500, 4000, 5000]:
        d = df if w == 3000 else relabel(df, w)
        dva, dte = d[d.split == "val"], d[d.split == "test"]
        fixed = saved(dte, th, f)
        hl = headline(SRC, MODEL, df=d)
        rows.append({"window_ms": w, "changed_total": d.attrs.get("changed", 0), "changed_test": d.attrs.get("changed_test", 0),
                     "test_n_shift": int((dte.label == 1).sum()), "test_n_hold": int((dte.label == 0).sum()),
                     "auc_test": M.safe_auc(dte), "fixed_lat": fixed["latency_mean"], "fixed_int": fixed["interruption_rate"],
                     "fixed_saved": fixed["saved_ms"], "repick_theta": hl["theta"], "repick_F": hl["fallback_ms"],
                     "repick_lat": hl["latency_mean"], "repick_int": hl["interruption_rate"], "repick_saved": hl["saved_ms"],
                     "repick_saved_lo": hl["saved_lo"], "repick_saved_hi": hl["saved_hi"]})
    pd.DataFrame(rows).to_csv(OUT / "q7.csv", index=False)
    dump("q7", rows)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["q1", "q2", "q3", "q4", "q5", "q6", "q7"]
    for q in todo:
        globals()[q]()
