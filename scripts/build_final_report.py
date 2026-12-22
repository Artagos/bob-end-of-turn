"""Final report (PDF): all seven steps of the end-of-turn project, every number read from the results on disk.

    uv run --no-sync --with weasyprint python scripts/build_final_report.py
    -> reports/final_report.pdf (+ final_fig_*.png, final_report.html)

Inputs: data/manifests, data/preds, data/raw/ami/derived/pauses.parquet, runs/smartturn_ft/summary_*.csv,
runs/smartturn_ft/latency.csv, data/asr/wer_*.json, data/fusion/manifest_*.parquet, runs/fusion/fallback_*.csv,
runs/fusion/timing_*.csv, runs/analysis/errors_*.json and (if done) runs/analysis/label_audit.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from turntaking import data_ami as A  # noqa: E402
from turntaking import features as F  # noqa: E402
from turntaking.eval import metrics as M  # noqa: E402
from turntaking.manifest import ROOT, drop_leak  # noqa: E402

REP = ROOT / "reports"
RUNS = ROOT / "runs"
PRED = ROOT / "data" / "preds"
SRC = ["ami_array", "ami_headset_bobsim", "ami_headset"]
MIC = {"ami_array": "table mic", "ami_headset_bobsim": "Bob-sim", "ami_headset": "headset"}
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def man(src: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "manifests" / f"{src}.parquet")


def scored(src: str, model: str, manifest: pd.DataFrame | None = None) -> pd.DataFrame:
    path = PRED / f"{model}__{src}.parquet"
    if not path.exists():
        path = PRED / f"{model}-ami_headset__{src}.parquet"
    m = manifest if manifest is not None else man(src)
    return drop_leak(m.merge(pd.read_parquet(path)[["id", "p_shift"]], on="id"))


def auc_ci(df: pd.DataFrame, n: int = 300) -> tuple[float, float, float]:
    te = df[df.split == "test"]
    lo, hi = M.bootstrap(te, lambda d: M.safe_auc(d), te["speaker"], n=n)
    return M.safe_auc(te), float(lo[0]), float(hi[0])


def op(df: pd.DataFrame, fallback: float = 1500.0) -> dict:
    va, te = df[df.split == "val"], df[df.split == "test"]
    th = M.theta_for_budget(va, fallback, M.timer(va, 700)["interruption_rate"])
    r = M.policy(te, th, fallback)
    r["saved"] = M.timer_latency_at(te, r["interruption_rate"]) - r["latency_mean"]
    return r


def f2(x: float) -> str:
    return f"{x:.2f}"


def ci(a: tuple[float, float, float], d: int = 2) -> str:
    return f"{a[0]:.{d}f} <span class='ci'>({a[1]:.{d}f}&ndash;{a[2]:.{d}f})</span>"


def ms(x: float) -> str:
    return "0 ms" if round(x) == 0 else f"{x:+.0f} ms".replace("-", "&minus;")


# ------------------------------------------------------------------ step 1: data
P = pd.read_parquet(ROOT / "data" / "raw" / "ami" / "derived" / "pauses.parquet")
P = P[P.meeting.isin(man("ami_headset").session.unique())]
HM = man("ami_headset")
split_rows = []
for s in ["train", "val", "test"]:
    d = HM[HM.split == s]
    split_rows.append(f"<tr><td>{s}</td><td>{d.session.nunique()}</td><td>{d.speaker.nunique()}</td>"
                      f"<td>{len(d):,}</td><td>{d.label.mean():.0%}</td></tr>")
d = HM
split_rows.append(f"<tr><td><b>all</b></td><td><b>{d.session.nunique()}</b></td><td><b>{d.speaker.nunique()}</b></td>"
                  f"<td><b>{len(d):,}</b></td><td><b>{d.label.mean():.0%}</b></td></tr>")
holds = HM[HM.label == 0]
hold_median = holds.pause_ms.median()
TIMERS = [300, 500, 700, 1000, 1500]
test_h = drop_leak(HM[HM.split == "test"])
timer_all = {t: (holds.pause_ms > t).mean() for t in TIMERS}
timer_test = {t: M.timer(test_h, t)["interruption_rate"] for t in TIMERS}

# ------------------------------------------------------------------ steps 2-3: classic models
CLASSIC = [("lr", "Logistic regression, voice"), ("rf", "Random forest, voice"), ("lgbm", "LightGBM, voice"),
           ("lr_text", "Logistic regression, voice + words*")]
classic_rows = []
for key, name in CLASSIC:
    cells = []
    for src in ["ami_headset", "ami_array"]:
        df = scored(src, key)
        cells += [ci(auc_ci(df)), ms(op(df)["saved"])]
    classic_rows.append(f"<tr><td>{name}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")

# ------------------------------------------------------------------ step 4: fine-tuning
SA = pd.read_csv(RUNS / "smartturn_ft" / "summary_ami.csv")
SS = pd.read_csv(RUNS / "smartturn_ft" / "summary_smartturn.csv")


def sa(model: str, src: str, col: str = "auc") -> float:
    r = SA[(SA.model == model) & (SA.source == src)]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def ss(model: str, src: str = "smartturn") -> float:
    r = SS[(SS.model == model) & (SS.source == src)]
    return float(r["auc"].iloc[0]) if len(r) else float("nan")


def ft_row(label: str, models: list[str], st_model: list[str] | None = None) -> str:
    cells = []
    for src in SRC:
        v = [sa(m, src) for m in models]
        lo, hi = f"{min(v):.2f}", f"{max(v):.2f}"
        cells.append(lo if lo == hi else f"{lo}&ndash;{hi}")
    sv = [ss(m) for m in (st_model or models)]
    cells.append(f"{min(sv):.2f}&ndash;{max(sv):.2f}" if len(sv) > 1 else f"{sv[0]:.3f}")
    return f"<tr><td>{label}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


ft_rows = "".join([
    ft_row("Smart Turn v3.2 as published (no training)", ["smartturn_v3"]),
    ft_row("Fine-tuned: AMI + Bob-sim + Smart Turn slice (main, 2 seeds)", ["smartturn_ft_main_s0", "smartturn_ft_main_s1"]),
    ft_row("Fine-tuned, encoder frozen", ["smartturn_ft_frozen_s0"]),
    ft_row("Fine-tuned on AMI only (2 seeds)", ["smartturn_ft_amionly_s0", "smartturn_ft_amionly_s1"]),
    ft_row("Plain Whisper-tiny start, AMI only (2 seeds)", ["smartturn_ft_whisper_amionly_s0", "smartturn_ft_whisper_amionly_s1"]),
])
MAIN = ["smartturn_ft_main_s0", "smartturn_ft_main_s1"]
AMIONLY = ["smartturn_ft_amionly_s0", "smartturn_ft_amionly_s1"]
zs = [sa("smartturn_v3", s) for s in SRC]
ft_gain = [sa(MAIN[0], s) - sa("smartturn_v3", s) for s in SRC]
# what the Smart Turn start + mixed-in slice costs on meetings (mean of 2 seeds each)
main_cost = [np.mean([sa(m, s) for m in AMIONLY]) - np.mean([sa(m, s) for m in MAIN]) for s in SRC]
main_train_min = np.mean([pd.read_csv(RUNS / "smartturn_ft" / m.removeprefix("smartturn_ft_") / "log.csv").time_s.max()
                          for m in MAIN]) / 60
curve = pd.read_csv(RUNS / "smartturn_ft" / "summary_curve.csv")
lat = pd.read_csv(RUNS / "smartturn_ft" / "latency.csv")
lat_int8_6 = float(lat[(lat.model == "model_int8dyn.onnx") & (lat.threads == 6)].total_median_ms.iloc[0])
lat_int8_1 = float(lat[(lat.model == "model_int8dyn.onnx") & (lat.threads == 1)].total_median_ms.iloc[0])

# ------------------------------------------------------------------ step 5: words + Bob's timing
wer = {s: json.loads((ROOT / "data" / "asr" / f"wer_{s}.json").read_text())["vs_window_test"]["wer"] for s in SRC}
FM = {s: pd.read_parquet(ROOT / "data" / "fusion" / f"manifest_{s}.parquet") for s in SRC}
words_rows = []
for key, name in [("fu_mfull_text_lr", "Words, human transcript (upper bound)"),
                  ("fu_asrp_text_lr", "Words, Bob's speech-to-text"),
                  ("smartturn_ft_main_s0", "Fine-tuned Smart Turn (voice only)"),
                  ("fu_late_audio_asrp_st_ft", "Fine-tuned Smart Turn + Bob's words")]:
    cells = [ci(auc_ci(scored(s, key, FM[s]), n=200)) for s in SRC]
    words_rows.append(f"<tr><td>{name}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
FB = {s: pd.read_csv(RUNS / "fusion" / f"fallback_{s}.csv").set_index("model") for s in SRC}
TM = {s: pd.read_csv(RUNS / "fusion" / f"timing_{s}.csv").set_index("policy") for s in SRC}
FT = "smartturn_ft_main_s0"
n_asr = sum(len(man(s)) for s in SRC)
human_words_auc = auc_ci(scored("ami_headset", "fu_mfull_text_lr", FM["ami_headset"]), n=200)[0]
fb_ms = [FB[s].loc[FT].fallback_ms for s in SRC]
fb_all_pos = all(FB[s].loc[FT].saved_lo > 0 for s in SRC)
n_test_meetings = HM[HM.split == "test"].session.nunique()
n_test_speakers = HM[HM.split == "test"].speaker.nunique()


def tm(src: str, policy: str) -> str:
    r = TM[src].loc[policy]
    return f"{ms(r.saving_ms)} <span class='ci'>({r.saving_lo:+.0f} to {r.saving_hi:+.0f})</span>".replace("-", "&minus;")


def fb(src: str, model: str = FT) -> str:
    r = FB[src].loc[model]
    return f"{ms(r.saved_ms)} <span class='ci'>({r.saved_lo:+.0f} to {r.saved_hi:+.0f})</span>".replace("-", "&minus;")


timing_rows = "".join([
    f"<tr><td>Voice model at 200 ms, fallback 1.5 s</td>" + "".join(f"<td>{tm(s, f'audio: {FT} @200')}</td>" for s in SRC) + "</tr>",
    f"<tr><td>Words only, once speech-to-text is done (~1.05 s)</td>" + "".join(f"<td>{tm(s, 'stt: fu_asrp_text_lr @300+STT')}</td>" for s in SRC) + "</tr>",
    f"<tr><td>Voice at 200 ms, then words at ~1.05 s, then 1.5 s</td>" + "".join(f"<td>{tm(s, f'cascade: {FT} @200 → fu_asrp_text_lr @300+STT')}</td>" for s in SRC) + "</tr>",
    f"<tr><td><b>Voice at 200 ms, fallback picked on val</b> "
    f"<span class='ci'>({', '.join(f'{FB[s].loc[FT].fallback_ms:.0f}' for s in SRC)} ms)</span></td>"
    + "".join(f"<td><b>{fb(s)}</b></td>" for s in SRC) + "</tr>",
])

# ------------------------------------------------------------------ step 7: errors
E = {s: json.loads((RUNS / "analysis" / f"errors_{FT}__{s}.json").read_text()) for s in SRC}
eh = E["ami_headset"]["tables"]


def trow(tab: str, key: str, val) -> dict:
    for k, v in eh.items():
        if k.startswith(tab):
            for r in v:
                if str(r[key]) == str(val):
                    return r
    raise KeyError((tab, val))


err = {
    "h_words12": trow("holds by words", "words_bin", "1-2")["interrupted %"],
    "h_words11": trow("holds by words", "words_bin", "11-30")["interrupted %"],
    "h_spurt05": trow("holds by length", "spurt_bin", "<0.5 s")["interrupted %"],
    "h_spurt5": trow("holds by length", "spurt_bin", ">5 s")["interrupted %"],
    "h_bc_yes": trow("holds with someone", "backchannel_in_pause", True)["interrupted %"],
    "h_bc_no": trow("holds with someone", "backchannel_in_pause", False)["interrupted %"],
    "h_long": trow("holds by pause", "pause_bin", "1500-3000")["interrupted %"],
    "h_short": trow("holds by pause", "pause_bin", "200-500")["interrupted %"],
    "s_words12": trow("shifts by words", "words_bin", "1-2")["missed %"],
    "s_words11": trow("shifts by words", "words_bin", "11-30")["missed %"],
}
spk = {s: E[s]["speaker_auc_range"] for s in SRC}
audit_path = RUNS / "analysis" / "label_audit.json"
audit = json.loads(audit_path.read_text()) if audit_path.exists() else None

# ------------------------------------------------------------------ Spanish appendix
stm = man("smartturn")
stt = stm[stm.split == "test"]
groups = {"English": stt.language == "en", "Spanish, synthetic voice": (stt.language == "es") & stt.synthetic,
          "Spanish, human voice": (stt.language == "es") & ~stt.synthetic}
es_rows = []
for key, name in [("smartturn_v3", "Smart Turn v3.2 as published"), (FT, "Fine-tuned on AMI (main)"),
                  ("lgbm", "LightGBM on voice features")]:
    p = pd.read_parquet(PRED / f"{key}__smartturn.parquet").set_index("id").p_shift
    cells = []
    for g in groups.values():
        sub = stt[g & stt.id.isin(p.index)]
        cells.append(f"{M.safe_auc(sub.assign(p_shift=p.loc[sub.id].to_numpy())):.3f} <span class='ci'>(n={len(sub):,})</span>")
    es_rows.append(f"<tr><td>{name}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(7.2, 3.6))
bs = scored("ami_headset_bobsim", FT, FM["ami_headset_bobsim"])
te = bs[bs.split == "test"]
grid = M.timers(te, np.arange(200, 1601, 25))
ax.plot(grid.interruption_rate * 100, grid.latency_mean, color=GRAY, lw=2, label="fixed timer (200–1600 ms)")
t7 = M.timer(te, 700)
ax.plot(t7["interruption_rate"] * 100, 700, "o", color=INK, ms=8, label="Bob today: 700 ms timer")
r15 = op(bs, 1500)
ax.plot(r15["interruption_rate"] * 100, r15["latency_mean"], "s", color=ORANGE, ms=9,
        label="fine-tuned model, fallback 1.5 s")
fbr = FB["ami_headset_bobsim"].loc[FT]
ax.plot(fbr.interruption_rate * 100, fbr.latency_mean, "D", color=BLUE, ms=9,
        label=f"fine-tuned model, fallback {fbr.fallback_ms:.0f} ms (picked on val)")
ax.set_xlabel("holds interrupted (%)  →  worse")
ax.set_ylabel("mean wait on finished turns (ms)")
ax.set_xlim(0, 75)
ax.set_ylim(0, 1700)
ax.grid(color="#eeeeee")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.tight_layout()
fig.savefig(REP / "final_fig_tradeoff.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.3))
models = [("lgbm", "Classic model, voice", GRAY), ("smartturn_v3", "Smart Turn as published", ORANGE),
          ("fu_asrp_text_lr", "Words from Bob's STT", AQUA), ("fu_mfull_text_lr", "Words, human transcript", "#7a5af5"),
          (FT, "Fine-tuned Smart Turn", BLUE)]
ys = np.arange(len(SRC))
for i, (key, name, col) in enumerate(models):
    vals = []
    for s in SRC:
        mf = FM[s] if key.startswith("fu_") else None
        a = auc_ci(scored(s, key, mf), n=200)
        vals.append(a)
    off = (i - (len(models) - 1) / 2) * 0.14
    ax.errorbar([v[0] for v in vals], ys + off, xerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
                fmt="o", color=col, ms=6, capsize=0, lw=1.2, label=name)
ax.axvline(0.5, color="#dddddd", lw=1)
ax.set_yticks(ys, [MIC[s] for s in SRC])
ax.set_xlabel("AUC on the test meetings (0.5 = guessing, 1 = perfect), 95% interval over speakers")
ax.set_xlim(0.45, 0.9)
ax.grid(axis="x", color="#eeeeee")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=3)
fig.tight_layout()
fig.savefig(REP / "final_fig_auc.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ HTML
n_extra = sum(len(v) for v in A.AMI_MEETINGS_EXTRA_EVAL.values())
audit_html = (
    f"<p>Listening check of 100 test pauses (50 holds, 50 shifts, the automatic label hidden): "
    f"<b>{audit['agreement']:.0%} agreement</b>, Cohen's &kappa; = {audit['cohen_kappa']:.2f} on {audit['scored']} "
    f"clear answers ({audit['unsure']} unsure). Holds confirmed {audit['holds_confirmed_%']:.0f}%, "
    f"shifts confirmed {audit['shifts_confirmed_%']:.0f}%.</p>" if audit else
    "<p><b>Pending:</b> a listening check of 100 test pauses (<code>scripts/label_audit.py</code>, page in "
    "<code>data/audit/</code>) will give the label accuracy. Until then the label quality is only bounded "
    "indirectly: speech activity is restricted to each speaker's human-transcribed words, so a hold always "
    "needs the same speaker's own transcribed words after the pause.</p>")

ftm = ("smartturn_ft_main_s0", "smartturn_ft_main_s1")
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 15mm 16mm; @bottom-right {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; }} }}
body {{ font-family: 'DejaVu Sans', sans-serif; font-size: 9.3pt; color: {INK}; line-height: 1.38; }}
h1 {{ font-size: 16pt; margin: 0 0 2pt 0; }} .sub {{ color: {INK2}; margin-bottom: 6pt; }}
h2 {{ font-size: 12pt; margin: 12pt 0 3pt 0; border-bottom: 1.5px solid #e5e5e5; padding-bottom: 2pt; }}
p {{ margin: 2pt 0 5pt 0; }} ul, ol {{ margin: 2pt 0 5pt 0; padding-left: 14pt; }} li {{ margin: 1.2pt 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 3pt 0 5pt 0; font-size: 8.5pt; }}
th {{ text-align: left; color: {INK2}; font-weight: 600; border-bottom: 1.2px solid #cfcfcf; padding: 2.5pt 4pt; }}
td {{ border-bottom: 1px solid #eeeeee; padding: 2.5pt 4pt; vertical-align: top; }}
.ci {{ color: {INK2}; font-size: 7.6pt; }} .note {{ color: {INK2}; font-size: 8pt; }}
.box {{ background: #f3f7fd; border-left: 3px solid {BLUE}; padding: 4pt 8pt; margin: 5pt 0; }}
.warn {{ background: #fdf6ef; border-left: 3px solid {ORANGE}; padding: 4pt 8pt; margin: 5pt 0; }}
img {{ width: 88%; display: block; margin: 2pt auto; }} .keep {{ page-break-inside: avoid; }}
code {{ font-size: 8pt; }}
</style></head><body>

<h1>End-of-turn prediction for Bob: final report</h1>
<div class="sub">Steps 1&ndash;7 of the proposal: data, baselines, models, sound + words, Bob's audio, errors
&nbsp;·&nbsp; December 2026</div>

<div class="box"><b>The task.</b> When someone talking to Bob pauses, decide whether they have <b>finished</b>
(a <i>shift</i>: Bob should answer) or are only <b>pausing</b> (a <i>hold</i>: Bob should wait), using only the
audio up to <b>200 ms</b> into the silence. Bob today answers after a fixed <b>700 ms</b> of silence. The score that
matters: how much sooner Bob answers finished turns <i>at the same interruption rate</i> as a timer.</div>

<div class="box"><b>Outcome.</b>
<ol>
<li>Bob's 700 ms timer interrupts <b>{timer_all[700]:.0%}</b> of mid-turn pauses in AMI meetings; no fixed timer
is both fast and polite.</li>
<li>Classic voice-feature models reach AUC {f2(auc_ci(scored('ami_headset','lgbm'))[0])}&ndash;{f2(auc_ci(scored('ami_headset','rf'))[0])}
on a headset but only about {f2(auc_ci(scored('ami_array','lgbm'))[0])} on a table mic; even with a tuned fallback the best saves
only {FB['ami_headset_bobsim'].loc['fu_audio_lgbm'].saved_ms:.0f} ms on Bob-sim and nothing on the table mic.</li>
<li>Fine-tuning Smart Turn on AMI lifts AUC from {min(zs):.2f}&ndash;{max(zs):.2f} to <b>{sa(ftm[0],'ami_array'):.2f} (table mic),
{sa(ftm[0],'ami_headset_bobsim'):.2f} (Bob-sim), {sa(ftm[0],'ami_headset'):.2f} (headset)</b>, runs in
{lat_int8_6:.0f} ms, and keeps Smart Turn's own skill (AUC {ss(ftm[0]):.2f} vs {ss('smartturn_v3'):.3f}).</li>
<li>With a fallback of {min(fb_ms)/1000:.2f}&ndash;{max(fb_ms)/1000:.2f} s picked on validation, the fine-tuned model answers finished turns
<b>{FB['ami_array'].loc[FT].saved_ms:.0f} / {FB['ami_headset_bobsim'].loc[FT].saved_ms:.0f} /
{FB['ami_headset'].loc[FT].saved_ms:.0f} ms sooner</b> (table mic / Bob-sim / headset) than a timer that
interrupts as often; {"all three intervals exclude zero" if fb_all_pos else "not every interval excludes zero"}.</li>
<li><b>Bob's speech-to-text adds nothing.</b> Even perfect words would only be about as good as the voice model (AUC {human_words_auc:.2f} from human
transcripts), and Bob's transcripts are {wer['ami_headset']:.0%}&ndash;{wer['ami_array']:.0%} wrong and arrive at
~1.05 s, by which time a timer does as well.</li>
</ol></div>

<h2>1 &middot; The data</h2>
<p><b>AMI Meeting Corpus</b> (CC BY 4.0): real meetings of four people, each with a headset microphone, plus
microphones on the table. Each pause (&ge; 200 ms of silence inside someone's speech) is one example: a
<b>hold</b> if the same person speaks again within 3 s before anyone else takes the floor, otherwise a
<b>shift</b>. Speech activity comes from each speaker's headset, allowed only inside that speaker's
human-transcribed words. Pauses where someone else was already talking are left out. Every pause exists in
three versions: the speaker's <b>headset</b>, the <b>table mic</b> (Array1-01), and <b>Bob-sim</b> (the headset
through a simulation of Bob's room, distance, noise and Opus codec).</p>
<table class="keep"><tr><th>split</th><th>meetings</th><th>speakers</th><th>pauses</th><th>shift</th></tr>{''.join(split_rows)}</table>
<p class="note">Splits follow AMI's own speaker groups (train / dev / eval), so no speaker appears in two splits.
Validation and test hold every meeting of their groups; AMI reuses each group of four across its meetings, so
{n_test_meetings} test meetings still mean only {n_test_speakers} test speakers.</p>
<div class="warn"><b>Changed from the first version of this report</b> (3 test and 3 validation meetings): with
{n_extra} more meetings, AUCs are 0.01&ndash;0.05 lower and the time saved fell from 114 / 185 / 220 ms to the
values below, with much tighter intervals. Training data and models are unchanged. The conclusions hold,
except one: the Smart Turn start now costs a little AUC on meetings (step 4).</div>
<p>Mid-turn pauses are long: median <b>{hold_median:.0f} ms</b>, and {(holds.pause_ms > 700).mean():.0%} last over
700 ms. Finished turns are the minority ({HM.label.mean():.0%}).</p>

<h2>2 &middot; Baseline: a fixed silence timer</h2>
<table class="keep"><tr><th>timer</th>{''.join(f'<th>{t} ms</th>' for t in TIMERS)}</tr>
<tr><td>holds interrupted, all {HM.session.nunique()} meetings</td>{''.join(f'<td>{timer_all[t]:.0%}</td>' for t in TIMERS)}</tr>
<tr><td>holds interrupted, test meetings</td>{''.join(f'<td>{timer_test[t]:.1%}</td>' for t in TIMERS)}</tr></table>
<p>A timer of T ms answers every finished turn after T ms and interrupts every hold longer than T. Shorter is
faster and ruder; no setting is good at both. A model has to beat the timer <i>curve</i>: answer sooner at the
same interruption rate. ({timer_all[700]:.0%} vs {timer_test[700]:.1%} for 700 ms: all meetings vs the {n_test_meetings} test meetings.)</p>

<h2>3 &middot; Classic models on voice features</h2>
<p>{len(F.MODEL_AUDIO_FEATURES)} voice features of the last seconds before the pause (pitch level, range and slope, energy and its fall,
voicing, speaking rate, length of the last syllable, &hellip;), and {len(F.MODEL_TEXT_FEATURES)} word features from the human transcript.
Two features were dropped: the trailing-silence length (an artifact of where the clip is cut, which leaks the
label) and a "has a transcript" flag (true for 99.4% of pauses, so it carries nothing). Hyperparameters were
picked on validation; the operating point too (θ for the timer's validation interruption rate, fallback 1.5 s).</p>
<table class="keep"><tr><th>model</th><th>headset AUC</th><th>saved vs timer</th><th>table mic AUC</th><th>saved vs timer</th></tr>
{''.join(classic_rows)}</table>
<p class="note">* Human transcripts, which Bob does not have; see step 5 for Bob's own. Brackets: 95% interval
from resampling whole speakers.</p>
<p>Voice features carry real signal close to the mouth and little of it from across the table. With the 1.5 s
fallback they lose to a timer; with the fallback tuned on validation (the protocol of step 5) the best (LightGBM)
saves {fb('ami_headset_bobsim', 'fu_audio_lgbm')} on Bob-sim and {fb('ami_headset', 'fu_audio_lgbm')} on a headset,
and nothing on the table mic ({fb('ami_array', 'fu_audio_lgbm')}): about a third of the fine-tuned model. The strongest
single cue is how many words the turn has so far.</p>

<h2>4 &middot; Fine-tuning Smart Turn</h2>
<p><b>Smart Turn v3.2</b> (Pipecat, BSD-2) is an 8M-parameter Whisper-tiny-based end-of-turn classifier trained
on single sentences, most of them synthetic. Out of the box it reproduces its published accuracy on its own
test set (AUC {ss('smartturn_v3'):.3f}) but scores only {min(zs):.2f}&ndash;{max(zs):.2f} on AMI. It was fine-tuned on AMI
training pauses in all three microphone versions, with a slice of its own data mixed in, on the GPU (about {main_train_min:.0f}
minutes per run for this recipe); the checkpoint with the best validation AUC is kept.</p>
<table class="keep"><tr><th>model</th><th>table mic</th><th>Bob-sim</th><th>headset</th><th>Smart Turn test</th></tr>
{ft_rows}</table>
<ul>
<li><b>Fine-tuning works:</b> AUC rises by {min(ft_gain):.2f}&ndash;{max(ft_gain):.2f} on every microphone.</li>
<li><b>On meetings, Smart Turn's pretraining is not what helps.</b> Starting from plain Whisper-tiny gives the
same AUC as starting from Smart Turn on AMI alone, and the main recipe (Smart Turn start plus its mixed-in data)
is {min(main_cost):.2f}&ndash;{max(main_cost):.2f} AUC <i>below</i> AMI only. What it buys is that the model <b>still works on single
sentences</b> (AUC {ss(ftm[0]):.2f}&ndash;{ss(ftm[1]):.2f} vs {ss('smartturn_ft_amionly_s1'):.2f} for AMI only and
{ss('smartturn_ft_whisper_amionly_s0'):.2f}&ndash;{ss('smartturn_ft_whisper_amionly_s1'):.2f} from plain Whisper).
That is close to how people speak to Bob, so the main recipe is still the one to use: a small loss on
meetings for not losing short commands.</li>
<li><b>Little data goes far:</b> with {curve.n_ami_pauses.min()} pauses the Bob-sim AUC is already
{curve[curve.n_ami_pauses == curve.n_ami_pauses.min()].auc_ami_headset_bobsim.mean():.2f} (2 seeds), vs
{curve[curve.n_ami_pauses == curve.n_ami_pauses.max()].auc_ami_headset_bobsim.mean():.2f} with all
{curve.n_ami_pauses.max():,}. A few hundred of Bob's own pauses could adapt it.</li>
<li><b>Fast enough:</b> int8 ONNX, {lat_int8_6:.0f} ms median on 6 CPU threads ({lat_int8_1:.0f} ms on one).</li>
</ul>

<h2>5 &middot; Sound + words, with Bob's real speech-to-text</h2>
<p>Every clip (train, val and test, all three microphones: {n_asr:,} clips) was transcribed with Bob's own
speech-to-text (faster-whisper small, English, his decoding options; run on the GPU, which differs from Bob's
CPU on 2.8% of words with the same error rate). Word error rate inside the clip: <b>{wer['ami_headset']:.0%}</b>
headset, <b>{wer['ami_headset_bobsim']:.0%}</b> Bob-sim, <b>{wer['ami_array']:.0%}</b> table mic. Text models
were trained on the training meetings; the score combiner (3&ndash;4 weights) on validation, with out-of-fold
scores there for picking θ.</p>
<table class="keep"><tr><th>AUC on test</th><th>table mic</th><th>Bob-sim</th><th>headset</th></tr>{''.join(words_rows)}</table>
<p><b>Timing decides it.</b> Bob starts speech-to-text after 300 ms of silence and it takes about 760 ms, so
text exists at about 1.05 s after the pause starts. Time saved vs a timer with the same interruption rate:</p>
<table class="keep"><tr><th>policy</th><th>table mic</th><th>Bob-sim</th><th>headset</th></tr>{timing_rows}</table>
<div class="warn"><b>Correction to the phase-2 report.</b> It credited the words with about 120 ms in the
"voice, then words" cascade. The same gain appears with <i>any</i> text model, and with no words at all once
the fallback is shortened: at ~1.05 s few holds are still silent, so the text stage behaves like a 1.05 s timer.
The gain is the shorter fallback, not the words.</div>
<div class="keep"><img src="final_fig_tradeoff.png"><p class="note">Bob-sim test pauses. Grey: every fixed
timer. Points below the grey line answer sooner than a timer that interrupts as often.</p></div>

<h2>6 &middot; Bob's own audio</h2>
<p>No recordings of people were made (the owner chose not to collect data until there is consent). Instead:
<b>Bob-sim</b> (step 1) and a <b>replay dry run</b>: AMI audio played through Bob's real listening code with the
capture module, to check it finds pauses and labels them like the reference. Bob's speech detector finds
42&ndash;56% of the pauses (it merges short gaps); its own labels agree with the reference at &kappa; = 0.80 in
one-to-one speech but only 0.20 in four-person meetings; and Bob's 700 ms timer fires in 40&ndash;44% of the
pauses his detector finds. A test set from Bob needs about 1,000 pauses from 8+ people (2&ndash;2.5 h of talk), with consent;
<code>turn_capture</code> is ready but switched off.</p>

<h2>7 &middot; Where the model goes wrong</h2>
<p>Fine-tuned model on headset test pauses, at a threshold picked on validation with the 1.5 s fallback:</p>
<ul>
<li><b>Short turns.</b> A pause after only 1&ndash;2 words is interrupted <b>{err['h_words12']:.0f}%</b> of the time vs
{err['h_words11']:.0f}% after 11+ words; after under 0.5 s of speech {err['h_spurt05']:.0f}% vs {err['h_spurt5']:.0f}% after
5+ s. In meetings most very short turns <i>are</i> finished ("yeah.", "okay."), and the model learned that.
For Bob, who hears many short commands, this is the most important weakness.</li>
<li><b>The end of long turns is missed:</b> {err['s_words11']:.0f}% of shifts after 11+ words wait for the fallback vs
{err['s_words12']:.0f}% after 1&ndash;2 words.</li>
<li><b>"Are you with me?" pauses sound finished:</b> holds where someone answered "mm-hmm" inside the pause are
interrupted {err['h_bc_yes']:.0f}% vs {err['h_bc_no']:.0f}%. Speakers signal "your turn for a nod" much like "your turn".</li>
<li><b>Long hesitations are interrupted more</b> ({err['h_long']:.0f}% for 1.5&ndash;3 s pauses vs {err['h_short']:.0f}% for
0.2&ndash;0.5 s); these are the least costly interruptions, as the speaker was slow to go on.</li>
<li><b>Speakers differ a lot:</b> per-speaker AUC {spk['ami_headset'][0]:.2f}&ndash;{spk['ami_headset'][1]:.2f}
(headset), {spk['ami_array'][0]:.2f}&ndash;{spk['ami_array'][1]:.2f} (table mic).</li>
</ul>
<p class="note">Tables per slice and the 40 most confident mistakes (with audio paths):
<code>runs/analysis/</code>.</p>
<h3 style="font-size:10pt;margin:6pt 0 2pt 0">Label quality</h3>
{audit_html}

<div class="keep"><img src="final_fig_auc.png" style="width:92%"></div>

<h2>Limitations</h2>
<ul>
<li><b>Few test speakers:</b> {n_test_meetings} meetings but only {n_test_speakers} people (AMI reuses each group
of four), and intervals resample people, so they stay fairly wide. All of AMI's dev/eval meetings are already
used; more <i>speakers</i> would need another corpus.</li>
<li><b>Meetings are not Bob.</b> Four people around a table pause, overlap and backchannel differently from one
person talking to a robot. Bob-sim models the microphone, not the conversation.</li>
<li><b>English only.</b> See the appendix for a first look at Spanish.</li>
<li><b>Labels are automatic</b> (from headset activity inside transcribed words); see "Label quality".</li>
<li><b>One operating point:</b> the timer's interruption rate. A different budget (fewer interruptions, slower
answers) changes the numbers, not the ranking.</li>
</ul>

<h2>How to reproduce</h2>
<p><code>ml/turn-taking/scripts/reproduce.sh</code> runs every step in order and reuses what is already on disk;
this report is <code>scripts/build_final_report.py</code>. Code, splits and metrics are documented in
<code>ml/turn-taking/README.md</code>.</p>

<h2>Appendix &middot; Spanish, first look</h2>
<p>The Smart Turn data already includes Spanish clips (single sentences labelled complete / incomplete; no
conversations). The same models, scored on its test split:</p>
<table class="keep"><tr><th>AUC</th>{''.join(f'<th>{g}</th>' for g in groups)}</tr>{''.join(es_rows)}</table>
<p class="note">The fine-tuned model is scored on the fixed 8,000-clip subset of the test split that every
fine-tuning run uses, hence the smaller n.</p>
<p>Real Spanish speech is the hardest case for every model, and fine-tuning on English meetings costs more in
Spanish than in English. If Bob will talk Spanish, Spanish has to be in the fine-tuning data. A Spanish
conversation corpus with one track per speaker (MagicData "Duplex Spanish", ~10 h, free for research) would
allow the AMI analysis in Spanish; it needs a sign-in to download.</p>
</body></html>"""

(REP / "final_report.html").write_text(html)
import weasyprint  # noqa: E402

weasyprint.HTML(str(REP / "final_report.html"), base_url=str(REP)).write_pdf(REP / "final_report.pdf")
print(f"-> {REP / 'final_report.pdf'}")
