"""Generate notebooks/end_of_turn_full_project.ipynb: the whole project, start to finish, from saved files.

    uv run --no-sync python scripts/make_notebook_full.py
    uv run --no-sync jupyter nbconvert --execute --to notebook --inplace notebooks/end_of_turn_full_project.ipynb

No training and no audio models run here: every number is recomputed from the manifests and saved
predictions (data/manifests, data/fusion, data/preds) or read from saved run outputs (runs/).
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


# =====================================================================================================
md("""
# When is the speaker done? End-of-turn prediction for Bob: the whole project

## 1 · The question and the headline

**Bob today.** Bob (a StackChan desk robot) answers after **700 ms of silence**. That timer is blind: it
answers a finished sentence as late as a mid-sentence pause, and it talks over anyone who pauses longer.

**The task.** Every time a speaker stops for 200 ms, predict from the audio heard so far (nothing after the
decision point) whether the turn is over:
- **shift** = the speaker has finished (Bob should answer now),
- **hold** = the same speaker goes on within 3 s (Bob should keep listening).

**The result in one sentence.** A fine-tuned Smart Turn model, on a simulated Bob microphone, answers finished
turns **about 100 ms sooner than a timer that interrupts as often** (93–120 ms across two training runs).

The notebook walks through the project in order: data → labels → timer baseline → classic models → Smart
Turn → fine-tuning → the decision rule → stress tests → words → errors → speed → limits. Nothing is trained
here and no audio model runs: every number is recomputed from the saved manifests and predictions, or read
from saved run outputs. It runs in a few minutes.
""")

code(r'''
import os, re, json, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
if Path.cwd().name == "notebooks":          # run from the project folder (ml/turn-taking)
    os.chdir("..")
T0 = time.time()

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn.metrics import roc_auc_score

from turntaking.eval import metrics as M          # timer, policy, theta_for_budget, timer_latency_at, bootstrap
from turntaking.manifest import drop_leak
from turntaking import features as F

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 60)
plt.rcParams.update({"figure.figsize": (8.5, 3.6), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "font.size": 10})
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"

SRC = ["ami_array", "ami_headset_bobsim", "ami_headset"]
MIC = {"ami_array": "table mic", "ami_headset_bobsim": "Bob-sim", "ami_headset": "headset"}
FT, FT1 = "smartturn_ft_main_s0", "smartturn_ft_main_s1"      # the fine-tuned model, two training runs (seeds)
GRID = list(range(700, 1501, 50))                              # fallback values tried on validation

def manifest(src, fusion=False):
    """One row per pause. data/fusion/ holds the val+test manifests used by the headline protocol."""
    return pd.read_parquet(f"data/{'fusion/manifest_' if fusion else 'manifests/'}{src}.parquet")

def preds(model, src):
    p = Path(f"data/preds/{model}__{src}.parquet")
    if not p.exists():                                         # classic models score Bob-sim with the headset model
        p = Path(f"data/preds/{model}-ami_headset__{src}.parquet")
    return pd.read_parquet(p)[["id", "p_shift"]]

def scored(src, model, fusion=False):
    """Manifest + predictions, with the next-speaker leak removed (section 3)."""
    return drop_leak(manifest(src, fusion).merge(preds(model, src), on="id"))

def auc(d):
    return M.safe_auc(d)

def auc_ci(df, n=300):
    te = df[df.split == "test"]
    lo, hi = M.bootstrap(te, auc, te["speaker"], n=n)
    return auc(te), lo[0], hi[0]

def fmt_ci(v, lo, hi, f="{:.2f}"):
    return f"{f.format(v)} ({f.format(lo)}–{f.format(hi)})"

def pick(va, grid=GRID):
    """The headline protocol, on validation only: θ for each fallback F = the fastest θ that interrupts no more
    than the 700 ms timer does on val; the F with the lowest val mean wait wins. Returns θ, F and the search table."""
    budget = M.timer(va, 700)["interruption_rate"]
    rows = []
    for f in grid:
        th = M.theta_for_budget(va, f, budget)
        q = M.policy(va, th, f)
        rows.append({"F (ms)": f, "θ": th, "val mean wait (ms)": q["latency_mean"], "val interrupted": q["interruption_rate"]})
    t = pd.DataFrame(rows)
    best = t.loc[t["val mean wait (ms)"].idxmin()]          # first minimum, like min() over (latency, F, θ)
    return float(best["θ"]), int(best["F (ms)"]), budget, t

def score(te, th, f):
    """Policy on test + the timer that interrupts exactly as often; saved = that timer's wait minus ours."""
    q = M.policy(te, th, f)
    q["timer_same"] = M.timer_latency_at(te, q["interruption_rate"])
    q["saved"] = q["timer_same"] - q["latency_mean"]
    return q

def boot_saved(te, th, f, groups, n=1000):
    """95% interval of (mean wait, interruptions, saved), resampling whole groups (speakers by default)."""
    def stat(d):
        q = M.policy(d, th, f)
        return [q["latency_mean"], q["interruption_rate"], M.timer_latency_at(d, q["interruption_rate"]) - q["latency_mean"]]
    return M.bootstrap(te, stat, groups, n=n)

def takeaway(s):
    display(Markdown(f"**Takeaway: {s}**"))

def note(s):
    display(Markdown(s))

def rjson(p):
    return json.loads(Path(p).read_text())
print("ready")
''')

# =====================================================================================================
md("""
## 2 · Data

**AMI Meeting Corpus** (CC BY 4.0): real meetings of four people. Every person wears a headset mic and there
are mics on the table. Each pause of ≥ 200 ms inside someone's speech is one example, and every example exists
in **three versions** of the same moment:
- **headset**: the speaker's close-talk mic (the easiest case),
- **table mic** (`ami_array`, Array1-01): far away, roomy and noisy,
- **Bob-sim**: the headset audio pushed through a simulation of Bob's room, distance, noise, mic and Opus codec.

The split is **by speaker group**: AMI reuses the same group of four people across a series of meetings
(e.g. ES2004a–d), and train / val / test use AMI's own disjoint groups.
""")

code(r'''
HM = manifest("ami_headset")
HM["group"] = HM.session.str[:6]
split_tab = (HM.groupby("split").agg(meetings=("session", "nunique"), speakers=("speaker", "nunique"),
                                     speaker_groups=("group", "nunique"), pauses=("id", "size"), shift_rate=("label", "mean"))
               .reindex(["train", "val", "test"]))
split_tab.loc["all"] = [HM.session.nunique(), HM.speaker.nunique(), HM.group.nunique(), len(HM), HM.label.mean()]
display(split_tab.astype({"meetings": int, "speakers": int, "speaker_groups": int, "pauses": int}).style.format({"shift_rate": "{:.0%}", "pauses": "{:,}"}))

groups = HM.groupby("split").group.unique().map(sorted)
for s in ["train", "val", "test"]:
    print(f"{s:5s} speaker groups: {', '.join(groups[s])}")
spk_splits = HM.groupby("speaker").split.nunique()
print(f"\nspeakers in more than one split: {(spk_splits > 1).sum()}  ·  groups in more than one split: {(HM.groupby('group').split.nunique() > 1).sum()}")

same = {s: set(manifest(s).id.str.split(":").str[-1]) for s in SRC}
print("pauses per mic:", {MIC[s]: len(v) for s, v in same.items()}, "· same pause keys in all three:", same["ami_array"] == same["ami_headset"] == same["ami_headset_bobsim"])
''')

md("""
**Smart Turn v3.2 dataset** (Pipecat): short single sentences spoken to a voice assistant, labelled
complete / incomplete, many of them synthetic voices. It is the data the off-the-shelf Smart Turn model was
trained on; here it is used to check that fine-tuning does not make the model forget it (section 7).
""")

code(r'''
ST = manifest("smartturn")
st_tab = ST.groupby("split").agg(clips=("id", "size"), complete=("label", "mean"),
                                 english=("language", lambda s: (s == "en").mean()),
                                 synthetic=("synthetic", "mean")).reindex(["train", "val", "test"])
display(st_tab.style.format({"clips": "{:,}", "complete": "{:.0%}", "english": "{:.0%}", "synthetic": "{:.0%}"}))
tr = split_tab.loc["train"]; va_ = split_tab.loc["val"]; te_ = split_tab.loc["test"]
takeaway(f"{split_tab.loc['all','meetings']:.0f} meetings, {split_tab.loc['all','speakers']:.0f} speakers, {split_tab.loc['all','pauses']:,.0f} pauses "
         f"(train {tr.meetings:.0f} meetings / {tr.speakers:.0f} speakers, val {va_.meetings:.0f} / {va_.speakers:.0f}, test {te_.meetings:.0f} / {te_.speakers:.0f}, "
         f"test groups {', '.join(groups['test'])}). No person is in two splits.")
''')

md("""
Note the odd shape: **train is the smallest split** (6 meetings). The AMI download mirror failed while the
training meetings were being fetched; when it came back, only more meetings of the existing val/test groups
were added, so that no new speaker could cross into train. Training data and every trained model stayed the
same. Many test meetings still means only **16 test people**, which is why the uncertainty intervals later on
resample people, not pauses.
""")

# =====================================================================================================
md("""
## 3 · Labels

From each speaker's headset (speech activity allowed only inside their own human-transcribed words):
- **hold (0)**: the same speaker speaks again within **3 s**, before anyone else takes the floor
  (`reason = resume`);
- **shift (1)**: otherwise. `reason` says which kind: `floor_taken` (someone else started talking),
  `timeout` (silence over 3 s), `end` (the speaker never speaks again in the meeting).

Two filters decide which pauses are kept:
1. **Overlap filter**: pauses where someone else is *already* talking at the onset are left out. They are almost
   all shifts by construction, and not Bob's situation (one person talks to Bob, then silence).
2. **Leak filter** (`drop_leak`): in some clips the *next* speaker already starts inside the 200 ms window, so
   their voice gives the answer away. Bob never hears the other party before he answers, so these are dropped
   before any evaluation.
""")

code(r'''
P = pd.read_parquet("data/raw/ami/derived/pauses.parquet")
P = P[P.meeting.isin(HM.session.unique())]                    # every derived pause of the 34 meetings
ov = P.groupby("split").agg(all_pauses=("label", "size"), overlap_at_onset=("overlap_at_onset", "sum")).reindex(["train", "val", "test"])
ov["kept"] = ov.all_pauses - ov.overlap_at_onset
leak = HM.next_other_ms < HM.decision_ms
ov["leaky (next speaker inside the clip)"] = leak.groupby(HM.split).sum()
ov["after leak filter"] = drop_leak(HM).groupby("split").size()
ov.loc["all"] = ov.sum()
display(ov.astype(int).style.format("{:,}"))
print(f"overlapped pauses that are shifts: {P[P.overlap_at_onset].label.mean():.1%}")
print(f"leaky clips: {leak.mean():.1%} of all pauses, {leak[HM.label == 1].mean():.0%} of shifts (all splits)")
''')

code(r'''
reasons = pd.crosstab(HM.reason, HM.split).reindex(columns=["train", "val", "test"])
reasons["label"] = ["hold" if r == "resume" else "shift" for r in reasons.index]
display(reasons)
holds = HM[HM.label == 0].pause_ms
print(f"hold pauses: median {holds.median():.0f} ms, {(holds > 700).mean():.0%} longer than 700 ms; finished turns are {HM.label.mean():.0%} of all pauses")

audit = Path("runs/analysis/label_audit.json")
print("label listening audit:", "done -> " + audit.read_text()[:200] if audit.exists() else "PENDING (scripts/label_audit.py, 100 test pauses; no result on disk yet)")
t_before, t_after = int(ov.loc["test", "kept"]), int(ov.loc["test", "after leak filter"])
takeaway(f"{int(ov.loc['all','overlap_at_onset']):,} overlapped pauses are left out ({int(ov.loc['all','all_pauses']):,} → {int(ov.loc['all','kept']):,}), "
         f"and the leak filter takes test from {t_before:,} to {t_after:,} pauses. Mid-turn pauses are long (median {holds.median():.0f} ms), "
         f"which is what makes a fixed timer rude. The label audit is still pending.")
''')

# =====================================================================================================
md("""
## 4 · Baseline: a fixed silence timer

A timer of *T* ms answers every finished turn after *T* ms and interrupts every hold whose pause is longer than
*T*. So the whole speed-vs-interruptions trade-off can be read straight from the labels. A model has to land
**below this curve**: answer sooner at the same interruption rate.
""")

code(r'''
TIMERS = [300, 500, 700, 1000, 1500]
test_h = drop_leak(HM[HM.split == "test"])
tt = pd.DataFrame({"holds interrupted, all 34 meetings (no leak filter)": [(holds > t).mean() for t in TIMERS],
                   "holds interrupted, test (leak filter)": [M.timer(test_h, t)["interruption_rate"] for t in TIMERS]},
                  index=[f"{t} ms" for t in TIMERS]).T
display(tt.style.format("{:.1%}"))

grid = M.timers(test_h, np.arange(200, 2001, 25))
fig, ax = plt.subplots()
ax.plot(grid.fallback_ms, grid.interruption_rate * 100, color=BLUE, lw=2)
t7 = M.timer(test_h, 700)["interruption_rate"]
ax.plot(700, t7 * 100, "o", ms=9, mfc="white", mec=INK, mew=2)
ax.annotate(f"Bob today: 700 ms → {t7:.1%} of holds interrupted", (700, t7 * 100), xytext=(12, 12), textcoords="offset points")
ax.set_xlabel("timer (ms) = the wait before answering every finished turn"); ax.set_ylabel("% of holds interrupted"); ax.set_ylim(0, 100)
ax.set_title("Fixed timers on the test pauses: faster means ruder", loc="left"); plt.tight_layout(); plt.show()
takeaway(f"Bob's 700 ms timer interrupts {t7:.1%} of mid-turn pauses on the test set; to get under 10% a timer must wait about "
         f"{grid.loc[grid.interruption_rate <= 0.10, 'fallback_ms'].min():.0f} ms on every answer.")
''')

# =====================================================================================================
md("""
## 5 · Classic models on voice features

`turntaking.features` measures interpretable cues in the seconds before the decision point (pitch level, range
and slope, energy and its fall, voicing, speaking rate, length of the last syllable, …) and word cues from the
human transcript. Three classic models (logistic regression, random forest, LightGBM) were trained on train,
tuned on val, and their predictions saved. Here we only score the saved predictions.
""")

code(r'''
print(f"{len(F.MODEL_AUDIO_FEATURES)} voice features:", ", ".join(F.MODEL_AUDIO_FEATURES))
print(f"{len(F.MODEL_TEXT_FEATURES)} word features:", ", ".join(F.MODEL_TEXT_FEATURES))
print("dropped:", F.CLIP_EDGE_FEATURES, "+ has_text")

# Why trail_sil_ms was dropped: alone, it predicts the label far too well for something Bob cannot use.
rows = []
for src in ["ami_headset", "ami_array"]:
    allp = manifest(src).merge(pd.read_parquet(f"data/features/{src}.parquet"), on="id")
    d = drop_leak(allp)
    r = {"mic": MIC[src]}
    for sp in ["train", "test"]:
        x = d[d.split == sp]
        r[f"AUC of trail_sil_ms alone, {sp}"] = roc_auc_score(x.label, x.trail_sil_ms.fillna(x.trail_sil_ms.median()))
    r["has_text = 1 (all pauses)"] = allp.has_text.mean()
    rows.append(r)
tsil = pd.DataFrame(rows).set_index("mic")
display(tsil.style.format({c: ("{:.1%}" if c.startswith("has_text") else "{:.2f}") for c in tsil.columns}))
''')

md("""
`trail_sil_ms` is the silence at the end of the clip. Bob always decides at 200 ms of silence, so for Bob it
would always be about 200 ms; in the data it varies only because of how the clips were cut, and it leaks the
label (shifts have less of it: an AUC far below 0.5 means "reverse it and it predicts well"). Keeping it would make the models look better than Bob could ever be.
`has_text` is 1 for almost every pause, so it carries nothing (99.3% here on the current 21,400 pauses; the final
report and `features.py` say 99.4%, a rounding-level difference).

**Scoring rule used everywhere below.** Pick θ on val so the model interrupts no more than the 700 ms timer does
on val; at test time answer at 200 ms if p ≥ θ, else wait for the fallback (here the original 1.5 s). "Saved" =
the wait of the timer that interrupts exactly as often on test, minus the model's mean wait.
""")

code(r'''
def op(df, fallback=1500.0):
    va, te = df[df.split == "val"], df[df.split == "test"]
    th = M.theta_for_budget(va, fallback, M.timer(va, 700)["interruption_rate"])
    return score(te, th, fallback)

CLASSIC = [("lr", "Logistic regression, voice"), ("rf", "Random forest, voice"), ("lgbm", "LightGBM, voice"),
           ("lr_text", "Logistic regression, voice + words (human transcript)")]
rows = []
for key, name in CLASSIC:
    r = {"model": name}
    for src in SRC:
        df = scored(src, key)
        r[f"{MIC[src]} AUC"] = fmt_ci(*auc_ci(df))
        r[f"{MIC[src]} saved (1.5 s fallback)"] = round(op(df)["saved"])
    rows.append(r)
classic = pd.DataFrame(rows).set_index("model")
display(classic)
''')

md("""
With the 1.5 s fallback, the voice-only models *lose* to a timer. Section 8 explains a better protocol: also pick
the fallback F on validation. Applied to the classic models (the LightGBM / LR versions retrained in the fusion
pipeline, `fu_audio_*`), it gives:
""")

code(r'''
def headline(src, model, n_boot=1000, groups="speaker"):
    df = scored(src, model, fusion=True)
    va, te = df[df.split == "val"], df[df.split == "test"]
    th, f, budget, _ = pick(va)
    q = score(te, th, f)
    lo, hi = boot_saved(te, th, f, te[groups], n=n_boot)
    return {"mic": MIC[src], "model": model, "θ": th, "F (ms)": f, "AUC": auc(te), "mean wait (ms)": q["latency_mean"],
            "interrupted": q["interruption_rate"], "same-interruption timer (ms)": q["timer_same"], "saved (ms)": q["saved"],
            "saved 95% CI": f"{lo[2]:+.0f} to {hi[2]:+.0f}", "_lo": lo[2], "_hi": hi[2]}

classic_fb = pd.DataFrame([headline(s, m) for m in ["fu_audio_lr", "fu_audio_lgbm"] for s in SRC])
display(classic_fb.drop(columns=["_lo", "_hi"]).set_index(["model", "mic"]).round({"θ": 3, "AUC": 3, "mean wait (ms)": 0, "same-interruption timer (ms)": 0, "saved (ms)": 0})
        .style.format({"interrupted": "{:.1%}", "θ": "{:.3f}", "AUC": "{:.3f}", "mean wait (ms)": "{:.0f}", "same-interruption timer (ms)": "{:.0f}", "saved (ms)": "{:+.0f}"}))
lg = classic_fb[(classic_fb.model == "fu_audio_lgbm")].set_index("mic")
takeaway(f"Voice features carry real signal close to the mouth (headset AUC {classic.loc['LightGBM, voice','headset AUC'][:4]}) and little from across the "
         f"table ({classic.loc['LightGBM, voice','table mic AUC'][:4]}). Even with a tuned fallback the best classic model saves only "
         f"{lg.loc['Bob-sim','saved (ms)']:+.0f} ms on Bob-sim ({lg.loc['Bob-sim','saved 95% CI']}) and {lg.loc['table mic','saved (ms)']:+.0f} ms on the table mic.")
''')

# =====================================================================================================
md("""
## 6 · Smart Turn v3.2 out of the box

Smart Turn v3.2 (Pipecat, BSD-2) is an open end-of-turn model for voice assistants. On its own test set it is
excellent; on meeting pauses it is close to guessing.
""")

code(r'''
st_ids = preds(FT, "smartturn").id                           # the fixed 8,000-clip Smart Turn test subset used for every run
def st_auc(model):
    d = ST.merge(preds(model, "smartturn"), on="id")
    return auc(d[d.id.isin(st_ids)])
zs = {MIC[s]: auc_ci(scored(s, "smartturn_v3")) for s in SRC}
display(pd.DataFrame({"AUC on AMI test": {k: fmt_ci(*v) for k, v in zs.items()}} ).T.assign(**{"Smart Turn test (own data)": f"{st_auc('smartturn_v3'):.3f}"}))
takeaway(f"Out of the box: AUC {' / '.join(f'{v[0]:.2f}' for v in zs.values())} (table / Bob-sim / headset) on meetings vs "
         f"{st_auc('smartturn_v3'):.3f} on its own data. Trained on clean single sentences, it does not transfer to real conversation.")
''')

# =====================================================================================================
md("""
## 7 · Fine-tuning Smart Turn

**The model.** Smart Turn v3.2 = the **Whisper-tiny encoder** (4 transformer layers, 384 wide) reading 8 s of
log-mel audio, **attention pooling** over time (a small layer scores each frame, the frames are averaged with
those weights), and a small **MLP head** that outputs P(turn complete). Pipecat ships only ONNX files, so the
architecture was rebuilt in PyTorch (`src/turntaking/models/smartturn_torch.py`) and the weights copied in.
""")

code(r'''
try:
    from turntaking.models.smartturn_torch import SmartTurnTorch      # architecture only, random weights: just to count
    net = SmartTurnTorch()
    parts = {"Whisper-tiny encoder": net.encoder, "attention pooling": net.pool_attention, "MLP head": net.classifier}
    n_par = {k: sum(p.numel() for p in m.parameters()) for k, m in parts.items()}
    n_par["total"] = sum(n_par.values())
    display(pd.Series(n_par, name="parameters").map("{:,}".format).to_frame())
    del net
except Exception as e:                                                # torch/transformers missing: not needed for the rest
    print("could not build the model to count parameters:", e)
''')

md("""
**The recipe** (`scripts/finetune_smartturn.py`): a full fine-tune (every weight trained) on the AMI training
pauses in **all three mic versions** (headset, table, Bob-sim), with a slice of Smart Turn's own data mixed in
against forgetting, then keep the checkpoint with the best validation AUC. The saved run config and log:
""")

code(r'''
RUNS = Path("runs/smartturn_ft")
cfg = rjson(RUNS / "main_s0/config.json")
display(pd.Series({k: cfg[k] for k in ["lr", "epochs", "batch", "weight_decay", "warmup",
                                         "freeze_encoder", "n_ami_pauses", "n_ami_clips", "n_st_clips", "n_train", "total_steps",
                                         "best_step", "device", "gpu"]}, name="main_s0").astype(str).to_frame())

def run_minutes(name):
    return pd.read_csv(RUNS / name / "log.csv").time_s.max() / 60
names = ["main_s0", "main_s1", "frozen_s0", "amionly_s0", "amionly_s1", "whisper_amionly_s0", "whisper_amionly_s1"]
mins = pd.Series({n: run_minutes(n) for n in names}, name="training minutes (GPU)")
display(mins.round(1).to_frame().T)
log = pd.read_csv(RUNS / "main_s0/log.csv")
fig, ax = plt.subplots(figsize=(8.5, 3))
ax.plot(log.step, log.ami_headset_bobsim_val_auc, "o-", color=BLUE, label="Bob-sim val AUC")
ax.plot(log.step, log.ami_array_val_auc, "s-", color=ORANGE, label="table-mic val AUC")
ax.axvline(cfg["best_step"], color=GRAY, ls="--"); ax.text(cfg["best_step"], ax.get_ylim()[0] + 0.01, "  kept checkpoint", color=INK)
ax.set_xlabel("training step"); ax.set_ylabel("AUC"); ax.legend(frameon=False, loc="lower right")
ax.set_title("main_s0: validation AUC during training (val as it was when training ran)", loc="left"); plt.tight_layout(); plt.show()
print(f"main recipe: {mins[['main_s0', 'main_s1']].mean():.0f} min per run on average")
''')

md("""
The kept checkpoint was chosen on the validation set as it was at training time (3 val meetings); the logged
AUCs above are on that set, not on the final 12-meeting val. Variants test what matters: freeze the encoder;
train on AMI only (no Smart Turn slice); start from plain Whisper-tiny instead of Smart Turn; two seeds each.
""")

code(r'''
VARIANTS = [("Smart Turn v3.2 as published", ["smartturn_v3"]),
            ("Fine-tuned main (AMI x3 mics + Smart Turn slice)", [FT, FT1]),
            ("Fine-tuned, encoder frozen", ["smartturn_ft_frozen_s0"]),
            ("Fine-tuned on AMI only", ["smartturn_ft_amionly_s0", "smartturn_ft_amionly_s1"]),
            ("Plain Whisper-tiny start, AMI only", ["smartturn_ft_whisper_amionly_s0", "smartturn_ft_whisper_amionly_s1"])]
AUC_FT = {}
rows = []
for name, models in VARIANTS:
    for m in models:
        AUC_FT[m] = {s: auc(scored(s, m).query("split == 'test'")) for s in SRC} | {"st": st_auc(m)}
    r = {"model": name, "runs": len(models)}
    for k in SRC + ["st"]:
        v = [AUC_FT[m][k] for m in models]
        r[MIC.get(k, "Smart Turn test")] = f"{min(v):.3f}" if len(v) == 1 else f"{min(v):.3f}–{max(v):.3f}"
    rows.append(r)
display(pd.DataFrame(rows).set_index("model"))
''')

code(r'''
gain = [AUC_FT[FT][s] - AUC_FT["smartturn_v3"][s] for s in SRC]
cost = [np.mean([AUC_FT[m][s] for m in ["smartturn_ft_amionly_s0", "smartturn_ft_amionly_s1"]]) - np.mean([AUC_FT[m][s] for m in [FT, FT1]]) for s in SRC]
note(f"- Fine-tuning lifts AUC by **{min(gain):.2f}–{max(gain):.2f}** on every mic.\n"
     f"- On meetings, Smart Turn's pretraining is not what helps: plain Whisper-tiny on AMI only is as good as Smart Turn on AMI only, and the main recipe is "
     f"{min(cost):.2f}–{max(cost):.2f} AUC *below* AMI only.\n"
     f"- What the Smart Turn start + mixed slice buys is **not forgetting** single sentences: Smart Turn test AUC "
     f"{AUC_FT[FT]['st']:.2f}–{AUC_FT[FT1]['st']:.2f} (main) vs {min(AUC_FT[m]['st'] for m in ['smartturn_ft_amionly_s0','smartturn_ft_amionly_s1']):.2f}–"
     f"{max(AUC_FT[m]['st'] for m in ['smartturn_ft_amionly_s0','smartturn_ft_amionly_s1']):.2f} (AMI only) and "
     f"{min(AUC_FT[m]['st'] for m in ['smartturn_ft_whisper_amionly_s0','smartturn_ft_whisper_amionly_s1']):.2f}–"
     f"{max(AUC_FT[m]['st'] for m in ['smartturn_ft_whisper_amionly_s0','smartturn_ft_whisper_amionly_s1']):.2f} (plain Whisper). "
     "Short commands to Bob look more like those sentences, so the main recipe is the one to use.")
''')

md("""
**How much data is needed?** The same recipe on 500, 1,000 and 2,000 AMI training pauses (two seeds each):
""")

code(r'''
curve = []
for tag in ["n500", "n1000", "n2000", "main"]:
    for seed in (0, 1):
        name = f"{tag}_s{seed}"
        n = rjson(RUNS / name / "config.json")["n_ami_pauses"]
        curve.append({"AMI training pauses": n, "seed": seed, **{MIC[s]: auc(scored(s, f"smartturn_ft_{name}").query("split == 'test'")) for s in SRC}})
curve = pd.DataFrame(curve)
cm = curve.groupby("AMI training pauses")[[MIC[s] for s in SRC]].mean()
display(cm.round(3))
fig, ax = plt.subplots(figsize=(8.5, 3.2))
for s, c, mk in zip(SRC, [ORANGE, BLUE, AQUA], ["s", "o", "^"]):
    ax.plot(cm.index, cm[MIC[s]], marker=mk, color=c, lw=2, label=MIC[s])
    ax.scatter(curve["AMI training pauses"], curve[MIC[s]], color=c, s=14, alpha=0.5)
    ax.annotate(MIC[s], (cm.index[-1], cm[MIC[s]].iloc[-1]), xytext=(6, -3), textcoords="offset points", color=INK)
ax.axhline(AUC_FT["smartturn_v3"]["ami_headset_bobsim"], color=GRAY, ls="--"); ax.text(500, AUC_FT["smartturn_v3"]["ami_headset_bobsim"] + 0.005, "Smart Turn as published (Bob-sim)", color=INK)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.set_xticks(cm.index, [f"{i:,}" for i in cm.index]); ax.set_xlim(400, 6000); ax.set_xlabel("AMI training pauses (log scale; each also used in 3 mic versions)")
ax.set_ylabel("test AUC"); ax.set_title("Little data goes far (line = mean of 2 seeds, dots = each seed)", loc="left"); plt.tight_layout(); plt.show()
takeaway(f"Fine-tuning works: Bob-sim AUC {AUC_FT['smartturn_v3']['ami_headset_bobsim']:.2f} → {AUC_FT[FT]['ami_headset_bobsim']:.2f} (seed 0) / "
         f"{AUC_FT[FT1]['ami_headset_bobsim']:.2f} (seed 1), and already {cm[MIC['ami_headset_bobsim']].iloc[0]:.2f} with only {cm.index[0]} pauses "
         f"({cm[MIC['ami_headset_bobsim']].iloc[-1]:.2f} with all {cm.index[-1]:,}). A few hundred of Bob's own pauses could adapt it.")
''')

# =====================================================================================================
md("""
## 8 · The decision rule and the headline

AUC says how well the model *ranks* pauses; Bob needs a **decision**. The policy:

> At 200 ms of silence: if p(shift) ≥ **θ**, answer now. Otherwise keep listening and answer when the silence
> reaches the **fallback F** (a plain timer as safety net).

Two knobs, both picked **on validation only**:
1. **The budget**: interrupt no more than Bob's 700 ms timer does on validation.
2. For each F from 700 to 1500 ms (50 ms steps), θ = the fastest threshold that stays within the budget
   (`theta_for_budget`). The F with the lowest validation mean wait wins.

Then θ and F are **frozen** and the test set is scored once (`scripts/fallback_tuning.py`).
""")

code(r'''
BS = scored("ami_headset_bobsim", FT, fusion=True)
VA, TE = BS[BS.split == "val"], BS[BS.split == "test"]
TH, FB, BUDGET, search = pick(VA)
print(f"budget = the 700 ms timer's interruption rate on val: {BUDGET:.1%}")
display(search.style.format({"θ": "{:.3f}", "val mean wait (ms)": "{:.0f}", "val interrupted": "{:.1%}"})
        .highlight_min(subset=["val mean wait (ms)"], color="#dcecfc"))
''')

code(r'''
fig, ax = plt.subplots(figsize=(8.5, 3.2))
ax.plot(search["F (ms)"], search["val mean wait (ms)"], "o-", color=BLUE, lw=2)
ax.plot(FB, search.set_index("F (ms)").loc[FB, "val mean wait (ms)"], "o", ms=12, mfc="none", mec=INK, mew=2)
ax.annotate(f"picked: F = {FB} ms, θ = {TH:.3f}", (FB, search.set_index("F (ms)").loc[FB, "val mean wait (ms)"]), xytext=(15, 30), textcoords="offset points", arrowprops=dict(arrowstyle="-", color=GRAY))
ax.set_xlabel("fallback F (ms)"); ax.set_ylabel("val mean wait on shifts (ms)")
ax.set_title("Validation search: every point interrupts ≤ the 700 ms timer on val", loc="left"); plt.tight_layout(); plt.show()
flat = search[(search["F (ms)"] >= 800) & (search["F (ms)"] <= 1000)]["val mean wait (ms)"]
print(f"between F = 800 and 1000 ms the val wait only moves from {flat.min():.0f} to {flat.max():.0f} ms: the curve is flat there, so the exact F matters little")
''')

code(r'''
H = score(TE, TH, FB)
lo, hi = boot_saved(TE, TH, FB, TE.speaker, n=1000)
head = pd.Series({"θ (frozen)": f"{TH:.4f}", "F (frozen)": f"{FB} ms", "test AUC": f"{auc(TE):.3f}",
                  "mean wait on finished turns": f"{H['latency_mean']:.0f} ms ({lo[0]:.0f}–{hi[0]:.0f})",
                  "holds interrupted": f"{H['interruption_rate']:.1%} ({lo[1]:.1%}–{hi[1]:.1%})",
                  "700 ms timer on test interrupts": f"{M.timer(TE, 700)['interruption_rate']:.1%}",
                  "timer that interrupts as often": f"{H['timer_same']:.0f} ms",
                  "saved vs that timer": f"{H['saved']:+.0f} ms ({lo[2]:+.0f} to {hi[2]:+.0f})"}, name="Bob-sim, test, seed 0")
display(head.to_frame())
print("95% intervals: 1000 resamples of whole test speakers (16 people)")
''')

code(r'''
grid = M.timers(TE, np.arange(200, 1601, 25))
r15 = op(BS, 1500)
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(grid.interruption_rate * 100, grid.latency_mean, color=GRAY, lw=2, label="fixed timer (200–1600 ms)")
ax.plot(M.timer(TE, 700)["interruption_rate"] * 100, 700, "o", color=INK, ms=9, label="Bob today: 700 ms timer")
ax.plot(r15["interruption_rate"] * 100, r15["latency_mean"], "s", color=ORANGE, ms=9, label="fine-tuned model, fallback 1.5 s")
ax.plot(H["interruption_rate"] * 100, H["latency_mean"], "D", color=BLUE, ms=10, label=f"fine-tuned model, fallback {FB} ms (picked on val)")
ax.annotate("", xy=(H["interruption_rate"] * 100, H["latency_mean"]), xytext=(H["interruption_rate"] * 100, H["timer_same"]),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5))
ax.text(H["interruption_rate"] * 100 - 1.5, H["latency_mean"] - 20, f"{H['saved']:.0f} ms sooner", color=INK, ha="right", va="top")
ax.set_xlabel("holds interrupted (%)  →  ruder"); ax.set_ylabel("mean wait on finished turns (ms)  →  slower")
ax.set_xlim(0, 75); ax.set_ylim(0, 1700); ax.legend(frameon=False, fontsize=9)
ax.set_title("Bob-sim test pauses: below the grey line = sooner than a timer that interrupts as often", loc="left"); plt.tight_layout(); plt.show()
''')

md("""
**All three mics, both training runs.** The same protocol (θ and F re-picked on each mic's validation set),
with 1000 speaker resamples each:
""")

code(r'''
HL = pd.DataFrame([headline(s, m) for m in [FT, FT1] for s in SRC])
HL["seed"] = HL.model.str[-1].astype(int)
display(HL.drop(columns=["model", "_lo", "_hi"]).set_index(["mic", "seed"]).sort_index()
        .style.format({"θ": "{:.3f}", "AUC": "{:.3f}", "mean wait (ms)": "{:.0f}", "interrupted": "{:.1%}",
                       "same-interruption timer (ms)": "{:.0f}", "saved (ms)": "{:+.0f}"}))
two = HL.groupby("mic")[["saved (ms)", "AUC"]].mean().reindex([MIC[s] for s in SRC])
display(two.rename(columns={"saved (ms)": "two-run mean saved (ms)", "AUC": "two-run mean AUC"}).style.format({"two-run mean saved (ms)": "{:+.0f}", "two-run mean AUC": "{:.3f}"}))
''')

md("""
**Two honest corrections to the 120 ms.** (1) The model needs time to run: early answers go out at
200 ms + compute, not at 200 ms (37 ms median and 69 ms p90 for the deployed int8 model on 6 CPU threads,
section 12). (2) Where the waiting goes: the model answers some finished turns at 200 ms and makes the rest
wait the full fallback.
""")

code(r'''
lat = pd.read_csv("runs/smartturn_ft/latency.csv")
dep = lat[(lat.model == "model_int8dyn.onnx") & (lat.threads == 6)].iloc[0]
rows = []
for c in [0, dep.total_median_ms, dep.total_p90_ms]:
    now, sh = TE.p_shift >= TH, TE.label == 1
    wait = np.where(now, 200 + c, FB)[sh].mean()                  # interruptions unchanged: the decision is taken at 200 ms
    rows.append({"compute (ms)": round(c), "early answer at (ms)": round(200 + c), "mean wait (ms)": wait,
                 "interrupted": H["interruption_rate"], "saved (ms)": H["timer_same"] - wait})
display(pd.DataFrame(rows).style.format({"mean wait (ms)": "{:.0f}", "interrupted": "{:.1%}", "saved (ms)": "{:+.0f}"}).hide(axis="index"))

sh = TE[TE.label == 1]; early = (sh.p_shift >= TH).mean()
print(f"finished turns answered at 200 ms: {early:.0%}  ·  waiting the full {FB} ms: {1 - early:.0%} "
      f"({FB - H['timer_same']:.0f} ms longer than the matched timer's {H['timer_same']:.0f} ms)")
s0, s1 = HL.set_index(["mic", "seed"]).loc[("Bob-sim", 0), "saved (ms)"], HL.set_index(["mic", "seed"]).loc[("Bob-sim", 1), "saved (ms)"]
takeaway(f"On Bob-sim the model answers finished turns {s0:.0f} ms sooner than a timer that interrupts as often (seed 0, CI {lo[2]:+.0f} to {hi[2]:+.0f}); "
         f"seed 1 gives {s1:+.0f} ms, two-run mean {np.mean([s0, s1]):+.0f} ms, and counting 37 ms of compute leaves {rows[1]['saved (ms)']:+.0f} ms. "
         f"Hence 'about 100 ms'.")
''')

# =====================================================================================================
md("""
## 9 · Stress tests

Independent checks of the headline (`runs/qa/open_questions.md`, `runs/qa/bob_vad/report.md`). The cheap ones
are recomputed here; for the expensive ones (hundreds of bootstrap repeats over many settings, replaying
whole meetings through Bob's code) the saved results are loaded and named.

### 9.1 Does the method create gains from noise?
(a) A **random** early-answer policy at the same interruption rate and the same fallback. (b) **Shuffled**
scores put through the full protocol (θ and F picked on val).
""")

code(r'''
h = TE[(TE.label == 0) & TE.pause_ms.notna()]
a, b = (h.pause_ms > 200).mean(), (h.pause_ms > FB).mean()
rate = (H["interruption_rate"] - b) / (a - b)          # share of pauses answered at random so interruptions match
rand_wait = 200 * rate + FB * (1 - rate)
print(f"(a) random policy: answers {rate:.0%} of pauses early, mean wait {rand_wait:.0f} ms vs {H['timer_same']:.0f} ms for the matched timer "
      f"→ saved {H['timer_same'] - rand_wait:+.0f} ms")

shuf = []
for s in range(10):                                    # the QA run did 50 shuffles (seeds 100-149); the first 10 here
    rng = np.random.default_rng(100 + s)
    d = BS.copy()
    for sp in ("val", "test"):
        m = d.split == sp
        d.loc[m, "p_shift"] = rng.permutation(d.loc[m, "p_shift"].to_numpy())
    th, f, _, _ = pick(d[d.split == "val"])
    shuf.append({"F": f, "saved": score(d[d.split == "test"], th, f)["saved"]})
shuf = pd.DataFrame(shuf)
q1 = rjson("runs/qa/q1.json")["shuffled_50"]
print(f"(b) shuffled scores, 10 shuffles here: F = {sorted(int(x) for x in shuf.F.unique())}, saved {shuf.saved.min():+.0f} to {shuf.saved.max():+.0f} ms "
      f"(saved QA run, 50 shuffles: F = {list(q1['F_counts'])}, saved {q1['saved_min']:+.0f} to {q1['saved_max']:+.0f} ms)")
CHECKS = {"headline (Bob-sim, seed 0)": H["saved"], "random scores, same interruptions": H["timer_same"] - rand_wait}
takeaway("Random scores land far above the timer curve and shuffled scores are turned back into the plain 700 ms timer: the gain comes from the model's scores, not from the tuning.")
''')

md("""
### 9.2 Both kinds of shift
Keep all holds and only one kind of shift; θ and F stay frozen.
""")

code(r'''
q2 = {r["shifts"]: r for r in rjson("runs/qa/q2.json")}
rows = []
for reason in ["all", "floor_taken", "timeout", "end"]:
    d = TE if reason == "all" else TE[(TE.label == 0) | (TE.reason == reason)]
    q = score(d, TH, FB)
    ci = f"{q2[reason]['saved_lo']:+.0f} to {q2[reason]['saved_hi']:+.0f}" if "saved_lo" in q2[reason] else ("see section 8" if reason == "all" else "n too small")
    rows.append({"shifts kept": reason, "shifts": int((d.label == 1).sum()), "AUC": auc(d), "saved (ms)": q["saved"], "saved 95% CI (saved QA run)": ci})
display(pd.DataFrame(rows).set_index("shifts kept").style.format({"AUC": "{:.3f}", "saved (ms)": "{:+.0f}"}))
r = pd.DataFrame(rows).set_index("shifts kept")["saved (ms)"]
CHECKS |= {"only floor-taken shifts": r["floor_taken"], "only timeout shifts": r["timeout"]}
takeaway(f"The gain is the same whether someone else took the floor ({r['floor_taken']:+.0f} ms) or the speaker just stopped ({r['timeout']:+.0f} ms).")
''')

md("""
### 9.3 The 3 s resume window
Redo the labels with a 2–5 s window (the manifest keeps the raw gap for every pause; 4–5 s is an
approximation) and score with θ/F frozen.
""")

code(r'''
def relabel(df, window_ms):
    d = df.copy()
    if window_ms < 3000:                               # holds whose pause is longer than the window become shifts
        m = (d.label == 0) & (d.gap_ms > window_ms)
        d.loc[m, ["label", "reason", "pause_ms"]] = [1, "timeout", np.nan]
    else:                                              # timeouts that resume within the window and nobody else spoke first become holds
        nxt = d.next_other_ms.fillna(np.inf)
        m = (d.reason == "timeout") & (d.gap_ms <= window_ms) & ~(nxt + 100 <= d.gap_ms)
        d.loc[m, "label"] = 0; d.loc[m, "reason"] = "resume"; d.loc[m, "pause_ms"] = d.loc[m, "gap_ms"]
    return d, int(m.sum())

q7 = {r["window_ms"]: r for r in rjson("runs/qa/q7.json")}
rows = []
for w in [2000, 2500, 3000, 4000, 5000]:
    d, changed = relabel(TE, w) if w != 3000 else (TE, 0)
    q = score(d, TH, FB)
    rows.append({"window (s)": f"{w / 1000:g}", "test labels changed": changed, "AUC": auc(d), "saved (ms)": q["saved"],
                 "95% CI (saved QA run)": f"{q7[w]['repick_saved_lo']:+.0f} to {q7[w]['repick_saved_hi']:+.0f}"})
win = pd.DataFrame(rows).set_index("window (s)")
display(win.style.format({"AUC": "{:.3f}", "saved (ms)": "{:+.0f}"}))
CHECKS |= {"2 s resume window": win.loc["2", "saved (ms)"], "5 s resume window": win.loc["5", "saved (ms)"]}
takeaway(f"Between a 2 s and a 5 s window the result moves only from {win['saved (ms)'].min():+.0f} to {win['saved (ms)'].max():+.0f} ms: the 3 s choice is not what makes it.")
''')

md("""
### 9.4 Clustered uncertainty: people, meetings, speaker groups
The 16 test people come in 4 groups of four. Resampling whole groups is the harshest honest interval.
""")

code(r'''
TEg = TE.assign(group=TE.session.str[:6])
rows = []
for unit in ["speaker", "session", "group"]:
    l, u = boot_saved(TEg, TH, FB, TEg[unit], n=1000)
    rows.append({"resampled unit": unit, "clusters": TEg[unit].nunique(), "saved 95% CI": f"{l[2]:+.0f} to {u[2]:+.0f}"})
display(pd.DataFrame(rows).set_index("resampled unit"))
per = pd.DataFrame([{"group": g, "pauses": len(d), "AUC": auc(d), **{k: score(d, TH, FB)[k] for k in ["latency_mean", "interruption_rate", "timer_same", "saved"]}}
                    for g, d in TEg.groupby("group")]).set_index("group")
display(per.style.format({"AUC": "{:.3f}", "latency_mean": "{:.0f}", "interruption_rate": "{:.1%}", "timer_same": "{:.0f}", "saved": "{:+.0f}"}))
per_meet = pd.Series({s: score(d, TH, FB)["saved"] for s, d in TEg.groupby("session")})
print(f"meetings with a positive saving: {(per_meet > 0).sum()} of {len(per_meet)}; negative: " + ", ".join(f"{k} {v:+.0f}" for k, v in per_meet[per_meet <= 0].items()))
print("train and val groups:", ", ".join(sorted(HM[HM.split != 'test'].group.unique())), " (no EN group)")
CHECKS |= {f"worst speaker group ({per.saved.idxmin()})": per.saved.min()}
takeaway(f"One of the four test groups, {per.saved.idxmin()} (AMI's non-scenario meetings, with nothing like it in train or val), gets {per.saved.min():+.0f} ms; "
         f"resampling whole groups widens the interval to {rows[2]['saved 95% CI']} ms.")
''')

md("""
### 9.5 Per pause vs per turn
A turn is one speaker's run of pauses up to and including their shift. A turn counts as interrupted if any of
its holds was cut. Timers cut the same long-pausing turns again and again; the model spreads its cuts.
""")

code(r'''
full = manifest("ami_headset_bobsim", fusion=True).query("split == 'test'").sort_values(["session", "speaker", "onset_s"])
prev = full.groupby(["session", "speaker"]).label.transform(lambda s: s.shift(fill_value=0).cumsum())
full["turn"] = full.session + "|" + full.speaker + "|" + prev.astype(str)
d = TE.merge(full[["id", "turn"]], on="id")
known = (d.label == 0) & d.pause_ms.notna()
cut_model = known & np.where(d.p_shift >= TH, d.pause_ms > 200, d.pause_ms > FB)
turn_share = lambda cut: d.assign(x=cut).groupby("turn").x.any().mean()
m_share = turn_share(cut_model)
ts = np.arange(200, 1501, 10)
shares = np.array([turn_share(known & (d.pause_ms > t)) for t in ts])
t_match = float(np.interp(m_share, shares[::-1], ts[::-1]))
q5 = rjson("runs/qa/q5_turns.json")[FT]
tab = pd.DataFrame({"turns with ≥ 1 interruption": [m_share, turn_share(known & (d.pause_ms > H["timer_same"])), turn_share(known & (d.pause_ms > 700))]},
                   index=["model (seed 0)", f"timer {H['timer_same']:.0f} ms (same per-pause rate)", "timer 700 ms"])
display(tab.style.format("{:.1%}"))
print(f"{d.turn.nunique():,} turns. Timer with the model's per-turn share: {t_match:.0f} ms → per-turn saving {t_match - H['latency_mean']:+.0f} ms "
      f"(95% CI from the saved QA run, 300 speaker resamples: {q5['per_turn_saved_ci_300_speaker_resamples'][0]:+.0f} to {q5['per_turn_saved_ci_300_speaker_resamples'][1]:+.0f})")
CHECKS |= {"counted per turn, not per pause": t_match - H["latency_mean"]}
takeaway(f"Per pause the model wins; per turn it interrupts {m_share:.0%} of turns vs {tab.iloc[1,0]:.0%} for the matched timer, and is no faster than a ~{t_match:.0f} ms timer.")
''')

md("""
### 9.6 Bob's own pause detector
The headline uses perfect pause onsets from the AMI annotation. Here, AMI meetings were played through the
Bob-sim channel into **Bob's real listening code** (Silero VAD, his config), which found its own pauses, cut its
own clips and labelled them by Bob's rule; the fine-tuned model scored those clips
(`scripts/qa_bob_vad_*.py`). Scoring from the saved predictions:
""")

code(r'''
bob = pd.read_parquet("runs/qa/bob_vad/preds_bobvad.parquet").assign(decision_ms=200.0)
bva, bte = bob[bob.split == "val"], bob[bob.split == "test"]
bth, bf, bbud, _ = pick(bva)
rows = []
for how, th, f in [("report θ/F (frozen)", TH, FB), ("θ/F re-picked on Bob-detected val pauses", bth, bf)]:
    q = score(bte, th, f)
    l, u = boot_saved(bte, th, f, bte.spk, n=1000)
    rows.append({"settings": how, "θ": th, "F": f, "pauses": len(bte), "AUC": auc(bte), "700 ms timer interrupts": M.timer(bte, 700)["interruption_rate"],
                 "model mean wait": q["latency_mean"], "model interrupts": q["interruption_rate"], "saved (ms)": q["saved"], "95% CI": f"{l[2]:+.0f} to {u[2]:+.0f}"})
bv = pd.DataFrame(rows).set_index("settings")
display(bv.style.format({"θ": "{:.3f}", "AUC": "{:.3f}", "700 ms timer interrupts": "{:.1%}", "model mean wait": "{:.0f}", "model interrupts": "{:.1%}", "saved (ms)": "{:+.0f}"}))
CHECKS |= {"Bob's own pause detector (report θ/F)": bv.iloc[0]["saved (ms)"], "Bob's own pause detector (re-tuned)": bv.iloc[1]["saved (ms)"]}
r0 = bv.iloc[0]
takeaway(f"On pauses Bob's own detector finds, the model still saves {r0['saved (ms)']:+.0f} ms with the report's settings ({bv.iloc[1]['saved (ms)']:+.0f} re-tuned); AUC drops to "
         f"{r0.AUC:.2f}. There Bob's 700 ms timer interrupts {r0['700 ms timer interrupts']:.1%}, and the model is both faster ({r0['model mean wait']:.0f} vs 700 ms) "
         f"and more polite ({r0['model interrupts']:.1%}).")
''')

md("""
### 9.7 Is the model reading the clip cut?
The same replayed audio cut at different points after the pause onset (only pauses that stay silent for at
least 300 ms, so every cut adds pure silence). A model that measured the silence would react.
""")

code(r'''
rc = pd.read_parquet("runs/qa/bob_vad/preds_refcut.parquet")
sw = rc[rc.split == "test"]
sw = sw[np.where(sw.label == 0, sw.pause_ms >= 300, sw.gap_ms >= 300) & (sw.next_other_ms >= 300)]
cut = sw.groupby("cut_ms").apply(lambda g: pd.Series({"pauses": len(g), "AUC": auc(g), "mean p, holds": g[g.label == 0].p_shift.mean(),
                                                     "mean p, shifts": g[g.label == 1].p_shift.mean()}), include_groups=False)
display(cut.style.format({"pauses": "{:.0f}", "AUC": "{:.3f}", "mean p, holds": "{:.3f}", "mean p, shifts": "{:.3f}"}))
takeaway(f"AUC stays at {cut.AUC.min():.3f}–{cut.AUC.max():.3f} whether the clip is cut 100 or 300 ms into the silence: the model listens to the speech, not to the length of the silence.")
''')

md("""
### 9.8 All checks at a glance
""")

code(r'''
CHECKS |= {"with 37 ms compute": H["timer_same"] - np.where(TE.p_shift >= TH, 200 + dep.total_median_ms, FB)[TE.label == 1].mean(),
           "seed 1 (second training run)": s1, "headset (seed 0)": HL.set_index(["mic", "seed"]).loc[("headset", 0), "saved (ms)"],
           "table mic (seed 0)": HL.set_index(["mic", "seed"]).loc[("table mic", 0), "saved (ms)"]}
chk = pd.Series(CHECKS).sort_values()
fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(chk) + 1))
colors = [ORANGE if v < 0 else (BLUE if k.startswith("headline") else AQUA) for k, v in chk.items()]
ax.barh(chk.index, chk.values, color=colors, height=0.6)
for i, v in enumerate(chk.values):
    ax.text(v + (4 if v >= 0 else -4), i, f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right", color=INK, fontsize=9)
ax.axvline(0, color=INK, lw=1); ax.grid(axis="y", visible=False); ax.set_xlim(chk.min() - 45, chk.max() + 35)
ax.set_xlabel("ms sooner than a timer that interrupts as often (Bob-sim unless named)")
ax.set_title("Stress tests: what survives (point estimates; intervals in the sections above)", loc="left"); plt.tight_layout(); plt.show()
''')

# =====================================================================================================
md("""
## 10 · Words: does Bob's speech-to-text help?

Every clip was transcribed with **Bob's own speech-to-text** (faster-whisper small, his decoding options).
Two questions: how good are the words, and when do they arrive?
""")

code(r'''
wer = pd.DataFrame({MIC[s]: {"word error rate inside the clip (test)": rjson(f"data/asr/wer_{s}.json")["vs_window_test"]["wer"]} for s in SRC})
display(wer.style.format("{:.0%}"))
timing_line = Path("runs/fusion/timing_ami_headset_bobsim.md").read_text().splitlines()[0]
print("STT timing (saved benchmark):", timing_line)
words = [("fu_mfull_text_lr", "Words, human transcript (upper bound)"), ("fu_asrp_text_lr", "Words, Bob's speech-to-text"),
         (FT, "Fine-tuned Smart Turn (voice only)"), ("fu_late_audio_asrp_st_ft", "Fine-tuned Smart Turn + Bob's words")]
rows = [{"model": name, **{MIC[s]: fmt_ci(*auc_ci(scored(s, key, fusion=True), n=200)) for s in SRC}} for key, name in words]
display(pd.DataFrame(rows).set_index("model"))
''')

md("""
**Timing decides it.** Bob starts speech-to-text after 300 ms of silence and it takes about 760 ms, so the
words exist only about a second after the pause starts (the final report rounds this to ~1.05 s; the saved
benchmark line above gives a mean of 1,039 ms). Saved vs the same-interruption timer (saved timing
evaluation `runs/fusion/timing_*.csv`, plus the fallback protocol of section 8):
""")

code(r'''
TM = {s: pd.read_csv(f"runs/fusion/timing_{s}.csv").set_index("policy") for s in SRC}
pol = [("Voice at 200 ms, fallback 1.5 s", f"audio: {FT} @200"), ("Words only, once STT is done", "stt: fu_asrp_text_lr @300+STT"),
       ("Voice at 200 ms → words at STT time → 1.5 s", f"cascade: {FT} @200 → fu_asrp_text_lr @300+STT")]
rows = [{"policy": name, **{MIC[s]: f"{TM[s].loc[p].saving_ms:+.0f} ({TM[s].loc[p].saving_lo:+.0f} to {TM[s].loc[p].saving_hi:+.0f})" for s in SRC}} for name, p in pol]
hl0 = HL[HL.seed == 0].set_index("mic")
rows.append({"policy": "Voice at 200 ms, fallback picked on val (no words)", **{MIC[s]: f"{hl0.loc[MIC[s], 'saved (ms)']:+.0f} ({hl0.loc[MIC[s], 'saved 95% CI']})" for s in SRC}})
display(pd.DataFrame(rows).set_index("policy"))
casc = {p.split("→ ")[1].split(" @")[0]: TM["ami_headset_bobsim"].loc[p].saving_ms for p in TM["ami_headset_bobsim"].index if p.startswith(f"cascade: {FT}")}
print("Bob-sim cascade saving with different text models:", {k: f"{v:+.0f}" for k, v in casc.items()})
''')

code(r'''
takeaway(f"The phase-2 report credited the words with the cascade's gain. That was wrong: any text model gives about the same ({min(casc.values()):+.0f} to "
         f"{max(casc.values()):+.0f} ms on Bob-sim), and no words at all with a shorter fallback gives {hl0.loc['Bob-sim','saved (ms)']:+.0f} ms. At about a second few holds are "
         f"still silent, so the text stage acts like a ~1 s timer. The gain came from the shorter fallback; Bob's words ({wer.iloc[0].min():.0%}–{wer.iloc[0].max():.0%} wrong) add nothing.")
''')

# =====================================================================================================
md("""
## 11 · Where the model goes wrong

Fine-tuned model on **headset** test pauses, θ picked on val for the 700 ms timer's val interruption rate, with
the original **1.5 s fallback** (the setting of `scripts/error_analysis.py`). Each hold is either *interrupted*
(p ≥ θ) or kept; each shift is either answered at 200 ms or *missed* (waits for the fallback).
""")

code(r'''
E = scored("ami_headset", FT)
eva, ete = E[E.split == "val"], E[E.split == "test"].copy()
eth = M.theta_for_budget(eva, 1500, M.timer(eva, 700)["interruption_rate"])
ete["early"] = ete.p_shift >= eth
ete["n_words"] = ete.text.fillna("").str.split().str.len()
ete["words"] = pd.cut(ete.n_words, [0, 1, 3, 6, 11, 31], labels=["0", "1-2", "3-5", "6-10", "11-30"], right=False)
ete["speech before pause"] = pd.cut(ete.spurt_ms, [0, 500, 1000, 2000, 5000, np.inf], labels=["<0.5 s", "0.5-1 s", "1-2 s", "2-5 s", ">5 s"], right=False)
ete["pause length"] = pd.cut(ete.pause_ms, [200, 500, 1000, 1500, 3001], labels=["0.2-0.5 s", "0.5-1 s", "1-1.5 s", "1.5-3 s"], right=False)
hh, ss = ete[ete.label == 0], ete[ete.label == 1]
print(f"θ = {eth:.3f}")
by_words = pd.DataFrame({"holds interrupted": hh.groupby("words", observed=True).early.mean(),
                         "shifts missed (wait 1.5 s)": 1 - ss.groupby("words", observed=True).early.mean(),
                         "holds": hh.groupby("words", observed=True).size(), "shifts": ss.groupby("words", observed=True).size()})
display(by_words.style.format({"holds interrupted": "{:.0%}", "shifts missed (wait 1.5 s)": "{:.0%}"}).set_caption("by words said so far in the turn"))
BC = "someone backchannelled ('mm-hmm') in the pause"
other = pd.concat({"speech before the pause": hh.groupby("speech before pause", observed=True).early.mean(),
                   "pause length": hh.groupby("pause length", observed=True).early.mean(),
                   BC: hh.groupby("backchannel_in_pause").early.mean()})
display(other.rename("holds interrupted").to_frame().style.format("{:.0%}"))
spk_auc = ete.groupby("speaker").filter(lambda g: g.label.nunique() == 2 and len(g) >= 30).groupby("speaker").apply(auc, include_groups=False)
print(f"per-speaker AUC: {spk_auc.min():.2f}–{spk_auc.max():.2f}")
bw = by_words
takeaway(f"Short turns are its weakness: a pause after 1–2 words is interrupted {bw.loc['1-2','holds interrupted']:.0%} of the time vs {bw.loc['11-30','holds interrupted']:.0%} "
         f"after 11+ words, and {bw.loc['11-30','shifts missed (wait 1.5 s)']:.0%} of long turns' ends are missed. Holds with a backchannel in the pause are interrupted "
         f"{other.loc[(BC, True)]:.0%} vs {other.loc[(BC, False)]:.0%}. "
         f"For Bob, who hears many short commands, short turns matter most.")
''')

# =====================================================================================================
md("""
## 12 · Speed

Bob runs on a CPU. The fine-tuned model was exported to ONNX in fp32 and two int8 versions (static and dynamic
quantization) and timed on this laptop (features + model, one 8 s clip).
""")

code(r'''
display(lat.set_index(["model", "threads"]).style.format("{:.1f}"))
agree = [l for l in Path("runs/smartturn_ft/export_main_s0.log").read_text().splitlines() if "AUC" in l]
print("agreement with the PyTorch model (export check):"); print("\n".join("  " + l for l in agree))
dyn = next(l for l in agree if l.startswith("model_int8dyn"))
mean_dp, auc_q, auc_t = re.search(r"mean ([\d.]+); AUC ([\d.]+) vs torch ([\d.]+)", dyn).groups()
takeaway(f"The deployed int8 (dynamic) model takes {dep.total_median_ms:.0f} ms median, {dep.total_p90_ms:.0f} ms p90 on 6 threads "
         f"({lat[(lat.model == 'model_int8dyn.onnx') & (lat.threads == 1)].total_median_ms.iloc[0]:.0f} ms on one). Its scores differ from the full-precision model by "
         f"{float(mean_dp):.3f} on average (AUC {float(auc_q):.3f} vs {float(auc_t):.3f} on the export check). The compute time is already counted in section 8 (+120 → +100 ms).")
''')

# =====================================================================================================
md("""
## 13 · Limits and next steps

**Limits**
- **Few test people.** 16 meetings but only 16 people in 4 groups; one group (EN2002) shows no gain. More
  *speakers* would need another corpus (all AMI dev/eval meetings are already used).
- **Meetings are not Bob.** Four people around a table pause, overlap and backchannel differently from one
  person talking to a robot. Bob-sim models the microphone, not the conversation.
- **Per pause, not per turn.** Counted per turn the model is no faster than a slightly shorter timer, and almost
  half of finished turns wait the full fallback.
- **Labels are automatic** and the listening audit is still pending.
- **English only**; one operating point (the timer's interruption rate).

**Next steps**
1. Collect ~1,000 of Bob's own pauses from 8+ consenting people (the capture code is ready, switched off) and
   re-tune θ/F on them (section 9.6 shows the settings should come from Bob's own pauses).
2. Fix the short-turn weakness: fine-tune with Bob-like short commands; a few hundred pauses already help (section 7).
3. Run the label listening audit (`scripts/label_audit.py`).
4. Try it live in **shadow mode** (the model decides silently next to the timer) before switching Bob over.

**Where to look**
- Final report: `reports/final_report.pdf` (built by `scripts/build_final_report.py`)
- Stress tests: `runs/qa/open_questions.md`, `runs/qa/bob_vad/report.md`
- Headline protocol: `scripts/fallback_tuning.py`; fine-tuning: `scripts/finetune_smartturn.py`; everything in order: `scripts/reproduce.sh`
- Demos (live mic, meeting replay, Bob in shadow mode): `demo/README.md`
""")

code(r'''
print(f"notebook ran in {time.time() - T0:.0f} s")
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "end_of_turn_full_project.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out.relative_to(ROOT))
