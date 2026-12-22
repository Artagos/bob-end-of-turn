"""Generate notebooks/steps1-3_end_of_turn.ipynb (explore the data, timer baseline, classic models).

    uv run --no-sync python scripts/make_notebook_steps123.py
    uv run --no-sync jupyter lab notebooks/steps1-3_end_of_turn.ipynb
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# When is the speaker done? End-of-turn prediction for Bob

**Steps 1–3:** explore the data, the fixed-timer baseline, voice features and classic models.

When someone talking to Bob (a StackChan desk robot) pauses, Bob must decide: has the person **finished**
(a *shift*: answer now) or are they only **pausing** (a *hold*: keep listening)? Today Bob answers after
**700 ms** of silence. Every example below is one pause, cut **200 ms** into the silence: the model only hears
what Bob would have heard at that moment.

Data and code come from this project (`ml/turn-taking`). The data folder is not in git; rebuild it with the
scripts in `scripts/` (see `README.md`).
""")

code("""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Audio, display
from sklearn.metrics import roc_auc_score

from turntaking.manifest import ROOT, load_manifest, load_audio, resolve, drop_leak
from turntaking import features as F
from turntaking.eval import metrics as M

pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.figsize": (9, 3.6), "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"

ami = load_manifest(ROOT / "data/manifests/ami_headset.parquet")      # close (headset) microphone
far = load_manifest(ROOT / "data/manifests/ami_array.parquet")        # far (table) microphone, same pauses
st  = load_manifest(ROOT / "data/manifests/smartturn.parquet")        # Pipecat Smart Turn v3.2
print(f"AMI: {len(ami):,} pauses · Smart Turn: {len(st):,} clips")
""")

md("""
## Step 1 · Explore the data

### 1.1 Two datasets
- **Smart Turn v3.2** (Pipecat, CC BY 4.0): people talking to voice assistants, labelled *complete* /
  *incomplete*. Mostly synthetic voices, close to the mic.
- **AMI Meeting Corpus** (CC BY 4.0): real 4-person meetings. Every pause has a **headset** recording and a
  **table-mic** recording, so we can measure what a far microphone (like Bob's) does. Labels come from who
  speaks next. Splits are **by meeting**, so test speakers are never seen in training.
""")

code("""
def overview(df, name):
    t = df.groupby("split").agg(examples=("label", "size"), shift_rate=("label", "mean"),
                                speakers=("speaker", "nunique"), sessions=("session", "nunique"))
    t.insert(0, "dataset", name)
    return t

pd.concat([overview(ami, "AMI"), overview(st, "Smart Turn")])
""")

md("""
**Imbalance:** in meetings only about a quarter of pauses end a turn (Smart Turn is 50/50 by design). Plain
accuracy would reward always saying "hold", so we use **AUC** (how well a model ranks finished above
unfinished pauses: 0.5 = guessing, 1 = perfect) and balanced accuracy.

### 1.2 Listen and look
""")

code("""
rng = np.random.default_rng(3)
def example(df, label):
    row = df[(df.split == "test") & (df.label == label) & (df.text.str.split().str.len() > 6)].sample(1, random_state=rng.integers(1e6)).iloc[0]
    return row

for label, name in ((0, "HOLD: the speaker continued"), (1, "SHIFT: the turn ended")):
    r = example(ami, label)
    print(f"{name}  ·  pause {r.pause_ms:.0f} ms" if label == 0 else name)
    print("  words so far: …", " ".join(str(r.text).split()[-15:]))
    display(Audio(str(resolve(r.audio_path)), rate=16000))
""")

code("""
fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
for ax, (df, name, color) in zip(axes, ((ami, "headset", BLUE), (far, "table mic", ORANGE))):
    r = df[df.id.str.endswith(example(ami, 0).id.split(":", 1)[1])].iloc[0]
    wav = load_audio(resolve(r.audio_path))
    t = np.arange(len(wav)) / 16000 - len(wav) / 16000
    ax.plot(t, wav, color=color, lw=0.4)
    ax.axvline(-r.decision_ms / 1000, color="k", ls="--", lw=1)
    ax.set_ylabel(name)
axes[1].set_xlabel("seconds before the decision point (dashed line = the pause starts)")
plt.suptitle("The same pause through two microphones"); plt.tight_layout()
""")

md("""
### 1.3 How long are mid-turn pauses?
For holds we know how long the silence really lasted (`pause_ms`). Any hold longer than Bob's timer is a
moment where Bob would talk over someone.
""")

code("""
holds = ami.loc[ami.label == 0, "pause_ms"]
print(holds.describe(percentiles=[.5, .75, .9, .95]).round(0).to_string())
print(f"\\nLonger than 700 ms: {(holds > 700).mean():.0%}")

plt.hist(holds.clip(upper=3000), bins=np.arange(200, 3100, 100), color=BLUE, edgecolor="white")
plt.axvline(700, color="k", ls="--"); plt.text(730, plt.ylim()[1] * .85, "Bob's 700 ms timer")
plt.xlabel("silence before the same person continues (ms)"); plt.ylabel("holds");
""")

md("""
### 1.4 The far microphone hides the silence
How much does the level drop in the 200 ms of silence, compared with the speech just before? (A sample of
400 test pauses; each pause is the same moment in both recordings.)
""")

code("""
def drop_db(path, decision_ms):
    wav = load_audio(resolve(path)); n = int(decision_ms * 16)
    db = lambda x: 10 * np.log10(np.mean(x ** 2) + 1e-10)
    return db(wav[-n - 16000:-n]) - db(wav[-n:])          # last 1 s of speech vs the silence

ids = ami[ami.split == "test"].sample(400, random_state=0).id.str.split(":", n=1).str[1]
rows = []
for name, df in (("headset", ami), ("table mic", far)):
    sub = df[df.id.str.split(":", n=1).str[1].isin(ids)]
    rows.append(pd.Series([drop_db(p, d) for p, d in zip(sub.audio_path, sub.decision_ms)], name=name))
drops = pd.concat(rows, axis=1)
drops.describe().loc[["50%", "25%", "75%"]].rename(index={"50%": "median dB drop"})
""")

md("""
### 1.5 Words: short turns end, "and / but / so" continue
""")

code("""
words = ami.text.fillna("").str.split()
n = words.str.len().clip(upper=30)
by_len = ami.groupby(pd.cut(n, [0, 4, 9, 19, 30]), observed=True).label.agg(["mean", "size"]).rename(columns={"mean": "shift rate"})
last = words.str[-1].fillna("")
by_last = ami.groupby(np.where(last.isin(["and", "but", "so", "or", "because"]), "ends with and/but/so…", "other ending")).label.mean()
display(by_len); display(by_last.rename("shift rate").to_frame())
""")

md("""
### 1.6 A trap to remove
In some meeting clips the **next** speaker already starts inside the 200 ms window, so their voice gives the
answer away. Bob never gets that clue, so these rows are dropped (`drop_leak`).
""")

code("""
leak = ami.next_other_ms < ami.decision_ms
print(f"leaky examples: {leak.mean():.1%} of all, {leak[ami.label == 1].mean():.0%} of shifts")
ami_clean = drop_leak(ami); far_clean = drop_leak(far)
""")

md("""
## Step 2 · The baseline: a fixed silence timer

A timer of *T* ms answers every finished turn after *T* ms, and interrupts every hold whose pause is longer
than *T*. So the whole trade-off can be read from the data.
""")

code("""
test = ami_clean[ami_clean.split == "test"].assign(p_shift=0.0)
tim = M.timers(test, [300, 500, 700, 1000, 1500])[["model", "latency_mean", "interruption_rate"]]
tim.rename(columns={"latency_mean": "wait when finished (ms)", "interruption_rate": "holds interrupted"})
""")

code("""
grid = M.timers(test, np.arange(200, 2001, 50))
plt.plot(grid.fallback_ms, grid.interruption_rate * 100, color=BLUE, lw=2)
t7 = M.timer(test, 700)
plt.plot(700, t7["interruption_rate"] * 100, "o", ms=10, mfc="none", mec="k")
plt.annotate(f"Bob today: {t7['interruption_rate']:.0%}", (700, t7["interruption_rate"] * 100), xytext=(15, 10), textcoords="offset points")
plt.xlabel("timer (ms) = wait before answering a finished turn"); plt.ylabel("% of holds interrupted"); plt.ylim(0);
""")

md("""
**No timer is good:** shorter waits interrupt far more, longer waits make every answer slow. A model must
land **below this curve**: answer sooner than a timer that interrupts as often.

## Step 3 · Voice features and classic models

### 3.1 Features
`turntaking.features` measures interpretable cues in the 8 s before the decision point:
- **pitch** (final pitch, range, slope at the end), **energy** (how quiet the end is, how fast it fades),
  **voicing** at the end, **rhythm** (speech duration and ratio, syllable rate, speed-up at the end, length of
  the last syllable);
- **words** (when a transcript exists): number of words, last word a filler / conjunction / question word.

They are cached in `data/features/<source>.parquet`. Computing them for one clip:
""")

code("""
r = ami_clean.iloc[0]
pd.Series(F.audio_features(load_audio(resolve(r.audio_path))) | F.text_features(r.text)).round(3).to_frame("value").T
""")

code("""
AUDIO = F.MODEL_AUDIO_FEATURES
WORDS = F.MODEL_TEXT_FEATURES

def table(man, source):
    feats = pd.read_parquet(ROOT / f"data/features/{source}.parquet")
    return man.merge(feats, on="id")

close = table(ami_clean, "ami_headset")
farm  = table(far_clean, "ami_array")
print(len(AUDIO), "voice features ·", len(WORDS), "word features")
close.groupby("label")[["speech_dur_s", "energy_final_rel", "f0_final_st", "n_words"]].median()
""")

md("""
### 3.2 Three classic models
Settings are chosen on the **validation** meetings, results reported on the **test** meetings.
""")

code("""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

def candidates():
    for C in (0.01, 0.1, 1.0):
        yield "Logistic regression", make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
    for leaf in (5, 20):
        yield "Random Forest", make_pipeline(SimpleImputer(), RandomForestClassifier(400, min_samples_leaf=leaf, class_weight="balanced", n_jobs=4, random_state=0))
    for lr in (0.03, 0.1):
        yield "LightGBM", LGBMClassifier(n_estimators=300, learning_rate=lr, num_leaves=15, min_child_samples=30, class_weight="balanced", verbose=-1, random_state=0)

def fit_best(df, cols):
    tr, va = df[df.split == "train"], df[df.split == "val"]
    best = {}
    for name, model in candidates():
        model.fit(tr[cols], tr.label)
        auc = roc_auc_score(va.label, model.predict_proba(va[cols])[:, 1])
        if name not in best or auc > best[name][0]:
            best[name] = (auc, model)
    return {k: v[1] for k, v in best.items()}

def score(models, df, cols):
    te = df[df.split == "test"]
    return {k: roc_auc_score(te.label, m.predict_proba(te[cols])[:, 1]) for k, m in models.items()}

voice_close = fit_best(close, AUDIO)
voice_far   = fit_best(farm, AUDIO)
words_close = {"Logistic regression + words": fit_best(close, AUDIO + WORDS)["Logistic regression"]}

res = pd.DataFrame({"headset (close)": score(voice_close, close, AUDIO),
                    "table mic (far)": score(voice_far, farm, AUDIO)})
res.loc["Logistic regression + words", "headset (close)"] = score(words_close, close, AUDIO + WORDS)["Logistic regression + words"]
res.round(3)
""")

md("""
Voice features carry real signal close up, but the **far microphone cuts it a lot**. Adding the words
(human transcripts here; Bob would only have his own speech recognition) helps the most.

### 3.3 Does a model beat the timer?
Pick the model's threshold on validation so it interrupts about as often as the 700 ms timer, then compare its
average wait on test with a timer that interrupts **exactly** as often. If the model doesn't decide at 200 ms,
it falls back to waiting 1.5 s.
""")

code("""
def versus_timer(model, df, cols, fallback=1500):
    va = df[df.split == "val"].assign(p_shift=lambda d: model.predict_proba(d[cols])[:, 1])
    te = df[df.split == "test"].assign(p_shift=lambda d: model.predict_proba(d[cols])[:, 1])
    budget = M.timer(va, 700)["interruption_rate"]
    theta = M.theta_for_budget(va, fallback, budget)
    p = M.policy(te, theta, fallback)
    same = M.timer_latency_at(te, p["interruption_rate"])
    return {"model wait (ms)": p["latency_mean"], "interrupts": p["interruption_rate"],
            "timer, same interruptions (ms)": same, "saved (ms)": same - p["latency_mean"]}

rows = {k: versus_timer(m, close, AUDIO) for k, m in voice_close.items()}
rows["Logistic regression + words"] = versus_timer(words_close["Logistic regression + words"], close, AUDIO + WORDS)
pd.DataFrame(rows).T.round(2)
""")

md("""
Voice-only classic models roughly **match a well-tuned timer**; the words make Bob answer sooner. (The test
set is 3 meetings and 12 speakers, so differences of a few tens of ms are within noise.)

### 3.4 What the model learned
""")

code("""
from sklearn.inspection import permutation_importance
va = close[close.split == "val"]
imp = permutation_importance(voice_close["LightGBM"], va[AUDIO], va.label, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=4)
s = pd.Series(imp.importances_mean, index=AUDIO).sort_values().tail(8)
s.plot.barh(color=BLUE); plt.xlabel("drop in validation AUC when the feature is shuffled");
""")

md("""
In meetings the strongest cues describe the **shape of the turn** (how much was said, how fast), plus a quiet
ending and the pitch range.

## Takeaways
1. Bob's 700 ms timer interrupts about **1 in 4** mid-turn pauses; no timer fixes both speed and interruptions.
2. Simple voice features carry signal close up (AUC ≈ 0.73–0.75), but a **far microphone** like Bob's cuts
   them to ≈ 0.63.
3. Voice-only classic models don't beat a tuned timer; **words** do.

**Next (steps 4–6):** the pretrained Smart Turn model, retrained on conversation and Bob-like audio
(`reports/finetune.md`, `reports/phase2_report.pdf`).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = ROOT / "notebooks" / "steps1-3_end_of_turn.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
