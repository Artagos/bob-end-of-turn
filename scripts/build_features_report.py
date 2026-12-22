"""Feature report (PDF): every feature kept or dropped, what it measures, what the data says about it.

    uv run --no-sync --with weasyprint python scripts/build_features_report.py
Computes runs/classical/feature_stats.csv (univariate AUC per source on the train split, after the leak
filter; Smart Turn with trailing silence trimmed to 200 ms) and reads the phase-1 LightGBM permutation
importances (validation split) from runs/classical/<source>/importance_*.csv.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from turntaking import features as F
from turntaking.manifest import ROOT, drop_leak, load_manifest

REP = ROOT / "reports"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"


def table(man, feat):
    m = drop_leak(load_manifest(ROOT / f"data/manifests/{man}.parquet"))
    return m.merge(pd.read_parquet(ROOT / f"data/features/{feat}.parquet"), on="id")


D = {"head": table("ami_headset", "ami_headset"), "arr": table("ami_array", "ami_array"),
     "st": table("smartturn", "smartturn_trim200")}


def imp(src, kind):
    p = ROOT / f"runs/classical/{src}/importance_{kind}.csv"
    return pd.read_csv(p).set_index("feature").perm_auc_drop if p.exists() else pd.Series(dtype=float)


IMP = {"head": imp("ami_headset", "lgbm"), "arr": imp("ami_array", "lgbm"), "st": imp("smartturn", "lgbm"),
       "text": imp("ami_headset", "lgbm_text")}


def uni(k, c):
    d = D[k][D[k].split == "train"]
    ok = d[c].notna()
    if ok.sum() < 50 or d.loc[ok, c].nunique() < 2:
        return np.nan
    return roc_auc_score(d.label[ok], d.loc[ok, c])


def med(k, c, label):
    d = D[k][(D[k].split == "train") & (D[k].label == label)]
    return d[c].median()


def miss(k, c):
    return D[k].loc[D[k].split == "train", c].isna().mean()


ALL = F.AUDIO_FEATURES + F.TEXT_FEATURES
stats = pd.DataFrame([{"feature": c, **{f"auc_{k}": uni(k, c) for k in D},
                       "imp_head": IMP["head"].get(c, np.nan), "imp_arr": IMP["arr"].get(c, np.nan),
                       "imp_st": IMP["st"].get(c, np.nan), "imp_text": IMP["text"].get(c, np.nan)} for c in ALL])
stats.to_csv(ROOT / "runs/classical/feature_stats.csv", index=False)
S = stats.set_index("feature")

# ---------------- chart: univariate AUC per feature and source ----------------
GROUPS = [("Rhythm", ["speech_dur_s", "speech_ratio", "n_internal_pauses", "syll_rate", "syll_rate_end_ratio",
                      "last_seg_ms", "last_seg_rel"]),
          ("Pitch", ["f0_median_hz", "f0_range_st", "f0_final_st", "f0_final_slope", "f0_last_st"]),
          ("Voicing", ["voiced_frac_end", "unvoiced_tail_ms"]),
          ("Loudness", ["energy_final_rel", "energy_slope_end"])]
NAMES = {"speech_dur_s": "Speech duration", "speech_ratio": "Share of time speaking",
         "n_internal_pauses": "Small pauses inside the turn", "syll_rate": "Syllable rate",
         "syll_rate_end_ratio": "Speed-up at the end", "last_seg_ms": "Last syllable length",
         "last_seg_rel": "Last syllable length (relative)", "f0_median_hz": "Typical pitch",
         "f0_range_st": "Pitch range", "f0_final_st": "Final pitch (last 0.3 s)", "f0_final_slope": "Pitch slope at the end",
         "f0_last_st": "Very last pitch", "voiced_frac_end": "Voiced share at the end",
         "unvoiced_tail_ms": "Unvoiced tail", "energy_final_rel": "Loudness at the end",
         "energy_slope_end": "Fade-out speed", "trail_sil_ms": "Trailing silence (dropped)",
         "has_text": "Transcript exists (dropped)", "n_words": "Number of words", "last_is_filler": "Ends on a filler",
         "last_is_conj": "Ends on a conjunction", "last_is_function": "Ends on a function word",
         "last_is_qword": "Ends on a question word", "first_is_qstart": "Starts like a question",
         "ends_qmark": "Ends with \"?\""}
order = [f for _, fs in GROUPS for f in fs]
fig, ax = plt.subplots(figsize=(7.4, 6.2))
for i, f in enumerate(order):
    for j, (k, color, lab) in enumerate((("head", BLUE, "AMI headset"), ("arr", ORANGE, "AMI table mic"),
                                         ("st", AQUA, "Smart Turn"))):
        v = S.loc[f, f"auc_{k}"]
        if np.isnan(v):
            continue
        y = i + (j - 1) * 0.22
        ax.plot([0.5, v], [y, y], color=color, lw=1.4, alpha=0.6)
        ax.plot(v, y, "o", ms=5.5, color=color, mec="white", mew=1, label=lab if i == 0 else None)
ax.axvline(0.5, color="#999999", lw=1)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([NAMES[f] for f in order], fontsize=8.5, color=INK)
ax.invert_yaxis()
ax.set_xlim(0.25, 0.75)
ax.set_xlabel("AUC of the feature on its own", fontsize=8.5)
ax.text(0.27, len(order) - 0.1, "← higher value = still talking", fontsize=8, color=INK2)
ax.text(0.73, len(order) - 0.1, "higher value = finished →", fontsize=8, color=INK2, ha="right")
ax.grid(axis="x", color="#eeeeee")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.06), ncol=3, frameon=False, fontsize=8.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
y = 0
for g, fs in GROUPS:
    if y:
        ax.axhline(y - 0.5, color="#dddddd", lw=0.8)
    y += len(fs)
fig.tight_layout()
fig.savefig(REP / "features_auc.png", dpi=200)
plt.close(fig)

# ---------------- tables ----------------
WHAT = {
    "speech_dur_s": "Seconds from the first to the last speech sound in the 8 s clip",
    "speech_ratio": "Share of that stretch that is speech (not silence)",
    "n_internal_pauses": "Silences of 150 ms or more inside the speech",
    "syll_rate": "Syllables per second (counted as loudness peaks)",
    "syll_rate_end_ratio": "Syllable rate in the last second ÷ overall rate",
    "last_seg_ms": "Length of the last voiced stretch (≈ last syllable)",
    "last_seg_rel": "That length ÷ the speaker's typical stretch",
    "f0_median_hz": "The speaker's typical pitch (Hz)",
    "f0_range_st": "Spread of pitch in the turn (semitones)",
    "f0_final_st": "Pitch in the last 0.3 s, relative to the speaker's typical pitch",
    "f0_final_slope": "Whether pitch rises or falls at the end",
    "f0_last_st": "Pitch of the very last voiced moment",
    "voiced_frac_end": "Share of the last 0.3 s that is voiced",
    "unvoiced_tail_ms": "Breath / consonant after the last voiced sound",
    "energy_final_rel": "Loudness of the last 0.2 s vs the speaker's typical loudness (dB)",
    "energy_slope_end": "How fast loudness falls at the end",
    "n_words": "Words in the turn so far (capped at about 30)",
    "last_is_filler": "Last word is um / uh / hmm…",
    "last_is_conj": "Last word is and / but / so / because…",
    "last_is_function": "Last word is the / a / to / of / my…",
    "last_is_qword": "Last word is what / where / how…",
    "first_is_qstart": "First word is what / is / do / can…",
    "ends_qmark": "Transcript ends with a question mark",
}
INSIGHT = {
    "speech_dur_s": "Weak alone, yet the top feature for LightGBM on headsets: it works together with the share of speaking time.",
    "speech_ratio": "In meetings, finished turns come with more silence in the window (short reactions between others' talk). Far mic: weaker, it hears the others too.",
    "n_internal_pauses": "Some signal alone but adds nothing in the model: it repeats what the share of speaking time says.",
    "syll_rate": "Same direction everywhere: faster speech means finished. One of the most consistent cues.",
    "syll_rate_end_ratio": "Strong in Smart Turn (finished sentences speed up at the end); absent in meetings.",
    "last_seg_ms": "Same direction everywhere: a long last syllable means the person continues (a drawn-out \"uhm…\" or \"and…\").",
    "last_seg_rel": "Same idea relative to the speaker; clear in Smart Turn, weak in meetings.",
    "f0_median_hz": "Almost no signal: a high or low voice says nothing about finishing. Good: little risk of bias by voice type.",
    "f0_range_st": "Wider pitch range means finished in meetings, probably because short reactions are more expressive.",
    "f0_final_st": "Textbook cue (finished = lower final pitch) shows in Smart Turn, barely in meetings. Missing in 15% of clips (no voicing at the end).",
    "f0_final_slope": "Surprisingly useless here: the classic falling pitch barely separates the classes. Missing in 10%.",
    "f0_last_st": "Second most useful for Smart Turn (finished ends lower); no signal in meetings.",
    "voiced_frac_end": "Strong in Smart Turn: finished sentences end less voiced; unfinished ones stop mid-sound.",
    "unvoiced_tail_ms": "Finished sentences end with a short breath or consonant in Smart Turn; nothing in meetings.",
    "energy_final_rel": "The two datasets disagree: in Smart Turn finished ends quieter, in meetings finished ends louder, probably because people trail off quietly when they are about to continue.",
    "energy_slope_end": "Weak on its own everywhere; gives a little help to the Smart Turn model.",
    "n_words": "By far the strongest feature. Median 6 words for finished turns, 30 for continuing ones.",
    "last_is_filler": "No signal: fillers appear before both.",
    "last_is_conj": "9% of turns; when present, only 10% are finished (vs 20%).",
    "last_is_function": "8% of turns; when present, only 6% are finished: an unfinished phrase (\"…to the\").",
    "last_is_qword": "Too rare to matter (0.5% of turns).",
    "first_is_qstart": "Weak: questions in meetings don't end turns more often.",
    "ends_qmark": "Always empty here: AMI punctuation was removed because it would give the answer away. Useful with Whisper's own \"?\" (phase 2).",
}


def fmt(v, digits=2):
    return "–" if pd.isna(v) else f"{v:.{digits}f}"


def imp_txt(f):
    vals = [S.loc[f, c] for c in ("imp_head", "imp_arr", "imp_st")]
    best = np.nanmax(vals) if not all(np.isnan(vals)) else np.nan
    return fmt(best, 3)


def rows(fs):
    out = ""
    for f in fs:
        out += (f"<tr><td><b>{NAMES[f]}</b><br><span class='what'>{WHAT[f]}</span></td>"
                f"<td>{fmt(S.loc[f, 'auc_head'])}</td><td>{fmt(S.loc[f, 'auc_arr'])}</td><td>{fmt(S.loc[f, 'auc_st'])}</td>"
                f"<td>{imp_txt(f)}</td><td class='ins'>{INSIGHT[f]}</td></tr>")
    return out


HEAD = ("<tr><th style='width:27%'>Feature</th><th>AMI<br>headset</th><th>AMI<br>table mic</th><th>Smart<br>Turn</th>"
        "<th>Model<br>importance</th><th>What we learned</th></tr>")
voice_tables = "".join(f"<h3>{g}</h3><table class='keep'>{HEAD}{rows(fs)}</table>" for g, fs in GROUPS)
TEXT = ["n_words", "last_is_conj", "last_is_function", "last_is_filler", "last_is_qword", "first_is_qstart", "ends_qmark"]
text_rows = ""
for f in TEXT:
    text_rows += (f"<tr><td><b>{NAMES[f]}</b><br><span class='what'>{WHAT[f]}</span></td>"
                  f"<td>{fmt(S.loc[f, 'auc_head'])}</td><td>{fmt(S.loc[f, 'imp_text'], 3)}</td><td class='ins'>{INSIGHT[f]}</td></tr>")

strength = {k: (S.loc[[f for f in order], f"auc_{k}"] - 0.5).abs().mean() for k in ("head", "arr", "st")}
ts_head, ts_arr, ts_st = (S.loc["trail_sil_ms", f"auc_{k}"] for k in ("head", "arr", "st"))
ht = D["head"].loc[D["head"].split == "train", "has_text"].mean()

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 15mm; @bottom-right {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; }} }}
body {{ font-family: 'DejaVu Sans', sans-serif; font-size: 9.4pt; color: {INK}; line-height: 1.38; }}
h1 {{ font-size: 16pt; margin: 0 0 2pt 0; }} .sub {{ color: {INK2}; margin-bottom: 8pt; }}
h2 {{ font-size: 12.5pt; margin: 13pt 0 4pt 0; border-bottom: 1.5px solid #e5e5e5; padding-bottom: 2pt; }}
h3 {{ font-size: 10.3pt; margin: 8pt 0 2pt 0; color: {BLUE}; }}
p {{ margin: 2pt 0 5pt 0; }} ul {{ margin: 2pt 0 5pt 0; padding-left: 15pt; }} li {{ margin: 1.5pt 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 3pt 0 6pt 0; font-size: 8.3pt; }}
th {{ text-align: left; color: {INK2}; font-weight: 600; border-bottom: 1.2px solid #cfcfcf; padding: 3pt 4pt; vertical-align: bottom; }}
td {{ border-bottom: 1px solid #eeeeee; padding: 3pt 4pt; vertical-align: top; }}
.what {{ color: {INK2}; font-size: 7.8pt; }} .ins {{ font-size: 8pt; }}
.box {{ background: #f3f7fd; border-left: 3px solid {BLUE}; padding: 5pt 9pt; margin: 6pt 0; }}
.note {{ color: {INK2}; font-size: 8.2pt; }} img {{ width: 80%; display: block; margin: 2pt auto; }}
.keep {{ page-break-inside: avoid; }}
</style></head><body>
<h1>The features: kept, dropped, and what each one tells us</h1>
<div class="sub">End-of-turn prediction for Bob · steps 1–3 · classic models</div>

<p>Each example is one pause. From the 8 s of audio before the decision point we measure <b>17 voice
features</b>, and from the transcript <b>8 word features</b>. The models use <b>16 voice + 7 word features</b>; two
were dropped.</p>

<div class="box"><b>How to read the numbers</b>
<ul>
<li><b>AUC on its own</b>: how well this one feature separates finished from continuing pauses. 0.50 = no
information. <b>Above 0.50</b>: a higher value means <i>finished</i>. <b>Below 0.50</b>: a higher value means
<i>still talking</i>. The further from 0.50, the stronger (0.30 is as strong as 0.70).</li>
<li><b>Model importance</b>: how much the LightGBM model's AUC drops when this feature is scrambled (highest of
the three datasets). 0.00 = the model doesn't need it, often because another feature says the same.</li>
<li>Measured on the training meetings, after removing the leaky clips. Smart Turn clips have their trailing
silence cut to 200 ms.</li>
</ul></div>

<h2>Key insights</h2>
<ul>
<li><b>The words beat every sound cue.</b> The number of words alone (AUC {fmt(S.loc['n_words','auc_head'])}, i.e.
{1 - S.loc['n_words','auc_head']:.2f} reversed) is stronger than any voice feature: short turns end, long ones continue.</li>
<li><b>Two cues agree everywhere:</b> faster speech means finished, and a long last syllable means the person
continues (a drawn-out "uhm…" or "and…"). These are the most trustworthy for Bob.</li>
<li><b>The two datasets disagree on the "textbook" cues.</b> In Smart Turn, finished sentences end quieter,
lower and less voiced. In meetings these cues are weak, and loudness even flips direction. A model trained on
one kind of speech transfers badly to the other; this is why the pretrained Smart Turn did poorly on meetings.</li>
<li><b>The far microphone weakens almost everything:</b> the average distance from 0.50 falls from
{strength['head']:.3f} (headset) to {strength['arr']:.3f} (table mic).</li>
<li><b>Several features carry little or nothing</b> (typical pitch, pitch slope, fade-out speed, fillers,
question words). They were kept because they don't hurt: the models give them little or no weight.</li>
</ul>

<div class="keep"><img src="features_auc.png"></div>

<h2>Voice features (16 kept)</h2>
{voice_tables}

<h2>Word features (7 kept)</h2>
<p class="note">Only in AMI (Smart Turn has no transcripts), from human transcripts. Importance is from the
LightGBM model that uses voice + words on headset audio.</p>
<table class="keep"><tr><th style="width:30%">Feature</th><th>AUC on its own</th><th>Model importance</th><th>What we learned</th></tr>
{text_rows}</table>
<p>Once the number of words is in the model, the other word features add almost nothing (importance ≈ 0).</p>

<h2>Dropped features (2)</h2>
<table class="keep"><tr><th style="width:22%">Feature</th><th>What it measures</th><th>Why it was dropped</th></tr>
<tr><td><b>Trailing silence</b></td><td>Milliseconds of silence at the end of the clip.</td>
<td>It describes <b>where the clip was cut</b>, not how the person spoke. Bob always decides at 200 ms of
silence, so for Bob it would always be about 200 ms. In our data it varies only because the clips were cut by
different detectors, and it leaks the answer: alone it scores {ts_head:.2f} on headsets ({1 - ts_head:.2f}
reversed) and {ts_st:.2f} on Smart Turn. Keeping it would make the models look better than Bob could ever be.</td></tr>
<tr><td><b>Transcript exists</b></td><td>1 if the pause has any words.</td>
<td>Almost always 1 ({ht:.1%} of meeting pauses; 0 in all Smart Turn clips). A feature that never changes
gives the model nothing to learn from. (The official runs still passed it to the word models; it was simply
ignored.)</td></tr></table>

<h2>Kept but effectively empty</h2>
<ul>
<li><b>Ends with "?"</b>: always 0 in AMI, because AMI's punctuation was removed on purpose (it would reveal the
answer). It becomes useful with Bob's own speech recognition, which adds "?" itself: in phase 2 that raised the
text model from 0.59 to 0.64.</li>
<li><b>Why no feature selection:</b> with 16–23 features and thousands of examples there is little risk of
overfitting; logistic regression shrinks unhelpful weights and the tree models don't split on them. Dropping
the empty ones would not change the scores in a meaningful way.</li>
</ul>
<p class="note">Numbers: runs/classical/feature_stats.csv (AUC on its own) and runs/classical/*/importance_*.csv
(permutation importance on the validation meetings). Code: src/turntaking/features.py.</p>
</body></html>"""

(REP / "features_report.html").write_text(html)
import weasyprint  # noqa: E402

weasyprint.HTML(str(REP / "features_report.html"), base_url=str(REP)).write_pdf(REP / "features_report.pdf")
print("ok", {k: round(v, 3) for k, v in strength.items()}, round(ts_head, 3), round(ts_st, 3), round(ht, 4))
