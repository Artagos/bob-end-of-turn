"""Slide deck (PDF) + speaker notes (PDF) presenting steps 1-3 of the end-of-turn project:
explore the data, the fixed-timer baseline, voice features + classic models.

    uv run --no-sync --with weasyprint python scripts/build_steps123_deck.py
Writes reports/steps123_deck.pdf, reports/steps123_notes.pdf and the deck_*.png charts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------- data ----------
man = pd.read_parquet(ROOT / "data" / "manifests" / "ami_headset.parquet")
holds = man[man.label == 0].pause_ms.dropna()
n_pauses, shift_rate = len(man), man.label.mean()
q = holds.quantile([0.5, 0.75, 0.9]).round(-1)
over700 = (holds > 700).mean()
s = pd.read_csv(ROOT / "runs" / "smartturn_ft" / "summary_ami.csv")

TIMERS = [(300, 71.3, 124.8), (500, 40.5, 70.9), (700, 25.8, 45.2), (1000, 14.2, 24.9), (1500, 6.7, 11.7)]

# ---------- chart 1: hold pause lengths ----------
fig, ax = plt.subplots(figsize=(8.6, 3.9))
bins = np.arange(200, 3100, 100)
ax.hist(holds.clip(upper=3000), bins=bins, color=BLUE, edgecolor="white", linewidth=1.5)
ax.axvline(700, color=INK, lw=1.5, ls="--")
ymax = ax.get_ylim()[1]
ax.text(730, ymax * 0.92, f"Bob's timer: 700 ms\n{over700:.0%} of these pauses are longer\n→ Bob would talk into them",
        fontsize=11.5, color=INK, va="top")
ax.set_xlabel("Length of the silence before the same person continues (ms)")
ax.set_ylabel("Mid-turn pauses")
ax.set_xlim(200, 3000)
ax.grid(axis="y", color="#eeeeee")
fig.tight_layout()
fig.savefig(REP / "deck_hold_pauses.png", dpi=200)
plt.close(fig)

# ---------- chart 2: timer trade-off ----------
fig, ax = plt.subplots(figsize=(8.6, 3.9))
xs = [t[0] for t in TIMERS]
ys = [t[1] for t in TIMERS]
ax.plot(xs, ys, color=BLUE, lw=2, marker="o", ms=9, mec="white", mew=1.5, zorder=3)
for x, y, per10 in TIMERS:
    bold = x == 700
    ax.annotate(f"{y:.0f}%" + ("  ← Bob today" if bold else ""), (x, y), xytext=(10, 6), textcoords="offset points",
                fontsize=12 if bold else 11, color=INK, fontweight="bold" if bold else "normal")
ax.plot(700, 25.8, "o", ms=13, mfc="none", mec=INK, mew=1.5, zorder=4)
ax.set_xlabel("Silence Bob waits before answering (ms)  =  delay when the person really finished")
ax.set_ylabel("Mid-turn pauses interrupted (%)")
ax.set_xticks(xs)
ax.set_ylim(0, 80)
ax.set_xlim(200, 1650)
ax.grid(axis="y", color="#eeeeee")
fig.tight_layout()
fig.savefig(REP / "deck_timer_tradeoff.png", dpi=200)
plt.close(fig)

# ---------- chart 3: AUC of classic models, close vs far mic ----------
def r(src, model):
    x = s[(s.source == src) & (s.model == model)].iloc[0]
    return x.auc, x.auc_lo, x.auc_hi


models = [("Logistic regression", "lr", "lr-ami_headset"),
          ("Random Forest", "rf", "rf-ami_headset"),
          ("LightGBM", "lgbm", "lgbm-ami_headset"),
          ("Logistic regression\n+ the words (human transcript)", "lr_text", "lr_text-ami_headset")]
series = [("Headset (close mic)", "ami_headset", 1, BLUE),
          ("Table mic (far, like Bob)", "ami_array", 1, ORANGE),
          ("Bob-like simulated audio", "ami_headset_bobsim", 2, AQUA)]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
for mi, m in enumerate(models):
    for si, (lab, src, col_idx, color) in enumerate(series):
        auc, lo, hi = r(src, m[col_idx])
        y = mi * 4 + si
        ax.plot([lo, hi], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.plot(auc, y, "o", ms=8, color=color, mec="white", mew=1.5, zorder=3)
        ax.text(hi + 0.006, y, f"{auc:.2f}", va="center", fontsize=10, color=INK)
ax.set_yticks([mi * 4 + 1 for mi in range(len(models))])
ax.set_yticklabels([m[0] for m in models], color=INK, fontsize=11)
ax.tick_params(axis="y", length=0)
ax.axvline(0.5, color="#dddddd", lw=1)
ax.set_xlim(0.55, 0.88)
ax.set_xlabel("AUC on 3 unseen test meetings (0.5 = guessing, 1 = perfect), 95% CI")
ax.invert_yaxis()
ax.grid(axis="x", color="#eeeeee")
handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=8, label=l) for l, _, _, c in series]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(REP / "deck_classic_auc.png", dpi=200)
plt.close(fig)


def op(src, model):
    x = s[(s.source == src) & (s.model == model)].iloc[0]
    return x.si_latency_mean, x.si_interruption_rate, x.si_timer_same_int


ops_rows = ""
for lab, model in (("LightGBM (voice)", "lgbm"), ("Random Forest (voice)", "rf"),
                   ("Logistic regression (voice)", "lr"), ("Logistic regression + words", "lr_text")):
    lat, inter, tim = op("ami_headset", model)
    d = tim - lat
    verdict = "faster" if d > 20 else ("slower" if d < -20 else "same")
    ops_rows += (f"<tr><td>{lab}</td><td>{lat:.0f} ms</td><td>{inter:.0%}</td><td>{tim:.0f} ms</td>"
                 f"<td class='{verdict}'>{d:+.0f} ms ({verdict})</td></tr>")

# ---------- slides ----------
CSS = f"""
@page {{ size: 297mm 167mm; margin: 0; }}
body {{ margin: 0; font-family: 'DejaVu Sans', sans-serif; color: {INK}; }}
.slide {{ width: 297mm; height: 167mm; box-sizing: border-box; padding: 13mm 17mm 10mm 17mm;
  page-break-after: always; position: relative; }}
.slide:last-child {{ page-break-after: auto; }}
.kicker {{ color: {BLUE}; font-size: 10pt; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  margin-bottom: 3mm; }}
h1 {{ font-size: 24pt; margin: 0 0 5mm 0; line-height: 1.15; }}
h2 {{ font-size: 20pt; margin: 0 0 5mm 0; line-height: 1.2; }}
p, li {{ font-size: 13pt; line-height: 1.42; }}
ul {{ margin: 0; padding-left: 7mm; }} li {{ margin: 1.6mm 0; }}
.cols {{ display: flex; gap: 9mm; }} .col {{ flex: 1; }}
.big {{ font-size: 34pt; font-weight: 700; color: {BLUE}; line-height: 1; }}
.cap {{ color: {INK2}; font-size: 10.5pt; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12pt; }}
th {{ text-align: left; color: {INK2}; font-weight: 600; border-bottom: 1.5px solid #cfcfcf; padding: 2.2mm 3mm; }}
td {{ border-bottom: 1px solid #eeeeee; padding: 2.2mm 3mm; }}
.faster {{ color: #0b7a2a; font-weight: 700; }} .slower {{ color: #b3261e; font-weight: 700; }}
.same {{ color: {INK2}; font-weight: 700; }}
.box {{ background: #f3f7fd; border-left: 4px solid {BLUE}; padding: 4mm 6mm; }}
.foot {{ position: absolute; bottom: 6mm; left: 17mm; right: 17mm; color: #999; font-size: 8.5pt;
  display: flex; justify-content: space-between; }}
img.chart {{ width: 100%; }}
.title {{ display: flex; flex-direction: column; justify-content: center; height: 100%; }}
.ex {{ font-size: 14pt; margin: 2mm 0; }} .tag {{ font-weight: 700; }}
"""


def slide(n, body, kicker=""):
    k = f'<div class="kicker">{kicker}</div>' if kicker else ""
    return (f'<section class="slide">{k}{body}<div class="foot"><span>End-of-turn prediction for Bob · steps 1–3'
            f'</span><span>{n}</span></div></section>')


slides = []
slides.append(f"""<section class="slide"><div class="title">
<div class="kicker">ML project · StackChan robot "Bob"</div>
<h1 style="font-size:30pt">When is the speaker done?<br>End-of-turn prediction for a talking robot</h1>
<p style="color:{INK2}; font-size:15pt">Steps 1–3: exploring the data · the timer baseline · voice features and
classic models</p></div></section>""")

slides.append(slide(2, f"""<h2>The problem: someone pauses. Should Bob answer?</h2>
<div class="cols"><div class="col">
<p class="ex">"I'd like to book a table for… <b>[pause]</b> …four people"</p>
<p class="ex"><span class="tag" style="color:{ORANGE}">Hold</span>: still talking. Bob must wait.</p>
<p class="ex" style="margin-top:6mm">"What's the weather tomorrow? <b>[pause]</b>"</p>
<p class="ex"><span class="tag" style="color:{BLUE}">Shift</span>: finished. Bob should answer now.</p>
</div><div class="col"><div class="box">
<p><b>Bob today</b> uses a fixed timer: he answers after <b>700 ms</b> of silence.</p>
<p>Too short → he interrupts people. Too long → he feels slow.</p>
<p><b>Goal:</b> a model that decides from the first <b>200 ms</b> of silence, using only the audio before it.</p>
</div></div></div>""", "The task"))

slides.append(slide(3, f"""<h2>Two public datasets</h2>
<table><tr><th></th><th>Smart Turn v3.2 (Pipecat)</th><th>AMI Meeting Corpus</th></tr>
<tr><td>What</td><td>People talking to voice assistants</td><td>Real 4-person meetings</td></tr>
<tr><td>Size used</td><td>70,915 clips (English + Spanish train, full test)</td><td>12 meetings · 44 speakers · {n_pauses:,} pauses</td></tr>
<tr><td>Labels</td><td>Given: "complete" / "incomplete"</td><td>Derived from who speaks next (word timings + headsets)</td></tr>
<tr><td>Finished turns</td><td>50%</td><td>{shift_rate:.0%}</td></tr>
<tr><td>Microphone</td><td>Close (81% synthetic voices)</td><td><b>Both</b>: headset and a table mic, like Bob's</td></tr>
<tr><td>Licence</td><td>CC BY 4.0</td><td>CC BY 4.0</td></tr></table>
<p class="cap" style="margin-top:4mm">Splits are by meeting: the 12 test speakers never appear in training. Each
example is one pause, cut at 200 ms of silence, at most 8 s long.</p>""", "Step 1 · Explore the data"))

slides.append(slide(4, f"""<h2>Mid-turn pauses are often longer than Bob's timer</h2>
<div class="cols"><div class="col" style="flex:2.2"><img class="chart" src="deck_hold_pauses.png"></div>
<div class="col"><p>Pauses where the speaker <b>continued</b> ({len(holds):,}):</p>
<p><span class="big">{q[0.5]:.0f}</span> ms median</p>
<p>1 in 4 is longer than <b>{q[0.75]:.0f} ms</b><br>1 in 10 is longer than <b>{q[0.9]:.0f} ms</b></p>
<p class="cap">When the turn really ended, the next person started a median 400 ms after the pause.</p>
</div></div>""", "Step 1 · Explore the data"))

slides.append(slide(5, f"""<h2>What else the data shows</h2>
<ul>
<li><b>Imbalanced classes:</b> in meetings only {shift_rate:.0%} of pauses end a turn (Smart Turn: 50%).
So we use AUC and balanced accuracy, not plain accuracy.</li>
<li><b>The far microphone hides pauses:</b> when someone stops, the level drops a median <b>27 dB</b> on the
headset but only <b>6.5 dB</b> on the table mic.</li>
<li><b>Short turns end:</b> turns of ≤ 4 words end the conversation turn 51% of the time; 30-word turns only 6–8%.</li>
<li><b>Fillers and conjunctions:</b> ending on "and / but / so" means the person continues (12% vs 19% shifts).
Lengthened "uhm…" also means hold.</li>
<li><b>A trap we removed:</b> in 6% of clips the next speaker already starts within the 200 ms. Their voice
would give the answer away, and Bob never has that clue.</li>
</ul>""", "Step 1 · Explore the data"))

slides.append(slide(6, f"""<h2>Baseline: no fixed timer is good</h2>
<div class="cols"><div class="col" style="flex:2.2"><img class="chart" src="deck_timer_tradeoff.png"></div>
<div class="col"><p>Bob's 700 ms timer interrupts <b>26%</b> of mid-turn pauses: about <b>45 times per 10 minutes</b>
of talk.</p>
<p>Halving the wait to 300 ms would interrupt <b>71%</b>.</p>
<p>Waiting 1.5 s cuts it to 7%, but every answer comes 1.5 s late.</p>
</div></div>""", "Step 2 · Timer baseline"))

slides.append(slide(7, f"""<h2>Features: what can be measured in the audio?</h2>
<div class="cols"><div class="col">
<p><b>16 voice features</b> from the 8 s before the decision point:</p>
<ul>
<li><b>Pitch</b>: final pitch, pitch range, pitch slope at the end</li>
<li><b>Energy</b>: how loud the end is, how fast it fades</li>
<li><b>Voicing</b>: share of voiced sound at the end</li>
<li><b>Rhythm</b>: speech duration, speech ratio, syllable rate, speed-up at the end, length of the last syllable</li>
</ul></div><div class="col">
<p><b>7 word features</b> (when a transcript exists):</p>
<ul><li>number of words</li><li>last word is a filler / conjunction / question word</li>
<li>starts like a question</li></ul>
<p style="margin-top:5mm"><b>Models</b>: logistic regression, Random Forest, LightGBM. Settings chosen on
validation meetings, never on test.</p>
</div></div>""", "Step 3 · Classic models"))

slides.append(slide(8, f"""<h2>Voice features work, but the far mic hurts them</h2>
<div class="cols"><div class="col" style="flex:2.3"><img class="chart" src="deck_classic_auc.png"></div>
<div class="col"><p>Close mic: voice-only models reach <b>0.73–0.75</b>.</p>
<p>Table mic: they drop to about <b>0.63</b>.</p>
<p>The <b>words</b> stay strong even far away: <b>0.79–0.80</b>.</p>
<p class="cap">On Smart Turn's own clips the same features reach 0.82.</p>
</div></div>""", "Step 3 · Classic models"))

slides.append(slide(9, f"""<h2>Do they beat the timer?</h2>
<p>Each model set to interrupt about as often as Bob's timer. Compared with a timer that interrupts exactly as
often (headset audio, test meetings):</p>
<table><tr><th>Model</th><th>Average wait</th><th>Interrupts</th><th>Timer, same interruptions</th><th>Difference</th></tr>
{ops_rows}</table>
<div class="box" style="margin-top:5mm"><p style="margin:0">Voice features alone only <b>match a well-tuned timer</b>.
The words make Bob about <b>70 ms faster</b>, but Bob only has human-quality transcripts in this experiment.</p></div>
""", "Step 3 · Classic models"))

slides.append(slide(10, f"""<h2>What the models learned</h2>
<div class="cols"><div class="col"><p><b>Meetings (AMI)</b>: the shape of the turn matters most</p>
<ul><li>How much was said: speech duration and speech ratio</li>
<li>Syllable rate and pitch range</li><li>A quiet ending</li>
<li>With words: <b>number of words</b> dominates (short reactions end a turn)</li></ul></div>
<div class="col"><p><b>Assistant speech (Smart Turn)</b>: the classic end-of-sentence cues</p>
<ul><li>A finished sentence ends <b>quieter</b>, <b>less voiced</b> and <b>lower in pitch</b></li>
<li>It speeds up at the end</li><li>Unfinished ones stop abruptly, at full voice</li></ul></div></div>
<p class="cap" style="margin-top:4mm">Measured with LightGBM gain and permutation importance on validation meetings.</p>""",
                     "Step 3 · Classic models"))

slides.append(slide(11, f"""<h2>Takeaways from steps 1–3</h2>
<ul>
<li>Bob's 700 ms timer interrupts <b>about 1 in 4</b> mid-turn pauses, and no timer fixes both speed and interruptions.</li>
<li>Simple voice features carry real signal (AUC 0.73–0.75 close up), but <b>a far microphone like Bob's</b>
cuts it to about 0.63.</li>
<li>Voice-only classic models <b>don't beat a tuned timer</b> yet; the words do.</li>
<li>Test set: 3 meetings, 12 speakers, so differences under about 0.04 AUC are noise.</li>
</ul>
<div class="box" style="margin-top:6mm"><p style="margin:0"><b>Next (steps 4–6):</b> a pretrained end-of-turn
model (Smart Turn), retrained on conversation and Bob-like audio.</p></div>""", "Summary"))

html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(slides)}</body></html>"
(REP / "steps123_deck.html").write_text(html)

notes = [
    ("1 · Title", "This project is about one decision a talking robot makes all the time: when someone stops "
     "speaking, are they done? I'll cover the first three steps: what the data looks like, how good a simple "
     "timer is, and what classic machine-learning models can do."),
    ("2 · The problem", "Every pause is either a hold, where the person continues, or a shift, where the turn "
     "is over. Bob today waits 700 ms of silence and then answers. The task is a binary classification: from "
     "the audio up to 200 ms into the silence, predict shift or hold."),
    ("3 · Datasets", "Smart Turn gives lots of labelled assistant-style clips, but mostly synthetic and close to "
     "the mic. AMI gives real conversation with both a headset and a table microphone, so we can measure the "
     "effect of distance. AMI labels are built from who speaks next; we split by meeting so test speakers are "
     "new."),
    ("4 · Pause lengths", f"This histogram is only pauses where the person continued. The median is about "
     f"{q[0.5]:.0f} ms, but the tail is long: about a quarter are longer than 700 ms. Every one of those is a "
     "moment where Bob's timer would talk over someone."),
    ("5 · Other findings", "Three things shaped the modelling: classes are imbalanced, so we use AUC; the far "
     "microphone barely shows the silence; and short turns tend to end. We also removed a leak where the next "
     "speaker is already audible inside the clip."),
    ("6 · Timer baseline", "Each point is one timer. Shorter waits answer faster but interrupt far more. At "
     "700 ms Bob interrupts 26% of mid-turn pauses, about 45 times in 10 minutes of conversation. This curve "
     "is what any model has to beat."),
    ("7 · Features", "We computed interpretable features: pitch, energy, voicing and rhythm near the end of the "
     "speech, plus a few word features when a transcript exists. Three classic models; all settings chosen "
     "on validation meetings."),
    ("8 · Results", "AUC measures how well a model ranks finished above unfinished pauses. Close up, voice "
     "features reach about 0.75. On the table mic they fall to about 0.63, which is the main problem for Bob. "
     "Words stay strong even far away, but these are human transcripts."),
    ("9 · Versus the timer", "AUC isn't the whole story. We set each model to interrupt as often as Bob's timer "
     "and compare its average wait with a timer that interrupts equally often. Voice-only models only match "
     "the timer; the text model is about 70 ms faster."),
    ("10 · What was learned", "In meetings the strongest clues are about the turn's shape: how much was said and "
     "how fast. In assistant speech the textbook cues appear: finished sentences end quieter and lower. With "
     "words, the number of words dominates."),
    ("11 · Takeaways", "The timer interrupts about one pause in four. Voice features help, but the far "
     "microphone hurts, and classic voice models don't beat a tuned timer. That motivates the next steps: a "
     "pretrained neural end-of-turn model, retrained on conversation and Bob-like audio."),
]
notes_html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>@page{{size:A4;margin:18mm}}"
              f"body{{font-family:'DejaVu Sans',sans-serif;font-size:10.5pt;color:{INK};line-height:1.45}}"
              f"h1{{font-size:16pt}}h3{{font-size:11pt;margin:9pt 0 2pt 0;color:{BLUE}}}p{{margin:0 0 4pt 0}}"
              f"</style></head><body><h1>Speaker notes · steps 1–3</h1>"
              + "".join(f"<h3>Slide {t}</h3><p>{n}</p>" for t, n in notes) + "</body></html>")
(REP / "steps123_notes.html").write_text(notes_html)

import weasyprint  # noqa: E402

weasyprint.HTML(str(REP / "steps123_deck.html"), base_url=str(REP)).write_pdf(REP / "steps123_deck.pdf")
weasyprint.HTML(string=notes_html).write_pdf(REP / "steps123_notes.pdf")
print("ok", len(holds), q.to_dict(), round(over700, 3), round(shift_rate, 3))
