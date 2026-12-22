"""Build reports/phase2_report.pdf (points 1-3 of the end-of-turn project) from the summary files.

    uv run --no-sync --with weasyprint python scripts/build_phase2_pdf.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FT = ROOT / "runs" / "smartturn_ft"

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2 = "#191919", "#666666"
SRC = {"ami_array": "Meetings, table mic", "ami_headset": "Meetings, headset",
       "ami_headset_bobsim": "Meetings, Bob-like audio"}

s = pd.read_csv(FT / "summary_ami.csv")
curve = pd.read_csv(FT / "summary_curve.csv")
st = pd.read_csv(FT / "summary_smartturn.csv")
quick = json.loads((ROOT / "runs" / "fusion" / "quick_ami_array.json").read_text())


def row(src, model):
    r = s[(s.source == src) & (s.model == model)]
    return r.iloc[0] if len(r) else None


BEST_AUDIO = {"ami_array": "rf", "ami_headset": "rf", "ami_headset_bobsim": "lr-ami_headset"}
TEXT = {"ami_array": "lr_text", "ami_headset": "lr_text", "ami_headset_bobsim": "lr_text-ami_headset"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: AUC with 95% CI per test audio, dot plot.
series = [("Pretrained Smart Turn", lambda src: "smartturn_v3", GRAY),
          ("Classic model, voice features", lambda src: BEST_AUDIO[src], AQUA),
          ("Text model, human transcripts", lambda src: TEXT[src], ORANGE),
          ("Retrained Smart Turn", lambda src: "smartturn_ft_main_s0", BLUE)]
fig, ax = plt.subplots(figsize=(6.6, 2.9))
srcs = list(SRC)
for gi, src in enumerate(srcs):
    for si, (label, fn, color) in enumerate(series):
        r = row(src, fn(src))
        y = gi * 5 + (3 - si)
        ax.plot([r.auc_lo, r.auc_hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(r.auc, y, "o", ms=7, color=color, mec="white", mew=1.5, zorder=3)
        ax.text(r.auc_hi + 0.008, y, f"{r.auc:.2f}", va="center", fontsize=8, color=INK)
ax.set_yticks([gi * 5 + 1.5 for gi in range(3)])
ax.set_yticklabels([SRC[x] for x in srcs], color=INK)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.55, 0.92)
ax.set_xlabel("AUC on test meetings (0.5 = guessing, 1 = perfect), 95% CI")
ax.grid(axis="x", color="#eeeeee")
ax.invert_yaxis()
handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=7, label=l) for l, _, c in series]
ax.legend(handles=handles[::-1], loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False,
          fontsize=8)
fig.tight_layout()
fig.savefig(REP / "phase2_fig_auc.png", dpi=200)
plt.close(fig)

# Figure 2: data-size curve.
fig, ax = plt.subplots(figsize=(6.6, 2.6))
n = [0] + curve[curve.seed == 0].n_ami_pauses.tolist()
for src, color in zip(srcs, (BLUE, ORANGE, AQUA)):
    ys = [row(src, "smartturn_v3").auc] + curve[curve.seed == 0][f"auc_{src}"].tolist()
    ax.plot(n, ys, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    ax.text(n[-1] + 90, ys[-1], SRC[src], va="center", fontsize=8, color=INK)
ax.set_xlim(-100, 5300)
ax.set_xticks(n)
ax.set_xticklabels(["0\n(pretrained)", "500", "1000", "2000", "3810\n(all)"])
ax.set_xlabel("Meeting pauses used for retraining")
ax.set_ylabel("AUC")
ax.grid(axis="y", color="#eeeeee")
fig.tight_layout()
fig.savefig(REP / "phase2_fig_curve.png", dpi=200)
plt.close(fig)


def saving(src, model):
    r = row(src, model)
    return r.si_timer_same_int - r.si_latency_mean, r.si_latency_mean, r.si_interruption_rate


ops = []
SHORT = {"ami_array": "Table mic", "ami_headset": "Headset", "ami_headset_bobsim": "Bob-like audio"}
for src in srcs:
    for label, model in (("Retrained Smart Turn", "smartturn_ft_main_s0"),
                         ("Retrained Smart Turn, 2nd run", "smartturn_ft_main_s1"),
                         ("Text model, human transcripts*", TEXT[src])):
        sv, lat, inter = saving(src, model)
        ops.append(f"<tr><td>{SHORT[src]}</td><td>{label}</td><td>{lat:.0f} ms</td><td>{inter:.0%}</td>"
                   f"<td>{lat + sv:.0f} ms</td><td><b>{sv:+.0f} ms</b></td></tr>")
ops_html = "\n".join(ops).replace("+", "&minus;" if False else "")

stm = st.set_index(["source", "model"]).auc

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 16mm 16mm 16mm;
  @bottom-right {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; }} }}
body {{ font-family: 'DejaVu Sans', sans-serif; font-size: 9.6pt; color: {INK}; line-height: 1.38; }}
h1 {{ font-size: 17pt; margin: 0 0 2pt 0; }}
.sub {{ color: {INK2}; margin-bottom: 10pt; }}
h2 {{ font-size: 12.5pt; margin: 14pt 0 4pt 0; border-bottom: 1.5px solid #e5e5e5; padding-bottom: 2pt; }}
h3 {{ font-size: 10.5pt; margin: 9pt 0 3pt 0; }}
p {{ margin: 3pt 0 5pt 0; }}
ul {{ margin: 2pt 0 5pt 0; padding-left: 15pt; }} li {{ margin: 1.5pt 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 4pt 0 6pt 0; font-size: 8.8pt; }}
th {{ text-align: left; color: {INK2}; font-weight: 600; border-bottom: 1.2px solid #cfcfcf; padding: 3pt 5pt; }}
td {{ border-bottom: 1px solid #eeeeee; padding: 3pt 5pt; }}
.box {{ background: #f3f7fd; border-left: 3px solid {BLUE}; padding: 6pt 9pt; margin: 6pt 0 8pt 0; }}
.note {{ color: {INK2}; font-size: 8.3pt; }}
img {{ width: 100%; }}
.keep {{ page-break-inside: avoid; }}
</style></head><body>

<h1>End-of-turn prediction for Bob: phase 2</h1>
<div class="sub">Retraining Smart Turn · adding Bob's own speech recognition · getting ready to collect Bob's data
&nbsp;·&nbsp; 15 December 2026</div>

<div class="box"><b>In short</b>
<ul>
<li><b>Retraining works.</b> Smart Turn retrained on meeting audio goes from AUC 0.61 to <b>0.81</b> on Bob-like
audio. When it interrupts about as often as Bob's 700 ms timer, it answers about <b>0.09&ndash;0.17 s faster</b>
on Bob-like and headset audio, and 0.03&ndash;0.05 s faster on the table mic. 500 example pauses already reach 0.76.
It decides in 37 ms on the CPU.</li>
<li><b>Bob's own transcripts don't help in practice.</b> Words were the best signal with human transcripts
(AUC 0.81), but Bob's speech recognition drops this to 0.59&ndash;0.64. The text also only arrives about
1.05 s after the pause, later than the 700 ms timer.</li>
<li><b>Bob's automatic labels can be trusted one-on-one</b> (96% agreement, &kappa; 0.80) but not with several
people (&kappa; 0.20). A useful Bob test set needs about 2&ndash;2.5 h from 8 or more people. No one was recorded yet.</li>
</ul></div>

<h2>The task and the baseline</h2>
<p>When someone talking to Bob pauses, has that person finished their turn (Bob should answer), or are they
only pausing (Bob should keep listening)? Bob decides with a fixed timer today: he answers after 700 ms of
silence. On the AMI meeting recordings, that timer cuts off <b>28%</b> of mid-turn pauses; through Bob's own
voice detector, about <b>39%</b>. A model is useful if it answers sooner than a timer that interrupts
equally often.</p>
<p class="note">Data: 12 AMI meetings (CC BY 4.0), split by meeting; the test set is 3 meetings and 12 speakers,
so differences under about 0.04 AUC are within noise. "Bob-like" audio is the headset audio passed through a
simulation of Bob's channel (room echo, office noise, his microphone, his Opus compression).
AUC: 0.5 = guessing, 1 = perfect.</p>

<h2>1. Retraining Smart Turn on conversation and Bob-like audio</h2>
<p>Smart Turn v3 is an open end-of-turn model (Pipecat; 8 M parameters). Used as is, it scores 0.98 on its
own test set but only 0.61&ndash;0.65 on meetings. We retrained the whole model on 3,810 meeting pauses
(table mic, headset and Bob-like versions of each) mixed with 8,000 of its original clips to limit forgetting.</p>
<div class="keep"><img src="phase2_fig_auc.png"></div>
<p>The retrained model is the best model that uses sound only. It matches the text model built on human
transcripts, which Bob doesn't have. A second training run with a different seed gives the same picture
(0.76&ndash;0.81).</p>

<h3>Does Bob answer faster?</h3>
<p>Each model's threshold was chosen on validation meetings to interrupt as often as the 700 ms timer. The table
compares its average answer time with a timer that interrupts as often as the model actually did on the test
meetings.</p>
<table class="keep"><tr><th>Test audio</th><th>Model</th><th>Answer time</th><th>Interrupts</th>
<th>Timer, same interruptions</th><th>Time saved</th></tr>
{ops_html}</table>
<p class="note">* Human transcripts are not available to Bob; shown as the upper bound for words. Interrupts are
the share of mid-turn pauses Bob would talk into (the 700 ms timer: 28%). Point estimates; the per-speaker
confidence intervals are about &plusmn;100 ms.</p>

<h3>How much data is needed</h3>
<div class="keep"><img src="phase2_fig_curve.png"></div>
<p>Most of the gain comes from the first 500 pauses (about 25 minutes of conversation). That is good news for
Bob: a small amount of his own data should be enough to adapt the model.</p>

<h3>Cost of retraining</h3>
<table class="keep"><tr><th></th><th>Pretrained</th><th>Retrained</th></tr>
<tr><td>AUC on Smart Turn's own test set (clean / Bob-like)</td>
<td>{stm[('smartturn','smartturn_v3')]:.2f} / {stm[('smartturn_bobsim','smartturn_v3')]:.2f}</td>
<td>{stm[('smartturn','smartturn_ft_main_s0')]:.2f} / {stm[('smartturn_bobsim','smartturn_ft_main_s0')]:.2f}</td></tr>
<tr><td>Decision time on Bob's laptop CPU (6 threads, int8)</td><td>20 ms</td><td>37 ms</td></tr>
</table>
<p>It forgets a little of its original data (0.98 &rarr; 0.96) and stays fast enough for Bob, whose
decision budget is about 50 ms.</p>

<h2>2. Sound plus words, with Bob's real speech recognition</h2>
<p>We transcribed the table-mic test clips with exactly Bob's speech recognition (Whisper small, int8, CPU,
English), then trained the text model on Bob's transcripts of the validation meetings.</p>
<table class="keep"><tr><th>Text model</th><th>AUC (table mic, test)</th></tr>
<tr><td>Human transcripts (upper bound)</td><td>{quick['manual_text_test_auc']:.2f}</td></tr>
<tr><td>Trained on human transcripts, used on Bob's transcripts</td><td>{quick['manual_text-asrtest_test_auc']:.2f}</td></tr>
<tr><td>Bob's transcripts</td><td>{quick['asr_text_test_auc']:.2f}</td></tr>
<tr><td>Bob's transcripts with Whisper's punctuation</td><td>{quick['asrp_text_test_auc']:.2f}</td></tr>
<tr><td>Retrained Smart Turn alone (sound)</td><td>{row('ami_array','smartturn_ft_main_s0').auc:.2f}</td></tr>
<tr><td>Retrained Smart Turn + Bob's transcripts combined</td><td>{quick['late_ft_asrp_text_test_auc']:.2f}</td></tr>
</table>
<p><b>Why words stop helping:</b> on far-field meeting audio, Bob's speech recognition gets about 42% of the
words wrong (about 63% when compared with the full turn). The question mark Whisper adds is the most useful part
of what remains.</p>
<p><b>Timing makes it worse.</b> Bob starts speech recognition after 300 ms of silence, and it takes about
0.76 s, so text exists only about <b>1.05 s</b> after the pause, after the 700 ms timer would have fired.
Simulating that delay on the test meetings:</p>
<table class="keep"><tr><th>How Bob decides</th><th>Answer time</th><th>Time saved vs timer</th></tr>
<tr><td>Sound only (retrained Smart Turn) at 200 ms</td><td>648 ms</td><td>30 ms (CI &minus;82 to 147)</td></tr>
<tr><td>Sound + words, waiting for speech recognition</td><td>1,042 ms</td><td>0 ms</td></tr>
<tr><td><b>Sound at 200 ms, then words instead of the 1.5 s fallback</b></td><td>533 ms</td><td><b>122 ms (CI 12 to 220)</b></td></tr>
<tr><td>What-if: speech recognition on the graphics card (~150 ms)</td><td>545 ms</td><td>137 ms (CI 79 to 190)</td></tr>
</table>
<p>So words are useful only as a <b>second step</b>: when the sound model isn't sure, Bob keeps listening and
the transcript decides instead of the long fallback timer. Faster speech recognition would make text useful
directly.</p>
<p class="note">Shortcut taken: the text models were trained on the 1,258 validation pauses (not on a separate
training set), and only the table-mic audio was transcribed. Smaller training data lowers the transcript
models a little; the full run would not change the conclusion.</p>

<h2>3. Getting ready to collect Bob's own data</h2>
<p>Bob's brain now has an opt-in recorder (off by default) that saves each pause and labels it automatically:
did the person continue within 3 s, or did the turn end? No one has been recorded yet. To check the labels without
recording anyone, we played the test meetings through Bob's real hearing code and compared his labels with the
known answers.</p>
<table class="keep"><tr><th></th><th>One person talking to Bob (simulated)</th><th>Several people (table mic)</th></tr>
<tr><td>Labels agree with the truth</td><td><b>96%</b> (&kappa; 0.80)</td><td>87% (&kappa; 0.20)</td></tr>
<tr><td>Pauses found (onset within 100 ms)</td><td>42%</td><td>56%</td></tr>
<tr><td>Effect of label errors on model scores</td><td colspan="2">about 0.01 AUC</td></tr>
</table>
<ul>
<li><b>One person at a time only.</b> Bob can't tell voices apart, so when someone else takes over he records
it as the first person continuing.</li>
<li><b>How much data:</b> a pilot of 2&ndash;3 people &times; 15 min checks the setup; a reliable test set needs
about 1,000 pauses (8+ people, about 2&ndash;2.5 h); adding a validation set for tuning needs about 4 h.</li>
<li>The protocol, a short consent text and a 15-minute pilot script are in
<i>ml/turn-taking/reports/bob_collection.md</i>.</li>
</ul>

<h2>Next steps</h2>
<ul>
<li>Run the 15-minute pilot once people agree, then collect about 2 hours of one-on-one talk as Bob's test set.</li>
<li>Put the retrained Smart Turn into Bob behind a switch, with words as the second step instead of the
1.5 s fallback.</li>
<li>Retrain on Bob's own data (500 pauses should already help) and check the gain on his test set.</li>
<li>Download the other 14 AMI meetings for tighter confidence intervals.</li>
</ul>
<p class="note">Limitations: meetings are not conversations with a robot; Bob's channel is simulated; the AMI
test set is small (3 meetings); in meetings 81% of turn ends are someone else jumping in, which Bob rarely
faces. Code, data pipeline and detailed reports: <i>stackchan-agent/ml/turn-taking</i>.</p>
</body></html>"""

out_html = REP / "phase2_report.html"
out_html.write_text(html)
import weasyprint  # noqa: E402

weasyprint.HTML(str(out_html), base_url=str(REP)).write_pdf(REP / "phase2_report.pdf")
print("wrote", REP / "phase2_report.pdf")
