"""Concise written report (PDF) of what was done in steps 1-3 and what came out.

    uv run --no-sync --with weasyprint python scripts/build_steps123_deck.py   # makes the deck_*.png charts
    uv run --no-sync --with weasyprint python scripts/build_steps123_report.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
s = pd.read_csv(ROOT / "runs" / "smartturn_ft" / "summary_ami.csv")


def auc(src, model):
    r = s[(s.source == src) & (s.model == model)].iloc[0]
    return f"{r.auc:.2f} <span class='ci'>({r.auc_lo:.2f}&ndash;{r.auc_hi:.2f})</span>"


def op(model, src="ami_headset"):
    r = s[(s.source == src) & (s.model == model)].iloc[0]
    d = r.si_timer_same_int - r.si_latency_mean
    return (f"<td>{r.si_latency_mean:.0f} ms</td><td>{r.si_interruption_rate:.0%}</td>"
            f"<td>{r.si_timer_same_int:.0f} ms</td><td><b>{d:+.0f} ms</b></td>")


INK, INK2, BLUE = "#191919", "#666666", "#257de0"
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm; @bottom-right {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; }} }}
body {{ font-family: 'DejaVu Sans', sans-serif; font-size: 9.6pt; color: {INK}; line-height: 1.4; }}
h1 {{ font-size: 16pt; margin: 0 0 2pt 0; }} .sub {{ color: {INK2}; margin-bottom: 8pt; }}
h2 {{ font-size: 12.5pt; margin: 14pt 0 4pt 0; border-bottom: 1.5px solid #e5e5e5; padding-bottom: 2pt; }}
h3 {{ font-size: 10.3pt; margin: 8pt 0 2pt 0; color: {BLUE}; }}
p {{ margin: 2pt 0 5pt 0; }} ul, ol {{ margin: 2pt 0 5pt 0; padding-left: 15pt; }} li {{ margin: 1.5pt 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 4pt 0 6pt 0; font-size: 8.8pt; }}
th {{ text-align: left; color: {INK2}; font-weight: 600; border-bottom: 1.2px solid #cfcfcf; padding: 3pt 5pt; }}
td {{ border-bottom: 1px solid #eeeeee; padding: 3pt 5pt; }}
.ci {{ color: {INK2}; font-size: 8pt; }} .note {{ color: {INK2}; font-size: 8.3pt; }}
.box {{ background: #f3f7fd; border-left: 3px solid {BLUE}; padding: 5pt 9pt; margin: 6pt 0; }}
img {{ width: 78%; display: block; margin: 2pt auto; }} .keep {{ page-break-inside: avoid; }}
</style></head><body>

<h1>End-of-turn prediction for Bob: steps 1&ndash;3</h1>
<div class="sub">What was done and what came out: exploring the data, the timer baseline, classic models
&nbsp;·&nbsp; December 2026</div>

<div class="box"><b>The task.</b> When someone talking to Bob pauses, decide whether the person has
<b>finished</b> (a <i>shift</i>: Bob should answer) or is only <b>pausing</b> (a <i>hold</i>: Bob should wait).
One example = one pause. A model may only use the audio up to <b>200 ms</b> into the silence, which is what
Bob has heard at that moment. Bob today answers after a fixed <b>700 ms</b> of silence.</div>

<div class="box"><b>Outcome in three lines.</b>
<ol>
<li>Mid-turn pauses are often long (median 420 ms, 1 in 4 over 700 ms), finished turns are rare in meetings
(23%), and a far microphone hides most of the silence.</li>
<li>Bob's 700 ms timer interrupts <b>26%</b> of mid-turn pauses, and no fixed timer fixes both speed and
interruptions.</li>
<li>Voice-feature models reach AUC 0.73&ndash;0.75 close up but about 0.63 on a far mic, and only
<b>match</b> a well-tuned timer. Adding the <b>words</b> (human transcripts) gives 0.79&ndash;0.80 and makes Bob
about 70 ms faster.</li>
</ol></div>

<h2>Step 1 &middot; Explore the data</h2>
<h3>What was done</h3>
<ul>
<li><b>Smart Turn v3.2</b> (Pipecat, CC BY 4.0): people talking to voice assistants, labelled complete /
incomplete. Downloaded the full test set (31,527 clips, 23 languages) and about half of the English and Spanish
training data (35,385 train + 4,003 validation clips). Each clip was cut to the last 8 s.</li>
<li><b>AMI Meeting Corpus</b> (CC BY 4.0): real 4-person meetings. Used 12 meetings (26 were planned; the
download server started refusing requests), split by the standard partition into 6 train / 3 validation /
3 test meetings (24 / 8 / 12 speakers, none shared).</li>
<li><b>Building AMI labels.</b> The official word timings have no gaps between words (97.6% of gaps are
exactly 0), so pauses were found from each person's own headset audio. A pause is a silence of at least 200 ms.
It is a <b>hold</b> if the same person continues within 3 s before anyone else takes over; short reactions by
others ("yeah", "mm-hmm") don't count as taking over. Pauses where someone else was already talking (29%)
were left out.</li>
<li>Every AMI pause was cut twice: from the person's <b>headset</b> and from a <b>table microphone</b>, which is
close to Bob's situation. Result: the same 7,561 pauses in two versions.</li>
</ul>
<h3>What came out</h3>
<table class="keep"><tr><th></th><th>Smart Turn</th><th>AMI</th></tr>
<tr><td>Examples</td><td>70,915</td><td>7,561 (train 4,075 · val 1,325 · test 2,161)</td></tr>
<tr><td>Share of finished turns</td><td>50%</td><td>23%</td></tr>
<tr><td>Voices</td><td>81% synthetic, close mic</td><td>real, headset + table mic</td></tr></table>
<div class="keep"><img src="deck_hold_pauses.png"></div>
<ul>
<li><b>Pause lengths</b> (holds): median 420 ms; 25% are longer than 720 ms, 10% longer than 1,230 ms.
When the turn really ended, the next person started a median 400 ms after the pause.</li>
<li><b>Far microphone:</b> when someone stops talking, the level drops a median 27 dB on the headset but only
6.5 dB on the table mic; in 24% of table-mic clips it drops less than 3 dB.</li>
<li><b>Words:</b> turns of 4 words or fewer end 51% of the time, 30-word turns only 6&ndash;8%. Ending on
"and / but / so" means the person usually continues (12% shifts vs 19%).</li>
<li><b>Two hidden shortcuts, removed:</b> in 5.8% of AMI clips (24% of shifts) the next speaker already starts
within the 200 ms, so their voice is in the clip; these were dropped. In Smart Turn, finished clips carry
more trailing silence (silence length alone predicts the label with AUC 0.59); clips were trimmed to 200 ms of
silence for the models.</li>
<li><b>Meetings differ from talking to a robot:</b> 81% of AMI turn endings are someone else jumping in.</li>
</ul>

<h2>Step 2 &middot; The baseline: a fixed silence timer</h2>
<h3>What was done</h3>
<p>For a timer of <i>T</i> ms: every finished turn is answered after <i>T</i> ms, and every hold whose pause
lasts longer than <i>T</i> is interrupted. Both numbers follow directly from the AMI pause lengths.</p>
<h3>What came out</h3>
<table class="keep"><tr><th>Timer</th><th>Mid-turn pauses interrupted</th><th>Interruptions per 10 min of talk</th>
<th>Wait when the person finished</th></tr>
<tr><td>300 ms</td><td>71%</td><td>125</td><td>0.3 s</td></tr>
<tr><td>500 ms</td><td>41%</td><td>71</td><td>0.5 s</td></tr>
<tr><td><b>700 ms (Bob today)</b></td><td><b>26%</b></td><td><b>45</b></td><td><b>0.7 s</b></td></tr>
<tr><td>1000 ms</td><td>14%</td><td>25</td><td>1.0 s</td></tr>
<tr><td>1500 ms</td><td>7%</td><td>12</td><td>1.5 s</td></tr></table>
<div class="keep"><img src="deck_timer_tradeoff.png"></div>
<p>No timer is good: shorter waits interrupt far more, longer waits make every answer slow. The 700 ms rate
varies between meeting sets (23% train, 32% validation, 28% test). This curve is what a model has to beat.</p>

<h2>Step 3 &middot; Voice features and classic models</h2>
<h3>What was done</h3>
<ul>
<li><b>Features</b> from the 8 s before the decision point: 16 voice features (pitch: final level, range,
end slope; energy: how quiet the end is, how fast it fades; voicing at the end; rhythm: speech duration and
ratio, syllable rate, speed-up at the end, length of the last syllable) and 7 word features (plus a flag saying a transcript exists) from the
transcript (number of words; last word a filler, conjunction, function word or question word; starts like a
question). No feature measures the silence itself.</li>
<li><b>Models:</b> logistic regression, Random Forest and LightGBM. Settings picked on the validation meetings;
results on the test meetings with 95% intervals from resampling speakers.</li>
<li><b>Microphone test:</b> trained on the table mic and tested on it; trained on headsets and tested on
"Bob-like" audio (headset audio passed through a simulation of Bob's room, microphone and compression).</li>
<li><b>Against the timer:</b> each model's threshold was set on validation to interrupt about as often as the
700 ms timer; on test, its average wait is compared with a timer that interrupts exactly as often. If the model
doesn't answer at 200 ms, it waits up to 1.5 s.</li>
</ul>
<h3>What came out</h3>
<table class="keep"><tr><th>Model</th><th>Headset</th><th>Table mic</th><th>Bob-like audio</th></tr>
<tr><td>Logistic regression</td><td>{auc('ami_headset','lr')}</td><td>{auc('ami_array','lr')}</td><td>{auc('ami_headset_bobsim','lr-ami_headset')}</td></tr>
<tr><td>Random Forest</td><td>{auc('ami_headset','rf')}</td><td>{auc('ami_array','rf')}</td><td>{auc('ami_headset_bobsim','rf-ami_headset')}</td></tr>
<tr><td>LightGBM</td><td>{auc('ami_headset','lgbm')}</td><td>{auc('ami_array','lgbm')}</td><td>{auc('ami_headset_bobsim','lgbm-ami_headset')}</td></tr>
<tr><td>Logistic regression + words</td><td>{auc('ami_headset','lr_text')}</td><td>{auc('ami_array','lr_text')}</td><td>{auc('ami_headset_bobsim','lr_text-ami_headset')}</td></tr>
</table>
<p class="note">AUC on the 3 test meetings (0.5 = guessing, 1 = perfect), 95% interval in brackets. On Smart
Turn's own clips the voice features reach 0.82 (LightGBM), and 0.75 on a Bob-like version.</p>

<table class="keep"><tr><th>Headset audio, test meetings</th><th>Model's average wait</th><th>Interrupts</th>
<th>Timer with the same interruptions</th><th>Time saved</th></tr>
<tr><td>LightGBM (voice)</td>{op('lgbm')}</tr>
<tr><td>Random Forest (voice)</td>{op('rf')}</tr>
<tr><td>Logistic regression (voice)</td>{op('lr')}</tr>
<tr><td>Logistic regression + words</td>{op('lr_text')}</tr></table>
<p class="note">Negative = slower than the equivalent timer. Intervals are about &plusmn;100 ms, so voice-only
models are effectively tied with the timer.</p>

<h3>What the models learned</h3>
<ul>
<li><b>Meetings:</b> the shape of the turn matters most: how much was said (speech duration and ratio),
syllable rate, pitch range, a quiet ending. With words, the <b>number of words</b> dominates. A lengthened last
syllable points to "continuing" (drawn-out "uhm&hellip;").</li>
<li><b>Assistant speech (Smart Turn):</b> the textbook cues: a finished sentence ends quieter, less voiced and
lower in pitch, and speeds up at the end.</li>
</ul>

<h2>Conclusions and limits</h2>
<ul>
<li>The timer is a real problem: about 1 in 4 mid-turn pauses gets interrupted.</li>
<li>Simple voice features carry signal, but a <b>far microphone like Bob's</b> removes much of it, and voice-only
classic models <b>do not beat a tuned timer</b>.</li>
<li>Words are the strongest clue, but here they come from <b>human transcripts</b>, which Bob doesn't have.</li>
<li>Limits: only 3 test meetings and 12 speakers (differences under about 0.04 AUC are noise); meetings are not
conversations with a robot; Bob-like audio is simulated.</li>
</ul>
<p class="note">Code and detailed reports: <i>stackchan-agent/ml/turn-taking</i> (reports/ami.md, smartturn.md,
baselines.md). An executable walk-through: notebooks/steps1-3_end_of_turn.ipynb (it recomputes some numbers
on the spot, so they differ slightly).</p>
</body></html>"""

(REP / "steps123_report.html").write_text(html)
import weasyprint  # noqa: E402

weasyprint.HTML(str(REP / "steps123_report.html"), base_url=str(REP)).write_pdf(REP / "steps123_report.pdf")
print("ok")
