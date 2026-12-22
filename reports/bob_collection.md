# Collecting real Bob data: protocol, and how far to trust the automatic labels

Bob's turn capture (`src/stackchan_agent/hearing/turn_capture.py`, `docs/features/turn-capture.md` in the repo)
records every pause people make while talking to him, with an automatic label: **hold** if the VAD hears
speech again within 3 s before Bob talks, **shift** otherwise. Nobody has been recorded yet. This report
has two parts:

1. **Dry run** (no people recorded): long AMI meeting audio played through the brain's real `Listener`
   (Silero VAD, the repo's `listening:` settings) with `TurnCapture` on its tap. The recorder's pauses and
   labels are compared with AMI's ground truth. This tells us how much to trust Bob's labels.
2. **Protocol** for real sessions: what to record, how much, consent, switching on and off, deleting,
   and a 15-minute pilot script.

## 1. Dry run: the recorder against AMI ground truth

Code: `scripts/replay_capture.py` (harness), `src/turntaking/replay.py` (ground truth, matching),
`tests/test_replay.py`. Numbers: `reports/replay_capture.md` (generated), plus `turntaking.eval` on the
replayed clips: `reports/eval_bob_replay_{array,headset_sim}[_gt].md`.

```
cd ml/turn-taking
W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 16-19"
$W .venv/bin/python scripts/replay_capture.py --tmp /some/tmp/dir     # ~1 h on 4 cores, < 300 MB of temp
$W .venv/bin/python scripts/replay_capture.py --tmp /some/tmp/dir --report-only   # reports again
```

**Why the harness lives in `ml/turn-taking/scripts`, not in the brain's tests.** It needs the AMI data,
the ground truth (`turntaking.data_ami`), the Bob channel simulator, the manifest builder, the models and
`turntaking.eval`, which all live here. It can't be a brain test either: the AMI audio is not in CI, and
a 1-hour run doesn't belong in a 1,272-test unit suite. The brain's own classes still do all the
listening: the script calls itself again under the brain's venv (`<repo>/.venv/bin/python`, `brain`
subcommand). That half imports only `stackchan_agent`, numpy and the standard library. It builds a
`Listener` and a `TurnCapture` from the repo's `config.yaml` and feeds them 32 ms frames on a simulated
clock. Nothing in `src/` or `tests/` of the brain changed. Nothing is reimplemented: no VAD, no
labelling. What is mocked:

- **Speech-to-text**: an oracle. AMI's own words stand in for early hearing at 300 ms of silence (the
  `text` of a pause) and for the `heard` event at the end of each utterance, which carries the speaker
  with the most words.
- **The robot**: no body, no network, no LLM, no TTS.

There are two set-ups. Both use the 3 AMI test meetings (ES2004b, IS1009b, TS3003c, 116 min).

| set-up | audio | who is "Bob" | what it tests |
|---|---|---|---|
| `array` | far-field table mic `Array1-01`, whole meeting | nobody: Bob never talks | Bob in a room where several people talk (the worst case for the rule) |
| `headset_sim` | each participant's headset, through the Bob channel simulator (`turntaking.bob_channel`, one draw per person: 0.5–2 m, RT60 0.3–0.7 s, pink/HVAC noise at 5–25 dB SNR, MEMS mic, 24→16 kHz, Opus) | every *other* participant's non-backchannel talk = Bob talking (`robot_speaking`, half duplex: the listener skips the VAD, as with the stock firmware) | **one person talking to Bob**, the case we will record |

AMI's ground truth is each speaker's talk spurts from their close-talk headset (`data_ami`): onset = end
of a spurt; hold = the same speaker resumes within 3 s before anyone else takes the floor. Recall counts
the manifest's kind of pause: nobody else talking at the onset or in the 200 ms decision window.

### Results

| | `array` (4 people, far field) | `headset_sim` (one-on-one, Bob channel) |
|---|---|---|
| audio, recorder pauses | 116 min, 2,072 pauses | 464 min (88 min of the people's own speech), 1,810 pauses |
| recorder shift share | 4.8 % | 15.3 % (185 "Bob answered", 92 silent 3 s) |
| **pause recall** (AMI pause found, onset within ±100 ms / ±200 ms) | 56 % / 67 % | 42 % / 56 % (44 % without the one person the VAD never heard) |
| **pause precision** (recorder pause has an AMI onset within ±100 ms) | 54 % | 48 % |
| onset offset, recorder − AMI, median (IQR) | +21 ms (−18…+48) | +32 ms (−13…+65) |
| **label agreement** with AMI, matched pauses | 86.6 %, κ = 0.20 (n = 1,055) | **96.2 %, κ = 0.80** (n = 864) |
| recorder holds that are AMI holds | 87.9 % | **99.9 %** |
| recorder shifts that are AMI shifts | 57 % | **77 %** |
| hold length (`pause_ms`), recorder − AMI | median +58 ms, p90 of the error size 529 ms | median +78 ms, p90 of the error size 566 ms |
| holds the 700 ms timer would cut (recorder / AMI) | 44 % / 30 % | 47 % / 29 % |

**The labels can be trusted in a one-on-one.** In `headset_sim`, a recorded hold is almost always a real
hold (99.9 %), and κ = 0.80. Almost all of the error is the VAD's, not the rule's. A recorder with a
perfect VAD would agree with AMI on 99.7 % of these pauses. The 32 AMI holds that the recorder called
shifts break down as follows:

- 20 times, "Bob" started talking before the VAD heard the person resume. This happens because AMI's
  "Bob" is a person who answers within 400 ms. The real Bob answers ≥ 1.5 s after the onset (700 ms timer,
  then STT, LLM and TTS), so this race will be rarer.
- 12 times, the VAD missed a soft restart for the full 3 s.

The shift class is the weak one: about 1 recorded shift in 4 is really a hold. Audit shifts first (see
section 2.6).

**With several people near Bob, the labels are wrong in a way we can't fix afterwards.** The recorder
can't tell voices apart, so another person's voice within 3 s counts as a hold. Of the 123 AMI shifts
where someone else took the floor, the recorder called 117 holds. This is the rule's fault; the VAD
agrees with a perfect-VAD recorder 97 % of the time. Result: κ = 0.20, and on the same pauses the
recorder has 4 % shifts where AMI has 13.9 %.

The builder's `speaker` column only helps a little. We tried relabelling a hold as a shift when talk
resumed in a new utterance with a different `heard` speaker. Even with oracle speaker names, this caught
26 more true shifts but also flipped 27 true holds (agreement 86.5 %, κ 0.3). **So the protocol is: one
person at a time, nobody else talking near Bob.**

**About half of the recorder's pauses are not AMI pauses, and that is mostly fine.**

- 31 % fall where AMI hears the person still talking. These are Silero dropping out for ≥ 200 ms inside
  speech. They are labelled hold (92–96 %), with a median `pause_ms` of 384 ms.
- 15–20 % are within 100–300 ms of an AMI onset: the same pause, timed differently.

These are exactly the moments where Bob's own timer starts running, because it runs on the same VAD. So
they are real decision points for Bob, and "they talked on" is the right label for them. They make Bob's
data look different from AMI's: shorter "pauses", more holds. Don't compare Bob's statistics with AMI's
1:1.

**Bob's VAD makes pauses look longer.** The recorder's `pause_ms` runs a median 60–80 ms longer than AMI's,
with a long tail. Silero ends speech a little late and picks it up again later still. As a result,
**Bob's 700 ms timer would cut in on 39 % of the holds he records** (`eval_bob_replay_headset_sim.md`,
95 % CI 32–44 %). On the same clips, AMI's pause lengths give 30.6 %, and the AMI test manifest gives
27.7 % with its clean close-talk VAD. That is the real interruption rate a model
has to beat on Bob, and these labels measure it the way Bob experiences it. That is the right reference.

**The recorder misses many pauses (recall 42–56 %), and the misses are biased:**

- Pauses after short spurts are mostly not recorded: 8–19 % found after a spurt < 300 ms, 52–63 % after
  one ≥ 1 s. The listener needs 160 ms of speech to start an utterance, and far-field Silero is choppy.
- Shifts are found less often than holds (29 % vs 45 % in `headset_sim`). Partly this is AMI's fast "Bob"
  starting before the decision point.

So Bob's data will under-represent short "yeah"/"okay" turns and shift-heavy moments. **Don't compute
"how often people pause" from it**, only "what happens at the pauses Bob notices", which is the question
the model answers anyway.

**Noise and distance can make Bob deaf, and then nothing is recorded.** One simulated person (1.4 m,
RT60 0.65 s, pink noise at 6.6 dB SNR) produced 0 pauses: Silero never reached 0.5 (99.9th percentile of
its speech probability: 0.07). Two others at ~6 dB SNR were recorded, but with lower recall. A noisy room doesn't give wrong
labels; it gives no data (and a Bob who doesn't hear). Record in a quiet room, close to Bob.

### End to end: brain capture → manifest → predictions → `turntaking.eval`

The path works unchanged:

1. The brain's `TurnCapture` writes `pauses.jsonl` + clips.
2. `turntaking.data_bob.build` (the same code as `scripts/build_bob_manifest.py`) makes a valid manifest.
   `speaker` and `text` are filled from the mocked `heard` and early-hearing events.
3. Pretrained Smart Turn v3.2 (int8, batch 1) and the phase-1 classical models (`runs/classical/ami_*`)
   score the clips.
4. `python -m turntaking.eval` writes the reports.

AUC on the replayed clips. Models are not retrained, and thresholds are 0.5 because there is no val split.
*Matched* = the clips whose pause AMI also has (eligible); they are scored once against the recorder's
labels and once against AMI's.

| model | `headset_sim`: recorder labels, all clips | matched, recorder labels | matched, AMI labels | `array`: recorder labels, all clips | matched, recorder labels | matched, AMI labels |
|---|---|---|---|---|---|---|
| smartturn_v3 | 0.636 | 0.640 | 0.655 | 0.588 | 0.556 | 0.600 |
| lr (audio, phase 1) | 0.702 | 0.713 | 0.719 | 0.693 | 0.627 | 0.636 |
| lr_text (phase 1) | 0.728 | 0.728 | 0.740 | 0.680 | 0.587 | 0.546 |

In the one-on-one set-up, the recorder's label noise costs about 0.01 AUC compared with the true
labels on the same clips (0.006–0.015). A model ranking measured on Bob's automatic labels will hold. These are AMI
meetings, not people talking to a robot, so the model numbers themselves say nothing new about Bob.

The text models drop on `array` because the mock `text` is "this utterance so far". AMI's manifests use
"the turn so far, up to 30 words", so `n_words` shifts. The same will happen on Bob: retrain text models
on Bob-style text.

### Limitations of the dry run

- AMI is a 4-person design meeting. `headset_sim` makes the other three people "Bob", so Bob answers at
  human speed, and sometimes after a backchannel-free overlap. Real Bob talk patterns (questions to a
  robot, his 1.5–3 s answer latency) will differ. The numbers bound label quality; they don't predict
  Bob's shift rate.
- The Bob channel is simulated (`reports/bob_channel.md`): one draw per person, no babble, and no Bob
  motor noise. Real Bob audio may be better or worse.
- AMI's ground truth has its own VAD (close-talk energy, ±50 ms). A 100 ms matching window is strict for
  far-field. Recall at ±200 ms is ~12 points higher.
- Speech-to-text is an oracle (AMI's words), so `text` and `speaker` are better than real Whisper and
  voice ID will give.
- The real Bob mic stops while Bob talks (no frames). The replay feeds frames and lets half duplex skip
  the VAD. `TurnCapture` handles both paths the same way, and `poll()` is still called.
- Not exercised: the daily size cap (set to 0 here), the `gap` path (mic stream stalling), and wake-word
  or listening-off periods.
- `data_bob` joins `heard` events to utterances by `(run, utt)`, where `run` is the brain's start time
  `HHMMSS`. Two brain runs started at the same second of day, on different days, would collide. That is
  harmless in practice; the replay gives each run its own start time.

## 2. Protocol for real sessions

### 2.1 What to record

- **One person at a time, talking to Bob.** Nobody else speaks in the room during the session; observers
  stay silent or leave. This is the single most important rule (see the `array` result).
- **Quiet room, close.** The person sits 0.5–1 m in front of Bob. No fan, music or TV. Bob's motors are
  fine.
- **Natural mid-turn pauses** are the point. Use prompts that make people think while they talk: lists,
  thinking aloud, multi-part questions, stories, numbers and spelling (see the pilot script). Pure Q&A
  ("what time is it?") gives one-pause turns that are all shifts.
- **Keep Bob's normal settings** (`listening.end_silence_ms: 700`, early hearing on). We want Bob's real
  decision points, and `timer_ended` marks every time the timer cut in. Optional: one session per person
  with a patient Bob (`end_silence_ms: 1500`) gives cleaner labels for long thinking pauses, because Bob
  answers less often before they resume. Mark which sessions used which setting (`timer_ms` is in every
  row).
- If voice ID is set up, **enroll the participant first**, so `speaker` gets filled. That gives
  per-person deletion and per-person splits.
- Keep a **private session log** (not in git): participant code, date, start and end time, settings,
  anything odd ("Bob cut me off twice", "door slammed"). Pauses carry wall-clock `t_onset`, so the log
  maps pauses to people even when `speaker` is empty.

### 2.2 How much

The measured rates come from the `headset_sim` dry run:

- **About 20 recorded pauses per minute of the person's own speech.** In a session the person talks maybe
  half the time, so expect **~10 pauses per session minute, ~150 per 15-minute session**.
- Shift share: 15 % in the dry run (AMI people). With Bob, every human turn ends in a shift and turns are
  short, so expect **20–35 %**.

Interval widths come from `reports/baselines.md`, with speaker bootstrap:

- AMI test: 2,161 pauses, 470 shifts, 12 speakers. AUC ±0.04, interruptions ±3.5 pp.
- `headset_sim` replay: 1,810 pauses, 277 shifts, 11 people. AUC ±0.05, interruptions ±6 pp.

The intervals are driven by the number of people as much as by the number of pauses.

| goal | pauses | shifts | people | session time | gives |
|---|---|---|---|---|---|
| **pilot** | ~300–450 | ≥ 60 | 2–3 | 1 × 15 min each | checks the pipeline, real channel statistics (re-centre the simulator), a label audit. Not for model decisions |
| **useful test set** | ≥ 1,000 | ≥ 200 | ≥ 8 | 15–20 min each, ~2–2.5 h total | AUC ±~0.05, interruptions ±~5 pp: enough to see whether Smart Turn or a fused model beats the 700 ms timer on Bob |
| **test + tuning** | ≥ 2,000–2,500 | ≥ 450 | ≥ 12–15 | ~4 h total | AMI-like intervals (±0.04 / ±3.5 pp), and a val split of other people to pick θ on (θ picked on AMI val drifted by 3–8 pp on test) |

Disk: ~250 kB per pause (8 s clips), so 2,000 pauses ≈ 0.5 GB. The default cap, `max_mb_per_day: 500`,
is about 2,000 pauses a day: enough, but don't run more than ~12 sessions in one day without raising it.

Split by person (or by day if `speaker` is empty), never by pause:
`scripts/build_bob_manifest.py --fractions 0.5,0.2,0.3 --group day`.

### 2.3 Consent (say it, get a yes, note it in the session log)

> "While you talk to Bob today, he'll record short clips of your voice: the few seconds before each pause,
> plus what you said. We use them only to teach Bob when you've finished talking. They stay on this
> computer and aren't shared or uploaded. You can stop at any time, and if you ask, we delete all of your
> recordings, today or later. Is that OK?"

Ask anyone else in the room to leave or stay quiet. Their voices would be recorded too.

### 2.4 Switch on, check, switch off

1. `config.yaml` (repo root):
   ```yaml
   turn_capture:
     enabled: true
   ```
   The other defaults are right: `dir: ml/turn-taking/data/raw/bob`, `decision_ms: 200`,
   `resume_window_s: 3`, `max_clip_s: 8`, `max_mb_per_day: 500`. Set `language:` (e.g. `en`, `es`) if all
   the day's sessions are in one language.
2. Restart the brain. The log must say `turn capture ON: recording pauses to …/ml/turn-taking/data/raw/bob`.
3. After a minute of talk, check that `ml/turn-taking/data/raw/bob/<today>/pauses.jsonl` grows and
   `clips/` fills.
4. **Afterwards:** set `enabled: false` and restart the brain. With it off, nothing is recorded (the
   listener's `tap` is `None`). Don't leave it on between sessions: it records anyone who talks to Bob.

### 2.5 Where the data goes, and how to delete it

- Path: `ml/turn-taking/data/raw/bob/<YYYY-MM-DD>/clips/*.wav` + `pauses.jsonl`. It is git-ignored and
  never committed. The manifest `data/manifests/bob.parquet` and `data/preds/*__bob.parquet` are derived
  from it.
- **Delete a day:** `rm -r ml/turn-taking/data/raw/bob/<day>`.
- **Delete one person:** use their session times from the log (or the manifest's `speaker`). Drop their
  rows from `pauses.jsonl` (`t_onset` between start and end) and delete those `clips/<id>.wav`. If in
  doubt, delete the whole day.
- After any deletion, rebuild: `uv run python scripts/build_bob_manifest.py`. Then delete
  `data/preds/*__bob.parquet` and `data/features/bob*.parquet` and rerun the predictions. Also delete any
  copy made for the label audit.

### 2.6 After each session

```
cd ml/turn-taking
uv run python scripts/build_bob_manifest.py                  # -> data/manifests/bob.parquet
uv run python scripts/predict_smartturn.py --manifest data/manifests/bob.parquet
uv run python -m turntaking.eval --manifest data/manifests/bob.parquet \
    --preds data/preds/smartturn_v3__bob.parquet --bootstrap 1000 --out reports/eval_bob.md
```

**Label audit (pilot, ~30 min).** Listen to 50 recorded shifts and 50 holds, picked at random. For each,
mark "they had finished" / "they were going to continue" / "not a pause".

The dry run predicts:

- holds are ~100 % right;
- about 1 shift in 4 is a hold. Check especially shifts with `bob_answered` and a short wait, and shifts
  with `resolved_by: window` after a soft restart.

If the pilot is much worse than that, fix the setting before collecting more: a second voice, noise,
distance, or `vad_threshold`. Also compare the pilot's channel statistics (speech level, noise floor in
the decision window, Opus kbps) with `*_bobsim` (`reports/bob_channel.md` §4).

### 2.7 Pilot session script (15 minutes)

The operator reads the prompts aloud, or shows them on a card. The participant talks to Bob, not to the
operator. Tell them:

> "Talk the way you normally would. If Bob jumps in before you've finished, just carry on, or say 'wait,
> I wasn't done'."

Use made-up numbers and addresses, never real ones.

| min | block | prompts (pick 1–2 per block) | why |
|---|---|---|---|
| 0–1 | set-up | Consent, check the log line, "Hi Bob, I'm <first name or code>." | start, voice ID |
| 1–3 | warm-up | "Tell Bob what you did this morning, from when you woke up." "Describe the room you're in to Bob." | easy talk, long turns |
| 3–6 | lists | "Tell Bob five things you'd pack for a weekend in the mountains, and why each one." "Walk Bob through the steps of your favourite recipe." "Name all the places you've lived, in order." | pauses between items: holds that sound final |
| 6–9 | thinking aloud | "Ask Bob to help you plan a dinner for six. Think aloud about who's coming and what they can't eat." "Estimate, out loud, how many coffees are drunk in this city every day." "You have €200 to redecorate a room: talk through how you'd spend it." | long thinking pauses, fillers ("um…", "so…") |
| 9–11 | questions | "Ask Bob a question that needs some background first: explain the situation, then ask." "Ask Bob two things in one go, e.g. a film to watch and what to cook with it." | holds before the question, a clean shift after it |
| 11–14 | story | "Tell Bob about a trip that went wrong." "Explain the plot of a film or book you like, without spoiling the end." | narrative pauses, the turn ends when the story does |
| 14–15 | numbers, wrap-up | "Read Bob this made-up phone number and spell this made-up name: 612 48 93 07, *Kowalczyk*." Then "Thanks Bob, that's all." | grouped-digit pauses (holds); a clear final shift |

Operator notes for the log: when Bob cut in on something unfinished (time ± 10 s), anything unusual,
start and end time.
