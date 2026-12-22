# AMI end-of-turn examples (far-field array + close-talk headset)

Source: AMI Meeting Corpus (CC BY 4.0, https://groups.inf.ed.ac.uk/ami/download), public manual annotations
v1.6.2 (word timings per speaker) and the per-channel WAVs of the AMI mirror: `Array1-01` (first mic of the
table-top circular array, the far-field channel) and each participant's `Headset-N` (close-talk).

Code: `src/turntaking/data_ami.py` (pauses, labels, headset VAD), `scripts/download_ami.py`,
`scripts/build_ami.py` (clips + manifests), `scripts/analyze_ami.py` (all numbers below),
`tests/test_ami.py`.

Outputs: `data/manifests/ami_array.parquet`, `data/manifests/ami_headset.parquet` (same example ids after the
source prefix, e.g. `ami_array:ES2002b_B_0015478` / `ami_headset:ES2002b_B_0015478`); clips in
`data/clips/ami_{array,headset}/<meeting>/<key>.wav` (8 s, 16 kHz mono PCM16, ending at pause onset + 200 ms);
every derived pause (incl. the overlapped ones not turned into clips) in `data/raw/ami/derived/pauses.parquet`.
Disk: clips 1.9 GB + 1.9 GB, raw (annotations, FLAC audio, energy cache) 1.8 GB.

## Meetings and split

Meetings come from the standard AMI **Full-corpus-ASR** partition, so the split is by meeting and the
speakers of val/test never appear in train (AMI partitions are disjoint in speakers; checked: 0 shared
`speaker` ids between train and val/test). We took the b/c meeting of as many speaker groups as possible,
across the sites (ES = Edinburgh, IS = IDIAP, TS = TNO).

| split | AMI partition | meetings used | speakers |
|---|---|---|---|
| train | SA (train) | ES2002b ES2003b ES2005b ES2012b IS1006b IS1007c | 24 |
| val | SB (dev) | ES2011b IS1008b IS1008c | 8 |
| test | SC (eval) | ES2004b IS1009b TS3003c | 12 |

**Fewer meetings than planned (18/4/4).** The AMI audio mirror throttles: it intermittently answers 503,
and after ~45 files (about 1.6 GB, 4 parallel connections) it answered 503 to every request for 30+ minutes,
so we shipped with the 12 meetings that were complete. The other planned meetings are listed in
`turntaking.data_ami.AMI_MEETINGS_PLANNED_EXTRA` (train: ES2006c ES2008c ES2010c ES2013c ES2015c IS1000b IS1003b
IS1004c TS3008c TS3009b TS3011b TS3012c; val: TS3004c; test: ES2004c). Some of their channels are already in
`data/raw/ami/audio` (resumable). To extend: `scripts/download_ami.py <meetings>` (one connection at a time is
gentler on the mirror), move them into `AMI_MEETINGS`, rebuild. No Hugging Face copy has the per-channel,
full-length headset audio (`edinburghcstr/ami` is segmented utterances, `diarizers-community/ami` only the
headset mix and SDM), so the mirror is the only source.

`speaker` in the manifests is AMI's corpus-wide `global_name` (e.g. `FEE005`), `session` the meeting id.

## How pauses and labels are derived

**The manual word times are not enough on their own.** Inside a transcriber segment AMI's word times are
contiguous (97.6 % of consecutive word gaps of a speaker are exactly 0 in ES2002b; the silence is absorbed
into the word durations: "that" lasting 650 ms, etc.). From words alone, pauses only show up at segment
boundaries, and their onsets are late. So:

1. **Speech activity per speaker from their headset**, restricted to their word spans (±50 ms): 10 ms frames,
   active if the level is above `noise + 0.35 * (speech - noise)` (noise = 5th percentile of the channel,
   speech = median level where only that speaker is transcribed) **and** at least 6 dB above the crosstalk
   expected from any other transcribed talker (their headset level + the measured coupling between the two
   headsets, estimated per meeting from solo stretches). Activity blips < 50 ms are dropped. Check: every
   no-overlap segment-boundary pause from the transcript is also found by the VAD (ES2002b, IS1009b, ES2011b:
   100 % for 11 of 12 speakers, 94 % for one), the VAD onset falls 0-50 ms after the transcript's word end there
   (median per speaker 0-48 ms), and the VAD marks 77-88 % of the transcribed word time as speech, i.e. it
   finds the pauses hidden inside segments.
2. **Talk spurts**: activity merged across gaps < 200 ms. Words are assigned to the spurt they overlap most.
3. **Pause** = the silence after a spurt (≥ 200 ms by construction), including after a speaker's last spurt.
   The onset is the end of the spurt.
4. **Backchannel** = a spurt < 1 s, ≤ 3 words, all from a short list (yeah, yes, mm-hmm, mm, hmm, uh-huh, okay,
   right, sure, oh, ah, wow, cool, true, exactly, really, uh, um, ...). "no", "so", "well" are *not* in the list
   (a lone "no" usually answers; "so"/"well" start turns). **A backchannel by someone else does not take the
   floor.**
5. **Floor taken** = a non-backchannel spurt of someone else overlaps the window
   [onset, min(resume, onset + 3 s)) by ≥ 100 ms, including talk that was already going on at the onset.
6. **Label**: hold (0) if the same speaker resumes within 3 s and nobody took the floor before; shift (1)
   otherwise (`reason` column: `floor_taken`, `timeout` = silent > 3 s, `end` = last word in the meeting).
   `pause_ms` = real silence (resume − onset) for holds, NaN for shifts; `gap_ms` keeps it for every pause.
7. **text** = the speaker's words in the current turn so far (spurts since their last shift), last 30 words,
   **no punctuation** (AMI's "." / "?" tokens would leak the label).

**Overlap.** Pauses where someone else (non-backchannel) is already talking at the onset
(`overlap_at_onset`, 29 % of all pauses) are **left out of the manifests** (still in `pauses.parquet`; use
`build_ami.py --keep-overlap` to include them). They are almost all shifts by construction (the speaker was
talked over or was themself interrupting), the array clip at the decision point is dominated by the other
talker, and they are not the situation Bob decides in (one person talking to Bob, then silence). Kept but
flagged: `own_backchannel` (the pause follows the speaker's own "yeah"/"mm-hmm": in a meeting that is mostly a
shift, for Bob a lone "yeah" is a complete answer too) and `backchannel_in_pause` (someone backchannelled in
the gap).

**No cap.** With 12 meetings every eligible pause is used (`build_ami.py --max-per-meeting N` takes a uniform
random sample per meeting, which keeps the natural class distribution, if disk gets tight). 42 examples (0.6 %)
have empty `text`: a short first spurt whose words the alignment gave to the next spurt.

Extra manifest columns: `onset_s`, `reason`, `gap_ms`, `next_other_ms` (start of the next non-backchannel talk
by someone else, from the onset; negative = already talking), `overlap_at_onset`, `own_backchannel`,
`backchannel_in_pause`, `spurt_ms`, `floor_taker`, `speaker_letter`, `channel`.

## Reproduce

```
R="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 6-10 uv run"
$R python scripts/download_ami.py                    # annotations + Array1-01 + headsets of AMI_MEETINGS, as FLAC
$R python scripts/build_ami.py --max-per-meeting 0   # VAD, pauses, labels, clips, both manifests
$R python scripts/analyze_ami.py                     # numbers below + reports/ami_hold_pauses.png
uv run pytest tests/test_ami.py
```

## Key findings

- **7,561 examples** (train 4,075 / val 1,325 / test 2,161), the same pauses in `ami_array` and `ami_headset`.
  Natural balance once overlapped pauses are left out: **23 % shift / 77 % hold**. Most pauses in meeting
  speech are mid-turn hesitations; a model has to be good at *not* answering.
- **Hold pauses are short but heavy-tailed**: median 420 ms, p75 720, p90 1,230, p95 1,690, p99 2,480
  (all splits, `ami_hold_pauses.png`).
- **Fixed-timer baseline** (the timer starts at the pause onset; interruption = the hold's silence is longer
  than the timer; shift latency is the timer itself):

  | timer | holds interrupted | interruptions per 10 min of talk | shift latency | shifts where a human had already taken the floor by then |
  |---|---|---|---|---|
  | 300 ms | 71 % | 124 | 300 ms | 42 % |
  | 500 ms | 41 % | 70 | 500 ms | 57 % |
  | **700 ms (Bob today)** | **26 %** | **45** | **700 ms** | **65 %** |
  | 1000 ms | 14 % | 25 | 1000 ms | 77 % |
  | 1500 ms | 7 % | 12 | 1500 ms | 89 % |

  Bob's 700 ms timer would cut in on about 1 in 4 mid-turn pauses of these speakers, while still being slower
  than the human next speaker in 65 % of real turn ends (humans: median gap 400 ms, IQR 170-940 ms). Getting
  under 10 % interruptions with a timer costs ~1.2 s on every answer. That's the room a model has to win back.
  Per split at 700 ms: train 23 %, val 32 %, test 28 % (speaker groups differ a lot; IS1008 pauses longest).
- **Far-field vs close-mic, before any model**: in the last 200 ms of the clip (the observed silence) the level
  drops a median **27 dB** below the preceding 500 ms of speech on the headset, but only **6.5 dB** on the
  array channel, and for **24 %** of array clips the drop is < 3 dB (2.5 % on the headset). On the table mic the
  pause is often barely visible: other people's noise, reverberation and distance fill it. Expect energy/VAD
  features to degrade a lot from `ami_headset` to `ami_array`; Bob's far-field mic is in the `ami_array` regime.

## Caveats

- **Meetings are not talking to a robot.** Four people around a table discussing a design task: lots of
  overlap, backchannels and competition for the floor, few question-answer exchanges with a single listener.
  With Bob there is one human and a listener that never backchannels, so turn-end cues and pause lengths will
  differ (people tend to make their turn ends more explicit to machines and pause longer while thinking).
  Use AMI for pretraining / acoustic robustness; calibrate and evaluate on Bob's own audio.
- **Labels depend on our VAD.** Pause onsets and lengths come from an energy VAD on the headsets inside the
  transcribed word spans (onset accuracy ~±50 ms vs the transcript at segment ends). Very soft trailing speech
  can end a spurt early; crosstalk during overlap can hide a pause (those are left out anyway). Short holds
  (200-300 ms, a quarter of holds) are the most sensitive to this. Bob's own VAD on a far-field mic would put
  onsets elsewhere, so the timer numbers are for an ideal close-talk silence detector.
- **"Shift" in a meeting** often means someone else jumped in (81 % of shifts in the manifests are
  `floor_taken`, many after a hold-like short gap), not that the speaker clearly finished. Part of the shift
  class is therefore "got interrupted", which a model cannot predict from the speaker's audio alone.
  `reason`, `next_other_ms` and `backchannel_in_pause` are in the manifest to slice on.
- **Array channel content**: the far-field clip contains everyone. In shifts where the next speaker starts
  within the 200 ms decision window (`next_other_ms < 200`), the array clip (and faintly the headset, by
  crosstalk) already contains the next speaker, a shortcut that does not exist for Bob (he is the next
  speaker). That is 24 % of the shifts (5.8 % of examples). Consider masking or dropping `next_other_ms < decision_ms` examples when training on `ami_array`.
- **Overlapped pauses left out** (29 % of all pauses), so the data skews to clean single-talker pauses.
  `--keep-overlap` brings them back (they are ~all shifts).
- **Own backchannels** (20 % of examples: the spurt before the pause is a lone "yeah"/"okay"/"mm") are only
  42 % shifts: in meetings a "yeah" is often the start of a turn ("yeah ... I think"). Slice on
  `own_backchannel`.
- **Only 12 meetings, 44 speakers** (see above); test has 3 speaker groups, so expect noisy per-split numbers.

<!-- NUMBERS: generated by scripts/analyze_ami.py, everything below is overwritten -->

## Counts

**All derived pauses (natural distribution, before filtering)**

| split | meetings | speakers | examples | shift | hold | shift_% |
|---|---|---|---|---|---|---|
| train | 6 | 24 | 5910 | 2783 | 3127 | 47.1 |
| val | 12 | 12 | 9285 | 5152 | 4133 | 55.5 |
| test | 16 | 16 | 16885 | 9170 | 7715 | 54.3 |
| all | 34 | 52 | 32080 | 17105 | 14975 | 53.3 | 

**Pauses with nobody else talking at the onset**

| split | meetings | speakers | examples | shift | hold | shift_% |
|---|---|---|---|---|---|---|
| train | 6 | 24 | 4075 | 967 | 3108 | 23.7 |
| val | 12 | 12 | 6333 | 2238 | 4095 | 35.3 |
| test | 16 | 16 | 10992 | 3357 | 7635 | 30.5 |
| all | 34 | 52 | 21400 | 6562 | 14838 | 30.7 | 

**Manifest examples (ami_array = ami_headset, same ids)**

| split | meetings | speakers | examples | shift | hold | shift_% |
|---|---|---|---|---|---|---|
| train | 6 | 24 | 4075 | 967 | 3108 | 23.7 |
| val | 12 | 12 | 6333 | 2238 | 4095 | 35.3 |
| test | 16 | 16 | 10992 | 3357 | 7635 | 30.5 |
| all | 34 | 52 | 21400 | 6562 | 14838 | 30.7 | 

**Reasons**

| split | end | floor_taken | resume | timeout |
|---|---|---|---|---|
| train | 8 | 2620 | 3127 | 155 |
| val | 17 | 4762 | 4133 | 373 |
| test | 26 | 8579 | 7715 | 565 | 

**Per meeting** (pauses = all derived; examples = in the manifests)

| split | meeting | pauses | shift_pct | examples | example_shift_pct |
|---|---|---|---|---|---|
| train | ES2002b | 949 | 54.6 | 563 | 24.3 |
| train | ES2003b | 814 | 34.2 | 670 | 20.1 |
| train | ES2005b | 1173 | 48.3 | 812 | 25.9 |
| train | ES2012b | 721 | 43.1 | 535 | 23.7 |
| train | IS1006b | 1170 | 46.9 | 801 | 22.7 |
| train | IS1007c | 1083 | 51.7 | 694 | 25.4 |
| val | ES2011a | 480 | 52.1 | 328 | 30.2 |
| val | ES2011b | 655 | 54.8 | 404 | 27.5 |
| val | ES2011c | 723 | 56.6 | 433 | 27.9 |
| val | ES2011d | 860 | 56.4 | 598 | 37.8 |
| val | IS1008a | 320 | 42.8 | 262 | 30.5 |
| val | IS1008b | 582 | 32.6 | 482 | 19.1 |
| val | IS1008c | 585 | 43.4 | 439 | 25.3 |
| val | IS1008d | 642 | 57.6 | 416 | 35.1 |
| val | TS3004a | 630 | 60.5 | 443 | 44.7 |
| val | TS3004b | 1100 | 55.0 | 717 | 32.4 |
| val | TS3004c | 1296 | 60.0 | 857 | 39.9 |
| val | TS3004d | 1412 | 66.1 | 954 | 50.3 |
| test | EN2002a | 1584 | 69.9 | 769 | 39.1 |
| test | EN2002b | 1115 | 66.5 | 570 | 36.1 |
| test | EN2002c | 1822 | 64.4 | 980 | 34.9 |
| test | EN2002d | 1620 | 72.4 | 746 | 41.2 |
| test | ES2004a | 494 | 59.1 | 302 | 33.8 |
| test | ES2004b | 961 | 46.9 | 653 | 22.8 |
| test | ES2004c | 1034 | 51.2 | 705 | 28.9 |
| test | ES2004d | 1061 | 62.6 | 680 | 42.8 |
| test | IS1009a | 390 | 60.8 | 243 | 38.3 |
| test | IS1009b | 853 | 53.2 | 524 | 24.2 |
| test | IS1009c | 659 | 37.9 | 524 | 21.9 |
| test | IS1009d | 981 | 55.0 | 679 | 35.3 |
| test | TS3003a | 651 | 32.3 | 569 | 22.7 |
| test | TS3003b | 1072 | 28.2 | 943 | 18.6 |
| test | TS3003c | 1122 | 29.1 | 984 | 19.7 |
| test | TS3003d | 1466 | 49.0 | 1121 | 34.1 | 

Flags in manifest: own_backchannel 20.7%, backchannel_in_pause 18.9%

## Hold pause lengths (ms)

![hold pauses](ami_hold_pauses.png)

| set | split | holds | mean | p10 | p25 | p50 | p75 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|---|
| all pauses | train | 3127 | 568 | 220 | 280 | 400 | 650 | 1170 | 1610 | 2455 |
| all pauses | val | 4133 | 671 | 230 | 290 | 470 | 840 | 1420 | 1904 | 2630 |
| all pauses | test | 7715 | 631 | 230 | 290 | 450 | 770 | 1310 | 1770 | 2529 |
| all pauses | all | 14975 | 629 | 230 | 290 | 440 | 770 | 1320 | 1780 | 2560 |
| no overlap at onset | train | 3108 | 568 | 220 | 280 | 400 | 650 | 1170 | 1610 | 2459 |
| no overlap at onset | val | 4095 | 672 | 230 | 300 | 470 | 840 | 1420 | 1910 | 2631 |
| no overlap at onset | test | 7635 | 631 | 230 | 290 | 450 | 770 | 1310 | 1770 | 2520 |
| no overlap at onset | all | 14838 | 629 | 230 | 290 | 440 | 770 | 1320 | 1780 | 2550 |
| manifest | train | 3108 | 568 | 220 | 280 | 400 | 650 | 1170 | 1610 | 2459 |
| manifest | val | 4095 | 672 | 230 | 300 | 470 | 840 | 1420 | 1910 | 2631 |
| manifest | test | 7635 | 631 | 230 | 290 | 450 | 770 | 1310 | 1770 | 2520 |
| manifest | all | 14838 | 629 | 230 | 290 | 440 | 770 | 1320 | 1780 | 2550 | 

## Fixed-timer baseline

**all pauses** (14975 holds, 17105 shifts)

| timer ms | holds interrupted % | interruptions / 10 min of talk | shift latency ms (mean = median) | shifts where a human already took the floor % |
|---|---|---|---|---|
| 300 | 72.1 | 122.5 | 300 | 37.7 |
| 500 | 43.0 | 73.1 | 500 | 52.7 |
| 700 | 28.2 | 48.0 | 700 | 63.3 |
| 1000 | 16.2 | 27.5 | 1000 | 75.0 |
| 1500 | 7.5 | 12.8 | 1500 | 87.6 | 

**no overlap at onset (= manifest population, uncapped)** (14838 holds, 6562 shifts)

| timer ms | holds interrupted % | interruptions / 10 min of talk | shift latency ms (mean = median) | shifts where a human already took the floor % |
|---|---|---|---|---|
| 300 | 72.1 | 121.4 | 300 | 37.7 |
| 500 | 43.1 | 72.6 | 500 | 52.7 |
| 700 | 28.3 | 47.6 | 700 | 63.3 |
| 1000 | 16.2 | 27.3 | 1000 | 75.0 |
| 1500 | 7.5 | 12.7 | 1500 | 87.6 | 

**Holds interrupted % per split (no overlap at onset)**

| split | 300 ms | 500 ms | 700 ms | 1000 ms | 1500 ms |
|---|---|---|---|---|---|
| train | 69.5 | 37.3 | 22.6 | 12.5 | 5.9 |
| val | 73.9 | 46.0 | 32.0 | 18.9 | 9.0 |
| test | 72.2 | 43.9 | 28.6 | 16.2 | 7.4 | 

Human floor-transfer gap (next speaker's start - onset) on floor_taken shifts with no overlap at onset: median 450 ms, p25 180, p75 1000

## Pause visibility, headset vs array

| clips | n | headset median drop dB | array median drop dB | array drop < 3 dB % | headset drop < 3 dB % |
|---|---|---|---|---|---|
| manifest sample | 400 | 27.4 | 5.6 | 31.0 | 2.2 | 

