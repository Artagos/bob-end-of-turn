"""Pause / label derivation for AMI on tiny synthetic word timings (no network, no audio)."""

import math

import numpy as np
import pytest

from turntaking.data_ami import (
    MAX_TEXT_WORDS,
    Word,
    derive_pauses,
    headset_activity,
    is_backchannel,
    merge_intervals,
    read_speakers,
    read_words,
)


def words(start: float, text: str, dur: float = 0.25) -> list[Word]:
    """Contiguous words starting at `start`, `dur` s each (like AMI's contiguous manual timings)."""
    out, t = [], start
    for tok in text.split():
        out.append(Word(t, t + dur, tok))
        t += dur
    return out


def by_speaker_pauses(ps, spk):
    return [p for p in ps if p.speaker == spk]


def test_hold_then_final_shift():
    a = words(0.0, "so I was thinking") + words(1.5, "that we could go")  # gap 1.0 - 1.5
    ps = derive_pauses({"A": a, "B": []})
    assert len(ps) == 2
    hold, end = ps
    assert hold.label == 0 and hold.reason == "resume"
    assert hold.onset == pytest.approx(1.0)
    assert hold.pause_ms == pytest.approx(500)
    assert hold.text == "so I was thinking"
    assert end.label == 1 and end.reason == "end" and math.isnan(end.pause_ms)
    assert end.text == "so I was thinking that we could go"


def test_short_gap_is_not_a_pause():
    a = words(0.0, "one two") + words(0.65, "three four")  # gap 150 ms
    ps = derive_pauses({"A": a})
    assert len(ps) == 1 and ps[0].reason == "end"


def test_gap_of_exactly_200ms_is_a_pause():
    a = words(0.0, "one two") + words(0.7, "three four")
    ps = derive_pauses({"A": a})
    assert len(ps) == 2 and ps[0].label == 0 and ps[0].pause_ms == pytest.approx(200)


def test_other_speaker_takes_floor_is_shift_and_resets_turn_text():
    a = words(0.0, "what do you think") + words(4.0, "okay then")
    b = words(1.3, "I think we should go with it")  # B starts 300 ms after A stops
    ps = derive_pauses({"A": a, "B": b})
    pa = by_speaker_pauses(ps, "A")
    assert pa[0].label == 1 and pa[0].reason == "floor_taken" and pa[0].floor_taker == "B"
    assert pa[0].next_other_ms == pytest.approx(300)
    assert not pa[0].overlap_at_onset
    assert pa[1].text == "okay then"  # new turn after the shift


def test_floor_taken_even_if_speaker_resumes_within_3s():
    a = words(0.0, "what do you think") + words(2.5, "about this")
    b = words(1.2, "well maybe")  # 0.5 s of real talk inside A's 1.5 s pause
    ps = by_speaker_pauses(derive_pauses({"A": a, "B": b}), "A")
    assert ps[0].label == 1 and ps[0].reason == "floor_taken"


def test_backchannel_does_not_take_the_floor():
    a = words(0.0, "and then we") + words(1.6, "move the button")
    b = [Word(0.9, 1.2, "Mm-hmm")]
    ps = by_speaker_pauses(derive_pauses({"A": a, "B": b}), "A")
    assert ps[0].label == 0 and ps[0].pause_ms == pytest.approx(850)
    assert ps[0].backchannel_in_pause
    # B's own "Mm-hmm" is a pause example too, flagged as a backchannel spurt
    pb = by_speaker_pauses(derive_pauses({"A": a, "B": b}), "B")
    assert pb[0].own_backchannel


def test_long_backchannel_like_spurt_takes_the_floor():
    a = words(0.0, "and then we") + words(2.5, "move it")
    b = [Word(0.9, 2.1, "yeah")]  # 1.2 s long: not a backchannel
    ps = by_speaker_pauses(derive_pauses({"A": a, "B": b}), "A")
    assert ps[0].label == 1 and ps[0].reason == "floor_taken"


def test_tiny_overlap_does_not_take_the_floor():
    a = words(0.0, "and then we") + words(1.5, "move it")
    b = words(0.0, "I mean the whole thing", dur=0.164)  # ends at 0.82: 70 ms into A's pause
    ps = by_speaker_pauses(derive_pauses({"A": a, "B": b}), "A")
    assert ps[0].label == 0


def test_overlapping_talk_at_onset_is_shift_with_flag():
    b = words(0.0, "no but listen the point is that we need more money for this")  # 0 - 3.25 s
    a = words(0.5, "but") + words(1.2, "the budget")
    ps = by_speaker_pauses(derive_pauses({"A": a, "B": b}), "A")
    assert ps[0].label == 1 and ps[0].overlap_at_onset
    assert ps[0].next_other_ms < 0


def test_no_resume_within_3s_is_timeout_shift():
    a = words(0.0, "right") + words(4.5, "anyway")
    ps = derive_pauses({"A": a})
    assert ps[0].label == 1 and ps[0].reason == "timeout" and ps[0].gap_ms == pytest.approx(4250)


def test_hold_at_exactly_3s():
    a = words(0.0, "one") + words(3.25, "two")
    ps = derive_pauses({"A": a})
    assert ps[0].label == 0 and ps[0].pause_ms == pytest.approx(3000)


def test_text_is_capped():
    a = words(0.0, " ".join(f"w{i}" for i in range(50)), dur=0.1)
    ps = derive_pauses({"A": a})
    toks = ps[0].text.split()
    assert len(toks) == MAX_TEXT_WORDS and toks[-1] == "w49"


def test_speech_intervals_override_word_spans():
    # AMI-like: words contiguous, but the audio shows a 400 ms silence inside "thinking"'s span.
    a = words(0.0, "so I was thinking that we could")
    speech = {"A": [(0.0, 0.9), (1.3, 1.75)]}
    ps = derive_pauses({"A": a}, speech)
    assert ps[0].label == 0 and ps[0].onset == pytest.approx(0.9) and ps[0].pause_ms == pytest.approx(400)
    assert ps[0].text == "so I was thinking"  # "thinking" (0.75-1.0) overlaps the first interval most


def test_is_backchannel():
    assert is_backchannel(["Yeah"], 0.3)
    assert is_backchannel(["Mm-hmm"], 0.5)
    assert is_backchannel(["Oh", "okay"], 0.6)
    assert not is_backchannel(["yeah"], 1.2)
    assert not is_backchannel(["no"], 0.3)
    assert not is_backchannel(["yeah", "I", "agree"], 0.8)


def test_merge_intervals():
    assert merge_intervals([(1.0, 2.0), (0.0, 0.5), (2.1, 3.0)], 0.2) == [(0.0, 0.5), (1.0, 3.0)]


def test_headset_activity_finds_silence_and_rejects_crosstalk():
    hop, n = 0.01, 600  # 6 s
    t = np.arange(n) * hop
    rng = np.random.default_rng(0)
    noise = 30.0
    a_on = ((t >= 0.5) & (t < 1.5)) | ((t >= 2.0) & (t < 2.8))  # A really talks, silence 1.5 - 2.0
    b_on = (t >= 3.5) & (t < 5.0)
    db_a = noise + rng.normal(0, 1, n) + np.where(a_on, 40, 0) + np.where(b_on, 20, 0)  # B leaks at -20 dB
    db_b = noise + rng.normal(0, 1, n) + np.where(b_on, 35, 0) + np.where(a_on, 15, 0)
    # A's transcript spans 0.5 - 2.8 (contiguous, silence absorbed) and also, wrongly, 3.4 - 4.0
    wa = words(0.5, "so we", dur=0.75) + words(2.0, "go now", dur=0.4) + [Word(3.4, 4.0, "yeah")]
    wb = [Word(3.5, 5.0, "I disagree with that")]
    act, stats = headset_activity({"A": db_a.astype(np.float32), "B": db_b.astype(np.float32)}, {"A": wa, "B": wb},
                                  hop=hop, win=0.025)
    a = merge_intervals(act["A"], 0.2)
    assert len(a) == 2, a
    assert a[0][0] == pytest.approx(0.5, abs=0.03) and a[0][1] == pytest.approx(1.5, abs=0.03)
    assert a[1][0] == pytest.approx(2.0, abs=0.03) and a[1][1] == pytest.approx(2.8, abs=0.03)
    b = merge_intervals(act["B"], 0.2)
    assert len(b) == 1 and b[0][0] == pytest.approx(3.5, abs=0.03)
    assert stats["A"]["speech_db"] > stats["A"]["noise_db"] + 30


def test_read_words_and_speakers(tmp_path):
    (tmp_path / "w.xml").write_text(
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n<nite:root xmlns:nite="http://nite.sourceforge.net/">'
        '<w nite:id="x1" starttime="1.0" endtime="1.2">Hello</w>'
        '<w nite:id="x2" starttime="1.2" endtime="1.2" punc="true">.</w>'
        '<vocalsound nite:id="x3" starttime="1.3" endtime="1.6" type="laugh"/>'
        '<w nite:id="x4">untimed</w>'
        '<w nite:id="x5" starttime="2.0" endtime="2.3">we&#39;re</w></nite:root>'
    )
    ws = read_words(tmp_path / "w.xml")
    assert [w.text for w in ws] == ["Hello", "we're"]
    (tmp_path / "m.xml").write_text(
        '<root><meeting observation="X1a"><speaker nxt_agent="A" channel="2" global_name="FEE1"/>'
        '<speaker nxt_agent="B" channel="0" global_name="MEE2"/></meeting></root>'
    )
    sp = read_speakers(tmp_path / "m.xml", "X1a")
    assert sp["A"].channel == 2 and sp["B"].global_name == "MEE2"
