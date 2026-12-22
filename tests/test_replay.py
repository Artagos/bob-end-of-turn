"""Turn-capture dry run: ground truth and matching (turntaking.replay, scripts/replay_capture.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from turntaking import data_ami as A
from turntaking import replay as R


def spurt(spk, s, e, bc=False):
    return A.Spurt(spk, s, e, ("yeah",) if bc else ("word",), bc)


def meeting(spurts: dict[str, list[A.Spurt]]) -> R.Meeting:
    """Pauses derived the same way as the corpus (derive_pauses), from the given spurts."""
    words = {s: [A.Word(x.start, x.end, w) for x in ss for w in x.words] for s, ss in spurts.items()}
    speech = {s: [(x.start, x.end) for x in ss] for s, ss in spurts.items()}
    pauses = pd.DataFrame([vars(p) for p in A.derive_pauses(words, speech, "M")])
    pauses["speaker_letter"] = pauses["speaker"]
    speakers = {s: A.SpeakerInfo(s, i, f"G{s}") for i, s in enumerate(spurts)}
    return R.Meeting("M", speakers, words, spurts, pauses)


def test_match_is_one_to_one_and_closest_first():
    rec = np.array([1.00, 1.05, 5.0, 9.0])
    gt = np.array([1.04, 4.85, 9.2])
    assert R.match(rec, gt, 0.1) == [(1, 0)]          # 1.05 is closer to 1.04 than 1.00 is
    assert R.match(rec, gt, 0.2) == [(1, 0), (2, 1), (3, 2)]
    assert R.match(np.array([]), gt) == []


def test_kappa_and_confusion():
    y = pd.Series([0, 0, 1, 1])
    assert R.kappa(y, y) == 1.0
    assert math.isclose(R.kappa(y, pd.Series([0, 1, 0, 1])), 0.0)
    c = R.confusion(y, pd.Series([0, 1, 1, 1]))
    assert c.loc["hold", "hold"] == 1 and c.loc["hold", "shift"] == 1 and c.loc["shift", "shift"] == 2


def test_ground_truth_array_any_voice_is_a_hold():
    # A talks, pauses 0.5 s, B answers (floor taken: an AMI shift), A talks again later
    m = meeting({"A": [spurt("A", 0, 2), spurt("A", 6, 8)], "B": [spurt("B", 2.5, 4)]})
    gt = R.ground_truth(m, "array").set_index(["speaker", "onset"])
    a = gt.loc[("A", 2.0)]
    assert a.label == 1 and a.reason == "floor_taken"
    assert a.ideal_label == 0 and math.isclose(a.ideal_ms, 500)   # a voice within 3 s: the recorder says hold
    assert a.detectable and a.eligible
    b = gt.loc[("B", 4.0)]                                       # nobody for 2 s, then A: hold for the recorder
    assert b.ideal_label == 0 and math.isclose(b.ideal_ms, 2000)
    assert gt.loc[("A", 8.0)].ideal_label == 1                    # nothing after: shift


def test_ground_truth_headset_sim_others_are_bob():
    # A pauses; B (= Bob) starts 0.1 s in (no example possible), later A pauses and resumes before Bob
    m = meeting({"A": [spurt("A", 0, 2), spurt("A", 5, 6), spurt("A", 6.8, 8)],
                 "B": [spurt("B", 2.1, 4), spurt("B", 6.3, 6.5, bc=True), spurt("B", 9, 10)]})
    gt = R.ground_truth(m, "headset_sim", "A").set_index("onset")
    assert set(gt.index) == {2.0, 6.0, 8.0}                      # only the human's pauses
    assert not gt.loc[2.0].detectable                             # Bob talks inside the decision window
    assert gt.loc[6.0].ideal_label == 0 and math.isclose(gt.loc[6.0].ideal_ms, 800)  # a backchannel isn't Bob
    assert gt.loc[8.0].ideal_label == 1                           # Bob answers at 9 s
    assert R.robot_intervals(m, "A") == [(2.1, 4), (9, 10)]


def test_compare_marks_matches_and_misses():
    m = meeting({"A": [spurt("A", 0, 2), spurt("A", 2.6, 6)], "B": [spurt("B", 10, 12)]})
    gt = R.ground_truth(m, "array")
    rec = pd.DataFrame({"id": ["bob:1", "bob:2", "bob:3", "bob:4"], "t": [2.05, 4.0, 6.25, 8.0],
                        "label": [0, 0, 0, 1]})
    out = R.compare(rec, gt, m).set_index("id")
    assert out.loc["bob:1", "matched"] and out.loc["bob:1", "gt_label"] == 0
    assert math.isclose(out.loc["bob:1", "gt_pause_ms"], 600)
    assert out.loc["bob:2", "miss_kind"] == "in_speech"           # AMI says A is talking at 4 s
    assert out.loc["bob:3", "miss_kind"] == "late"                # 250 ms after A's onset at 6 s
    assert out.loc["bob:4", "miss_kind"] == "in_silence"
    found = R.recall(gt, rec)
    assert found.sum() == 1


def test_word_list_is_sorted_with_global_names():
    m = meeting({"A": [spurt("A", 3, 4)], "B": [spurt("B", 1, 2)]})
    assert R.word_list(m) == [(1, 2, "word", "GB"), (3, 4, "word", "GA")]
    assert R.word_list(m, ["A"]) == [(3, 4, "word", "GA")]
