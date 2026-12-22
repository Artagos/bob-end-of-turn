"""ASR + fusion utilities. No model download: faster-whisper is replaced by a fake."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from turntaking import asr
from turntaking import fusion as FU


class FakeWhisper:
    def __init__(self, segments):
        self.segments, self.calls = segments, []

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        return iter(self.segments), SimpleNamespace(language="en")


def seg(text, lp=-0.3, nsp=0.1, ntok=5):
    return SimpleNamespace(text=text, avg_logprob=lp, no_speech_prob=nsp, tokens=list(range(ntok)))


def test_transcriber_uses_bobs_options_and_summarises():
    fake = FakeWhisper([seg(" Hello there.", -0.2, 0.1, 3), seg(" How are you?", -0.6, 0.3, 1)])
    out = asr.Transcriber(model=fake).transcribe(np.zeros(16000, dtype=np.float32))
    assert out["asr_text"] == "Hello there. How are you?"
    assert out["avg_logprob"] == pytest.approx((-0.2 * 3 - 0.6) / 4)
    assert out["no_speech_prob"] == pytest.approx(0.2)
    assert out["n_tokens"] == 4 and out["seconds"] >= 0
    kw = fake.calls[0]
    assert kw["language"] == "en" and kw["beam_size"] == 1 and kw["vad_filter"] is False
    assert kw["without_timestamps"] and kw["condition_on_previous_text"] is False
    c = asr.AsrConfig()
    assert (c.model, c.device, c.compute_type) == ("small", "cpu", "int8")


def test_transcriber_empty():
    out = asr.Transcriber(model=FakeWhisper([])).transcribe(np.zeros(100))
    assert out["asr_text"] == "" and np.isnan(out["avg_logprob"]) and out["n_tokens"] == 0


def test_normalize_and_wer():
    assert asr.normalize("Mm-hmm, I've got 2 OK?") == "mmhmm i've got two okay"
    assert asr.normalize("Um, so uh yes", drop_fillers=True) == "so yes"
    assert asr.strip_punct("Yes. So, what?") == "Yes So what"
    r = asr.wer(["the cat sat", "hello", ""], ["the cat sat", "yellow", "noise word"])
    assert r["ref_words"] == 4 and r["sub"] == 1 and r["ins"] == 2
    assert r["wer"] == pytest.approx(3 / 4)


def test_window_reference():
    W = SimpleNamespace
    words = [W(start=0.0, end=0.4, text="a"), W(start=1.0, end=1.2, text="b"), W(start=7.9, end=8.3, text="c")]
    assert asr.window_reference(words, 0.5, 8.0) == "b"
    assert asr.window_reference(words, 0.0, 9.0) == "a b c"


def test_run_cache_resumes(tmp_path):
    path = tmp_path / "asr" / "x.parquet"
    calls = []

    def many(jobs):
        calls.append(len(jobs))
        return [{"id": i, "asr_text": f"t{i}", "avg_logprob": -0.1, "no_speech_prob": 0.0, "seconds": 0.5,
                 "n_tokens": 2} for i, _ in jobs]

    jobs = [(f"s:{k}", f"p{k}") for k in range(5)]
    asr.run_cache(jobs[:3], path, many, chunk=2, log=lambda s: None)
    out = asr.run_cache(jobs, path, many, chunk=2, log=lambda s: None)
    assert calls == [2, 1, 2] and sorted(out["id"]) == sorted(j[0] for j in jobs)
    assert list(out.columns) == asr.ASR_COLUMNS


def test_text_features_punct_and_tokens():
    df = FU.text_frame(pd.Series(["So what do you think?", "and then", ""]), punct=True)
    assert df.loc[0, "ends_qmark"] == 1 and df.loc[1, "ends_nopunct"] == 1
    assert df.loc[0, "n_words"] == 5 and df.loc[1, "last_is_conj"] == 1
    assert "has_text" not in df.columns and np.isnan(df.loc[2, "n_words"])  # has_text: no information, dropped
    nop = FU.text_frame(pd.Series(["So what do you think?"]), punct=False)
    assert not set(FU.PUNCT_FEATURES) & set(nop.columns)  # no punctuation leaks into the no-punct view
    assert "?" not in FU.text_tokens("Really?", punct=False)
    assert "__end1_?" in FU.text_tokens("Really?", punct=True).split()


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    texts = pd.Series(np.where(y == 1, "that's it okay", "and then we") + " " + rng.choice(["a", "b"], n))
    groups = np.repeat(np.arange(20), n // 20)
    return texts, y, groups


def test_text_scorer_and_oof():
    texts, y, groups = _toy()
    auc, C, s = FU.fit_text_scorer(texts[:300], y[:300], texts[300:], y[300:], punct=False, Cs=(1.0,))
    assert auc > 0.95
    oof = FU.oof_scores(texts, y, groups, punct=False, C=1.0)
    assert not np.isnan(oof).any() and ((oof > 0.5) == y).mean() > 0.95


def test_late_fusion_oof_and_test():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    scores = pd.DataFrame({"a": np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, .2, 300), 0, 1),
                           "b": rng.uniform(0, 1, 300)})
    oof, pt, m = FU.late_fusion(scores, y, np.repeat(np.arange(10), 30), scores.iloc[:50])
    assert oof.shape == (300,) and pt.shape == (50,) and not np.isnan(oof).any()
    assert abs(m.coef_[0][0]) > abs(m.coef_[0][1])


def _ops():
    # 2 shifts, 3 holds. pause_ms of holds: 250, 600, 2000
    return pd.DataFrame({"label": [1, 1, 0, 0, 0], "pause_ms": [np.nan, np.nan, 250, 600, 2000],
                         "pa": [0.9, 0.1, 0.1, 0.9, 0.1], "pt": [0.1, 0.9, 0.9, 0.1, 0.1],
                         "t_text": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0]})


def test_staged_policy():
    df = _ops()
    r = FU.staged_policy(df, [("pa", 0.5, 200.0)], 1500)
    assert r["latency_mean"] == pytest.approx((200 + 1500) / 2)
    assert r["interruption_rate"] == pytest.approx(2 / 3)  # pause 600 answered at 200; 2000 > fallback
    r = FU.staged_policy(df, [("pa", 2.0, 200.0), ("pt", 0.5, "t_text")], 1500)
    # shift 2 answered at 1000 ms; hold 250 resumed before the text arrived: no interruption
    assert r["latency_mean"] == pytest.approx((1500 + 1000) / 2)
    assert r["interruption_rate"] == pytest.approx(1 / 3)
    # a stage later than the fallback never fires
    r = FU.staged_policy(df, [("pt", 0.5, "t_text")], 700)
    assert r["latency_mean"] == 700


def test_pick_thetas_respects_budget():
    df = _ops()
    th = FU.pick_thetas(df, [("pa", 200.0), ("pt", "t_text")], 1500, max_interruptions=1 / 3)
    r = FU.staged_policy(df, [("pa", th[0], 200.0), ("pt", th[1], "t_text")], 1500)
    # both shifts by text at 1000 ms; hold 600 resumed before the text, hold 2000 is lost anyway
    assert r["interruption_rate"] <= 1 / 3 + 1e-9 and r["latency_mean"] == pytest.approx(1000)


def test_asr_budget_subset_same_examples_across_sources():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_asr

    def man(src):
        return pd.DataFrame({"id": [f"{src}:x{i}" for i in range(50)],
                             "split": ["train"] * 20 + ["val"] * 10 + ["test"] * 20})

    a = run_asr.subset(man("a"), None, {"train": 5, "test": 8})
    b = run_asr.subset(man("b"), None, {"train": 5, "test": 8})
    assert a.groupby("split").size().to_dict() == {"test": 8, "train": 5, "val": 10}
    assert list(a["id"].str[2:]) == list(b["id"].str[2:])  # same examples in every source
    assert len(run_asr.subset(man("a"), 3, {"train": 0})) == 6  # --limit and the plan combine (min)
