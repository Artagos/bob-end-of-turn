import numpy as np
import pandas as pd
import pytest

from turntaking.eval import metrics as M
from turntaking.eval.__main__ import main as eval_main


def toy():
    # 2 shifts, 3 holds (pause 300, 1000, 2000 ms), 1 hold with unknown pause.
    return pd.DataFrame({
        "id": [f"t:{i}" for i in range(6)],
        "label": [1, 1, 0, 0, 0, 0],
        "p_shift": [0.9, 0.2, 0.8, 0.1, 0.1, 0.9],
        "pause_ms": [np.nan, np.nan, 300, 1000, 2000, np.nan],
        "decision_ms": [200.0] * 6,
    })


def test_policy_by_hand():
    r = M.policy(toy(), theta=0.5, fallback_ms=700)
    assert r["latency_mean"] == pytest.approx((200 + 700) / 2)
    assert r["latency_median"] == pytest.approx(450)
    # hold 300 answered early (300 > 200: interrupted); 1000 and 2000 hit the 700 fallback: both interrupted
    assert r["interruption_rate"] == pytest.approx(3 / 3)
    assert r["n_hold_scored"] == 3 and r["n_hold_unknown"] == 1
    assert r["early_answer_holds"] == pytest.approx(2 / 4)
    r = M.policy(toy(), theta=0.5, fallback_ms=1500)
    assert r["interruption_rate"] == pytest.approx(2 / 3)  # 300 (early) and 2000 (fallback)


def test_timer_is_always_wait_policy():
    t = M.timer(toy(), 1500)
    assert t["latency_mean"] == 1500
    assert t["interruption_rate"] == pytest.approx(1 / 3)  # only the 2000 ms pause
    assert M.timer(toy(), 3000)["interruption_rate"] == 0


def test_curve_endpoints_and_monotonic():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"label": y, "p_shift": np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1),
                       "pause_ms": np.where(y == 0, rng.uniform(250, 3000, n), np.nan), "decision_ms": 200.0})
    c = M.curve(df, 700).sort_values("theta")
    assert c["latency_mean"].iloc[0] == 200  # θ=0: always answer at the decision point
    assert c["interruption_rate"].iloc[0] == 1.0
    assert c["latency_mean"].iloc[-1] == 700  # θ>1: the plain 700 ms timer
    assert c["interruption_rate"].iloc[-1] == pytest.approx(M.timer(df, 700)["interruption_rate"])
    assert c["latency_mean"].is_monotonic_increasing
    budget = M.timer(df, 700)["interruption_rate"]
    theta = M.theta_for_budget(df, 700, budget)
    assert M.policy(df, theta, 700)["interruption_rate"] <= budget + 1e-12


def test_classification_metrics():
    c = M.classification(np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9]), threshold=0.5)
    assert c["auc"] == pytest.approx(0.75)
    assert c["bal_acc"] == pytest.approx(0.5)
    assert c["f1_shift"] == pytest.approx(0.5)
    assert M.best_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) > 0.2


def test_eval_cli(synth_root, tmp_path):
    man = pd.read_parquet(synth_root / "data/manifests/synth.parquet")
    rng = np.random.default_rng(1)
    preds = []
    for name, noise in (("good", 0.3), ("random", 1.0)):
        p = np.clip(man["label"] * (1 - noise) + rng.random(len(man)) * noise, 0, 1)
        path = tmp_path / f"{name}__synth.parquet"
        pd.DataFrame({"id": man["id"], "p_shift": p}).to_parquet(path)
        preds += ["--preds", str(path)]
    out = tmp_path / "eval_synth.md"
    eval_main(["--manifest", str(synth_root / "data/manifests/synth.parquet"), *preds, "--out", str(out)])
    text = out.read_text()
    assert "| good |" in text and "| random |" in text and "timer 700 ms" in text
    assert out.with_suffix(".png").stat().st_size > 10_000


def test_bootstrap_by_group():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(0, 1, 300)})
    lo, hi = M.bootstrap(df, lambda d: d["x"].mean(), pd.Series(np.repeat(np.arange(30), 10)), n=200)[:, 0]
    assert lo < df["x"].mean() < hi and hi - lo < 1


def test_eval_cli_filters_and_ci(synth_root, tmp_path):
    man = pd.read_parquet(synth_root / "data/manifests/synth.parquet")
    man["next_other_ms"] = np.where(np.arange(len(man)) % 10 == 0, 100.0, 5000.0)  # 10% "leaky" clips
    man["reason"] = np.where(man["label"] == 1, np.where(np.arange(len(man)) % 3, "floor_taken", "timeout"), "resume")
    mpath = tmp_path / "synth.parquet"
    man.to_parquet(mpath)
    ppath = tmp_path / "m__synth.parquet"
    p = np.clip(man["label"] * 0.5 + 0.5 * np.random.default_rng(0).random(len(man)), 0, 1)
    pd.DataFrame({"id": man["id"], "p_shift": p}).to_parquet(ppath)
    out = tmp_path / "e.md"
    eval_main(["--manifest", str(mpath), "--preds", str(ppath), "--out", str(out), "--drop-leak",
               "--query", "reason != 'floor_taken'", "--bootstrap", "50"])
    text = out.read_text()
    assert "Dropped 12 examples" in text and "Subset" in text and "–" in text
