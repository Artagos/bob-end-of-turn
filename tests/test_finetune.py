"""Fine-tuning utilities: training tables, audio window, torch port of Smart Turn (CPU only, no data files)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turntaking import finetune_data as FD


def _ami(source: str, n: int = 20, leaky=(3, 7)) -> pd.DataFrame:
    keys = [f"M1_A_{i:04d}" for i in range(n)]
    df = pd.DataFrame({
        "id": [f"{source}:{k}" for k in keys], "source": source,
        "split": ["train"] * (n - 4) + ["val"] * 4, "audio_path": [f"data/clips/{source}/{k}.wav" for k in keys],
        "label": [i % 4 == 0 for i in range(n)], "pause_ms": 500.0, "decision_ms": 200.0,
        "speaker": ["S1"] * (n - 4) + ["S2"] * 4, "session": "M1", "language": "en", "text": "",
        "next_other_ms": [100.0 if i in leaky else 5000.0 for i in range(n)],
    })
    df["label"] = df["label"].astype(int)
    if source.endswith("bobsim"):  # simulate_bob.py: id = <out>:<orig id>, orig_id kept
        df["orig_id"] = [f"ami_headset:{k}" for k in keys]
        df["id"] = [f"{source}:ami_headset:{k}" for k in keys]
    return df


def _st(source: str, n: int, split: str = "train") -> pd.DataFrame:
    ids = [f"u{i:03d}" for i in range(n)]
    df = pd.DataFrame({
        "id": [f"smartturn:{u}" for u in ids], "source": "smartturn", "split": split,
        "audio_path": [f"data/clips/smartturn/{u}.wav" for u in ids], "label": np.arange(n) % 2,
        "pause_ms": np.nan, "decision_ms": np.linspace(0, 900, n), "speaker": "", "session": "",
        "language": "en", "text": "",
    })
    if source != "smartturn":
        df["orig_id"], df["id"], df["source"] = df["id"], [f"{source}:{i}" for i in df["id"]], source
    return df


@pytest.fixture
def manifests(tmp_path):
    for s in FD.AMI_TRAIN_SOURCES:
        _ami(s).to_parquet(tmp_path / f"{s}.parquet", index=False)
    _st("smartturn", 40).to_parquet(tmp_path / "smartturn.parquet", index=False)
    _st("smartturn_bobsim_train", 10).to_parquet(tmp_path / "smartturn_bobsim_train.parquet", index=False)
    return tmp_path


def test_ami_table_drops_leak_and_groups_channels(manifests):
    tab = FD.ami_table("train", manifests=manifests)
    assert len(tab) == 3 * (16 - 2)  # 16 train pauses, 2 leaky, x3 channels
    assert tab.groupby("pause")["source"].nunique().eq(3).all()
    sub = FD.sample_pauses(tab, 5, seed=0)
    assert sub["pause"].nunique() == 5 and len(sub) == 15
    assert sub.equals(FD.sample_pauses(tab, 5, seed=0))  # deterministic
    assert set(FD.sample_pauses(tab, 5, seed=1)["pause"]) != set(sub["pause"])
    assert len(FD.sample_pauses(tab, None, 0)) == len(tab) == len(FD.sample_pauses(tab, 999, 0))


def test_training_table_mix(manifests):
    tab = FD.training_table(n_ami=4, st_ratio=1.0, seed=0, manifests=manifests)
    ami, st = tab[tab["kind"] == "ami"], tab[tab["kind"] == "smartturn"]
    assert len(ami) == 12 and len(st) == 12
    assert (st["source"] == "smartturn_bobsim_train").sum() == 6  # half Bob-sim
    sim_orig = {i.split(":", 1)[1] for i in st.loc[st["source"] != "smartturn", "id"]}
    assert not sim_orig & set(st.loc[st["source"] == "smartturn", "id"])  # a pause appears once
    assert (st["cut_ms"] >= 0).all() and (ami["cut_ms"] == 0).all()
    assert tab["id"].is_unique
    assert FD.training_table(n_ami=4, st_ratio=0, manifests=manifests)["kind"].eq("ami").all()


def test_trim_and_window():
    df = pd.DataFrame({"decision_ms": [0.0, 150.0, 200.0, 950.0]})
    assert FD.trim_cut_ms(df).tolist() == [0, 0, 0, 750]
    x = np.arange(1, 16001, dtype=np.float32)  # 1 s
    w = FD.window(x, cut_ms=250)
    assert len(w) == 8 * 16000 and w[-1] == 12000 and (w[: 7 * 16000 + 4000] == 0).all()
    long = np.ones(10 * 16000, dtype=np.float32)
    assert len(FD.window(long)) == 8 * 16000
    assert FD.pos_weight(np.array([1, 0, 0, 0])) == pytest.approx(3.0)


def test_torch_port_loads_its_own_onnx_export(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from turntaking.models.smartturn_torch import SmartTurnTorch, export_onnx, load_onnx_weights

    torch.manual_seed(0)
    a, b = SmartTurnTorch().eval(), SmartTurnTorch().eval()
    with torch.no_grad():  # no two identical tensors (zero biases, unit norms): the exporter would merge them
        for t in a.parameters():
            t.add_(0.01 * torch.randn_like(t))
    path = export_onnx(a, tmp_path / "m.onnx")
    load_onnx_weights(b, path)
    x = torch.randn(2, 80, 800)
    with torch.no_grad():
        assert a(x).shape == (2,)
        assert torch.allclose(a(x), b(x), atol=1e-5)
    import onnxruntime as ort

    p = ort.InferenceSession(str(path)).run(None, {"input_features": x.numpy()})[0]
    assert p.shape == (2, 1) and np.allclose(p[:, 0], torch.sigmoid(a(x)).detach().numpy(), atol=1e-4)
