"""Fine-tune Smart Turn v3.2 on AMI (+ Bob-sim) with a Smart Turn slice against forgetting.

    W="systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 nice -n 10 taskset -c 0-9"
    $W uv run python scripts/finetune_smartturn.py check                 # torch port == ONNX fp32
    $W uv run python scripts/finetune_smartturn.py bench                 # train-step speed, cuda vs cpu
    $W uv run python scripts/finetune_smartturn.py train --name main_s0 --seed 0
    $W uv run python scripts/finetune_smartturn.py train --name n500_s0 --n-ami 500 --seed 0
    $W uv run python scripts/finetune_smartturn.py train --name frozen_s0 --freeze-encoder --lr 1e-3
    $W uv run python scripts/finetune_smartturn.py predict --name main_s0      # (train does it too)
    $W uv run python scripts/finetune_smartturn.py export --name main_s0       # fp32 + int8 ONNX, agreement
    $W uv run python scripts/finetune_smartturn.py latency --onnx runs/smartturn_ft/main_s0/model_int8.onnx

Outputs: runs/smartturn_ft/<name>/{best.pt, log.csv, config.json, train_ids.txt},
data/preds/smartturn_ft_<name>__<source>.parquet (id, p_shift) for AMI val+test, smartturn val+test,
smartturn_bobsim test. Model selection: best AUC on AMI val (array + Bob-sim, leak dropped), checked
`--evals` times over the run. Initial weights: smart-turn-v3.2-gpu.onnx (fp32), see models/smartturn_torch.py.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from turntaking import finetune_data as FD  # noqa: E402
from turntaking.manifest import ROOT, load_manifest  # noqa: E402
from turntaking.models.smartturn_torch import export_onnx, load_pretrained, load_whisper_init  # noqa: E402

RUNS = ROOT / "runs/smartturn_ft"
PREDS = ROOT / "data/preds"
PRED_SOURCES = {  # source -> splits to score
    "ami_array": ("val", "test"), "ami_headset": ("val", "test"), "ami_headset_bobsim": ("val", "test"),
    "smartturn": ("val", "test"), "smartturn_bobsim": ("test",),
}
ST_SUBSET = 8000  # Smart Turn test clips scored for every run (all 31.5k + val only with --full)


def pred_table(src: str, full: bool, trim: bool = False) -> pd.DataFrame:
    """Rows to score. Smart Turn: without `full`, a fixed random 8000-clip test subset (the same pauses
    in smartturn and smartturn_bobsim), to save GPU time. `trim`: Smart Turn clips cut to at most 200 ms
    of trailing silence (Bob's decision point, as in training)."""
    if not src.startswith("smartturn") or full:
        tab = FD.eval_table(src, PRED_SOURCES[src])
    else:
        ids = FD.eval_table("smartturn", ("test",))["id"]
        keep = set(ids.iloc[np.random.default_rng(0).permutation(len(ids))[:ST_SUBSET]])
        tab = FD.eval_table(src, ("test",))
        orig = tab["id"] if src == "smartturn" else tab["id"].str.split(":", n=1).str[1]
        tab = tab[orig.isin(keep).to_numpy()].reset_index(drop=True)
    if trim and src.startswith("smartturn"):
        man = load_manifest(ROOT / f"data/manifests/{src}.parquet").set_index("id")
        tab["cut_ms"] = FD.trim_cut_ms(man.loc[tab["id"]].reset_index())
    return tab


def loader(table: pd.DataFrame, batch: int, workers: int, shuffle: bool = False, seed: int = 0) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(FD.ClipDataset(table), batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=g, drop_last=shuffle,
                      persistent_workers=False, prefetch_factor=4 if workers else None)


@torch.no_grad()
def score(model, table: pd.DataFrame, device: str, workers: int, batch: int = 16) -> np.ndarray:
    model.eval()
    out = np.zeros(len(table), dtype=np.float64)
    for x, _, idx in loader(table, batch, workers):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logit = model(x.to(device, non_blocking=True))
        p = torch.sigmoid(logit.float())
        out[idx.numpy()] = p.cpu().numpy()
    return out


def auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def val_tables(seed: int = 0) -> dict[str, pd.DataFrame]:
    ami = FD.ami_table("val", FD.AMI_VAL_SOURCES)
    st = FD.eval_table("smartturn", ("val",))
    st = st.iloc[np.random.default_rng(seed).permutation(len(st))[:1000]].reset_index(drop=True)
    return {"ami_val": ami, "st_val": st}


def device_of(arg: str) -> str:
    return "cuda" if arg == "auto" and torch.cuda.is_available() else ("cpu" if arg == "auto" else arg)


# ----------------------------------------------------------------------------------------------- check
def cmd_check(args) -> None:
    from turntaking.models.smartturn import SmartTurnV3

    table = FD.eval_table("ami_array", ("val",)).head(args.n)
    ort = SmartTurnV3(variant="gpu", intra_threads=4)
    fm = FD.FeatureMaker()
    from turntaking.manifest import load_audio

    feats = np.stack([fm(FD.window(load_audio(p))) for p in table["path"]])
    ref = np.concatenate([ort.run(feats[i:i + 1]) for i in range(len(feats))])
    ref_np = np.array([ort.predict_proba(load_audio(p)) for p in table["path"]])  # SmartTurnV3's own features
    model = load_pretrained()
    with torch.no_grad():
        mine = torch.sigmoid(model(torch.from_numpy(feats))).numpy()
    print(f"{len(table)} AMI clips: |torch - onnx fp32| max {np.abs(mine - ref).max():.2e}, "
          f"mean {np.abs(mine - ref).mean():.2e}; our features vs SmartTurnV3.features: "
          f"max |dp| {np.abs(ref - ref_np).max():.2e}")


# ----------------------------------------------------------------------------------------------- bench
def cmd_bench(args) -> None:
    x = torch.randn(args.batch, 80, 800)
    y = (torch.rand(args.batch) > 0.5).float()
    devs = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        torch.set_num_threads(args.threads)
        model = load_pretrained().to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        xb, yb = x.to(dev), y.to(dev)
        amp = dev == "cuda"
        for k in range(args.steps + 3):
            if k == 3:
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb).float(), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / args.steps
        print(f"{dev}{' bf16' if amp else ' fp32'} ({args.threads} threads): {dt * 1000:.0f} ms/step of "
              f"{args.batch} -> {args.batch / dt:.0f} clips/s")
    fm = FD.FeatureMaker()
    wav = np.random.default_rng(0).normal(0, 0.1, 8 * 16000).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(50):
        fm(wav)
    print(f"features: {(time.perf_counter() - t0) / 50 * 1000:.1f} ms/clip on 1 core")


# ----------------------------------------------------------------------------------------------- train
def cmd_train(args) -> None:
    dev = device_of(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if dev == "cpu":
        torch.set_num_threads(args.threads)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    train = FD.training_table(args.n_ami, args.st_ratio, args.seed)
    vals = val_tables()
    pw = FD.pos_weight(train["label"].to_numpy())
    steps_per_epoch = len(train) // args.batch
    total = max(args.epochs * steps_per_epoch, args.min_steps)
    eval_every = max(1, math.ceil(total / args.evals))
    cfg = vars(args) | {"device": dev, "n_train": len(train), "n_ami_clips": int((train["kind"] == "ami").sum()),
                        "n_ami_pauses": int(train.loc[train["kind"] == "ami", "pause"].nunique()),
                        "n_st_clips": int((train["kind"] == "smartturn").sum()),
                        "shift_rate": float(train["label"].mean()), "pos_weight": pw, "total_steps": total,
                        "eval_every": eval_every, "torch": torch.__version__,
                        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else ""}
    print(json.dumps(cfg, indent=1))
    (out / "train_ids.txt").write_text("\n".join(train["id"]) + "\n")

    model = (load_whisper_init(args.seed) if args.init == "whisper" else load_pretrained()).to(dev)
    if args.freeze_encoder:
        model.freeze_encoder()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warm = int(args.warmup * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    amp = dev == "cuda"

    def evaluate(step: int, loss: float) -> dict:
        row = {"step": step, "train_loss": loss, "time_s": time.time() - t0}
        for k, tab in vals.items():
            p = score(model, tab, dev, args.workers)
            row[f"{k}_auc"] = auc(tab["label"], p)
            if k == "ami_val":
                for s in FD.AMI_VAL_SOURCES:
                    m = (tab["source"] == s).to_numpy()
                    row[f"{s}_val_auc"] = auc(tab["label"][m], p[m])
        model.train()
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        return row

    t0 = time.time()
    log = [evaluate(0, float("nan"))]
    best = {"auc": log[0]["ami_val_auc"], "step": 0, "state": copy.deepcopy(model.state_dict())}
    step, run_loss, n_loss, epoch = 0, 0.0, 0, 0
    model.train()
    while step < total:
        for x, y, _ in loader(train, args.batch, args.workers, shuffle=True, seed=args.seed * 1000 + epoch):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                logit = model(x)
            loss = lossf(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.item()
            n_loss += 1
            if step % eval_every == 0 or step == total:
                row = evaluate(step, run_loss / n_loss)
                row["epoch"] = epoch
                log.append(row)
                run_loss, n_loss = 0.0, 0
                if row["ami_val_auc"] > best["auc"]:
                    best = {"auc": row["ami_val_auc"], "step": step, "state": copy.deepcopy(model.state_dict())}
            if step >= total:
                break
        epoch += 1
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    cfg |= {"best_step": best["step"], "best_ami_val_auc": best["auc"], "train_time_s": time.time() - t0}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.save(best["state"], out / "best.pt")
    print(f"best AMI val AUC {best['auc']:.4f} at step {best['step']} / {total}; {time.time() - t0:.0f} s")
    model.load_state_dict(best["state"])
    predict_torch(model, f"smartturn_ft_{args.name}", dev, args.workers, args.sources, full=False)


def load_run(name: str, dev: str = "cpu"):
    model = load_pretrained()
    model.load_state_dict(torch.load(RUNS / name / "best.pt", map_location="cpu"))
    return model.to(dev).eval()


_SESSION = None


def _ort_init(onnx_path: str) -> None:
    global _SESSION
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _SESSION = (ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"]),
                FD.FeatureMaker())


def _ort_score(jobs: list[tuple[str, float]]) -> list[float]:
    from turntaking.manifest import load_audio

    sess, fm = _SESSION
    return [float(sess.run(None, {"input_features": fm(FD.window(load_audio(p), c))[None]})[0].item())
            for p, c in jobs]


def predict_onnx(onnx_path: Path, model: str, workers: int, sources=None, full: bool = False,
                 chunk: int = 128, trim: bool = False) -> None:
    """Score every clip of the eval sources with the fp32 ONNX export, batch 1, one thread per worker
    (on this laptop much faster than the power-capped GPU or torch on CPU)."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers, initializer=_ort_init, initargs=(str(onnx_path),)) as ex:
        for src in sources or PRED_SOURCES:
            tab = pred_table(src, full, trim)
            jobs = list(zip(tab["path"], tab["cut_ms"]))
            t = time.time()
            p = np.array([v for part in ex.map(_ort_score, [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)])
                          for v in part])
            path = PREDS / f"{model}__{src}.parquet"
            pd.DataFrame({"id": tab["id"], "p_shift": p}).to_parquet(path, index=False)
            test = tab["id"].isin(FD.eval_table(src, ("test",))["id"]).to_numpy()
            print(f"{path.name}: {len(tab)} rows in {time.time() - t:.0f} s, "
                  f"test AUC {auc(tab['label'][test], p[test]):.4f}", flush=True)


def predict_torch(model, name: str, dev: str, workers: int, sources=None, full: bool = False,
                  trim: bool = False) -> None:
    """Score with the torch model (bf16 autocast on the GPU: 2.5x faster than fp32 on this power-capped GPU;
    |p - p_fp32| is checked in reports/finetune.md)."""
    for src in sources or PRED_SOURCES:
        tab = pred_table(src, full, trim)
        t = time.time()
        p = score(model, tab, dev, max(workers, 4))
        path = PREDS / f"{name}__{src}.parquet"
        pd.DataFrame({"id": tab["id"], "p_shift": p}).to_parquet(path, index=False)
        test = tab["id"].isin(FD.eval_table(src, ("test",))["id"]).to_numpy()
        print(f"{path.name}: {len(tab)} rows in {time.time() - t:.0f} s, "
              f"test AUC {auc(tab['label'][test], p[test]):.4f}", flush=True)


def cmd_predict(args) -> None:
    sfx = "_trim200" if args.trim200 else ""
    if args.device != "onnx":
        dev = device_of(args.device)
        model = load_pretrained().to(dev).eval() if args.pretrained else load_run(args.name, dev)
        name = (args.model or f"smartturn_ft_{args.name}") + sfx
        predict_torch(model, name, dev, args.workers, args.sources, full=args.full, trim=args.trim200)
        return
    if args.onnx:  # any Smart Turn-style ONNX, e.g. the pretrained fp32 model: --onnx ... --model smartturn_v3_fp32
        predict_onnx(Path(args.onnx), args.model + sfx, args.workers, args.sources, args.full, trim=args.trim200)
        return
    onnx_path = RUNS / args.name / f"{args.onnx_file}.onnx"
    if not onnx_path.exists():
        export_onnx(load_run(args.name), onnx_path)
    name = args.model or f"smartturn_ft_{args.name}" + ("" if args.onnx_file == "model_fp32" else f"_{args.onnx_file[6:]}")
    predict_onnx(onnx_path, name + sfx, args.workers, args.sources, args.full, trim=args.trim200)


# ---------------------------------------------------------------------------------------------- export
def _chunked_histogram_calibration(chunk: int = 16) -> None:
    """ORT's entropy calibrator keeps every intermediate tensor of every calibration clip in RAM (~100 MB
    per clip here; CalibMaxIntermediateOutputs is ignored by histogram calibrators) -> OOM at 6 GB.
    Its histogram collector merges across calls, so feed collect_data `chunk` clips at a time."""
    from onnxruntime.quantization.calibrate import CalibrationDataReader, HistogramCalibrater

    if getattr(HistogramCalibrater, "_chunked", False):
        return
    original = HistogramCalibrater.collect_data

    class _Chunk(CalibrationDataReader):
        def __init__(self, items):
            self.it = iter(items)

        def get_next(self):
            return next(self.it, None)

    def collect_data(self, data_reader):
        while True:
            items = []
            while len(items) < chunk and (x := data_reader.get_next()):
                items.append(x)
            if items:
                original(self, _Chunk(items))
            if len(items) < chunk:
                return

    HistogramCalibrater.collect_data = collect_data
    HistogramCalibrater._chunked = True


def cmd_export(args) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quant_pre_process, quantize_dynamic, quantize_static)

    out = RUNS / args.name
    model = load_run(args.name, "cpu")
    fp32 = out / "model_fp32.onnx"
    if not fp32.exists():
        export_onnx(model, fp32)
    # int8 as Pipecat's train.py: static QDQ, per-channel weights, entropy calibration (they use 1024 train
    # clips; default here 256: the entropy histograms cost ~3 s per clip on 6 cores)
    train = FD.training_table(None, 0.7, 0)
    calib = train.iloc[np.random.default_rng(0).permutation(len(train))[: args.calib]].reset_index(drop=True)
    fm = FD.FeatureMaker()
    from turntaking.manifest import load_audio

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib.itertuples())

        def get_next(self):
            r = next(self.it, None)
            if r is None:
                return None
            return {"input_features": fm(FD.window(load_audio(r.path), r.cut_ms))[None]}

    _chunked_histogram_calibration()
    pre = out / "model_pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_optimization=False, skip_symbolic_shape=True)
    int8 = out / "model_int8.onnx"
    if args.force or not int8.exists():
        quantize_static(str(pre), str(int8), Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibrate_method=CalibrationMethod.Entropy, op_types_to_quantize=["Conv", "MatMul", "Gemm"])
    # alternative without calibration: int8 weights, activations quantised on the fly per input
    dyn = out / "model_int8dyn.onnx"
    quantize_dynamic(str(pre), str(dyn), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gemm"])
    pre.unlink()
    # agreement with torch on held-out AMI val clips (batch 1, as Bob would run it)
    tab = FD.ami_table("val", FD.AMI_VAL_SOURCES)
    tab = tab.iloc[np.random.default_rng(1).permutation(len(tab))[: args.n_check]]
    feats = [fm(FD.window(load_audio(p)))[None] for p in tab["path"]]
    with torch.no_grad():
        ref = np.array([torch.sigmoid(model(torch.from_numpy(f))).item() for f in feats])
    for path in (fp32, int8, dyn):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        p = np.array([s.run(None, {"input_features": f})[0].item() for f in feats])
        print(f"{path.name} ({path.stat().st_size / 1e6:.1f} MB): |p - torch| max {np.abs(p - ref).max():.4f} "
              f"mean {np.abs(p - ref).mean():.4f}; AUC {auc(tab['label'], p):.4f} vs torch {auc(tab['label'], ref):.4f}")


def cmd_latency(args) -> None:
    import onnxruntime as ort

    from turntaking.manifest import load_audio

    tab = FD.eval_table("ami_headset_bobsim", ("test",))
    paths = tab["path"].sample(args.n, random_state=0).tolist()
    audios = [load_audio(p) for p in paths]
    fm = FD.FeatureMaker()
    rows = []
    for th in (1, 6):
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = th
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s = ort.InferenceSession(args.onnx, sess_options=so, providers=["CPUExecutionProvider"])
        fe, run = [], []
        for k, a in enumerate(audios):
            t0 = time.perf_counter()
            x = fm(FD.window(a))[None]
            t1 = time.perf_counter()
            s.run(None, {"input_features": x})
            t2 = time.perf_counter()
            if k >= 5:
                fe.append(t1 - t0)
                run.append(t2 - t1)
        fe, run = np.array(fe) * 1000, np.array(run) * 1000
        tot = fe + run
        rows.append({"model": Path(args.onnx).name, "threads": th, "features_ms": np.median(fe),
                     "onnx_ms": np.median(run), "total_median_ms": np.median(tot),
                     "total_p90_ms": np.percentile(tot, 90)})
    df = pd.DataFrame(rows).round(1)
    print(df.to_string(index=False))
    if args.out:
        df.to_csv(args.out, mode="a", header=not Path(args.out).exists(), index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=24)
    b = sub.add_parser("bench")
    b.add_argument("--batch", type=int, default=32)
    b.add_argument("--steps", type=int, default=5)
    b.add_argument("--threads", type=int, default=10)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--n-ami", type=int, help="AMI train pauses (x3 channel versions); default all")
    t.add_argument("--st-ratio", type=float, default=0.7, help="Smart Turn clips per AMI clip (0 = AMI only)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--freeze-encoder", action="store_true")
    t.add_argument("--init", choices=["smartturn", "whisper"], default="smartturn",
                   help="start from Smart Turn v3.2 (default) or from openai/whisper-tiny + a fresh head (ablation)")
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup", type=float, default=0.1)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--min-steps", type=int, default=600)
    t.add_argument("--evals", type=int, default=8)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--threads", type=int, default=10)
    t.add_argument("--device", default="auto")
    t.add_argument("--workers", type=int, default=2, help="data-loader workers")
    t.add_argument("--sources", nargs="*", choices=list(PRED_SOURCES), help="prediction files after training")
    pr = sub.add_parser("predict")
    pr.add_argument("--name")
    pr.add_argument("--onnx", help="score this ONNX instead of a run (needs --model)")
    pr.add_argument("--model", help="model name for the prediction files (default smartturn_ft_<name>)")
    pr.add_argument("--device", default="auto", help="auto/cuda/cpu (torch) or onnx (CPU onnxruntime, fp32)")
    pr.add_argument("--pretrained", action="store_true", help="score the pretrained weights (torch)")
    pr.add_argument("--full", action="store_true", help="all of smartturn val+test and smartturn_bobsim test")
    pr.add_argument("--trim200", action="store_true",
                    help="Smart Turn clips cut to <= 200 ms trailing silence; prediction files get a _trim200 suffix")
    pr.add_argument("--onnx-file", default="model_fp32",
                    help="with --device onnx --name: model_fp32 / model_int8 / model_int8dyn (file suffix _int8...)")
    pr.add_argument("--workers", type=int, default=8)
    pr.add_argument("--sources", nargs="*", choices=list(PRED_SOURCES))
    e = sub.add_parser("export")
    e.add_argument("--name", required=True)
    e.add_argument("--calib", type=int, default=256)
    e.add_argument("--force", action="store_true", help="redo the static int8 model if it exists")
    e.add_argument("--n-check", type=int, default=400)
    la = sub.add_parser("latency")
    la.add_argument("--onnx", required=True)
    la.add_argument("--n", type=int, default=200)
    la.add_argument("--out")
    args = ap.parse_args()
    {"check": cmd_check, "bench": cmd_bench, "train": cmd_train, "predict": cmd_predict,
     "export": cmd_export, "latency": cmd_latency}[args.cmd](args)


if __name__ == "__main__":
    main()
