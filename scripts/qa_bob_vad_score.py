"""QA: score fine-tuned Smart Turn (runs/smartturn_ft/main_s0/model_fp32.onnx, CPU, batch 1) on

* ``std``    the existing AMI manifests (the headline clips), to have fp32-ONNX scores next to the
             report's torch/bf16 scores;
* ``bobvad`` the clips Bob's own Listener + TurnCapture wrote in the replays (scripts/qa_bob_vad_replay.py):
             cut at Bob-VAD onset + 200 ms;
* ``refcut`` the SAME replayed Bob-sim streams (regenerated, deterministic), cut at the AMI reference onset
             + 100/150/200/250/300 ms, processed exactly as the listener does (int16, per-frame DC removal).

Outputs runs/qa/bob_vad/preds_*.parquet. Nothing existing is touched.

    W="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 nice -n 10"
    $W uv run --no-sync python scripts/qa_bob_vad_score.py std
    $W uv run --no-sync python scripts/qa_bob_vad_score.py bobvad
    $W uv run --no-sync python scripts/qa_bob_vad_score.py refcut
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from turntaking import finetune_data as FD  # noqa: E402
from turntaking.manifest import load_audio, resolve  # noqa: E402

ONNX = PROJECT / "runs/smartturn_ft/main_s0/model_fp32.onnx"
QA = PROJECT / "data/qa/bob_vad"
OUT = PROJECT / "runs/qa/bob_vad"
SR = 16000
FRAME = 512
CUTS_MS = (100, 150, 200, 250, 300)
TEST = ["EN2002a", "EN2002b", "EN2002c", "EN2002d", "ES2004a", "ES2004b", "ES2004c", "ES2004d",
        "IS1009a", "IS1009b", "IS1009c", "IS1009d", "TS3003a", "TS3003b", "TS3003c", "TS3003d"]
VAL = ["ES2011a", "ES2011b", "ES2011c", "ES2011d", "IS1008a", "IS1008b", "IS1008c", "IS1008d",
       "TS3004a", "TS3004b", "TS3004c", "TS3004d"]

_S = None


def _init() -> None:
    global _S
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _S = (ort.InferenceSession(str(ONNX), sess_options=so, providers=["CPUExecutionProvider"]), FD.FeatureMaker())


def _run(sess, fm, wav: np.ndarray) -> float:
    return float(sess.run(None, {"input_features": fm(FD.window(wav, 0.0))[None]})[0].item())


def _score_paths(paths: list[str]) -> list[float]:
    sess, fm = _S
    return [_run(sess, fm, load_audio(p)) for p in paths]


def _score_arrays(arrs: list[np.ndarray]) -> list[float]:
    sess, fm = _S
    return [_run(sess, fm, a) for a in arrs]


def _map(ex, fn, items: list, chunk: int = 64) -> np.ndarray:
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    return np.array([v for part in ex.map(fn, parts) for v in part], float)


# ---------------------------------------------------------------------------------------------- std
def cmd_std(ex, args) -> None:
    for src, splits in (("ami_headset_bobsim", ("val", "test")), ("ami_headset", ("val", "test"))):
        out = OUT / f"preds_std_{src}.parquet"
        if out.exists():
            print(f"{out.name} exists", flush=True)
            continue
        man = pd.read_parquet(PROJECT / f"data/fusion/manifest_{src}.parquet")
        man = man[man["split"].isin(splits)].reset_index(drop=True)
        t = time.time()
        p = _map(ex, _score_paths, [str(resolve(a)) for a in man["audio_path"]])
        pd.DataFrame({"id": man["id"], "p_shift": p}).to_parquet(out, index=False)
        print(f"{out.name}: {len(man)} clips in {time.time() - t:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------- bobvad
def _speakers(meeting: str) -> dict:
    from turntaking import data_ami as A

    return A.read_speakers(PROJECT / "data/raw/ami/annotations/corpusResources/meetings.xml", meeting)


def cmd_bobvad(ex, args) -> None:
    out = OUT / "preds_bobvad.parquet"
    rows = []
    for split, ms in (("val", VAL), ("test", TEST)):
        for m in ms:
            f = QA / m / "headset_sim" / "compare_headset_sim.parquet"
            if not f.exists():
                print(f"missing {f}", flush=True)
                continue
            c = pd.read_parquet(f)
            spk = _speakers(m)
            c["split"] = split
            c["spk"] = c["human"].map(lambda h: spk[h].global_name)
            c["id"] = m + ":" + c["id"]
            rows.append(c)
    df = pd.concat(rows, ignore_index=True)
    t = time.time()
    df["p_shift"] = _map(ex, _score_paths, [str(resolve(a)) for a in df["audio_path"]])
    df.to_parquet(out, index=False)
    print(f"{out.name}: {len(df)} clips in {time.time() - t:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------- refcut
def _listener_stream(x: np.ndarray) -> np.ndarray:
    """What the listener's tap sees: PCM16 in, /32768, per-32-ms-frame mean removed."""
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    f = pcm.astype(np.float32) / 32768.0
    n = len(f) // FRAME * FRAME
    fr = f[:n].reshape(-1, FRAME)
    fr = fr - fr.mean(axis=1, keepdims=True)
    return fr.reshape(-1)


def _as_wav(seg: np.ndarray) -> np.ndarray:
    """The capture writes PCM16 (x 32767), load_audio reads / 32768."""
    return ((np.clip(seg, -1, 1) * 32767).astype(np.int16).astype(np.float32) / 32768.0)


def _clip(y: np.ndarray, end: int, start_min: int = 0) -> np.ndarray:
    start = max(end - 8 * SR, start_min, 0)
    return _as_wav(y[start:end])


def cmd_refcut(ex, args) -> None:
    import replay_capture as RC

    from turntaking import replay as R

    out = OUT / "preds_refcut.parquet"
    done = pd.read_parquet(out) if out.exists() else None
    parts = [done] if done is not None else []
    checks = []
    for split, ms in (("val", VAL), ("test", TEST)):
        if args.split and split != args.split:
            continue
        for m in ms:
            d = QA / m / "headset_sim"
            if done is not None and (done["meeting"] == m).any():
                continue
            if not (d / "compare_headset_sim.parquet").exists():
                print(f"refcut {m}: replay not finished, skipped", flush=True)
                continue
            gt = pd.read_parquet(d / "gt_headset_sim.parquet")
            cmp = pd.read_parquet(d / "compare_headset_sim.parquet")
            meet = R.load_meeting(m)
            t = time.time()
            for human in sorted(gt["human"].unique()):
                g = gt[(gt["human"] == human) & gt["eligible"]].reset_index(drop=True)
                x, _ = RC._bob_sim(RC._audio(m, f"Headset-{meet.speakers[human].channel}"), f"{m}:{human}",
                                   [(s.start, s.end) for s in meet.spurts[human]])
                y = _listener_stream(x)
                # determinism check against 3 clips Bob's capture wrote for this person
                ch = cmp[cmp["human"] == human].head(3)
                for r in ch.itertuples():
                    ref = load_audio(resolve(r.audio_path))
                    on = int(round(r.t * SR))
                    best = min(np.abs(_clip(y, on + k + 3200)[-len(ref):] - ref).max() if len(_clip(y, on + k + 3200)) >= len(ref) else 9
                               for k in range(-16, 17))
                    checks.append({"meeting": m, "human": human, "max_abs_diff": best})
                jobs, meta = [], []
                for r in g.itertuples():
                    on = int(round(r.t * SR))
                    for c in CUTS_MS:
                        jobs.append(_clip(y, on + c * SR // 1000))
                        meta.append((r.Index, c))
                p = _map(ex, _score_arrays, jobs, chunk=32)
                res = pd.DataFrame(meta, columns=["row", "cut_ms"])
                res["p_shift"] = p
                cols = ["meeting", "speaker", "speaker_letter", "onset", "label", "pause_ms", "gap_ms", "next_other_ms",
                        "reason", "found", "detectable", "ideal_label"]
                res = res.join(g[cols], on="row").drop(columns="row")
                res["split"] = split
                parts.append(res)
                del x, y, jobs
            pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
            print(f"refcut {m}: {time.time() - t:.0f} s; checks {checks[-4:]}", flush=True)
    pd.DataFrame(checks).to_csv(OUT / "refcut_determinism.csv", index=False, mode="a",
                                header=not (OUT / "refcut_determinism.csv").exists())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["std", "bobvad", "refcut"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        {"std": cmd_std, "bobvad": cmd_bobvad, "refcut": cmd_refcut}[args.cmd](ex, args)


if __name__ == "__main__":
    main()
