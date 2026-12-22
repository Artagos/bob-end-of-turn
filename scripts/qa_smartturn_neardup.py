"""Q8 follow-up: near-duplicate search between Smart Turn test (en/es) and train+val, on 50 ms log-energy
envelopes of the last 4 s of each clip; candidates verified by waveform correlation. Writes runs/qa/q8_neardup.*"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from qa_common import OUT, ROOT  # noqa: E402

N = 80  # frames of 50 ms = last 4 s


def env(path):
    x, sr = sf.read(str(ROOT / path), dtype="float32")
    x = x[-N * 800:]
    if len(x) < N * 800:
        x = np.pad(x, (N * 800 - len(x), 0))
    e = 10 * np.log10((x.reshape(N, 800) ** 2).mean(1) + 1e-8)
    return e.astype(np.float32)


def corr(pair):
    a, b = pair
    xa, _ = sf.read(str(ROOT / a), dtype="float32")
    xb, _ = sf.read(str(ROOT / b), dtype="float32")
    n = min(len(xa), len(xb), 64000)
    return float(np.corrcoef(xa[-n:], xb[-n:])[0, 1])


def main():
    m = pd.read_parquet(ROOT / "data" / "manifests" / "smartturn.parquet")
    m = m[(m.split != "test") | m.language.isin(["en", "es"])].reset_index(drop=True)
    with Pool(8) as p:
        E = np.stack(p.map(env, m.audio_path, chunksize=200))
    E = E - E.mean(1, keepdims=True)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
    te = np.flatnonzero(m.split == "test")
    tr = np.flatnonzero(m.split != "test")
    best_s, best_j = np.zeros(len(te)), np.zeros(len(te), int)
    for k in range(0, len(te), 1000):
        S = E[te[k:k + 1000]] @ E[tr].T
        best_j[k:k + 1000] = tr[S.argmax(1)]
        best_s[k:k + 1000] = S.max(1)
    cand = np.flatnonzero(best_s > 0.97)
    pairs = [(m.audio_path[te[i]], m.audio_path[best_j[i]]) for i in cand]
    with Pool(8) as p:
        cs = p.map(corr, pairs)
    res = pd.DataFrame({"test_id": m.id[te[cand]].to_numpy(), "train_id": m.id[best_j[cand]].to_numpy(),
                        "env_sim": best_s[cand], "wave_corr": cs,
                        "dataset": m.dataset[te[cand]].to_numpy(), "label_test": m.label[te[cand]].to_numpy(),
                        "label_train": m.label[best_j[cand]].to_numpy()})
    res.to_csv(OUT / "q8_neardup.csv", index=False)
    dup = res[res.wave_corr > 0.9]
    out = {"test_en_es": int(len(te)), "train_val": int(len(tr)), "candidates_env_sim_gt_0.97": int(len(cand)),
           "near_duplicates_wave_corr_gt_0.9": int(len(dup)), "share_of_en_es_test": len(dup) / len(te),
           "by_dataset": dup.dataset.value_counts().to_dict(),
           "label_agree": float((dup.label_test == dup.label_train).mean()) if len(dup) else None,
           "env_sim_quantiles": np.quantile(best_s, [0.5, 0.9, 0.99, 0.999]).tolist()}
    (OUT / "q8_neardup.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
