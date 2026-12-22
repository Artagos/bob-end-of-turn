"""Q8: could Smart Turn train and test overlap? Hash every converted clip (full PCM, and the last 1 s of audio
before the trailing silence) and compare across splits. Writes runs/qa/q8_hashes.parquet and q8.json."""
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from qa_common import OUT, ROOT  # noqa: E402


def job(args):
    i, path, trail_ms = args
    x, sr = sf.read(str(ROOT / path), dtype="int16")
    full = hashlib.sha1(x.tobytes()).hexdigest()
    end = len(x) - int(round((trail_ms if np.isfinite(trail_ms) else 0) / 1000 * sr))
    seg = x[max(0, end - sr):max(0, end)]
    ok = len(seg) >= sr // 2 and (np.abs(seg) > 64).mean() > 0.3
    tail = hashlib.sha1(seg.tobytes()).hexdigest() if ok else ""
    # coarse fingerprint robust to tiny offsets: rms envelope (50 ms frames) of that segment, quantised
    if ok:
        fr = seg[: len(seg) // 800 * 800].astype(np.float32).reshape(-1, 800)
        env = np.round(10 * np.log10((fr ** 2).mean(1) + 1)).astype(np.int8)
        coarse = hashlib.sha1(env.tobytes()).hexdigest()
    else:
        coarse = ""
    return i, full, tail, coarse, len(x) / sr


def main():
    m = pd.read_parquet(ROOT / "data" / "manifests" / "smartturn.parquet")
    jobs = list(zip(range(len(m)), m.audio_path, m.trailing_silence_ms.astype(float)))
    with Pool(8) as p:
        res = sorted(p.imap_unordered(job, jobs, chunksize=200))
    h = pd.DataFrame(res, columns=["i", "full", "tail", "coarse", "dur"])
    m = m.reset_index(drop=True).join(h.set_index("i"))
    m[["id", "split", "dataset", "label", "language", "full", "tail", "coarse", "dur"]].to_parquet(OUT / "q8_hashes.parquet")
    out = {"n": len(m), "split_counts": m.split.value_counts().to_dict()}
    tr = m[m.split.isin(["train", "val"])]
    te = m[m.split == "test"]
    for col in ["full", "tail", "coarse"]:
        a = m[m[col] != ""]
        trs, tes = set(tr[col]) - {""}, set(te[col]) - {""}
        common = trs & tes
        te_hit = te[te[col].isin(common)]
        out[col] = {"usable": int(len(a)), "dup_within_test": int(te[col][te[col] != ""].duplicated().sum()),
                    "dup_within_train": int(tr[col][tr[col] != ""].duplicated().sum()),
                    "test_clips_matching_train": int(len(te_hit)),
                    "test_share_matching_train": float(len(te_hit) / len(te)),
                    "by_dataset": te_hit.dataset.value_counts().to_dict(),
                    "label_agree_share": None}
        if len(te_hit):
            lab_tr = tr[tr[col].isin(common)].groupby(col).label.agg(lambda s: s.mode().iloc[0])
            out[col]["label_agree_share"] = float((te_hit[col].map(lab_tr) == te_hit.label).mean())
    out["id_overlap"] = int(len(set(tr.id.str.split(":").str[-1]) & set(te.id.str.split(":").str[-1])))
    (OUT / "q8.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
