"""QA: replay AMI meetings through Bob's real Listener + TurnCapture (headset_sim) and KEEP the clips.

Independent check, nothing existing is modified. Re-uses scripts/replay_capture.py (replay_one,
compare_condition) but: one work folder per meeting (data/qa/bob_vad/<meeting>/), clips kept, no
classical scoring, no report writing into reports/. Scoring is done by scripts/qa_bob_vad_score.py.

    W="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 nice -n 10"
    $W uv run --no-sync python scripts/qa_bob_vad_replay.py --meetings ES2004a,ES2004b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import replay_capture as RC  # noqa: E402

OUT = PROJECT / "data/qa/bob_vad"
COND = "headset_sim"


def one_meeting(meeting: str) -> None:
    from turntaking import data_bob as B

    base = OUT / meeting
    d = base / COND
    cap_root = d / "capture"
    info_f = d / "runs.json"
    if (d / f"compare_{COND}.parquet").exists():
        print(f"{meeting}: done already", flush=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    infos = json.loads(info_f.read_text()) if info_f.exists() else []
    done = {(i["meeting"], i["human"]) for i in infos}
    args = argparse.Namespace(tmp=str(base), no_text=False, brain_python=str(REPO / ".venv/bin/python"), config=None)
    meetings: dict = {}
    for k, (m, human) in enumerate(RC._jobs(COND, [meeting])):
        if (m, human) in done:
            continue
        t = time.time()
        info = RC.replay_one(args, COND, k, m, human, cap_root, meetings)
        info["wall_s"] = round(time.time() - t, 1)
        infos.append(info)
        info_f.write_text(json.dumps(infos, indent=1))
    RC.compare_condition(base, COND, meetings)
    man = B.build(cap_root, PROJECT)
    print(f"{meeting}: {len(man)} recorder pauses", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meetings", required=True)
    a = ap.parse_args()
    for m in a.meetings.split(","):
        one_meeting(m)


if __name__ == "__main__":
    main()
