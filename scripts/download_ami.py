"""Download AMI annotations + audio (Array1-01 and all headsets) for the meetings in turntaking.data_ami.

    uv run python scripts/download_ami.py                 # everything in AMI_MEETINGS
    uv run python scripts/download_ami.py ES2002b IS1009b  # some meetings

Audio is fetched as WAV from the AMI mirror and stored as FLAC (lossless, ~half the size) under
data/raw/ami/audio/<meeting>/<meeting>.<channel>.flac. The mirror often answers 503: curl retries with
backoff. Annotations: data/raw/ami/annotations (ami_public_manual_1.6.2.zip, unzipped).
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turntaking.data_ami import AMI_MEETINGS  # noqa: E402

RAW = ROOT / "data/raw/ami"
ANN_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.{ch}.wav"


def curl(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    cmd = ["curl", "-sS", "-f", "-L", "--retry", "20", "--retry-all-errors", "--retry-delay", "30", "--retry-max-time", "1800",
           "--connect-timeout", "30", "-m", "1800", "-C", "-", "-o", str(tmp), url]
    for attempt in range(5):
        r = subprocess.run(cmd)
        if r.returncode == 0:
            tmp.rename(out)
            return
        print(f"  curl exit {r.returncode} for {url} (attempt {attempt + 1})", flush=True)
    raise RuntimeError(f"download failed: {url}")


def annotations() -> Path:
    d = RAW / "annotations"
    z = d / "ami_public_manual_1.6.2.zip"
    if not z.exists():
        curl(ANN_URL, z)
    if not (d / "words").exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(d)
    return d


def wav_to_flac(wav: Path, flac: Path) -> None:
    tmp = flac.with_suffix(".tmp.flac")
    with sf.SoundFile(wav) as src:
        assert src.samplerate == 16000 and src.channels == 1, (wav, src.samplerate, src.channels)
        with sf.SoundFile(tmp, "w", samplerate=16000, channels=1, subtype="PCM_16", format="FLAC") as dst:
            for block in src.blocks(blocksize=16000 * 60, dtype="int16"):
                dst.write(block)
    tmp.rename(flac)
    wav.unlink()


def channels_for(meeting: str, ann: Path) -> list[str]:
    from turntaking.data_ami import read_speakers

    spk = read_speakers(ann / "corpusResources/meetings.xml", meeting)
    return ["Array1-01"] + [f"Headset-{s.channel}" for s in sorted(spk.values(), key=lambda s: s.channel)]


def meeting_audio(meeting: str, ann: Path) -> None:
    d = RAW / "audio" / meeting
    for ch in channels_for(meeting, ann):
        flac = d / f"{meeting}.{ch}.flac"
        if flac.exists():
            continue
        wav = d / f"{meeting}.{ch}.wav"
        if not wav.exists():
            print(f"{meeting} {ch}: downloading", flush=True)
            curl(AUDIO_URL.format(m=meeting, ch=ch), wav)
        wav_to_flac(wav, flac)
        print(f"{meeting} {ch}: {flac.stat().st_size / 1e6:.0f} MB flac", flush=True)


def main(argv: list[str]) -> None:
    ann = annotations()
    meetings = argv or [m for ms in AMI_MEETINGS.values() for m in ms]
    for m in meetings:
        meeting_audio(m, ann)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
