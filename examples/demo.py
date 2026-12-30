"""Six seconds of geometric footage with a separate, invented transcript."""

import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = Path("output")
out.mkdir(exist_ok=True)
clip = out / "squares.mp4"
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "lavfi",
        "-i",
        (
            "color=c=0x14213d:s=360x640:r=30:d=6,"
            "drawbox=x=100:y=210:w=160:h=160:c=0xee7652:t=fill:enable='lt(t,2)',"
            "drawbox=x=100:y=210:w=160:h=160:c=0xffbe55:t=fill:enable='between(t,2,4)',"
            "drawbox=x=100:y=210:w=160:h=160:c=0x418dff:t=fill:enable='gte(t,4)'"
        ),
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=stereo:d=6",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        str(clip),
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable,
        str(here.parent / "scripts" / "takes.py"),
        str(clip),
        "--script",
        str(here / "lines.txt"),
        "--transcript",
        str(here / "phrases.json"),
        "--out",
        str(out / "review"),
    ],
    check=True,
)
