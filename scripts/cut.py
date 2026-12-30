"""Build a vertical rough cut from a reviewed take selection."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("takes")
ap.add_argument("--out", required=True)
ap.add_argument("--pick")
ap.add_argument("--span", help="START-END in seconds: one stretch, no cuts inside")
ap.add_argument("--video", type=int, default=0)
ap.add_argument("--title")
ap.add_argument("--flip", action="store_true")
ap.add_argument("--plain", action="store_true")
o = ap.parse_args()
if Path(o.out).exists():
    sys.exit("Choose a new output file.")
manifest = Path(o.takes)
D = json.loads(manifest.read_text())
D["videos"] = [str((manifest.parent / v).resolve()) for v in D["videos"]]
if not all(Path(v).is_file() for v in D["videos"]):
    sys.exit("Source video missing.")
by = {f"{t['line'] + 1}.{t['n']}": t for t in D["takes"]}
pick = o.pick.split(",") if o.pick else [k for k, t in by.items() if t.get("best")]
bad = [k for k in pick if k not in by]
if bad:
    sys.exit(f"No such take: {', '.join(bad)}. Have: {', '.join(by)}")
tmp = tempfile.mkdtemp(prefix="pieces-", dir=Path(o.out).resolve().parent)
norm = lambda s: re.sub(r"[^a-z0-9']", "", s.lower())


def font(size):
    return ImageFont.load_default(size=size)


def text(p, s, size, y, box=False):
    im = Image.new("RGBA", (1080, 1920))
    d = ImageDraw.Draw(im)
    f = font(size)
    width = max(f.getlength(line) for line in s.split("\n"))
    if width > 930:
        f = font(max(1, int(size * 930 / width)))
    a = {"font": f, "anchor": "mm", "align": "center", "spacing": 14}
    if box:
        b = d.multiline_textbbox((540, y), s, **a)
        d.rounded_rectangle(
            (b[0] - 34, b[1] - 24, b[2] + 34, b[3] + 24), 26, fill=(255, 255, 255, 245)
        )
        d.multiline_text((540, y), s, fill=(15, 15, 18), **a)
    else:
        d.multiline_text(
            (540, y), s, fill="white", stroke_width=7, stroke_fill=(0, 0, 0, 235), **a
        )
    im.save(p)


if o.span:
    try:
        a, b = map(float, o.span.split("-"))
        if not 0 <= a < b < float("inf"):
            raise ValueError
    except ValueError:
        sys.exit("Expected a span with 0 <= start < end.")
    ts = sorted(
        (t for t in D["takes"] if t["v"] == o.video and t["b"] > a and t["a"] < b),
        key=lambda t: t["a"],
    )
    if not ts:
        sys.exit("No speech in that span.")
    fs = [t["face"] for t in ts if t["face"]]
    mid = [sorted(f[i] for f in fs)[len(fs) // 2] for i in range(4)] if fs else None
    ws = sorted(
        (w for t in ts for w in t["w"] if w["a"] >= a - 0.05 and w["b"] <= b + 0.05),
        key=lambda w: w["a"],
    )
    by = {"span": dict(ts[0], line=0, w=ws, parts=[[a, b]], face=mid)}
    pick = ["span"]
    D["lines"] = [" ".join(w["w"] for w in ws)]
# pieces: each take, minus any pause over 0.35 s inside it
pieces = []
for k in pick:
    t = by[k]
    ws = t["w"]
    heard = [norm(w["w"]) for w in ws]
    said = D["lines"][t["line"]].split()
    if heard == [norm(w) for w in said]:
        ws = [
            dict(w, w=s) for w, s in zip(ws, said)
        ]  # the script's spelling when the words match
    parts = [t["parts"][0][:]]
    for a, b in t["parts"][1:]:
        if a - parts[-1][1] > 0.35:
            parts.append([a, b])
        else:
            parts[-1][1] = b
    for i, (a, b) in enumerate(parts):
        a0, b0 = max(0, a - 0.07), b + 0.11
        pieces.append(
            {
                "k": k,
                "t": t,
                "a": a0,
                "n": round((b0 - a0) * 30),
                "w": [
                    w
                    for w in ws
                    if (w["a"] >= a - 0.15 or i == 0)
                    and (w["b"] <= b + 0.2 or i == len(parts) - 1)
                ],
            }
        )


def build(j):
    i, p = j
    t = p["t"]
    dur = p["n"] / 30
    x, y, w, h = t["face"] or (0.35, 0.35, 0.3, 0.3)
    cx, cy = x + w / 2, y + h / 2
    # big enough to read a face, and the second take of each pair is closer, so a cut looks meant
    z = (
        min(1, max(0.5, w / (0.36 if i % 2 == 0 else 0.44)))
        if not o.span
        else min(0.86, max(0.6, w / 0.4))
    )
    X = min(max(0, cx - z / 2), 1 - z)
    Y = min(max(0, cy - z * 0.37), 1 - z)
    ov = []
    c = []
    if not o.plain:
        ch = []
        for q in p["w"]:
            if (
                ch
                and len(" ".join(r["w"] for r in ch[-1])) + len(q["w"]) < 24
                and ch[-1][-1]["w"][-1:] not in ".?!,"
            ):
                ch[-1].append(q)
            else:
                ch.append([q])
        for m, q in enumerate(ch):
            f = f"{tmp}/{i}-{m}.png"
            text(f, " ".join(r["w"] for r in q), 76, 1330)
            ov.append(
                (
                    f,
                    0 if m == 0 else q[0]["a"] - p["a"],
                    ch[m + 1][0]["a"] - p["a"] if m + 1 < len(ch) else dur + 1,
                )
            )
    if o.title:
        f = f"{tmp}/{i}-t.png"
        text(f, o.title.replace("|", "\n"), 54, 250, True)
        ov.append((f, 0, dur + 1))
    fx = f"[0:v]fps=30,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,crop=iw*{z:.4f}:ih*{z:.4f}:iw*{X:.4f}:ih*{Y:.4f}{',hflip' if o.flip else ''},scale=1080:1920:flags=lanczos,eq=gamma={min(1.22, max(1, 1 + (118 - t.get('light', 118)) / 260)):.3f},unsharp=5:5:.4,setsar=1[v0]"
    for m, (f, u, v) in enumerate(ov):
        c += ["-i", f]
        fx += (
            f";[v{m}][{m + 1}:v]overlay=enable='gte(t,{u:.3f})*lt(t,{v:.3f})'[v{m + 1}]"
        )
    out = f"{tmp}/{i:03}.mov"
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-ss",
            f"{p['a']:.3f}",
            "-t",
            f"{dur:.4f}",
            "-i",
            D["videos"][t["v"]],
            *c,
            "-filter_complex",
            fx
            + f";[0:a]aresample=48000,afade=t=in:d=0.012,afade=t=out:st={max(0, dur - 0.025):.3f}:d=0.025[a]",
            "-map",
            f"[v{len(ov)}]",
            "-map",
            "[a]",
            "-frames:v",
            str(p["n"]),
            "-t",
            f"{dur:.4f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
            out,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:
        sys.exit("ffmpeg failed on take " + p["k"] + ": " + r.stderr[-400:])
    return out


if not pieces:
    sys.exit("No takes selected.")
with ThreadPoolExecutor(3) as pool:
    files = list(pool.map(build, enumerate(pieces)))
Path(tmp, "l.txt").write_text("".join(f"file {Path(f).name}\n" for f in files))
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "concat",
        "-i",
        tmp + "/l.txt",
        "-t",
        f"{sum(p['n'] for p in pieces) / 30:.6f}",
        "-af",
        "highpass=f=85,afftdn=nr=10:nf=-45,acompressor=threshold=-26dB:ratio=3:attack=8:release=140:makeup=4,equalizer=f=3200:t=q:w=1:g=2,loudnorm=I=-14:TP=-1.2:LRA=7,aresample=48000",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        o.out,
    ],
    check=True,
)
print(
    f"{o.out}: {sum(p['n'] for p in pieces) / 30:.1f} s, {len(pieces)} pieces, takes {', '.join(pick)}"
)
