"""Group and rank recorded attempts at each script line."""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

SR = 16000
FILL = {"um", "uh", "uhm", "erm", "hmm", "like", "basically", "literally"}
norm = lambda s: [
    w for w in re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'")).split()
]


def audio(v):
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            v,
            "-vn",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=False,
    ).stdout
    return np.frombuffer(raw, "float32")


def faces(v, fps=4, W=360, H=640):
    """Rows: t x y w h yaw pitch gazeX gazeY open light, then red green blue of the top of the picture (fractions, y from the top). Apple's face finder, nothing leaves the Mac."""
    try:
        import Quartz
        import Vision
    except ImportError:
        print("no face finder: pictures are not cropped to the face")
        return np.zeros((0, 14))
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            v,
            "-vf",
            f"fps={fps},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}",
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    rows = []
    i = 0
    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    while True:
        raw = p.stdout.read(W * H * 4)
        if len(raw) < W * H * 4:
            break
        t = (i + 0.5) / fps
        i += 1
        im = Quartz.CGImageCreate(
            W,
            H,
            8,
            32,
            W * 4,
            cs,
            Quartz.kCGImageAlphaNoneSkipLast,
            Quartz.CGDataProviderCreateWithData(None, raw, len(raw), None),
            None,
            False,
            0,
        )
        r = Vision.VNDetectFaceLandmarksRequest.alloc().init()
        Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
            im, None
        ).performRequests_error_([r], None)
        fs = r.results() or []
        if not fs:
            continue
        f = max(fs, key=lambda q: q.boundingBox().size.width)
        q = f.boundingBox()
        x, y, w, h = (
            q.origin.x,
            1 - q.origin.y - q.size.height,
            q.size.width,
            q.size.height,
        )
        g = [0, 0, 0]
        l = f.landmarks()
        n = 0
        for e, k in (
            ((l.leftEye(), l.leftPupil()), (l.rightEye(), l.rightPupil())) if l else ()
        ):
            if not (e and k):
                continue
            pts = np.array(
                [(c.x, c.y) for c in e.normalizedPoints()[0 : e.pointCount()]]
            )
            c = k.normalizedPoints()[0]
            ew, eh = np.ptp(pts, axis=0)
            m = pts.mean(0)
            if ew > 0:
                g[0] += (c.x - m[0]) / ew
                g[1] += (c.y - m[1]) / ew
                g[2] += eh * h * H / (ew * w * W)
                n += 1
        a = np.frombuffer(raw, "uint8").reshape(H, W, 4)[
            max(0, int(y * H)) : int((y + h) * H),
            max(0, int(x * W)) : int((x + w) * W),
            :3,
        ]
        rows.append(
            [
                t,
                x,
                y,
                w,
                h,
                57.3 * (f.yaw() or 0),
                57.3 * (f.pitch() or 0) if f.respondsToSelector_("pitch") else 0,
            ]
            + [z / max(1, n) for z in g]
            + [float(a.mean()) if a.size else 0]
            + [
                float(c)
                for c in np.frombuffer(raw, "uint8")
                .reshape(H, W, 4)[: H // 7, :, :3]
                .mean((0, 1))
            ]
        )
    p.wait()
    return np.array(rows) if rows else np.zeros((0, 14))


def same(a, b):  # how much of line b is in a, and how much extra a has
    m = sum(
        x.size for x in difflib.SequenceMatcher(None, a, b, False).get_matching_blocks()
    )
    return 2 * m / max(1, len(a) + len(b)), m / max(1, len(b))


def pitch(x):  # rough pitch per 40 ms, for how lively the voice is
    out = []
    for i in range(0, len(x) - 640, 320):
        f = x[i : i + 640] - x[i : i + 640].mean()
        if np.sqrt((f**2).mean()) < 0.02:
            continue
        c = np.correlate(f, f, "full")[639:]
        k = 45 + int(np.argmax(c[45:230]))
        if c[0] > 0 and c[k] / c[0] > 0.5:
            out.append(SR / k)
    if len(out) < 8:
        return 0
    s = 12 * np.log2(np.array(out))
    return float(np.percentile(s, 90) - np.percentile(s, 10))


def read_transcript(path, vids):
    """Use even word spacing when only phrase times are supplied."""
    result = []
    ends = [0.0] * len(vids)
    for row in json.loads(path.read_text()):
        n = row.get("video", 0)
        start, end = float(row["start"]), float(row["end"])
        words = row["text"].split()
        if not (
            0 <= n < len(vids)
            and ends[n] <= start < end <= len(vids[n]["x"]) / SR + 0.001
            and words
        ):
            raise ValueError(
                "check video index, phrase order, words and audio duration"
            )
        step = (end - start) / len(words)
        timed = [
            {"w": word, "a": start + j * step, "b": start + (j + 1) * step}
            for j, word in enumerate(words)
        ]
        result.append({"v": n, "a": start, "b": end, "w": timed})
        ends[n] = end
    return sorted(result, key=lambda b: (b["v"], b["a"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--script")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="local faster-whisper model directory")
    source.add_argument("--transcript", type=Path, help="timed phrases in JSON")
    ap.add_argument(
        "--faces", action="store_true", help="use macOS Vision for face framing"
    )
    o = ap.parse_args()
    if Path(o.out).exists() and (
        not Path(o.out).is_dir() or any(Path(o.out).iterdir())
    ):
        sys.exit("Choose an empty output folder.")
    os.makedirs(o.out, exist_ok=True)
    if o.script and not Path(o.script).is_file():
        sys.exit("No such script.")
    for v in o.videos:
        if not os.path.isfile(v):
            sys.exit("No such video: " + v)
    if o.model:
        if not Path(o.model).is_dir():
            sys.exit("Provide a local model directory.")
        from faster_whisper import WhisperModel
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        model = WhisperModel(
            o.model,
            compute_type="int8",
            cpu_threads=4,
            num_workers=2,
            local_files_only=True,
        )
    vids = []
    bursts = []
    for vi, v in enumerate(o.videos):
        x = audio(v)
        if len(x) < SR // 2:
            sys.exit("Need at least half a second of audio in each video.")
        g = min(20, 0.5 / max(1e-4, float(np.percentile(np.abs(x), 99.5))))
        y = np.clip(x * g, -1, 1)
        vids.append({"path": v, "x": y, "gain": g})
        if o.transcript:
            continue
        for s in get_speech_timestamps(
            y,
            VadOptions(
                min_silence_duration_ms=280,
                speech_pad_ms=30,
                min_speech_duration_ms=120,
            ),
        ):
            bursts.append({"v": vi, "a": s["start"] / SR, "b": s["end"] / SR})

    def hear(b):
        x = vids[b["v"]]["x"]
        p = 0.15
        a0 = max(0, b["a"] - p)
        y = np.concatenate(
            [
                np.zeros(3200, "float32"),
                x[int(a0 * SR) : int((b["b"] + p) * SR)],
                np.zeros(4800, "float32"),
            ]
        )
        seg = model.transcribe(
            y,
            word_timestamps=True,
            condition_on_previous_text=False,
            beam_size=2,
            temperature=0,
        )[0]
        b["w"] = [
            {
                "w": w.word.strip(),
                "a": round(a0 + w.start - 0.2, 2),
                "b": round(a0 + w.end - 0.2, 2),
            }
            for s in seg
            if s.no_speech_prob < 0.8
            for w in s.words
        ]
        for w in b["w"]:
            w["a"] = max(w["a"], round(b["a"], 2))
            w["b"] = max(
                w["b"], w["a"]
            )  # the first word is often timed from the silence before it
        return b

    split = []
    if o.transcript:
        try:
            heard = read_transcript(o.transcript, vids)
        except (
            AttributeError,
            KeyError,
            ValueError,
            IndexError,
            OSError,
            TypeError,
        ) as error:
            sys.exit(f"Invalid transcript ({error})")
    else:
        with ThreadPoolExecutor(2) as pool:
            heard = list(pool.map(hear, bursts))
    for b in heard:
        cur = []
        for i, w in enumerate(b["w"]):
            cur.append(w)
            last = i == len(b["w"]) - 1
            if last or w["w"][-1:] in ".?!":
                split.append(
                    {
                        "v": b["v"],
                        "a": b["a"] if cur[0] is b["w"][0] else cur[0]["a"],
                        "b": b["b"] if last else w["b"],
                        "w": cur,
                    }
                )
                cur = []
    bursts = split
    bursts = [
        b for b in bursts if b["a"] < b["b"] and b["a"] < len(vids[b["v"]]["x"]) / SR
    ]
    if not bursts:
        sys.exit("No speech found.")
    txt = lambda bs: " ".join(w["w"] for b in bs for w in b["w"])
    # neighbours that could be one line said with a pause in the middle
    runs = [
        bursts[i:j]
        for i in range(len(bursts))
        for j in range(i + 1, min(i + 6, len(bursts)) + 1)
        if all(
            q["v"] == p["v"] and q["a"] - p["b"] < 1.6
            for p, q in zip(bursts[i:j], bursts[i + 1 : j])
        )
    ]
    if o.script:
        lines = [
            l.strip() for l in Path(o.script).read_text().splitlines() if l.strip()
        ]
    else:  # lines = groups of bursts that say nearly the same thing
        groups = []
        for b in bursts:
            t = norm(txt([b]))
            if len(t) < 4:
                continue
            for g in groups:
                if max(same(t, norm(q))[0] for q in g) > 0.62:
                    g.append(txt([b]))
                    break
            else:
                groups.append([txt([b])])
        lines = [
            max(g, key=lambda q: sum(same(norm(q), norm(r))[0] for r in g))
            for g in groups
        ]
    L = [norm(l) for l in lines]
    cand = []
    for r in runs:
        t = norm(txt(r))
        for k, l in enumerate(L):
            s, cov = same(t, l)
            if s > 0.5:
                cand.append((s - 0.015 * (len(r) - 1), k, cov, r))
    used = set()
    takes = []
    for s, k, cov, r in sorted(cand, key=lambda c: -c[0]):
        ids = {id(b) for b in r}
        if ids & used:
            continue
        used |= ids
        takes.append(
            {
                "line": k,
                "match": round(s, 2),
                "cover": round(cov, 2),
                "v": r[0]["v"],
                "a": r[0]["a"],
                "b": r[-1]["b"],
                "w": [w for b in r for w in b["w"]],
                "gap": max([q["a"] - p["b"] for p, q in pairwise(r)] + [0]),
                "parts": [[b["a"], b["b"]] for b in r],
                "text": txt(r),
            }
        )
    if not takes:
        sys.exit("No matching takes. Check the script or provide longer lines.")
    fc = [faces(v) if o.faces else np.zeros((0, 14)) for v in o.videos]
    base = {}
    for vi, f in enumerate(fc):
        sp = [t for t in takes if t["v"] == vi]
        if len(f):
            m = np.zeros(len(f), bool)
            for take in sp:
                m |= (f[:, 0] >= take["a"]) & (f[:, 0] <= take["b"])
            base[vi] = np.median(f[m] if m.any() else f, axis=0)
    for t in takes:
        x = vids[t["v"]]["x"][int(t["a"] * SR) : int(t["b"] * SR)]
        n = norm(t["text"])
        rms = (
            np.array(
                [
                    np.sqrt((x[i : i + 800] ** 2).mean())
                    for i in range(0, max(1, len(x) - 800), 800)
                ]
            )
            + 1e-5
        )
        db = 20 * np.log10(rms)
        loud = np.percentile(db, 70)
        t["wpm"] = round(len(n) / max(0.3, t["b"] - t["a"]) * 60)
        t["loud"] = round(float(loud), 1)
        t["enddrop"] = round(float(loud - np.percentile(db[-7:], 80)), 1)
        t["lively"] = round(pitch(x), 1)
        t["fill"] = sum(w in FILL and w not in L[t["line"]] for w in n) + sum(
            p == q for p, q in pairwise(n)
        )
        f = fc[t["v"]]
        q = f[(f[:, 0] >= t["a"]) & (f[:, 0] <= t["b"])] if len(f) else f
        t["away"] = t["face"] = None
        if len(q):
            z = base[t["v"]]
            off = (
                (abs(q[:, 5] - z[5]) > 13)
                | (abs(q[:, 6] - z[6]) > 13)
                | (abs(q[:, 7] - z[7]) > 0.13)
            )
            t["away"] = round(float(off.mean()), 2)
            t["face"] = [round(float(v), 3) for v in np.median(q[:, 1:5], axis=0)]
            t["light"] = int(np.median(q[:, 10]))
            t["tint"] = [round(float(c)) for c in np.median(q[:, 11:14], axis=0)]
    for t in takes:
        mates = [q for q in takes if q["line"] == t["line"]]
        ml, mv, mw, me = (
            float(np.median([q[k] for q in mates]))
            for k in ("loud", "lively", "wpm", "enddrop")
        )
        why = []
        s = 100 - 60 * (1 - t["cover"]) - 45 * max(0, t["cover"] - t["match"])
        extra = len(norm(t["text"])) - round(t["cover"] * len(L[t["line"]]))
        if t["cover"] < 0.93:
            why.append("different words")
        if extra > 1:
            why.append(f"{extra} extra words")
        if t["fill"]:
            s -= 9 * t["fill"]
            why.append("filler or repeat")
        if t["gap"] > 0.45:
            s -= 14 * min(1.5, t["gap"])
            why.append(f"{t['gap']:.1f} s pause inside")
        if t["enddrop"] > max(9, me + 2):
            s -= min(12, t["enddrop"] - me + 3)
            why.append("fades at the end")
        if (t["away"] or 0) > 0.25:
            s -= 22 * t["away"]
            why.append(f"looks away {t['away']:.0%}")
        s += (
            max(-6, min(6, (t["lively"] - mv) * 1.5))
            + max(-5, min(5, (t["wpm"] - mw) / 8))
            + max(-4, min(4, t["loud"] - ml))
        )
        if t["lively"] > mv + 1.5:
            why.append("livelier voice")
        if t["wpm"] > mw + 20:
            why.append("quicker")
        if t["wpm"] < mw - 25:
            why.append("slow")
        if t["loud"] < ml - 2.5:
            why.append("quiet")
        t["score"] = round(s)
        t["why"] = ", ".join(why) or "clean"
    # coloured lights drift, so the best set is judged together: good takes whose background matches
    tint = lambda p, q: (
        float(np.abs(np.array(p["tint"]) - q["tint"]).mean())
        if p.get("tint") and q.get("tint")
        else 0
    )
    sets = [
        {
            k: max(
                (t for t in takes if t["line"] == k),
                key=lambda t: (t["score"] - 0.7 * tint(t, z), t["v"], t["a"]),
            )
            for k in {t["line"] for t in takes}
        }
        for z in takes
    ]
    zs = max(
        range(len(takes)),
        key=lambda i: sum(
            t["score"] - 0.7 * tint(t, takes[i]) for t in sets[i].values()
        ),
    )
    for t in sets[zs].values():
        t["best"] = True
    top = {
        k: max((t for t in takes if t["line"] == k), key=lambda t: t["score"])
        for k in sets[zs]
    }
    drift = max(tint(p, q) for p in takes for q in takes)
    takes.sort(key=lambda t: (t["line"], t["v"], t["a"]))
    md = [
        f"# Takes: {len(takes)} takes of {len({t['line'] for t in takes})} lines",
        "Scores compare takes of one line only; they are rules of thumb, not taste. Seconds are in the original clip.",
        "",
    ]
    for k, l in enumerate(lines):
        ts = [t for t in takes if t["line"] == k]
        md.append(f"## {k + 1}. {l}")
        if not ts:
            md.append("NOT FILMED (or not heard)")
            continue
        for i, t in enumerate(ts):
            t["n"] = i + 1
        for t in ts:
            md.append(
                f'- {"**BEST** " if t.get("best") else ""}take {k + 1}.{t["n"]} | {os.path.basename(vids[t["v"]]["path"])} {t["a"]:.1f}-{t["b"]:.1f} s | {t["score"]} | {t["wpm"]} wpm | {t["why"]} | "{t["text"]}"'
            )
        md.append("")
    if drift > 12:
        md.append(
            f"LIGHTS CHANGED COLOUR during filming (background moved {drift:.0f} of 255). BEST is the best set that matches; on its own the top take would be "
            + ", ".join(f"{t['line'] + 1}.{t['n']}" for t in top.values())
            + "."
        )
    rest = [b for b in bursts if id(b) not in used]
    if rest:
        md.append(
            "Not used: " + "; ".join(f'{b["a"]:.1f} s "{txt([b])}"' for b in rest)
        )
    folder = Path(o.out)
    (folder / "takes.md").write_text("\n".join(md) + "\n")
    data = {
        "videos": [os.path.relpath(v, folder) for v in o.videos],
        "lines": lines,
        "takes": takes,
    }
    (folder / "takes.json").write_text(
        json.dumps(data, indent=2, default=float, allow_nan=False)
    )
    sheet(o, vids, lines, takes)
    print("\n".join(md))


def sheet(o, vids, lines, takes):
    from PIL import Image, ImageDraw, ImageFont

    f = ImageFont.load_default(size=17)
    W, H = 118, 150
    most = max(t["n"] for t in takes)

    def grab(j):
        t, i = j
        at = t["a"] + (t["b"] - t["a"]) * (i + 0.5) / 2
        x, y, w, h = t["face"] or (0, 0, 1, 1)
        x, y, w, h = max(0, x - w * 0.3), max(0, y - h * 0.45), w * 1.6, h * 1.6
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{at:.2f}",
                "-i",
                vids[t["v"]]["path"],
                "-frames:v",
                "1",
                "-vf",
                (
                    f"scale=360:640:force_original_aspect_ratio=increase,crop=360:640,"
                    f"crop=iw*{min(w, 1 - x):.3f}:ih*{min(h, 1 - y):.3f}:iw*{x:.3f}:ih*{y:.3f},"
                    f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
                ),
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ],
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        return Image.frombytes("RGB", (W, H), raw) if raw else None

    jobs = [(t, i) for t in takes for i in (0, 1)]
    pics = dict(
        zip([(id(t), i) for t, i in jobs], ThreadPoolExecutor(6).map(grab, jobs))
    )
    im = Image.new(
        "RGB", (max(500, most * (W * 2 + 12) + 8), len(lines) * (H + 48)), "#16161c"
    )
    d = ImageDraw.Draw(im)
    for k, l in enumerate(lines):
        y = k * (H + 48)
        d.text((6, y + 3), f"{k + 1}. {l}"[:130], font=f, fill="#fff")
        for t in [t for t in takes if t["line"] == k]:
            x = 6 + (t["n"] - 1) * (W * 2 + 12)
            c = "#54e08a" if t.get("best") else "#9a9ab0"
            d.text(
                (x, y + 24),
                f"{k + 1}.{t['n']}  {t['a']:.1f}s  {t['score']}",
                font=f,
                fill=c,
            )
            for i in (0, 1):
                if pics[(id(t), i)] is not None:
                    im.paste(pics[(id(t), i)], (x + i * W, y + 45))
            if t.get("best"):
                d.rectangle(
                    (x - 2, y + 43, x + W * 2 + 1, y + 46 + H), outline=c, width=3
                )
    im.save(o.out + "/sheet.jpg", quality=84)


if __name__ == "__main__":
    main()
