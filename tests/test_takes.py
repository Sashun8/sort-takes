import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


class Demo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp(prefix="take demo ' "))
        subprocess.run(
            [sys.executable, str(ROOT / "examples" / "demo.py")],
            cwd=cls.folder,
            check=True,
            capture_output=True,
        )
        cls.review = cls.folder / "output" / "review"
        cls.data = json.loads((cls.review / "takes.json").read_text())
        cls.video = cls.folder / "output" / "squares.mp4"

    def command(self, script, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / script), *args],
            cwd=self.folder,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_selection(self):
        rows = self.data["takes"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            [(t["line"], t["n"]) for t in rows if t.get("best")], [(0, 2), (1, 1)]
        )
        self.assertIn("filler", rows[0]["why"])
        self.assertLess(rows[0]["score"], rows[1]["score"])

    def test_sheet_and_report(self):
        with Image.open(self.review / "sheet.jpg") as sheet:
            self.assertEqual(sheet.size, (504, 396))
            sheet.verify()
        self.assertIn("take 1.2", (self.review / "takes.md").read_text())
        self.assertEqual(self.data["videos"], ["../squares.mp4"])

    def test_without_script(self):
        p = self.command(
            "takes.py",
            self.video,
            "--transcript",
            ROOT / "examples" / "phrases.json",
            "--out",
            "inferred",
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("3 takes of 2 lines", p.stdout)

    def test_invalid_times(self):
        bad = self.folder / "reverse.json"
        bad.write_text('[{"start":4,"end":1,"text":"test"}]')
        p = self.command("takes.py", self.video, "--transcript", bad, "--out", "bad")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Invalid transcript", p.stderr)

    def test_no_match(self):
        lines = self.folder / "unmatched.txt"
        lines.write_text("Take five steps forward.")
        p = self.command(
            "takes.py",
            self.video,
            "--transcript",
            ROOT / "examples" / "phrases.json",
            "--script",
            lines,
            "--out",
            "none",
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("No matching takes", p.stderr)

    def test_wrong_pick(self):
        p = self.command(
            "cut.py", self.review / "takes.json", "--pick", "9.8", "--out", "wrong.mp4"
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("No such take", p.stderr)

    def test_render(self):
        out = self.folder / "cut.mp4"
        p = self.command("cut.py", self.review / "takes.json", "--out", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("takes 1.2, 2.1", p.stdout)
        result = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", out]
        )
        video, audio = json.loads(result)["streams"]
        self.assertEqual((video["width"], video["height"]), (1080, 1920))
        self.assertAlmostEqual(float(video["duration"]), 94 / 30, delta=0.04)
        self.assertEqual(audio["codec_name"], "aac")
        self.assertAlmostEqual(
            float(video["duration"]), float(audio["duration"]), delta=0.04
        )
        # The source has no white pixels. The rendered caption should supply them.
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                "0.3",
                "-i",
                out,
                "-vf",
                "crop=1080:200:0:1220",
                "-frames:v",
                "1",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        self.assertGreater(raw.count(255), 100)
