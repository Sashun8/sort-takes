# sort-takes

Sort Takes groups recorded attempts by script line, suggests one take per line and turns a reviewed selection into a captioned vertical rough cut.

![Review sheet from the demo: two attempts at line 1 and one at line 2, best takes outlined in green](examples/demo-sheet.jpg)

## Install

Use Python 3.10+ and FFmpeg with ffprobe, libx264 and AAC. From this directory run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The example supplies its own transcript. For recorded speech install `faster-whisper` separately and pass `--model` with a local model directory in place of `--transcript`. For optional face framing on macOS install `pyobjc-framework-Vision` and `pyobjc-framework-Quartz` and add `--faces`.

To use it as an agent skill, copy this whole folder into your agent's skills folder (for Claude Code, `~/.claude/skills/sort-takes`) and run the commands from there.

## Example

```sh
python examples/demo.py
python scripts/cut.py output/review/takes.json --out output/rough.mp4
```

To run the demo again, first move or delete `output/`; it does not overwrite files. The demo creates six seconds of colored squares with a silent audio track. Three invented phrases stand in for speech. In `output/review/takes.md`, take 1.1 starts with “Um”. Take 1.2 follows the script and wins. The green outlines in `sheet.jpg` mark 1.2 and 2.1.

To try the other opening, pass a list of line.take numbers in playback order.

```sh
python scripts/cut.py output/review/takes.json --pick 1.1,2.1 --out output/alternate.mp4
```

To sort another recording, supply one script line per row and phrase times in seconds as in `examples/phrases.json`. With multiple videos set each phrase's `video` index starting at zero.

```sh
python scripts/takes.py output/squares.mp4 --script examples/lines.txt --transcript examples/phrases.json --out output/second-review
```

## Limits

- Use local footage with an audio track and a fresh output directory. Keep the original videos in place relative to the review folder. Intermediate clips remain in a `pieces-*` folder beside the cut.
- Matching targets English. Without a script, grouping ignores phrases under four words. Pauses, recognition errors and similar lines can split or merge attempts. Phrase-only transcripts approximate word timing by spacing words evenly.
- Scores use wording, pauses, pace, pitch and volume. Optional face estimates also influence framing and lighting consistency. Review the choices and the 9:16 crop. Scores across different lines are not comparable.
- Reports, thumbnails and intermediate clips can reveal footage, filenames and speech. Keep them private.

## Tests and credit

`python -m unittest discover -s tests` generates the footage, checks selection and inspects a rendered clip.

The idea of transcribing speech bursts independently and favoring later ties comes from ghost-editor (MIT). This package includes no ghost-editor source or model weights.

Built with AI coding tools. MIT licence.
