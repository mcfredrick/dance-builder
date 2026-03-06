# dance-builder

Automatically syncs dance video clips to a master audio track and assembles them into a single output video.

Given a folder of video clips (each containing the same music), `dance-builder` figures out where each clip sits within the master audio file using two-stage audio fingerprinting, then stitches them together in timeline order. When clips overlap, they appear side-by-side in a split-screen. Gaps between clips are filled with black.

## Requirements

- Python 3.13+
- [ffmpeg](https://ffmpeg.org/) installed and on your PATH

## Installation

```bash
pip install dance-builder
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install dance-builder
```

## Usage

```bash
dance-builder --audio track.mp3 --videos ./clips/
```

### Options

| Option | Default | Description |
|---|---|---|
| `--audio` | *(required)* | Master audio file (the full dance track) |
| `--videos` | *(required)* | Directory containing video clips |
| `--output` | `output.mp4` | Output video file path |
| `--mix-audio` | off | Blend clip audio under the master track |
| `--min-confidence` | `0.05` | Drop clips whose sync confidence is below this threshold (0–1) |
| `--debug` | off | Print coarse and fine sync estimates for each clip |

### Video clip naming

Only files whose names contain `music` (case-insensitive) and do **not** contain `no music` are processed. This lets you keep "no music" alternate takes in the same folder without them being picked up.

Supported formats: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`

### Example

```bash
dance-builder \
  --audio ~/Music/my-dance-track.mp3 \
  --videos ~/Videos/recital-clips/ \
  --output ~/Desktop/recital-final.mp4 \
  --mix-audio
```

## How it works

1. **Match** — Each clip's audio is compared against the master track using a two-stage cross-correlation algorithm:
   - *Coarse*: multi-band RMS spectrogram correlation finds the approximate position (±a few seconds).
   - *Fine*: onset-strength correlation with a Gaussian penalty around the coarse estimate locks in the beat-accurate offset.

2. **Assemble** — Clips are laid out on a timeline. Overlapping clips produce a split-screen segment. Gaps are filled with black frames. The master audio is used as the final soundtrack (optionally blended with clip audio via `--mix-audio`).
