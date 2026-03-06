import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .match import ClipMatch

_MIN_GAP = 0.05  # seconds — gaps smaller than this are ignored


def _video_info(path: Path) -> tuple[int, int, str]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "json",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    return stream["width"], stream["height"], stream["r_frame_rate"]


def _audio_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


@dataclass
class _Seg:
    kind: str        # 'black' | 'solo' | 'split'
    t_start: float
    t_end: float
    a: ClipMatch | None = None  # primary (or left) clip
    b: ClipMatch | None = None  # right clip for split
    freeze: float = 0.0         # seconds to freeze last frame after segment ends


def _vid_pos(match: ClipMatch, master_t: float) -> float:
    """Position in the video file that corresponds to master timeline time t."""
    return match.clip_trim + (master_t - match.offset)


def _build_timeline(matches: list[ClipMatch], master_duration: float) -> list[_Seg]:
    """Convert matches into a flat sequence of segments.
    Overlapping clips produce a split-screen segment flanked by solo segments."""
    segs: list[_Seg] = []
    t = 0.0
    i = 0

    while i < len(matches):
        m = matches[i]
        m_start = max(m.offset, t)
        m_end = m.offset + m.duration

        if m_start >= m_end:
            i += 1
            continue

        # Black gap before this clip
        if m.offset > t + _MIN_GAP:
            segs.append(_Seg("black", t, m.offset))

        # Check for overlap with the next clip
        if i + 1 < len(matches) and matches[i + 1].offset < m_end:
            n = matches[i + 1]
            n_end = n.offset + n.duration
            overlap_start = max(n.offset, m_start)
            overlap_end = min(m_end, n_end)

            if overlap_start > m_start:
                segs.append(_Seg("solo", m_start, overlap_start, a=m))

            segs.append(_Seg("split", overlap_start, overlap_end, a=m, b=n))
            t = overlap_end

            if m_end > n_end:
                # m continues after the overlap; n is fully consumed
                segs.append(_Seg("solo", overlap_end, m_end, a=m))
                t = m_end
                i += 2
            else:
                # n extends further; let the next iteration handle n's remainder
                i += 1
        else:
            segs.append(_Seg("solo", m_start, m_end, a=m))
            t = m_end
            i += 1

    # Freeze the last segment to fill to master_duration
    if segs:
        segs[-1].freeze = max(0.0, master_duration - segs[-1].t_end)

    return segs


def assemble(
    audio_path: Path,
    matches: list[ClipMatch],
    output_path: Path,
    mix_audio: bool = False,
) -> None:
    if not matches:
        raise ValueError("No clips to assemble")

    width, height, fps = _video_info(matches[0].path)
    master_duration = _audio_duration(audio_path)
    half_width = width // 2

    scale = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=yuv420p"
    )
    half_scale = (
        f"scale={half_width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={half_width}:{height}:(ow-iw)/2:(oh-ih)/2,format=yuv420p"
    )

    # Collect unique video inputs (a path may appear in multiple segments)
    path_to_idx: dict[Path, int] = {}
    inputs: list[str] = []

    def video_idx(path: Path) -> int:
        if path not in path_to_idx:
            path_to_idx[path] = len(path_to_idx)
            inputs.extend(["-i", str(path)])
        return path_to_idx[path]

    segs = _build_timeline(matches, master_duration)
    video_filters: list[str] = []
    audio_filters: list[str] = []
    seg_labels: list[str] = []

    for n, seg in enumerate(segs):
        label = f"[s{n}]"
        dur = seg.t_end - seg.t_start
        tpad = (
            f",tpad=stop_mode=clone:stop_duration={seg.freeze:.6f}"
            if seg.freeze > _MIN_GAP else ""
        )

        if seg.kind == "black":
            video_filters.append(
                f"color=black:size={width}x{height}:rate={fps}:duration={dur:.6f}{label}"
            )

        elif seg.kind == "solo":
            idx = video_idx(seg.a.path)
            vs = _vid_pos(seg.a, seg.t_start)
            ve = _vid_pos(seg.a, seg.t_end)
            video_filters.append(
                f"[{idx}:v]trim=start={vs:.6f}:end={ve:.6f},"
                f"setpts=PTS-STARTPTS,{scale}{tpad}{label}"
            )
            if mix_audio:
                delay_ms = int(seg.t_start * 1000)
                audio_filters.append(
                    f"[{idx}:a:0]atrim=start={vs:.6f}:end={ve:.6f},"
                    f"asetpts=PTS-STARTPTS,adelay={delay_ms}|{delay_ms}[ca{n}]"
                )

        elif seg.kind == "split":
            l_idx = video_idx(seg.a.path)
            r_idx = video_idx(seg.b.path)
            lvs, lve = _vid_pos(seg.a, seg.t_start), _vid_pos(seg.a, seg.t_end)
            rvs, rve = _vid_pos(seg.b, seg.t_start), _vid_pos(seg.b, seg.t_end)

            video_filters.append(
                f"[{l_idx}:v]trim=start={lvs:.6f}:end={lve:.6f},"
                f"setpts=PTS-STARTPTS,{half_scale}[l{n}]"
            )
            video_filters.append(
                f"[{r_idx}:v]trim=start={rvs:.6f}:end={rve:.6f},"
                f"setpts=PTS-STARTPTS,{half_scale}[r{n}]"
            )
            if tpad:
                video_filters.append(f"[l{n}][r{n}]hstack=inputs=2[h{n}]")
                video_filters.append(f"[h{n}]tpad=stop_mode=clone:stop_duration={seg.freeze:.6f}{label}")
            else:
                video_filters.append(f"[l{n}][r{n}]hstack=inputs=2{label}")

            if mix_audio:
                delay_ms = int(seg.t_start * 1000)
                audio_filters.append(
                    f"[{l_idx}:a:0]atrim=start={lvs:.6f}:end={lve:.6f},"
                    f"asetpts=PTS-STARTPTS,adelay={delay_ms}|{delay_ms}[cal{n}]"
                )
                audio_filters.append(
                    f"[{r_idx}:a:0]atrim=start={rvs:.6f}:end={rve:.6f},"
                    f"asetpts=PTS-STARTPTS,adelay={delay_ms}|{delay_ms}[car{n}]"
                )

        seg_labels.append(label)

    # Video concat
    video_filters.append(f"{''.join(seg_labels)}concat=n={len(seg_labels)}:v=1:a=0[outv]")

    # Audio
    master_idx = len(path_to_idx)
    inputs.extend(["-i", str(audio_path)])

    if mix_audio:
        clip_labels = [
            lbl
            for n, seg in enumerate(segs)
            for lbl in (
                [f"[ca{n}]"] if seg.kind == "solo"
                else [f"[cal{n}]", f"[car{n}]"] if seg.kind == "split"
                else []
            )
        ]
        if clip_labels:
            audio_filters.append(
                f"[{master_idx}:a]{''.join(clip_labels)}"
                f"amix=inputs={len(clip_labels) + 1}:duration=first:normalize=0[outa]"
            )
            out_audio = "[outa]"
        else:
            out_audio = f"{master_idx}:a"
    else:
        out_audio = f"{master_idx}:a"

    filter_complex = ";".join(video_filters + audio_filters)

    cmd = ["ffmpeg", "-y", "-ignore_unknown"] + inputs + [
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", out_audio,
        "-t", f"{master_duration:.6f}",
        "-r", fps,
        "-c:v", "libx264",
        "-c:a", "aac",
        str(output_path),
    ]

    subprocess.run(cmd, check=True)
