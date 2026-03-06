from pathlib import Path

import typer

from .assemble import assemble
from .match import match_clips

app = typer.Typer(help="Sync dance video clips to a master audio file.")


@app.command()
def main(
    audio: Path = typer.Option(..., help="Master audio file (the full dance track)"),
    videos: Path = typer.Option(..., help="Directory containing video clips"),
    output: Path = typer.Option(Path("output.mp4"), help="Output video file"),
    mix_audio: bool = typer.Option(
        False, "--mix-audio", help="Blend clip audio with master (default: master audio only)"
    ),
    min_confidence: float = typer.Option(
        0.05, help="Reject clips whose music match confidence is below this threshold (0–1)"
    ),
    debug: bool = typer.Option(False, "--debug", help="Print coarse and fine stage estimates for each clip"),
) -> None:
    video_paths = sorted(
        p for p in videos.iterdir()
        if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
        and p.resolve() != output.resolve()
        and "music" in p.stem.lower()
        and "no music" not in p.stem.lower()
    )
    if not video_paths:
        typer.echo(f"No video files found in {videos}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Matching {len(video_paths)} clip(s) against {audio.name}...")
    matches = match_clips(audio, video_paths, debug=debug)

    rejected = [m for m in matches if m.confidence < min_confidence]
    matches = [m for m in matches if m.confidence >= min_confidence]
    for m in rejected:
        typer.echo(f"  Skipped {m.path.name} — no music detected (confidence {m.confidence:.2f})", err=True)

    for m in matches:
        trim_note = f", clip_trim={m.clip_trim:.2f}s" if m.clip_trim > 0.1 else ""
        typer.echo(f"  {m.path.name}: offset={m.offset:.2f}s, duration={m.duration:.2f}s, confidence={m.confidence:.2f}{trim_note}")

    if not matches:
        typer.echo("No clips passed confidence threshold.", err=True)
        raise typer.Exit(1)

    typer.echo(f"Assembling output -> {output} ({'master + clip audio' if mix_audio else 'master audio only'})...")
    assemble(audio, matches, output, mix_audio=mix_audio)
    typer.echo("Done.")
