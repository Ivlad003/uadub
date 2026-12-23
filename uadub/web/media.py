"""Which files the web editor plays, and the proxy for inputs a browser cannot play.

`python -m uadub.web.media proxy <src> <dst>` makes the proxy (the server runs it as a job).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .. import audio as A

PROXY_BITRATE = 1_500_000
MIME = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm",
        ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
        ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg"}


def browser_playable(info: dict, suffix: str) -> bool:
    """Whether current browsers play this file as it is (ffprobe output and the file's suffix).

    Conservative: anything doubtful (HEVC, 10-bit H.264, Matroska, AC-3, ALAC …) gets a proxy."""
    names = set((info.get("format") or {}).get("format_name", "").split(","))
    video, audio = A.streams(info, "video"), A.streams(info, "audio")
    a = audio[0].get("codec_name") if audio else None
    suffix = suffix.lower()
    if video:
        v = video[0]
        if names & {"mp4", "mov"}:
            ok = v.get("codec_name") in ("vp9", "av1") or (
                v.get("codec_name") == "h264" and v.get("pix_fmt") in ("yuv420p", "yuvj420p"))
            return ok and a in (None, "aac", "mp3")
        if "webm" in names and suffix == ".webm":
            return v.get("codec_name") in ("vp8", "vp9", "av1") and a in (None, "opus", "vorbis")
        return False
    if a is None:
        return False
    if "mp3" in names:
        return a == "mp3"
    if "wav" in names:
        return a.startswith("pcm_")
    if "flac" in names:
        return a == "flac"
    if "ogg" in names:
        return a in ("vorbis", "opus", "flac")
    if names & {"mp4", "mov"}:
        return a in ("aac", "mp3")
    return False


def proxy_path(master: Path, *, video: bool) -> Path:
    return Path(master) / "web" / ("proxy.mp4" if video else "proxy.m4a")


def proxy_command(src: Path, dst: Path, *, video: bool, encoder: tuple[str, ...] = ()) -> list[str]:
    """ffmpeg command of the proxy: 480p H.264 with a keyframe every second (exact seeking) and the
    original sound as AAC; for an audio-only input just the sound."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", str(src)]
    if video:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-vf", "scale=-2:'min(480,ih)'", "-pix_fmt", "yuv420p",
                *encoder, "-force_key_frames", "expr:gte(t,n_forced*1)"]
    else:
        cmd += ["-map", "0:a:0", "-vn"]
    return cmd + ["-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", str(dst)]


def dub_file(work: Path) -> Path | None:
    """The dub of a part: the last mix, or the FLAC a finished part of a long video keeps."""
    for name in ("mix.wav", "dub.flac"):
        if (Path(work) / name).exists():
            return Path(work) / name
    return None


def clip_file(work: Path, uid: int) -> Path | None:
    path = Path(work) / "tts" / f"{int(uid):04d}.wav"
    return path if path.exists() else None


def version(path: Path) -> str:
    """Changes whenever the file does: appended to media URLs so the page reloads a new mix."""
    st = Path(path).stat()
    return f"{st.st_mtime_ns:x}-{st.st_size:x}"


def make_proxy(src: Path, dst: Path) -> None:
    info = A.probe(src)
    video = bool(A.streams(info, "video"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name("part." + dst.name)
    cmd = proxy_command(src, part, video=video, encoder=A._video_encoder(PROXY_BITRATE) if video else ())
    print("Готую копію для перегляду в браузері (оригінал не змінюється)…", flush=True)
    try:
        subprocess.run(cmd, check=True)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dst)
    print("Готово.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "proxy":
        try:
            make_proxy(Path(sys.argv[2]), Path(sys.argv[3]))
        except subprocess.CalledProcessError as e:
            sys.exit(e.returncode or 1)
    else:
        sys.exit("usage: python -m uadub.web.media proxy <src> <dst>")
