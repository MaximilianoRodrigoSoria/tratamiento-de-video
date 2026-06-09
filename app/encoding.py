"""Muxeo final con FFmpeg: combina el video restaurado con el audio original."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from media import has_ffmpeg

logger = logging.getLogger(__name__)


class FfmpegMuxer:
    """Reencoda el video crudo procesado y le re-pega el audio del original.

    El audio se copia sin recomprimir cuando es posible para no degradarlo.
    """

    def __init__(self, crf: int = 18, preset: str = "slow", threads: int = 0):
        self.crf = crf
        self.preset = preset
        self.threads = threads

    @property
    def available(self) -> bool:
        return has_ffmpeg()

    def mux(self, processed_raw: Path, original_video: Path, output_video: Path,
            has_audio: bool = True, video_filter: str = "") -> None:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(processed_raw),
            "-i", str(original_video),
            "-map", "0:v:0",
        ]
        if has_audio:
            cmd += ["-map", "1:a:0?"]
        if video_filter:
            cmd += ["-vf", video_filter]
        cmd += [
            "-c:v", "libx264",
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-pix_fmt", "yuv420p",
        ]
        if self.threads and self.threads > 0:
            cmd += ["-threads", str(self.threads)]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-shortest", str(output_video)]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                "FFmpeg falló al muxear:\n" + " ".join(cmd) + "\n\n" +
                (result.stderr[-2000:] or "")
            )
