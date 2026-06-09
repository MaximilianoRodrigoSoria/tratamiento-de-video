"""Sondeo de metadatos de video usando ffprobe/ffmpeg del sistema.

Este módulo aísla todo el conocimiento sobre el contenedor/codec del video.
Sirve para decidir, antes de tocar OpenCV, si conviene transcodificar
(por ejemplo videos AV1/HEVC que el FFmpeg embebido en opencv no decodifica)
o desentrelazar (típico en material digitalizado de VHS).
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Codecs cuyo decoder interno de OpenCV suele fallar en muchas plataformas.
# Para estos forzamos transcodificación a H.264 con el FFmpeg del sistema.
PROBLEMATIC_CODECS = {"av1", "hevc", "vp9"}

# Órdenes de campo que indican material entrelazado (VHS, captura analógica).
INTERLACED_FIELD_ORDERS = {"tt", "bb", "tb", "bt"}


@dataclass(frozen=True)
class MediaInfo:
    """Metadatos relevantes de un stream de video."""

    path: Path
    codec: str
    width: int
    height: int
    fps: float
    nb_frames: int
    duration: float
    has_audio: bool
    pix_fmt: str
    field_order: str

    @property
    def is_interlaced(self) -> bool:
        return self.field_order.lower() in INTERLACED_FIELD_ORDERS

    @property
    def likely_unsupported_by_opencv(self) -> bool:
        return self.codec.lower() in PROBLEMATIC_CODECS


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def has_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def probe_media(path: Path) -> Optional[MediaInfo]:
    """Devuelve MediaInfo o None si ffprobe no está disponible o falla."""
    if not has_ffprobe():
        logger.warning("ffprobe no disponible; se omite el sondeo de metadatos.")
        return None

    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,pix_fmt,field_order"
        ":format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning("ffprobe falló para %s: %s", path.name, result.stderr.strip())
        return None

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None

    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        return None
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    return MediaInfo(
        path=path,
        codec=video.get("codec_name", "unknown"),
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        fps=_parse_fraction(video.get("r_frame_rate", "25/1")),
        nb_frames=int(video.get("nb_frames") or 0),
        duration=float(data.get("format", {}).get("duration") or 0.0),
        has_audio=has_audio,
        pix_fmt=video.get("pix_fmt", ""),
        field_order=video.get("field_order", "progressive"),
    )


def _parse_fraction(value: str) -> float:
    try:
        if "/" in value:
            num, den = value.split("/")
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        return float(value)
    except (ValueError, ZeroDivisionError):
        return 0.0
