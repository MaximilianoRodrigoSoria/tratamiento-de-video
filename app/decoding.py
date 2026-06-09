"""Fuente de frames robusta.

OpenCV usa un FFmpeg embebido que en muchas plataformas NO decodifica AV1,
HEVC o VP9: ``cap.read()`` devuelve False en cada frame y el análisis termina
leyendo cero frames (datos basura) o el writer genera un video vacío.

``FrameSource`` resuelve esto: si detecta un codec problemático, o si una
prueba de lectura falla, transcodifica el video a H.264 con el FFmpeg del
sistema (que sí tiene libdav1d) y usa esa copia SOLO para leer frames.
El archivo original se conserva para muxear el audio al final, sin recomprimirlo.
También aplica desentrelazado (yadif) cuando el material es entrelazado (VHS).
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import cv2

from media import MediaInfo, has_ffmpeg

logger = logging.getLogger(__name__)


class FrameSourceError(RuntimeError):
    pass


class FrameSource:
    def __init__(
        self,
        path: Path,
        temp_dir: Path,
        info: Optional[MediaInfo] = None,
        deinterlace: str = "auto",  # "auto" | "on" | "off"
    ):
        self.original_path = path
        self.temp_dir = temp_dir
        self.info = info
        self.deinterlace = deinterlace
        self.decode_path = path
        self.transcoded = False

    # ---- preparación -------------------------------------------------
    def prepare(self) -> "FrameSource":
        if self._should_transcode():
            self.decode_path = self._transcode(deinterlace=self._should_deinterlace())
            self.transcoded = True
        elif not self._opencv_can_read(self.original_path):
            logger.warning("OpenCV no pudo leer %s; se transcodifica.", self.original_path.name)
            self.decode_path = self._transcode(deinterlace=self._should_deinterlace())
            self.transcoded = True
        return self

    def _should_deinterlace(self) -> bool:
        if self.deinterlace == "on":
            return True
        if self.deinterlace == "off":
            return False
        return bool(self.info and self.info.is_interlaced)

    def _should_transcode(self) -> bool:
        if self._should_deinterlace():
            return True
        if self.info and self.info.likely_unsupported_by_opencv:
            return True
        return False

    @staticmethod
    def _opencv_can_read(path: Path) -> bool:
        cap = cv2.VideoCapture(str(path))
        ok = False
        if cap.isOpened():
            ok, frame = cap.read()
            ok = bool(ok) and frame is not None
        cap.release()
        return ok

    def _transcode(self, deinterlace: bool) -> Path:
        if not has_ffmpeg():
            raise FrameSourceError(
                f"No se puede decodificar '{self.original_path.name}' con OpenCV y "
                "FFmpeg no está disponible para transcodificar. "
                "Instalá ffmpeg o convertí el video a H.264 manualmente."
            )
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        target = self.temp_dir / f"{self.original_path.stem}_decodable.mp4"

        cmd = ["ffmpeg", "-y", "-i", str(self.original_path)]
        if deinterlace:
            cmd += ["-vf", "yadif=1"]
            logger.info("Desentrelazando (yadif) %s.", self.original_path.name)
        cmd += [
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "16",
            "-pix_fmt", "yuv420p",
            str(target),
        ]
        logger.info("Transcodificando %s a H.264 para decodificación robusta...",
                    self.original_path.name)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not target.exists():
            raise FrameSourceError(
                "Falló la transcodificación con FFmpeg:\n" + (result.stderr[-2000:] or "")
            )
        return target

    # ---- lectura -----------------------------------------------------
    def open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(self.decode_path))
        if not cap.isOpened():
            raise FrameSourceError(f"No se pudo abrir para lectura: {self.decode_path}")
        return cap

    @staticmethod
    def properties_from(cap: cv2.VideoCapture) -> Tuple[int, int, float, int]:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return width, height, fps, total

    def cleanup(self) -> None:
        if self.transcoded and self.decode_path.exists():
            try:
                self.decode_path.unlink()
            except OSError:
                pass
