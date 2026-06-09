"""Super-resolución opcional con Real-ESRGAN (realesrgan-ncnn-vulkan).

No usa PyTorch: hace shell-out a un binario ncnn-vulkan que corre en GPU vía
Vulkan (ideal para una RTX 3070). El flujo es:

    extraer frames (FFmpeg) -> upscalear en GPU -> reensamblar (FFmpeg)

A diferencia de Lanczos, Real-ESRGAN *reconstruye* detalle (no solo interpola).
Es pesado: procesa frame por frame, así que conviene probarlo con --max-frames.

Si el binario no está disponible (no instalado / sin GPU), ``available`` es
False y el pipeline cae a reescalado Lanczos sin romperse.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class UpscaleUnavailable(RuntimeError):
    pass


class RealEsrganUpscaler:
    """Envuelve el binario realesrgan-ncnn-vulkan."""

    def __init__(self, binary: Optional[str] = None, model: str = "realesrgan-x4plus",
                 factor: int = 4, models_dir: Optional[Path] = None):
        self.binary = binary or os.environ.get("REALESRGAN_BIN", "realesrgan-ncnn-vulkan")
        self.model = model
        self.factor = factor
        self.models_dir = models_dir

    @property
    def available(self) -> bool:
        return shutil.which(self.binary) is not None or Path(self.binary).exists()

    def upscale_video(self, src_video: Path, temp_dir: Path, fps: float) -> Path:
        """Devuelve un video upscaleado (sin audio); el audio se muxea después."""
        if not self.available:
            raise UpscaleUnavailable(
                f"No se encontró el binario '{self.binary}'. Real-ESRGAN no disponible."
            )

        work = temp_dir / f"{src_video.stem}_sr"
        frames_in = work / "in"
        frames_out = work / "out"
        for d in (frames_in, frames_out):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        # 1) extraer frames
        self._run([
            "ffmpeg", "-y", "-i", str(src_video),
            str(frames_in / "f%06d.png"),
        ], "extracción de frames")

        # 2) upscalear la carpeta en GPU
        cmd = [self.binary, "-i", str(frames_in), "-o", str(frames_out),
               "-s", str(self.factor), "-n", self.model, "-f", "png"]
        if self.models_dir:
            cmd += ["-m", str(self.models_dir)]
        self._run(cmd, "super-resolución Real-ESRGAN")

        # 3) reensamblar a video (sin audio), respetando los fps originales
        out = temp_dir / f"{src_video.stem}_upscaled.mp4"
        self._run([
            "ffmpeg", "-y",
            "-framerate", f"{fps:.6f}",
            "-i", str(frames_out / "f%06d.png"),
            "-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-pix_fmt", "yuv420p",
            str(out),
        ], "reensamblado")

        shutil.rmtree(work, ignore_errors=True)
        return out

    @staticmethod
    def _run(cmd: list, label: str) -> None:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise UpscaleUnavailable(
                f"Falló {label}:\n" + (result.stderr[-1500:] or "")
            )
