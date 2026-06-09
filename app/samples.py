"""Guardado de fotogramas de muestra antes/después, en rutas comparables.

Estructura corregida (antes había un doble anidado que dejaba el 'after'
en otra carpeta):

    samples/<video>/before/sample_01.jpg
    samples/<video>/after/sample_01.jpg
"""
from __future__ import annotations

from pathlib import Path

import cv2

from analysis import sample_frame_indexes


class SampleSaver:
    def __init__(self, samples_dir: Path, max_frames: int = 4):
        self.samples_dir = samples_dir
        self.max_frames = max_frames

    def save(self, video_path: Path, video_stem: str, subdir: str) -> None:
        """Extrae N fotogramas representativos de ``video_path`` y los guarda
        bajo ``samples/<video_stem>/<subdir>/``."""
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idx_set = set(sample_frame_indexes(total, self.max_frames))

        target_dir = self.samples_dir / video_stem / subdir
        target_dir.mkdir(parents=True, exist_ok=True)

        frame_index = 0
        saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index in idx_set:
                cv2.imwrite(str(target_dir / f"sample_{saved + 1:02d}.jpg"), frame)
                saved += 1
            frame_index += 1
        cap.release()
