"""Corrección de color por referencia -> LUT 3D (.cube), aplicada con FFmpeg.

Filosofía: no reinventar color. Se miden referencias confiables en un muestreo
de frames y se calcula una corrección de balance de blancos acotada, que se
hornea en una LUT .cube y se aplica una sola vez con FFmpeg (lut3d).

Estrategia de referencias (en orden de confianza):
  1. White-patch: highlights claros y poco saturados (techo, blancos, grises).
     Es la referencia más robusta y la que ignora paredes/objetos saturados.
  2. Gray-world robusto: media sobre píxeles NO saturados (excluye, p.ej., una
     pared roja que sesgaría un gray-world global).
  3. Tono de piel: solo si un detector de caras confirma la zona (la máscara de
     piel por color sola es poco fiable en escenas muy rojas, donde el rojo cae
     en el rango de piel). Por eso la piel es un refinamiento opcional.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Rango de piel en YCrCb (amplio).
SKIN_CR = (135, 180)
SKIN_CB = (85, 135)


@dataclass
class ColorReferences:
    neutral_bgr: Optional[np.ndarray]
    skin_bgr: Optional[np.ndarray]
    grayworld_bgr: Optional[np.ndarray]
    neutral_frames: int
    skin_frames: int


class FaceSkinLocator:
    """Detector de caras opcional (OpenCV DNN res10). Si no hay modelo, queda None
    y el estimador usa solo referencias neutras/gray-world."""

    def __init__(self, model_dir: Optional[Path] = None):
        self.net = None
        if model_dir:
            proto = Path(model_dir) / "deploy.prototxt"
            weights = Path(model_dir) / "res10_300x300_ssd_iter_140000.caffemodel"
            if proto.exists() and weights.exists():
                try:
                    self.net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
                    logger.info("Detector de caras DNN cargado.")
                except cv2.error:
                    self.net = None

    @property
    def available(self) -> bool:
        return self.net is not None

    def face_boxes(self, frame: np.ndarray, conf: float = 0.5) -> List[tuple]:
        if self.net is None:
            return []
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        self.net.setInput(blob)
        det = self.net.forward()
        boxes = []
        for i in range(det.shape[2]):
            if det[0, 0, i, 2] >= conf:
                x1, y1, x2, y2 = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
                boxes.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
        return boxes


class ColorReferenceEstimator:
    def __init__(self, locator: Optional[FaceSkinLocator] = None,
                 min_pixels: int = 300):
        self.locator = locator
        self.min_pixels = min_pixels

    @staticmethod
    def _neutral_mask(frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        return (v > 150) & (v < 252) & (s < 45)

    @staticmethod
    def _skin_mask(frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        return ((cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1]) &
                (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1]) &
                (y > 40) & (y < 240))

    @staticmethod
    def _nonsaturated_mask(frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        return (s < 60) & (v > 30) & (v < 250)

    def estimate(self, frames: List[np.ndarray]) -> ColorReferences:
        neutral_acc, skin_acc, gray_acc = [], [], []
        for f in frames:
            nm = self._neutral_mask(f)
            if nm.sum() > self.min_pixels:
                neutral_acc.append(f[nm].mean(axis=0))

            gm = self._nonsaturated_mask(f)
            if gm.sum() > self.min_pixels:
                gray_acc.append(f[gm].mean(axis=0))

            # Piel: solo dentro de caras detectadas (confiable).
            if self.locator and self.locator.available:
                sm = self._skin_mask(f)
                face_region = np.zeros(f.shape[:2], dtype=bool)
                for (x1, y1, x2, y2) in self.locator.face_boxes(f):
                    face_region[y1:y2, x1:x2] = True
                sm = sm & face_region
                if sm.sum() > self.min_pixels:
                    skin_acc.append(f[sm].mean(axis=0))

        return ColorReferences(
            neutral_bgr=np.mean(neutral_acc, axis=0) if neutral_acc else None,
            skin_bgr=np.mean(skin_acc, axis=0) if skin_acc else None,
            grayworld_bgr=np.mean(gray_acc, axis=0) if gray_acc else None,
            neutral_frames=len(neutral_acc),
            skin_frames=len(skin_acc),
        )


class WhiteBalanceSolver:
    """Calcula ganancias BGR acotadas a partir de las referencias."""

    def __init__(self, min_gain: float = 0.80, max_gain: float = 1.25,
                 strength: float = 1.0):
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.strength = strength

    def solve(self, refs: ColorReferences) -> np.ndarray:
        ref = refs.neutral_bgr if refs.neutral_frames >= 2 else None
        if ref is None:
            ref = refs.grayworld_bgr
        if ref is None and refs.skin_bgr is not None:
            ref = refs.skin_bgr
        if ref is None:
            return np.ones(3)

        target = float(np.mean(ref))
        gains = target / np.clip(ref, 1.0, None)
        gains = np.clip(gains, self.min_gain, self.max_gain)
        gains = 1.0 + (gains - 1.0) * self.strength
        return gains


def write_cube_lut(path: Path, gains_bgr: np.ndarray, gamma: float = 1.0,
                   size: int = 33, title: str = "auto-wb") -> None:
    """Escribe una LUT 3D .cube a partir de ganancias por canal (orden BGR)."""
    gr, gg, gb = float(gains_bgr[2]), float(gains_bgr[1]), float(gains_bgr[0])
    grgb = np.array([gr, gg, gb])
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}"]
    denom = size - 1
    for b in range(size):
        for g in range(size):
            for r in range(size):
                inp = np.array([r, g, b]) / denom
                out = np.clip((inp * grgb) ** gamma, 0.0, 1.0)
                lines.append(f"{out[0]:.6f} {out[1]:.6f} {out[2]:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class ColorLutBuilder:
    """Fachada: de un muestreo de frames a un archivo .cube."""

    def __init__(self, locator: Optional[FaceSkinLocator] = None,
                 strength: float = 1.0):
        self.estimator = ColorReferenceEstimator(locator)
        self.solver = WhiteBalanceSolver(strength=strength)

    def build(self, frames: List[np.ndarray], cube_path: Path) -> dict:
        refs = self.estimator.estimate(frames)
        gains = self.solver.solve(refs)
        write_cube_lut(cube_path, gains)
        info = {
            "gains_bgr": [round(float(x), 4) for x in gains],
            "neutral_frames": refs.neutral_frames,
            "skin_frames": refs.skin_frames,
            "reference": ("neutral" if refs.neutral_frames >= 2
                          else "grayworld" if refs.grayworld_bgr is not None
                          else "skin" if refs.skin_bgr is not None else "none"),
            "cube": cube_path.name,
        }
        logger.info("LUT de color generada: %s", info)
        return info
