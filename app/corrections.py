"""Operaciones de corrección de color y ruido (patrón Strategy).

Cada corrección es una clase con un método ``apply(frame) -> frame``.
El pipeline arma una lista ordenada de estas operaciones (una "receta")
a partir del análisis, y las aplica frame a frame. Agregar una corrección
nueva es escribir una clase nueva — no tocar el motor.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

# Categorías usadas por la UI/diagnóstico. El foco del proyecto es color y ruido.
CATEGORY_COLOR = "color"
CATEGORY_NOISE = "noise"
CATEGORY_DETAIL = "detail"
CATEGORY_TONE = "tone"


class FrameOperation(ABC):
    """Interfaz de una operación de restauración aplicable frame a frame."""

    name: str = "operation"
    category: str = CATEGORY_COLOR

    @abstractmethod
    def apply(self, frame: np.ndarray) -> np.ndarray:
        ...

    def describe(self) -> str:
        return self.name


class HighlightRecovery(FrameOperation):
    """Recupera altas luces suavemente para frenar el clipping de la cinta."""

    name = "highlight_recovery"
    category = CATEGORY_TONE

    def __init__(self, gamma: float = 1.035):
        self.gamma = gamma

    def apply(self, frame: np.ndarray) -> np.ndarray:
        image = frame.astype(np.float32) / 255.0
        image = np.power(image, self.gamma)
        return np.clip(image * 255.0, 0, 255).astype(np.uint8)


class GrayWorldWhiteBalance(FrameOperation):
    """Balance de blancos gray-world acotado para neutralizar dominantes."""

    name = "white_balance"
    category = CATEGORY_COLOR

    def __init__(self, strength: float):
        self.strength = strength

    def apply(self, frame: np.ndarray) -> np.ndarray:
        image = frame.astype(np.float32)
        b, g, r = cv2.split(image)
        avg_b, avg_g, avg_r = np.mean(b), np.mean(g), np.mean(r)
        target = (avg_b + avg_g + avg_r) / 3.0

        scale_b = np.clip(target / max(avg_b, 1.0), 0.90, 1.18)
        scale_g = np.clip(target / max(avg_g, 1.0), 0.92, 1.10)
        scale_r = np.clip(target / max(avg_r, 1.0), 0.86, 1.04)

        b *= 1.0 + (scale_b - 1.0) * self.strength
        g *= 1.0 + (scale_g - 1.0) * self.strength
        r *= 1.0 + (scale_r - 1.0) * self.strength

        return np.clip(cv2.merge([b, g, r]), 0, 255).astype(np.uint8)


class WarmCastReduction(FrameOperation):
    """Reduce dominante cálida (exceso de rojo) y completa déficit de azul."""

    name = "warm_cast_reduction"
    category = CATEGORY_COLOR

    def __init__(self, reduce_red: float, increase_blue: float):
        self.reduce_red = reduce_red
        self.increase_blue = increase_blue

    def apply(self, frame: np.ndarray) -> np.ndarray:
        image = frame.astype(np.float32)
        image[:, :, 2] *= (1.0 - self.reduce_red)
        image[:, :, 0] *= (1.0 + self.increase_blue)
        return np.clip(image, 0, 255).astype(np.uint8)


class ChromaDenoise(FrameOperation):
    """Reduce ruido de croma (manchas de color) preservando el detalle de luma.

    Es lo más típico en VHS: el canal de color es el más ruidoso. Trabajamos
    en YCrCb para suavizar fuerte la crominancia y poco la luminancia.
    """

    name = "chroma_denoise"
    category = CATEGORY_NOISE

    def __init__(self, luma_strength: int = 2, chroma_strength: int = 6):
        self.luma_strength = luma_strength
        self.chroma_strength = chroma_strength

    def apply(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr = cv2.medianBlur(cr, 3)
        cb = cv2.medianBlur(cb, 3)
        if self.chroma_strength > 0:
            cr = cv2.bilateralFilter(cr, 5, self.chroma_strength * 10, 7)
            cb = cv2.bilateralFilter(cb, 5, self.chroma_strength * 10, 7)
        if self.luma_strength > 0:
            y = cv2.bilateralFilter(y, 5, self.luma_strength * 8, 5)
        return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


class SpatialDenoise(FrameOperation):
    """Denoise espacial Non-Local Means (más fuerte, más lento)."""

    name = "spatial_denoise"
    category = CATEGORY_NOISE

    LEVELS = {
        "soft": (2, 2, 7, 15),
        "medium": (4, 4, 7, 21),
    }

    def __init__(self, level: str = "soft"):
        self.level = level
        self.params = self.LEVELS.get(level, self.LEVELS["soft"])

    def apply(self, frame: np.ndarray) -> np.ndarray:
        h, h_color, template, search = self.params
        return cv2.fastNlMeansDenoisingColored(frame, None, h, h_color, template, search)


class ClaheContrast(FrameOperation):
    """Contraste local adaptativo (CLAHE) sobre la luminancia."""

    name = "contrast"
    category = CATEGORY_TONE

    def __init__(self, strength: float):
        self.strength = strength

    def apply(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.2 + self.strength, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        l_mix = cv2.addWeighted(l, 1.0 - self.strength, l2, self.strength, 0)
        return cv2.cvtColor(cv2.merge([l_mix, a, b]), cv2.COLOR_LAB2BGR)


class UnsharpMask(FrameOperation):
    """Realce de nitidez (unsharp mask) con intensidad configurable.

    ``amount`` controla cuánta diferencia de borde se reinyecta; ``sigma`` el
    radio del detalle realzado. Niveles preconfigurados para material blando
    (VHS/digitalizaciones), donde el sharpen suave anterior casi no se notaba.
    """

    name = "sharpen"
    category = CATEGORY_DETAIL

    LEVELS = {
        "soft":   (0.35, 1.0),
        "medium": (0.60, 1.2),
        "strong": (0.90, 1.4),
    }

    def __init__(self, level: str = "soft"):
        self.level = level
        self.amount, self.sigma = self.LEVELS.get(level, self.LEVELS["soft"])

    def apply(self, frame: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(frame, (0, 0), self.sigma)
        return cv2.addWeighted(frame, 1.0 + self.amount, blurred, -self.amount, 0)


class ColorSanityGuard:
    """Red de seguridad: si una corrección desaturó de más, mezcla con el original.

    No es una FrameOperation porque necesita el frame original para comparar.
    El pipeline la aplica siempre como último paso.
    """

    threshold = 0.70

    def apply(self, original: np.ndarray, processed: np.ndarray) -> np.ndarray:
        hsv_o = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
        hsv_p = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
        sat_o = float(np.mean(hsv_o[:, :, 1]))
        sat_p = float(np.mean(hsv_p[:, :, 1]))
        if sat_p < sat_o * self.threshold:
            return cv2.addWeighted(original, 0.30, processed, 0.70, 0)
        return processed
