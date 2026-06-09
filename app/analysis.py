"""Análisis de color y ruido de un video.

Produce un objeto ``Analysis`` con métricas, un perfil detectado y una lista
de acciones recomendadas. El esquema del reporte JSON se mantiene compatible
con la versión anterior (mismos campos), para no romper el visor de reportes.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Analysis:
    video: str
    width: int
    height: int
    fps: float
    total_frames: int
    sampled_frames: int
    avg_r: float
    avg_g: float
    avg_b: float
    red_cast_score: float
    yellow_cast_score: float
    blue_deficit_score: float
    contrast_score: float
    noise_score: float
    chroma_noise_score: float
    sharpness_score: float
    overexposure_score: float
    underexposure_score: float
    detected_profile: str
    recommended_actions: dict
    source_codec: str = "unknown"
    interlaced: bool = False
    transcoded: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_mean(values: list) -> float:
    return float(np.mean(values)) if values else 0.0


def sample_frame_indexes(total_frames: int, max_samples: int = 120) -> set:
    if total_frames <= 0:
        return set(range(max_samples))
    start = int(total_frames * 0.05)
    end = int(total_frames * 0.95)
    if end <= start:
        start, end = 0, max(1, total_frames - 1)
    count = min(max_samples, max(1, end - start + 1))
    return set(np.linspace(start, end, count, dtype=int).tolist())


class ColorNoiseAnalyzer:
    """Recorre un muestreo de frames y mide dominantes de color y ruido."""

    def __init__(self, max_samples: int = 120):
        self.max_samples = max_samples

    def analyze(self, source, video_name: str) -> Analysis:
        """``source`` es un FrameSource ya preparado."""
        cap = source.open()
        width, height, fps, total_frames = source.properties_from(cap)
        indexes = sample_frame_indexes(total_frames, self.max_samples)

        rs, gs, bs = [], [], []
        contrasts, noises, chroma_noises = [], [], []
        sharpness_values, overexposed, underexposed = [], [], []

        frame_index = 0
        sampled = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index in indexes:
                sampled += 1
                bs.append(float(np.mean(frame[:, :, 0])))
                gs.append(float(np.mean(frame[:, :, 1])))
                rs.append(float(np.mean(frame[:, :, 2])))

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                contrasts.append(float(np.std(gray)))
                noises.append(float(np.std(cv2.Laplacian(gray, cv2.CV_64F))))
                sharpness_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                overexposed.append(float(np.mean(gray > 242)))
                underexposed.append(float(np.mean(gray < 12)))
                chroma_noises.append(self._chroma_noise(frame))
            frame_index += 1
        cap.release()

        if sampled == 0:
            raise RuntimeError(
                f"No se pudo leer ningún frame de '{video_name}'. "
                "El video puede estar corrupto o en un codec no soportado."
            )

        avg_r, avg_g, avg_b = _safe_mean(rs), _safe_mean(gs), _safe_mean(bs)
        metrics = dict(
            avg_r=avg_r, avg_g=avg_g, avg_b=avg_b,
            red_cast_score=max(0.0, (avg_r - max(avg_g, avg_b)) / 255.0),
            yellow_cast_score=max(0.0, ((avg_r + avg_g) / 2.0 - avg_b) / 255.0),
            blue_deficit_score=max(0.0, (max(avg_r, avg_g) - avg_b) / 255.0),
            contrast_score=_safe_mean(contrasts),
            noise_score=_safe_mean(noises),
            chroma_noise_score=_safe_mean(chroma_noises),
            sharpness_score=_safe_mean(sharpness_values),
            overexposure_score=_safe_mean(overexposed),
            underexposure_score=_safe_mean(underexposed),
        )

        profile = self._detect_profile(metrics)
        actions = self._recommend_actions(profile, metrics)

        info = source.info
        return Analysis(
            video=video_name,
            width=width, height=height, fps=fps,
            total_frames=total_frames, sampled_frames=sampled,
            detected_profile=profile, recommended_actions=actions,
            source_codec=info.codec if info else "unknown",
            interlaced=bool(info.is_interlaced) if info else False,
            transcoded=source.transcoded,
            **metrics,
        )

    @staticmethod
    def _chroma_noise(frame: np.ndarray) -> float:
        """Ruido en los canales de color (Cr/Cb), típico de VHS."""
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        return float((np.std(cv2.Laplacian(cr, cv2.CV_64F)) +
                      np.std(cv2.Laplacian(cb, cv2.CV_64F))) / 2.0)

    @staticmethod
    def _detect_profile(m: dict) -> str:
        if m["red_cast_score"] > 0.12 and m["blue_deficit_score"] > 0.18:
            return "strong_warm_red_cast"
        if m["yellow_cast_score"] > 0.16 and m["blue_deficit_score"] > 0.14:
            return "warm_yellow_cast"
        if m["blue_deficit_score"] < -0.02 or (m["avg_b"] - max(m["avg_r"], m["avg_g"])) > 18:
            return "cold_blue_cast"
        if m["contrast_score"] < 35:
            return "low_contrast_soft_video"
        return "balanced_or_scene_warm"

    @staticmethod
    def _recommend_actions(profile: str, m: dict) -> dict:
        actions = {
            "white_balance": "none",
            "reduce_red": 0.0,
            "increase_blue": 0.0,
            "reduce_blue": 0.0,
            "contrast": "none",
            "denoise": "none",
            "chroma_denoise": "none",
            "sharpen": "none",
            "highlight_recovery": "none",
        }

        if profile == "strong_warm_red_cast":
            actions["white_balance"] = "medium"
            actions["reduce_red"] = 0.08
            actions["increase_blue"] = 0.10
        elif profile == "warm_yellow_cast":
            actions["white_balance"] = "soft"
            actions["reduce_red"] = 0.05
            actions["increase_blue"] = 0.07
        elif profile == "cold_blue_cast":
            actions["white_balance"] = "soft"
            actions["reduce_blue"] = 0.08

        if m["contrast_score"] < 42:
            actions["contrast"] = "soft"

        # Ruido de croma: prioridad para VHS.
        if m["chroma_noise_score"] > 14:
            actions["chroma_denoise"] = "medium"
        elif m["chroma_noise_score"] > 8:
            actions["chroma_denoise"] = "soft"

        if m["noise_score"] > 18:
            actions["denoise"] = "medium"
        elif m["noise_score"] > 11:
            actions["denoise"] = "soft"

        # Material más blando -> realce más fuerte.
        if m["sharpness_score"] < 50:
            actions["sharpen"] = "strong"
        elif m["sharpness_score"] < 100:
            actions["sharpen"] = "medium"
        elif m["sharpness_score"] < 160:
            actions["sharpen"] = "soft"

        # Controlador adaptativo ruido <-> nitidez: nunca amplificar grano.
        # Si el material es ruidoso, se baja la nitidez y se asegura denoise.
        noise_high = m["noise_score"] > 16 or m["chroma_noise_score"] > 12
        noise_mid = m["noise_score"] > 10 or m["chroma_noise_score"] > 7
        steps = ["strong", "medium", "soft", "none"]
        if actions["sharpen"] in steps:
            idx = steps.index(actions["sharpen"])
            if noise_high:
                idx = min(idx + 2, 3)
            elif noise_mid:
                idx = min(idx + 1, 3)
            actions["sharpen"] = steps[idx]
        if noise_mid and actions["chroma_denoise"] == "none":
            actions["chroma_denoise"] = "soft"

        if m["overexposure_score"] > 0.08:
            actions["highlight_recovery"] = "soft"

        return actions
# fin del módulo de análisis
