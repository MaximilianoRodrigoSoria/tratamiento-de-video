"""Doblaje EXPERIMENTAL: reemplaza el audio por voces sintéticas traducidas,
respetando el género de cada hablante (voz masculina o femenina).

Motor primario: **Piper** (TTS neuronal local y offline) -> sin 403, sin internet.
Respaldo: edge-tts con reintentos.

Género: se estima el tono (F0) de cada tramo del audio original; si es grave se
usa voz masculina, si es agudo, femenina. Requiere dos voces Piper (M y F);
si solo hay una, usa esa para todo.

Limitaciones honestas: no separa hablantes que se solapan ni clona la voz real;
solo elige entre una voz de hombre y una de mujer por tramo.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Umbral de frecuencia fundamental (Hz) para separar voz masculina/femenina.
F0_GENDER_THRESHOLD = 165.0

# Voces edge-tts de respaldo por género.
EDGE_VOICE_MALE = "es-AR-TomasNeural"
EDGE_VOICE_FEMALE = "es-AR-ElenaNeural"


def _median_f0(samples: np.ndarray, sr: int, fmin: int = 70, fmax: int = 350) -> float:
    """Estima la F0 mediana de un tramo (autocorrelación por ventanas)."""
    if len(samples) < sr * 0.1:
        return 0.0
    win, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = sr // fmax, sr // fmin
    f0s = []
    for i in range(0, len(samples) - win, hop):
        w = samples[i:i + win].astype(np.float32)
        w = w - w.mean()
        if np.sqrt((w ** 2).mean()) < 200:  # tramo casi silencioso
            continue
        corr = np.correlate(w, w, "full")[win - 1:]
        seg = corr[lo:hi]
        if len(seg) == 0:
            continue
        lag = int(np.argmax(seg)) + lo
        if lag > 0 and corr[lag] > 0.3 * corr[0]:
            f0s.append(sr / lag)
    return float(np.median(f0s)) if f0s else 0.0


def estimate_genders(audio_path: Path, segments: List) -> Optional[List[str]]:
    """Devuelve ['male'|'female', ...] por segmento, o None si falla."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        genders = []
        for seg in segments:
            chunk = data[int(seg.start * sr):int(seg.end * sr)]
            f0 = _median_f0(chunk, sr)
            genders.append("male" if (0 < f0 < F0_GENDER_THRESHOLD) else "female")
        logger.info("Géneros estimados: %d masc / %d fem",
                    genders.count("male"), genders.count("female"))
        return genders
    except Exception as exc:  # noqa: BLE001
        logger.warning("No se pudo estimar el género (%s); voz única.", exc)
        return None


class Dubber:
    def __init__(self, voice: str = "es-AR-TomasNeural",
                 piper_bin: Optional[str] = None, piper_model: Optional[str] = None,
                 piper_model_m: Optional[str] = None, piper_model_f: Optional[str] = None,
                 max_speedup: float = 1.6):
        self.voice = voice
        self.piper_bin = piper_bin or os.environ.get("PIPER_BIN", "")
        self.piper_model = piper_model or os.environ.get("PIPER_MODEL", "")
        self.piper_model_m = piper_model_m or os.environ.get("PIPER_MODEL_M", "")
        self.piper_model_f = piper_model_f or os.environ.get("PIPER_MODEL_F", "")
        self.max_speedup = max_speedup

    # ---- disponibilidad ---------------------------------------------
    def _model_for(self, gender: Optional[str]) -> str:
        if gender == "male" and self.piper_model_m and Path(self.piper_model_m).exists():
            return self.piper_model_m
        if gender == "female" and self.piper_model_f and Path(self.piper_model_f).exists():
            return self.piper_model_f
        for m in (self.piper_model, self.piper_model_m, self.piper_model_f):
            if m and Path(m).exists():
                return m
        return ""

    @property
    def piper_available(self) -> bool:
        return bool(self.piper_bin) and Path(self.piper_bin).exists() and \
            bool(self._model_for(None))

    @property
    def edge_available(self) -> bool:
        try:
            import edge_tts  # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def available(self) -> bool:
        try:
            import pydub  # noqa: F401
        except ImportError:
            return False
        return self.piper_available or self.edge_available

    @property
    def engine(self) -> str:
        return "piper" if self.piper_available else "edge-tts"

    # ---- síntesis ----------------------------------------------------
    def _synth(self, text: str, base: Path, gender: Optional[str]) -> Path:
        if self.piper_available:
            model = self._model_for(gender)
            out = base.with_suffix(".wav")
            r = subprocess.run(
                [self.piper_bin, "--model", model, "--output_file", str(out)],
                input=text, capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                raise RuntimeError("piper: " + (r.stderr[-300:] or "error"))
            return out
        # Respaldo edge-tts (voz por género) con reintentos.
        voice = EDGE_VOICE_FEMALE if gender == "female" else EDGE_VOICE_MALE
        out = base.with_suffix(".mp3")
        last = None
        for _ in range(3):
            try:
                asyncio.run(self._synth_edge(text, out, voice))
                return out
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(1.5)
        raise RuntimeError(f"edge-tts: {last}")

    async def _synth_edge(self, text: str, path: Path, voice: str) -> None:
        import edge_tts
        await edge_tts.Communicate(text, voice).save(str(path))

    # ---- pista completa ---------------------------------------------
    def synth_track(self, segments: List, total_seconds: float, temp_dir: Path,
                    genders: Optional[List[str]] = None) -> Path:
        from pydub import AudioSegment

        temp_dir.mkdir(parents=True, exist_ok=True)
        total_ms = max(int(total_seconds * 1000), 1000)
        track = AudioSegment.silent(duration=total_ms)
        logger.info("Motor de voz: %s%s", self.engine,
                    " (por género)" if genders else "")

        ok = 0
        for i, seg in enumerate(segments):
            text = seg.text.strip()
            if not text:
                continue
            gender = genders[i] if (genders and i < len(genders)) else None
            base = temp_dir / f"_dub_{i:05d}"
            try:
                piece = self._synth(text, base, gender)
                audio = AudioSegment.from_file(piece)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falló segmento %d (%s); se omite.", i, exc)
                continue

            next_start = segments[i + 1].start if i + 1 < len(segments) else seg.end
            slot_ms = max(int((next_start - seg.start) * 1000), 200)
            if len(audio) > slot_ms:
                factor = min(len(audio) / slot_ms, self.max_speedup)
                if factor > 1.05:
                    audio = audio.speedup(playback_speed=factor)

            track = track.overlay(audio, position=int(seg.start * 1000))
            piece.unlink(missing_ok=True)
            ok += 1

        logger.info("Segmentos sintetizados: %d/%d", ok, len(segments))
        if ok == 0:
            raise RuntimeError("No se sintetizó ningún segmento (el motor de voz falló).")
        out = temp_dir / "dub_track.wav"
        track.export(out, format="wav")
        return out
