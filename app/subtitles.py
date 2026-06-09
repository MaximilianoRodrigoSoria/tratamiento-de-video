"""Subtitulado automático: transcribe el audio y genera subtítulos (.srt).

Motor: faster-whisper (CTranslate2) — corre en CPU o GPU, sin PyTorch.
Idioma de salida:
  - Si el audio ya está en el idioma destino -> se usa la transcripción directa.
  - Si el destino es inglés -> Whisper traduce nativamente (task="translate").
  - Si el destino es otro (p.ej. español) y el audio está en otro idioma ->
    se traduce el texto con argos-translate (offline).

Todo es best-effort: si falta faster-whisper o el modelo, ``available`` es False
y el pipeline sigue sin subtítulos (con un aviso), sin romperse.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _fmt_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: List[Segment], path: Path) -> None:
    lines = []
    for i, seg in enumerate(segments, 1):
        text = seg.text.strip()
        if not text:
            continue
        lines.append(str(i))
        lines.append(f"{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}")
        lines.append(text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


class SubtitleGenerator:
    """Transcribe audio a segmentos con tiempos y, si hace falta, traduce."""

    def __init__(self, model_size: str = "small", device: str = "auto",
                 compute_type: str = "auto", cpu_threads: int = 0):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self._model = None

    @property
    def available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_size, device=self.device,
                                       compute_type=self.compute_type,
                                       cpu_threads=self.cpu_threads or 0)
        return self._model

    def generate(self, audio_path: Path, target_lang: str = "es",
                 source_lang: Optional[str] = None) -> List[Segment]:
        from tqdm import tqdm

        model = self._load()
        # 1) transcripción. Si source_lang se especifica, NO se autodetecta
        #    (evita errores tipo "detectó jemer con 45% de confianza").
        forced = None if (not source_lang or source_lang == "auto") else source_lang
        segments_iter, info = model.transcribe(
            str(audio_path), task="transcribe", language=forced)
        detected = forced or (info.language or "").lower()
        if forced:
            logger.info("Idioma de origen forzado: %s", forced)
        else:
            logger.info("Idioma detectado: %s (conf. %.2f)", detected,
                        getattr(info, "language_probability", 0.0) or 0.0)

        segments = []
        with tqdm(total=round(info.duration, 1), unit="s", desc="Transcribiendo") as bar:
            for s in segments_iter:
                segments.append(Segment(s.start, s.end, s.text))
                bar.update(max(0.0, round(s.end - bar.n, 1)))

        if not target_lang or target_lang == detected:
            return segments

        if target_lang == "en":
            # Whisper traduce nativamente a inglés.
            seg_iter, _ = model.transcribe(str(audio_path), task="translate",
                                           language=forced)
            return [Segment(s.start, s.end, s.text) for s in seg_iter]

        # Destino distinto de inglés (p.ej. español). Ruta robusta: si el audio
        # NO es inglés, primero lo pasamos a inglés con Whisper (traducción nativa)
        # y luego inglés -> destino con argos. Así solo se necesita el paquete
        # en->es (el más común) y funciona para cualquier idioma de origen.
        if detected == "en":
            base = segments
        else:
            seg_iter, _ = model.transcribe(str(audio_path), task="translate",
                                           language=forced)
            base = [Segment(s.start, s.end, s.text) for s in seg_iter]

        translated = self._translate_segments(base, "en", target_lang)
        if translated is None:
            logger.warning("No se pudo traducir a '%s'; quedan en idioma base. "
                           "Verificá conexión para instalar el paquete de traducción.",
                           target_lang)
            return base
        return translated

    @staticmethod
    def _translate_segments(segments: List[Segment], from_code: str,
                            to_code: str) -> Optional[List[Segment]]:
        try:
            import argostranslate.package as pkg
            import argostranslate.translate as trans
        except ImportError:
            logger.warning("argos-translate no instalado; sin traducción.")
            return None
        try:
            translation = SubtitleGenerator._ensure_translation(pkg, trans,
                                                                from_code, to_code)
            if translation is None:
                return None
            out = [Segment(s.start, s.end, translation.translate(s.text))
                   for s in segments]
            logger.info("Subtítulos traducidos %s -> %s.", from_code, to_code)
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("Falló la traducción (%s).", exc)
            return None

    @staticmethod
    def _ensure_translation(pkg, trans, from_code: str, to_code: str):
        """Devuelve el objeto de traducción from->to, instalando el paquete si falta."""
        def find():
            langs = trans.get_installed_languages()
            src = next((l for l in langs if l.code == from_code), None)
            dst = next((l for l in langs if l.code == to_code), None)
            if src and dst:
                return src.get_translation(dst)
            return None

        t = find()
        if t is not None:
            return t
        # No está instalado: intentar descargarlo (requiere internet, una vez).
        logger.info("Instalando paquete de traducción %s->%s ...", from_code, to_code)
        try:
            pkg.update_package_index()
            for p in pkg.get_available_packages():
                if p.from_code == from_code and p.to_code == to_code:
                    p.install()
                    break
        except Exception as exc:  # noqa: BLE001
            logger.warning("No se pudo instalar el paquete de traducción (%s).", exc)
            return None
        return find()
