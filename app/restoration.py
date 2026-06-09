"""Motor de restauración: construye el plan de correcciones y lo ejecuta.

Clases:
- ``RestorationPlan``  : lista ordenada de operaciones + guard de color.
- ``PlanBuilder``      : traduce un Analysis (+ modo) en un RestorationPlan.
- ``RestorationPipeline`` : orquesta un video o un lote completo.
"""
from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import cv2
import numpy as np
from tqdm import tqdm

from analysis import Analysis, ColorNoiseAnalyzer
from corrections import (
    ChromaDenoise,
    ClaheContrast,
    ColorSanityGuard,
    FrameOperation,
    GrayWorldWhiteBalance,
    HighlightRecovery,
    SpatialDenoise,
    UnsharpMask,
    WarmCastReduction,
)
from color_lut import ColorLutBuilder, FaceSkinLocator
from dubbing import Dubber, estimate_genders
from decoding import FrameSource
from encoding import FfmpegMuxer
from media import probe_media
from samples import SampleSaver
from subtitles import SubtitleGenerator, write_srt
from upscale import RealEsrganUpscaler, UpscaleUnavailable

logger = logging.getLogger(__name__)

MODE_MULTIPLIERS = {"conservative": 0.65, "quality": 1.00, "auto": 0.85}

# Nitidez vía FFmpeg CAS (Contrast Adaptive Sharpening): más limpio que unsharp,
# sin halos, y corre en el pase de encode (rápido). 'max' suma un unsharp fino.
CAS_STRENGTH = {"soft": 0.45, "medium": 0.70, "strong": 0.90, "max": 0.95}


def sharpen_video_filter(level: str) -> str:
    if level in (None, "off", "none"):
        return ""
    strength = CAS_STRENGTH.get(level, 0.70)
    if level == "max":
        return f"cas={strength},unsharp=5:5:0.6:5:5:0.0"
    return f"cas={strength}"


@dataclass
class RestorationPlan:
    operations: List[FrameOperation] = field(default_factory=list)
    guard: ColorSanityGuard = field(default_factory=ColorSanityGuard)

    def process(self, frame: np.ndarray) -> np.ndarray:
        original = frame
        result = frame
        for op in self.operations:
            result = op.apply(result)
        return self.guard.apply(original, result)

    def describe(self) -> List[str]:
        return [f"{op.category}:{op.describe()}" for op in self.operations]


class PlanBuilder:
    """Convierte las acciones recomendadas del análisis en operaciones concretas."""

    def build(self, analysis: Analysis, mode: str, include_color: bool = True,
              denoise_override: str = "auto", contrast_override: str = "auto") -> RestorationPlan:
        """Plan de color y ruido (OpenCV). La nitidez se aplica aparte, en FFmpeg.

        - ``include_color=False`` omite el balance de color OpenCV (lo hace la LUT
          o se pidió 'none').
        - ``denoise_override`` / ``contrast_override``: 'auto' usa el análisis;
          'off' desactiva; 'soft'/'medium' fuerzan. Permiten correr cada
          operación por separado."""
        actions = analysis.recommended_actions
        m = MODE_MULTIPLIERS.get(mode, 0.85)
        ops: List[FrameOperation] = []

        if include_color and actions["highlight_recovery"] != "none":
            ops.append(HighlightRecovery())

        if include_color:
            if actions["white_balance"] == "medium":
                ops.append(GrayWorldWhiteBalance(0.50 * m))
            elif actions["white_balance"] == "soft":
                ops.append(GrayWorldWhiteBalance(0.32 * m))

            reduce_red = float(actions.get("reduce_red", 0.0)) * m
            increase_blue = float(actions.get("increase_blue", 0.0)) * m
            reduce_blue = float(actions.get("reduce_blue", 0.0)) * m
            if reduce_red > 0 or increase_blue > 0:
                ops.append(WarmCastReduction(reduce_red, increase_blue))
            if reduce_blue > 0:
                # dominante fría: bajamos azul subiendo rojo de forma simétrica
                ops.append(WarmCastReduction(reduce_red=-reduce_blue * 0.5, increase_blue=-reduce_blue))

        # --- Ruido (croma + espacial), con override ---
        chroma = actions.get("chroma_denoise", "none")
        spatial = actions["denoise"]
        if denoise_override == "off":
            chroma, spatial = "none", "none"
        elif denoise_override in ("soft", "medium"):
            chroma = denoise_override
            spatial = denoise_override
        if chroma == "medium":
            ops.append(ChromaDenoise(luma_strength=2, chroma_strength=8))
        elif chroma == "soft":
            ops.append(ChromaDenoise(luma_strength=1, chroma_strength=5))
        if spatial != "none":
            ops.append(SpatialDenoise(spatial))

        # --- Contraste, con override ---
        contrast = actions["contrast"] if contrast_override == "auto" else contrast_override
        if contrast in ("soft", "on"):
            ops.append(ClaheContrast(0.22 * m))

        return RestorationPlan(operations=ops)

    def resolve_sharpen_level(self, analysis: Analysis, override: str) -> str:
        """Devuelve el nivel de nitidez efectivo ('off'/'soft'/.../'max')."""
        if override == "auto":
            return analysis.recommended_actions.get("sharpen", "none")
        return override


class RestorationPipeline:
    """Orquestador de alto nivel para analizar y restaurar videos."""

    VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".mpeg", ".mpg", ".wmv", ".m4v"}

    def __init__(self, output_dir: Path, reports_dir: Path, samples_dir: Path,
                 temp_dir: Path, deinterlace: str = "auto", max_frames: int = 0,
                 sharpen: str = "auto", color: str = "classic",
                 scale: str = "none", denoise: str = "auto", contrast: str = "auto",
                 upscale: str = "none", upscale_factor: int = 4,
                 subtitles: str = "off", subtitle_lang: str = "es",
                 audio_lang: str = "auto",
                 whisper_model: str = "small", dub_voice: str = "es-AR-TomasNeural",
                 threads: int = 0, label: str = "", face_model_dir: Path = None):
        self.output_dir = output_dir
        self.reports_dir = reports_dir
        self.samples_dir = samples_dir
        self.temp_dir = temp_dir
        self.deinterlace = deinterlace
        self.max_frames = max_frames  # 0 = sin límite (procesa todo)
        self.sharpen = sharpen  # "auto" | "off" | "soft" | "medium" | "strong" | "max"
        self.color = color  # "classic" (OpenCV) | "skin-lut" (referencia + LUT FFmpeg)
        self.scale = scale  # "none" | altura objetivo ("720"/"1080"/"1440"/"2160")
        self.denoise = denoise  # "auto" | "off" | "soft" | "medium"
        self.contrast = contrast  # "auto" | "off"
        self.upscale = upscale  # "none" | "ai" (Real-ESRGAN)
        self.subtitles = subtitles  # "off" | "soft" | "hard" | "both"
        self.subtitle_lang = subtitle_lang
        self.audio_lang = audio_lang  # "auto" o idioma forzado (en/es/...)
        self.threads = threads  # 0 = sin límite; >0 = modo eco
        self.label = label  # sufijo del archivo de salida (para no pisar resultados)

        self.analyzer = ColorNoiseAnalyzer()
        self.plan_builder = PlanBuilder()
        self.muxer = FfmpegMuxer(threads=threads)
        self.sampler = SampleSaver(samples_dir)
        # Detector de caras opcional: se activa solo si el modelo está presente.
        model_dir = face_model_dir or (Path(__file__).resolve().parent / "models")
        locator = FaceSkinLocator(model_dir)
        self.lut_builder = ColorLutBuilder(locator)
        self.upscaler = RealEsrganUpscaler(factor=upscale_factor)
        self.subtitler = SubtitleGenerator(model_size=whisper_model, cpu_threads=threads)
        self.dubber = Dubber(voice=dub_voice)

    # ---- API de lote -------------------------------------------------
    def find_videos(self, input_dir: Path) -> List[Path]:
        return sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.VIDEO_EXTENSIONS
        )

    def run_batch(self, mode: str, input_dir: Path) -> None:
        for d in (self.output_dir, self.reports_dir, self.samples_dir, self.temp_dir):
            d.mkdir(parents=True, exist_ok=True)

        if mode == "resubtitle":
            self.resubtitle_outputs()
            return

        videos = self.find_videos(input_dir)
        if not videos:
            logger.warning("No se encontraron videos en: %s", input_dir)
            return

        for video in videos:
            try:
                if mode == "subtitle-only":
                    self.subtitle_only(video)
                elif mode == "dub":
                    self.dub_video(video)
                else:
                    self.process_one(video, mode)
            except Exception as exc:  # noqa: BLE001 - reportar y seguir con el resto
                logger.error("Error procesando %s: %s", video.name, exc)

    def subtitle_only(self, video: Path) -> None:
        """Subtitula un video sin restaurar la imagen (copia el video tal cual)."""
        logger.info("=" * 70)
        logger.info("Solo subtitular: %s", video.name)
        if self.subtitles == "off":
            self.subtitles = "hard"  # en este modo, al menos quemar
        out = self.output_dir / f"{video.stem}_subtitulado.mp4"
        copy = subprocess.run(["ffmpeg", "-y", "-i", str(video), "-c", "copy", str(out)],
                              capture_output=True, text=True)
        if copy.returncode != 0:
            # algunos contenedores no admiten copy directo; reencodear liviano
            subprocess.run(["ffmpeg", "-y", "-i", str(video), "-c:v", "libx264",
                            "-crf", "18", "-c:a", "aac", str(out)], capture_output=True)
        self._subtitle(out, video)
        logger.info("Video subtitulado: %s", out.name)

    def dub_video(self, video: Path) -> None:
        """Reemplaza el audio por una voz sintética traducida (experimental)."""
        logger.info("=" * 70)
        logger.info("Doblaje (traducir audio): %s", video.name)
        if not self.subtitler.available:
            logger.warning("faster-whisper no disponible; no se puede doblar.")
            return
        if not self.dubber.available:
            logger.warning("edge-tts/pydub no disponibles; no se puede doblar.")
            return

        wav = self.temp_dir / f"{video.stem}_audio.wav"
        if subprocess.run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1",
                           "-ar", "16000", str(wav)], capture_output=True).returncode != 0:
            logger.warning("No se pudo extraer el audio; sin doblaje.")
            return

        logger.info("Transcribiendo y traduciendo a '%s'...", self.subtitle_lang)
        segments = self.subtitler.generate(wav, self.subtitle_lang, self.audio_lang)
        if not segments:
            logger.warning("Sin segmentos de texto; no se generó doblaje.")
            wav.unlink(missing_ok=True)
            return

        # Estimar género por tramo (antes de borrar el audio original).
        genders = estimate_genders(wav, segments)
        wav.unlink(missing_ok=True)

        info = probe_media(video)
        total = info.duration if (info and info.duration) else (segments[-1].end + 1.0)
        out = self.output_dir / f"{video.stem}_doblado.mp4"

        try:
            track = self.dubber.synth_track(segments, total, self.temp_dir, genders)
        except Exception as exc:  # noqa: BLE001
            logger.error("Doblaje falló (%s). Dejo el video con el audio ORIGINAL.", exc)
            r = subprocess.run(["ffmpeg", "-y", "-i", str(video), "-c", "copy", str(out)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                logger.error("No se pudo generar la copia: %s", (r.stderr or "")[-400:])
            return

        r = subprocess.run([
            "ffmpeg", "-y", "-i", str(video), "-i", str(track),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
        ], capture_output=True, text=True)
        track.unlink(missing_ok=True)
        if r.returncode != 0:
            logger.error("FFmpeg falló al generar el doblado: %s", (r.stderr or "")[-400:])
            return
        logger.info("Video doblado: %s", out.name)

    def resubtitle_outputs(self) -> None:
        """Re-aplica los .srt editados de output/ a sus videos, sin transcribir.

        Busca cada ``output/<nombre>.srt`` y lo vuelve a aplicar a
        ``output/<nombre>.mp4``: por defecto quema una copia ``*_sub.mp4`` y,
        si se pidió 'soft'/'both', también embebe la pista."""
        srts = sorted(self.output_dir.glob("*.srt"))
        if not srts:
            logger.warning("No hay .srt en %s para re-subtitular. "
                           "Generá subtítulos primero y editá el .srt.", self.output_dir)
            return

        mode_eff = self.subtitles if self.subtitles in ("soft", "hard", "both") else "hard"
        for srt in srts:
            video = srt.with_suffix(".mp4")
            if not video.exists():
                logger.warning("Sin video para %s (busqué %s).", srt.name, video.name)
                continue
            logger.info("Re-subtitulando %s con %s", video.name, srt.name)
            srt_arg = str(srt).replace("\\", "/")
            if mode_eff in ("soft", "both"):
                self._embed_soft_subs(video, srt_arg)
            if mode_eff in ("hard", "both"):
                self._burn_hard_subs(video, srt_arg)

    # ---- API de un video --------------------------------------------
    def process_one(self, video: Path, mode: str) -> None:
        logger.info("=" * 70)
        logger.info("Procesando: %s", video.name)

        info = probe_media(video)
        source = FrameSource(video, self.temp_dir, info, self.deinterlace).prepare()
        if source.transcoded:
            logger.info("Decodificación vía copia transcodificada (%s).", source.decode_path.name)

        analysis = self.analyzer.analyze(source, video.name)
        report_path = self.reports_dir / f"{video.stem}_analysis.json"
        report_path.write_text(
            json.dumps(analysis.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Perfil detectado: %s | reporte: %s",
                    analysis.detected_profile, report_path.name)

        # Muestras "antes" desde la copia decodificable.
        self.sampler.save(source.decode_path, video.stem, "before")

        if mode == "analyze-only":
            source.cleanup()
            return

        effective_mode = "quality" if mode == "auto" else mode

        # Color por LUT (referencia): genera un .cube y desactiva el color OpenCV.
        lut_path = None
        use_lut = self.color == "skin-lut" and self.muxer.available
        include_color = self.color == "classic"  # 'none' no aplica color
        if use_lut:
            lut_path = self.temp_dir / f"{video.stem}.cube"
            frames = self._sample_frames(source, 60)
            lut_info = self.lut_builder.build(frames, lut_path)
            (self.reports_dir / f"{video.stem}_color.json").write_text(
                json.dumps(lut_info, indent=2, ensure_ascii=False), encoding="utf-8")

        plan = self.plan_builder.build(analysis, effective_mode, include_color=include_color,
                                       denoise_override=self.denoise,
                                       contrast_override=self.contrast)
        sharpen_level = self.plan_builder.resolve_sharpen_level(analysis, self.sharpen)
        logger.info("Color: %s | plan ruido: %s | nitidez (CAS): %s",
                    "LUT referencia" if use_lut else "OpenCV clásico",
                    plan.describe() or ["(ninguna)"], sharpen_level)

        output = self._restore(source, video, analysis, plan, effective_mode,
                               has_audio=bool(info.has_audio) if info else True,
                               sharpen_level=sharpen_level, lut_path=lut_path)
        logger.info("Video generado: %s", output)

        if self.subtitles != "off" and (not info or info.has_audio):
            self._subtitle(output, video)

        self.sampler.save(output, video.stem, "after")
        source.cleanup()

    def _subtitle(self, video_out: Path, original: Path) -> None:
        """Transcribe el audio, genera el .srt y lo agrega al video (quemado/embebido)."""
        if not self.subtitler.available:
            logger.warning("faster-whisper no disponible; se omiten los subtítulos.")
            return

        wav = self.temp_dir / f"{original.stem}_audio.wav"
        extract = subprocess.run(
            ["ffmpeg", "-y", "-i", str(original), "-vn", "-ac", "1", "-ar", "16000",
             str(wav)], capture_output=True, text=True)
        if extract.returncode != 0:
            logger.warning("No se pudo extraer el audio; sin subtítulos.")
            return

        logger.info("Transcribiendo audio (Whisper) -> subtítulos en '%s'...", self.subtitle_lang)
        try:
            segments = self.subtitler.generate(wav, self.subtitle_lang, self.audio_lang)
        except Exception as exc:  # noqa: BLE001
            logger.error("Falló la transcripción (%s); sin subtítulos.", exc)
            wav.unlink(missing_ok=True)
            return
        wav.unlink(missing_ok=True)

        # El .srt se guarda junto al video (mismo nombre) para editarlo y
        # poder re-aplicarlo después con la opción "re-subtitular".
        srt_path = video_out.with_suffix(".srt")
        write_srt(segments, srt_path)
        logger.info("Subtítulos: %s (%d líneas)", srt_path.name, len(segments))

        srt_arg = str(srt_path).replace("\\", "/")
        if self.subtitles in ("soft", "both"):
            self._embed_soft_subs(video_out, srt_arg)
        if self.subtitles in ("hard", "both"):
            self._burn_hard_subs(video_out, srt_arg)

    def _embed_soft_subs(self, video_out: Path, srt_arg: str) -> None:
        """Agrega el SRT como pista de subtítulos (toggleable) sin recodificar el video."""
        tmp = video_out.with_name(video_out.stem + "_softsub.mp4")
        cmd = ["ffmpeg", "-y", "-i", str(video_out), "-i", srt_arg,
               "-map", "0", "-map", "1", "-c", "copy", "-c:s", "mov_text",
               "-metadata:s:s:0", f"language={self.subtitle_lang}", str(tmp)]
        if subprocess.run(cmd, capture_output=True, text=True).returncode == 0:
            tmp.replace(video_out)
        else:
            tmp.unlink(missing_ok=True)
            logger.warning("No se pudo embeber la pista de subtítulos.")

    def _burn_hard_subs(self, video_out: Path, srt_arg: str) -> None:
        """Genera una copia con los subtítulos 'quemados' (siempre visibles)."""
        burned = video_out.with_name(video_out.stem + "_sub.mp4")
        style = "FontSize=18,Outline=1,Shadow=0,MarginV=20"
        cmd = ["ffmpeg", "-y", "-i", str(video_out),
               "-vf", f"subtitles='{srt_arg}':force_style='{style}'",
               "-c:a", "copy", str(burned)]
        if subprocess.run(cmd, capture_output=True, text=True).returncode == 0:
            logger.info("Video con subtítulos quemados: %s", burned.name)
        else:
            burned.unlink(missing_ok=True)
            logger.warning("No se pudieron quemar los subtítulos.")

    def _sample_frames(self, source: FrameSource, count: int) -> List[np.ndarray]:
        """Lee ``count`` frames repartidos a lo largo del video para estimar color."""
        cap = source.open()
        _, _, _, total = source.properties_from(cap)
        if total <= 0:
            total = count * 10
        step = max(1, total // count)
        frames, idx = [], 0
        while len(frames) < count:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frames.append(frame)
            idx += 1
        cap.release()
        return frames

    def _restore(self, source: FrameSource, original: Path, analysis: Analysis,
                 plan: RestorationPlan, mode: str, has_audio: bool,
                 sharpen_level: str = "none", lut_path: Path = None) -> Path:
        # Si no hay FFmpeg, la nitidez se hace en OpenCV como fallback.
        if not self.muxer.available and sharpen_level not in ("none", "off", None):
            fallback = {"max": "strong"}.get(sharpen_level, sharpen_level)
            plan.operations.append(UnsharpMask(fallback))

        cap = source.open()
        width, height, fps, total = source.properties_from(cap)
        fps = fps or analysis.fps or 25.0

        temp_raw = self.temp_dir / f"{original.stem}_processed_raw.mp4"
        suffix = self.label if self.label else f"restaurado_{mode}"
        output_video = self.output_dir / f"{original.stem}_{suffix}.mp4"

        writer = cv2.VideoWriter(
            str(temp_raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("No se pudo crear el archivo temporal de video.")

        written = 0
        limit = self.max_frames if self.max_frames > 0 else None
        bar_total = min(total, limit) if (total and limit) else (total or limit)
        with tqdm(total=bar_total or None, unit="frame") as bar:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(plan.process(frame))
                written += 1
                bar.update(1)
                if limit and written >= limit:
                    break
        cap.release()
        writer.release()

        if written == 0:
            raise RuntimeError(
                f"Se escribieron 0 frames para '{original.name}'. Abortando para no "
                "generar un video vacío (revisá la decodificación del origen)."
            )

        # ---- Super-resolución IA (Real-ESRGAN), si se pidió y está disponible ----
        if self.upscale == "ai" and self.muxer.available and self.upscaler.available:
            # El color se aplica ANTES del upscale para que la IA trabaje sobre
            # tono ya corregido; la nitidez (CAS) va DESPUÉS, a resolución final.
            sr_input = temp_raw
            if lut_path is not None and lut_path.exists():
                sr_input = self._apply_lut(temp_raw, lut_path)
            logger.info("Super-resolución IA (Real-ESRGAN x%d)...", self.upscaler.factor)
            try:
                upscaled = self.upscaler.upscale_video(sr_input, self.temp_dir, fps)
                self.muxer.mux(upscaled, original, output_video, has_audio=has_audio,
                               video_filter=sharpen_video_filter(sharpen_level))
                for f in {temp_raw, sr_input, upscaled}:
                    f.unlink(missing_ok=True)
                return output_video
            except UpscaleUnavailable as exc:
                logger.error("Upscale IA falló (%s); continúo con reescalado clásico.", exc)
        elif self.upscale == "ai":
            logger.warning("Real-ESRGAN no disponible; uso reescalado clásico (Lanczos).")

        # ---- Camino clásico: LUT + Lanczos + CAS aplicados en el muxeo ----
        if self.muxer.available:
            filters = []
            if lut_path is not None and lut_path.exists():
                # lut3d necesita la ruta con las barras escapadas para FFmpeg.
                filters.append("lut3d=" + str(lut_path).replace("\\", "/"))
            # Reescalado de alta calidad (Lanczos). Va antes del sharpen para
            # afilar a la resolución final. No agrega detalle real (eso es IA SR).
            if self.scale not in ("none", "", None):
                target_h = int(self.scale)
                if target_h != height:
                    filters.append(f"scale=-2:{target_h}:flags=lanczos")
            sharp = sharpen_video_filter(sharpen_level)
            if sharp:
                filters.append(sharp)
            self.muxer.mux(temp_raw, original, output_video, has_audio=has_audio,
                           video_filter=",".join(filters))
            temp_raw.unlink(missing_ok=True)
        else:
            temp_raw.replace(output_video)
        return output_video

    def _apply_lut(self, src: Path, lut_path: Path) -> Path:
        """Aplica una LUT 3D a un video (sin audio) y devuelve la ruta resultante."""
        out = self.temp_dir / f"{src.stem}_color.mp4"
        cmd = [
            "ffmpeg", "-y", "-i", str(src),
            "-vf", "lut3d=" + str(lut_path).replace("\\", "/"),
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(out),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning("No se pudo pre-aplicar la LUT; sigo sin ella.")
            return src
        return out
