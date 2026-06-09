"""CLI del Video Restaurador.

Punto de entrada delgado: configura logging, parsea argumentos y delega en
``RestorationPipeline``. La función ``run(...)`` se mantiene para que el
launcher interactivo y los scripts .bat existentes sigan funcionando.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from restoration import RestorationPipeline


def apply_thread_limit(threads: int) -> None:
    """Limita el paralelismo para reducir el calor (modo eco). 0 = sin límite."""
    if threads and threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
        try:
            import cv2
            cv2.setNumThreads(threads)
        except Exception:  # noqa: BLE001
            pass
        logging.getLogger(__name__).info(
            "Modo eco: limitado a %d hilos (más lento, menos calor).", threads)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )


def run(mode: str, input_dir: Path, output_dir: Path, reports_dir: Path,
        samples_dir: Path, temp_dir: Path, deinterlace: str = "auto",
        max_frames: int = 0, sharpen: str = "auto", color: str = "classic",
        scale: str = "none", denoise: str = "auto", contrast: str = "auto",
        upscale: str = "none", upscale_factor: int = 4,
        subtitles: str = "off", subtitle_lang: str = "es", audio_lang: str = "auto",
        whisper_model: str = "small", dub_voice: str = "es-AR-TomasNeural",
        threads: int = 0, label: str = "") -> None:
    apply_thread_limit(threads)
    pipeline = RestorationPipeline(
        output_dir=output_dir,
        reports_dir=reports_dir,
        samples_dir=samples_dir,
        temp_dir=temp_dir,
        deinterlace=deinterlace,
        max_frames=max_frames,
        sharpen=sharpen,
        color=color,
        scale=scale,
        denoise=denoise,
        contrast=contrast,
        upscale=upscale,
        upscale_factor=upscale_factor,
        subtitles=subtitles,
        subtitle_lang=subtitle_lang,
        audio_lang=audio_lang,
        whisper_model=whisper_model,
        dub_voice=dub_voice,
        threads=threads,
        label=label,
    )
    pipeline.run_batch(mode, input_dir)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Restaurador de color y ruido para video.")
    parser.add_argument("--input", default="/data/input")
    parser.add_argument("--output", default="/data/output")
    parser.add_argument("--reports", default="/data/reports")
    parser.add_argument("--samples", default="/data/samples")
    parser.add_argument("--temp", default="/data/temp")
    parser.add_argument(
        "--mode",
        choices=["auto", "conservative", "quality", "analyze-only", "resubtitle",
                 "subtitle-only", "dub"],
        default="auto",
    )
    parser.add_argument(
        "--deinterlace",
        choices=["auto", "on", "off"],
        default="auto",
        help="Desentrelazado (yadif). 'auto' lo activa si el origen es entrelazado.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Limita la cantidad de frames a procesar (0 = todos). Útil para previews.",
    )
    parser.add_argument(
        "--sharpen",
        choices=["auto", "off", "soft", "medium", "strong", "max"],
        default="auto",
        help="Nitidez vía FFmpeg CAS. 'auto' la decide el análisis; 'max' suma unsharp.",
    )
    parser.add_argument(
        "--color",
        choices=["classic", "skin-lut", "none"],
        default="classic",
        help="Motor de color. 'classic'=OpenCV; 'skin-lut'=referencia+LUT; 'none'=sin color.",
    )
    parser.add_argument(
        "--denoise",
        choices=["auto", "off", "soft", "medium"],
        default="auto",
        help="Reducción de ruido. 'auto'=segun analisis; 'off'=desactivar; o forzar nivel.",
    )
    parser.add_argument(
        "--contrast",
        choices=["auto", "off"],
        default="auto",
        help="Contraste local (CLAHE). 'auto'=segun analisis; 'off'=desactivar.",
    )
    parser.add_argument(
        "--scale",
        choices=["none", "720", "1080", "1440", "2160"],
        default="none",
        help="Reescalado a la altura indicada con Lanczos (alta calidad). No inventa detalle.",
    )
    parser.add_argument(
        "--upscale",
        choices=["none", "ai"],
        default="none",
        help="Super-resolución IA (Real-ESRGAN, GPU). 'ai' reconstruye detalle; cae a Lanczos si no está disponible.",
    )
    parser.add_argument(
        "--upscale-factor",
        type=int,
        choices=[2, 3, 4],
        default=4,
        help="Factor de la super-resolución IA (x2/x3/x4).",
    )
    parser.add_argument(
        "--subtitles",
        choices=["off", "soft", "hard", "both"],
        default="off",
        help="Subtítulos: 'soft'=pista embebida, 'hard'=quemados, 'both'=ambos.",
    )
    parser.add_argument(
        "--subtitle-lang",
        default="es",
        help="Idioma de salida de los subtítulos (ISO 639-1, p.ej. es/en).",
    )
    parser.add_argument(
        "--audio-lang",
        default="auto",
        help="Idioma del audio de origen (p.ej. en). 'auto' lo detecta Whisper. "
             "Forzarlo evita errores de detección.",
    )
    parser.add_argument(
        "--whisper-model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Tamaño del modelo Whisper (más grande = más preciso y lento).",
    )
    parser.add_argument(
        "--dub-voice",
        default="es-AR-TomasNeural",
        help="Voz de TTS para el doblaje (edge-tts), p.ej. es-AR-ElenaNeural.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Límite de hilos (modo eco). 0 = sin límite. Ej: 2 = más lento y frío.",
    )
    parser.add_argument(
        "--label",
        default="",
        help="Sufijo del archivo de salida: <video>_<label>.mp4. "
             "Evita que distintas operaciones se pisen entre sí.",
    )
    args = parser.parse_args()

    run(
        mode=args.mode,
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        reports_dir=Path(args.reports),
        samples_dir=Path(args.samples),
        temp_dir=Path(args.temp),
        deinterlace=args.deinterlace,
        max_frames=args.max_frames,
        sharpen=args.sharpen,
        color=args.color,
        scale=args.scale,
        denoise=args.denoise,
        contrast=args.contrast,
        upscale=args.upscale,
        upscale_factor=args.upscale_factor,
        subtitles=args.subtitles,
        subtitle_lang=args.subtitle_lang,
        audio_lang=args.audio_lang,
        whisper_model=args.whisper_model,
        dub_voice=args.dub_voice,
        threads=args.threads,
        label=args.label,
    )


if __name__ == "__main__":
    main()
