# Plan de mejora — Video Restaurador Local

**Objetivo del proyecto:** analizar videos digitalizados de VHS (dominantes de color rojas/azules, bajo contraste, ruido) y corregirlos automáticamente conservando el audio.

**Fecha de revisión:** 2026-06-08
**Estado actual:** el pipeline **no cumple su objetivo** sobre el material de prueba. La causa raíz se detalla abajo (P0-1).

---

## 1. Diagnóstico de la falla reportada

El traceback que se corta en `0/11255` no es un problema de hardware. La secuencia real es:

1. El input `input/01.mp4` está codificado en **AV1** (1280×720, 11255 frames).
2. El **FFmpeg embebido en `opencv-python-headless` no puede decodificar AV1** en esta plataforma. Cada `cap.read()` devuelve `False` (los mensajes `Your platform doesn't support hardware accelerated AV1 decoding` / `Get current frame error` son el síntoma).
3. En **análisis**, el bucle no lee ningún frame: el reporte sale con `sampled_frames: 0` y todos los scores en `0.0`. No falla, pero el diagnóstico es basura — detecta `low_contrast_soft_video` solo porque `contrast_score (0) < 35`.
4. En **restauración**, al no leer frames se escribe un `temp_raw.mp4` vacío (Duration `00:00:00`). Luego `encode_with_ffmpeg` corre y FFmpeg aborta con `Stream map '0:v:0' matches no streams` → `RuntimeError`. **Ese es el crash.**

Dato relevante: el `ffmpeg` del **sistema** (instalado en el Dockerfile) sí tiene `libdav1d` y decodifica AV1 sin problema. El roto es exclusivamente el decoder interno de OpenCV.

---

## 2. Hallazgos priorizados

### P0 — Bloqueantes (rompen la funcionalidad central)

| # | Hallazgo | Impacto |
|---|----------|---------|
| P0-1 | OpenCV no decodifica AV1 (y potencialmente otros codecs no soportados por su FFmpeg interno). | El análisis devuelve ceros y la restauración crashea. |
| P0-2 | No hay *guard*: si se leen 0 frames, el pipeline continúa con datos inválidos en vez de abortar con un mensaje claro. | Reportes y videos corruptos silenciosos. |

**Fix P0-1 (recomendado):** antes de procesar cada video, probar si OpenCV puede leer un frame. Si no, **transcodificar a H.264 con el FFmpeg del sistema** a un archivo temporal y usar *esa* copia para todas las lecturas con OpenCV. El video **original** se sigue usando solo para muxear el audio en el paso final, así no se pierde nada de calidad de audio.

**Fix P0-2:** tras el análisis, si `sampled_frames == 0` → `raise RuntimeError` con mensaje explicativo. Igual en `process_video` si se escribieron 0 frames.

### P1 — Calidad de la corrección, específica para VHS

| # | Hallazgo | Detalle |
|---|----------|---------|
| P1-1 | **No hay desentrelazado.** VHS es entrelazado; el material suele tener *combing* (peine) en movimiento. | Aplicar `yadif` (FFmpeg) en el pre-pase de decodificación. |
| P1-2 | **Detección de dominante por media global de canal.** Se deja engañar por escenas dominadas por un color (cielo, pasto, piel). | Usar estimación de balance de blancos más robusta (p. ej. gray-world sobre percentiles, o "white patch" sobre highlights neutros), o medianas en vez de medias. |
| P1-3 | **Ruido de croma / dot crawl** típico de VHS no se trata. El denoise actual es espacial genérico. | Separar denoise de luma vs croma; considerar denoise temporal (`hqdn3d`/`nlmeans` de FFmpeg) que es mucho más efectivo en cinta. |
| P1-4 | **Banda de head-switching** (ruido en las últimas líneas inferiores) no se recorta. | Recorte opcional de N px inferiores + relleno, o `crop` configurable. |
| P1-5 | El perfil `low_contrast_soft_video` se dispara con `contrast_score < 35/42`: umbrales fijos sin calibrar contra material VHS real. | Calibrar umbrales con muestras reales una vez que P0 esté resuelto. |

### P2 — Robustez y correctitud

| # | Hallazgo | Detalle |
|---|----------|---------|
| P2-1 | **Bug de rutas en samples "after".** En `process_video` se llama `save_sample_frames(output_video, samples_dir / video_path.stem, "after")` y dentro la función vuelve a anidar por `video_path.stem`. Resultado: `samples/<stem>/<stem>_restaurado_quality/after` en vez de `samples/<stem>/after`. Las muestras *before/after* no quedan comparables. | Unificar el contrato de rutas: pasar siempre `samples_dir` raíz y el `stem` del video original. |
| P2-2 | **Bug en mensajes de error** (`pipeline.py:43`): el string usa `"\\n"` (barra invertida literal) en vez de `"\n"`. Los errores se imprimen en una sola línea con `\n` literal. | Reemplazar por saltos de línea reales. |
| P2-3 | `total_frames` (`CAP_PROP_FRAME_COUNT`) es poco confiable en varios contenedores; se usa como total de la barra y se persiste en el reporte. | Tras el transcode a H.264 el conteo es fiable; aun así tolerar `0`/`None`. |
| P2-4 | `temp/` no se limpia: quedan `*_processed_raw.mp4` de corridas previas acumulándose. | Borrar el `temp_raw` tras muxear, o limpiar `temp/` al iniciar. |
| P2-5 | `launcher.open_folder` usa `os.startfile` (solo Windows) dentro de un contenedor Linux. | Detectar entorno o eliminar la función; está envuelta en try/except así que no rompe, pero no funciona. |

### P3 — Performance y UX

| # | Hallazgo | Detalle |
|---|----------|---------|
| P3-1 | `cv2.fastNlMeansDenoisingColored` por frame es **muy lento** (potencialmente horas en 11k frames a 720p). Hoy no se dispara en este input, pero sí en los perfiles con `denoise=medium/soft`. | Sustituir por denoise de FFmpeg (`hqdn3d`/`nlmeans`) en el pase de video, mucho más rápido, o reducir parámetros / bajar resolución de trabajo. |
| P3-2 | Procesamiento estrictamente secuencial, sin reanudación. | Opcional: procesar por chunks / multiproceso si el volumen lo justifica. |
| P3-3 | El "antes/después" son solo 4 JPGs sueltos; no hay un comparativo visual cómodo. | Generar un *contact sheet* o un par lado-a-lado por muestra. |

---

## 3. Plan de implementación por fases

**Fase 1 — Desbloquear (P0).** *Prioridad inmediata.*
Helper `ensure_decodable()`: si OpenCV no lee un frame del original, transcodificar a H.264 con FFmpeg del sistema (`-c:v libx264 -crf 16 -pix_fmt yuv420p`, sin audio) a `temp/<stem>_decodable.mp4`. Enrutar todas las lecturas de OpenCV (análisis, samples, restauración) a esa copia; usar el original solo para el audio en el mux final. Agregar guards de "0 frames". Con esto el proyecto vuelve a funcionar de punta a punta.

**Fase 2 — Calidad VHS (P1).**
Incorporar `yadif` (desentrelazado) y, opcionalmente, denoise temporal (`hqdn3d`) y recorte de head-switching en el pase de FFmpeg. Mejorar la estimación de dominante de color (percentiles/medianas en vez de medias). Recalibrar umbrales con muestras reales de VHS.

**Fase 3 — Robustez (P2).**
Corregir rutas de samples, el bug `\n`, limpieza de `temp/`, manejo de `total_frames` no confiable, y limpiar `open_folder`.

**Fase 4 — Performance/UX (P3).**
Migrar el denoise pesado a FFmpeg, generar comparativos before/after más útiles, y evaluar paralelismo si hace falta.

---

## 4. Recomendación

Empezar por **Fase 1** ya: es lo que separa "el proyecto crashea / produce videos vacíos" de "funciona end-to-end con audio". Es un cambio acotado y de bajo riesgo (~40-60 líneas, sin tocar la lógica de corrección de color). El resto se prioriza según cuánto material AV1/entrelazado real haya que procesar.
