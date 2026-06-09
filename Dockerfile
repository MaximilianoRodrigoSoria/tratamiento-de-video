FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    unzip \
    libvulkan1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Modelo de detección de caras (opcional, para anclaje de tono de piel en el
# modo --color skin-lut). Best-effort: si no hay red en el build, no falla.
RUN mkdir -p /workspace/app/models && \
    curl -fsSL -o /workspace/app/models/deploy.prototxt \
      https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt && \
    curl -fsSL -o /workspace/app/models/res10_300x300_ssd_iter_140000.caffemodel \
      https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel \
    || echo "Modelo de caras no descargado (opcional); skin-lut usará referencias neutras."

# Real-ESRGAN (ncnn-vulkan) para super-resolución por IA en GPU (modo --upscale ai).
# Best-effort: si no hay red en el build, el pipeline cae a Lanczos.
ENV REALESRGAN_BIN=/opt/realesrgan/realesrgan-ncnn-vulkan
RUN mkdir -p /opt/realesrgan && cd /opt/realesrgan && \
    curl -fsSL -o re.zip \
      https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip && \
    unzip -o re.zip && rm re.zip && \
    chmod +x realesrgan-ncnn-vulkan \
    || echo "Real-ESRGAN no instalado (opcional); --upscale ai caerá a Lanczos."

# Precarga del modelo Whisper (subtítulos) y del paquete de traducción a español.
# Best-effort: si no hay red en el build, se descargan en el primer uso.
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small')" \
    || echo "Modelo Whisper no precargado; se baja al primer uso."
RUN python -c "import argostranslate.package as p; p.update_package_index(); [pkg.install() for pkg in p.get_available_packages() if pkg.to_code=='es' and pkg.from_code=='en']" \
    || echo "Paquete de traducción no precargado."

# Piper TTS (local/offline) para el doblaje: voz en español sin depender de
# Microsoft (evita los 403 de edge-tts). Best-effort; si falla, cae a edge-tts.
ENV PIPER_BIN=/opt/piper/piper
ENV PIPER_MODEL=/opt/piper/voice_m.onnx
ENV PIPER_MODEL_M=/opt/piper/voice_m.onnx
ENV PIPER_MODEL_F=/opt/piper/voice_f.onnx
ENV LD_LIBRARY_PATH=/opt/piper
ARG HF=https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_ES
RUN cd /opt && \
    curl -fsSL -o piper.tgz \
      https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz && \
    tar -xzf piper.tgz && rm piper.tgz && \
    curl -fsSL -o /opt/piper/voice_m.onnx      ${HF}/davefx/medium/es_ES-davefx-medium.onnx && \
    curl -fsSL -o /opt/piper/voice_m.onnx.json ${HF}/davefx/medium/es_ES-davefx-medium.onnx.json && \
    curl -fsSL -o /opt/piper/voice_f.onnx      ${HF}/sharvard/medium/es_ES-sharvard-medium.onnx && \
    curl -fsSL -o /opt/piper/voice_f.onnx.json ${HF}/sharvard/medium/es_ES-sharvard-medium.onnx.json \
    || echo "Piper no instalado (opcional); el doblaje caerá a edge-tts."

CMD ["python", "app/launcher.py"]
