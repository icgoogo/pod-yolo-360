FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    PYTHONUNBUFFERED=1 \
    OUT_DIR=/app/output

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl xz-utils iproute2 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Replace with the verified BtbN Linux64 GPL static build URL (includes h264_cuvid / hevc_cuvid)
RUN curl -L https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz \
    | tar -xJ --strip-components=2 -C /usr/local/bin --wildcards '*/bin/ffmpeg' '*/bin/ffprobe'

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py net_logger.py ./
COPY *.pt ./
COPY rtdetr_v2_r18vd ./rtdetr_v2_r18vd
COPY face_detection_yunet_2023mar.onnx face_detection_yunet.LICENSE* ./

VOLUME ["/app/output"]
CMD ["python", "app.py"]