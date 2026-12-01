#!/usr/bin/env bash

run_id="${1:-${RUN_ID:-4k_$(date +%Y%m%d_%H%M%S)}}"
src="${2:-${SRC:-rtsp://localhost:8554/live/theta}}"
dec="${3:-${DEC:-nvdec}}"
mode="${4:-${MODE:-PASSTHROUGH}}"
imgsz="${5:-${IMGSZ:-640}}"
mask_style="${6:-${MASK_STYLE:-box}}"
enc="${7:-${ENC:-1}}"
sink="${8:-${SINK:-rtmp}}"
bitrate="${9:-${BITRATE:-40M}}"
cv_thread="${10:-${CV_THREAD:-4}}"
dur="${11:-${RUN_SECONDS:-0}}"

echo "============================================================"
echo "[RUN] $run_id  | dec=$dec | mode=$mode | imgsz=$imgsz | enc=$enc | sink=$sink" | duration=$dur"
echo "============================================================"
mkdir -p "output/${run_id}"

podman run --rm \
    --device nvidia.com/gpu=0 \
    --network host \
    -e RUN_ID="$run_id" \
    -e RTSP_URL="$src" \
    -e OUT_RTMP="rtmp://localhost:1935/live/theta_blurred" \
    -e DECODE_BACKEND="$dec" \
    -e ANONYMIZATION_MODE="$mode" \
    -e IMGSZ="$imgsz" \
    -e MASK_STYLE="$mask_style" \
    -e ENCODE="$enc" \
    -e OUT_SINK="$sink" \
    -e OUT_BITRATE="$bitrate" \
    -e CV2_THREADS="$cv_thread" \
    -e RUN_SECONDS="$dur" \
    -v "$(pwd)":/app:Z \
    -v "$(pwd)/output":/app/output:Z \
    -v "$HOME/work":/work:ro \
    pod-yolo