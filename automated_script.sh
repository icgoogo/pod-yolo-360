#!/usr/bin/env bash
set -euo pipefail
# Give the recorder its own process group so it and FFmpeg can finalize on Ctrl+C.
set -m

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

run_id="${1:-${RUN_ID:-4k}}"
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
record_seconds="${RECORD_SECONDS:-15}"

if [[ ! "$run_id" =~ ^[[:alnum:]_.-]+$ ]]; then
  echo "[ERROR] Use only letters, numbers, dots, underscores or hyphens in RUN_ID." >&2
  exit 1
fi
if [[ ! "$dur" =~ ^[0-9]+([.][0-9]+)?$ || ! "$record_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "[ERROR] RUN_SECONDS and RECORD_SECONDS must be nonnegative numbers." >&2
  exit 1
fi

record=0
if [[ "$enc" == 1 && "${sink,,}" == rtmp && ! "$record_seconds" =~ ^0+([.]0+)?$ ]]; then
  record=1
  for cmd in ffmpeg ffprobe timeout; do
    if ! command -v "$cmd" >/dev/null; then
      echo "[ERROR] $cmd is required for recording." >&2
      exit 1
    fi
  done
fi

stamp="$(date +%Y%m%d_%H%M%S)"
mkdir -p output
out_dir="$(mktemp -d "output/${run_id}_${stamp}_XXXXXX")"
run_id="${out_dir##*/}"
container_name="pod-yolo-${run_id}"
net_csv="$out_dir/net_raw_${stamp}.csv"
NET_PID=""
APP_PID=""
RECORD_PID=""

cleanup() {
  if [[ -n "$NET_PID" ]]; then
    kill -TERM "$NET_PID" 2>/dev/null || true
    wait "$NET_PID" 2>/dev/null || true
  fi
  if [[ -n "$RECORD_PID" ]]; then
    kill -INT -- "-$RECORD_PID" 2>/dev/null || true
    wait "$RECORD_PID" 2>/dev/null || true
  fi
  if [[ -n "$APP_PID" ]]; then
    podman stop --ignore --time 15 "$container_name" >/dev/null ||
      echo "[ERROR] Could not stop container $container_name." >&2
    kill -TERM "$APP_PID" 2>/dev/null || true
    wait "$APP_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

check_running() {
  local pid="$1" name="$2" status=0
  if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid" || status=$?
    echo "[ERROR] $name exited early (status $status)." >&2
    exit "$((status == 0 ? 1 : status))"
  fi
}

echo "[RUN] $run_id | dec=$dec | mode=$mode | imgsz=$imgsz | enc=$enc | sink=$sink"
echo "[INFO] Output directory: $out_dir"
python3 net_logger.py --out-csv "$net_csv" &
NET_PID=$!
while [[ ! -s "$net_csv" ]]; do
  check_running "$NET_PID" "Network logger"
  sleep 0.2
done

if [[ -t 0 ]]; then
  read -r -p "Turn on the camera, then press Enter to start Podman. " || exit 1
fi
check_running "$NET_PID" "Network logger"

podman run --rm --name "$container_name" \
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
  pod-yolo &
APP_PID=$!

if [[ "$record" == 1 ]]; then
  echo "[INFO] Waiting for the blurred stream before recording."
  deadline=$((SECONDS + 60))
  while true; do
    check_running "$APP_PID" "Podman app"
    check_running "$NET_PID" "Network logger"
    if stream_type=$(timeout 5s ffprobe -v error -rtsp_transport tcp \
        -select_streams v:0 -show_entries stream=codec_type -of csv=p=0 \
        rtsp://127.0.0.1:8554/live/theta_blurred 2>/dev/null) && [[ "$stream_type" == video* ]]; then
      break
    fi
    if (( SECONDS >= deadline )); then
      echo "[ERROR] The blurred stream did not become readable within 60 seconds." >&2
      exit 1
    fi
    sleep 1
  done
  check_running "$APP_PID" "Podman app"
  check_running "$NET_PID" "Network logger"

  python3 record_incoming.py "$record_seconds" 127.0.0.1 both --out-dir "$out_dir" &
  RECORD_PID=$!
  while kill -0 "$RECORD_PID" 2>/dev/null; do
    check_running "$APP_PID" "Podman app"
    check_running "$NET_PID" "Network logger"
    sleep 1
  done
  status=0
  wait "$RECORD_PID" || status=$?
  RECORD_PID=""
  if (( status != 0 )); then
    echo "[ERROR] Recorder exited with status $status." >&2
    exit "$status"
  fi

  if [[ "$dur" =~ ^0+([.]0+)?$ ]]; then
    podman stop --ignore --time 15 "$container_name" >/dev/null
  fi
fi

while kill -0 "$APP_PID" 2>/dev/null; do
  check_running "$NET_PID" "Network logger"
  sleep 1
done
status=0
wait "$APP_PID" || status=$?
if (( status != 0 )); then
  echo "[ERROR] Podman app exited with status $status." >&2
  exit "$status"
fi
APP_PID=""
echo "[INFO] Experiment finished. Results are in $out_dir."
