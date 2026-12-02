#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

run_id="${1:-${RUN_ID:-4k}}"
src="${2:-${SRC:-rtsp://localhost:9554/live/theta}}"
dec="${3:-${DEC:-nvdec}}"
mode="${4:-${MODE:-PASSTHROUGH}}"
imgsz="${5:-${IMGSZ:-640}}"
mask_style="${6:-${MASK_STYLE:-box}}"
enc="${7:-${ENC:-1}}"
sink="${8:-${SINK:-rtmp}}"
bitrate="${9:-${BITRATE:-40M}}"
cv_thread="${10:-${CV_THREAD:-4}}"
dur="${11:-${RUN_SECONDS:-0}}"

if [[ ! "$run_id" =~ ^[[:alnum:]_.-]+$ ]]; then
  echo "[ERROR] Use only letters, numbers, dots, underscores or hyphens in RUN_ID." >&2
  exit 1
fi
if [[ ! "$dur" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "[ERROR] RUN_SECONDS must be a nonnegative number." >&2
  exit 1
fi

stamp="$(date +%Y%m%d_%H%M%S)"
mkdir -p output
out_dir="$(mktemp -d "output/${run_id}_${stamp}_XXXXXX")"
run_id="${out_dir##*/}"
container_name="pod-yolo-${run_id}"
net_csv="$out_dir/net_raw_${stamp}.csv"
NET_PID=""
APP_PID=""

cleanup() {
  if [[ -n "$NET_PID" ]]; then
    kill -TERM "$NET_PID" 2>/dev/null || true
    wait "$NET_PID" 2>/dev/null || true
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
  -e OUT_RTMP="rtmp://localhost:9935/live/theta_blurred" \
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
