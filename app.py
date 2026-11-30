"""
# 1. Pure NVDEC Decode Only (local MP4, zero network, zero encode) -> tests B & C
podman run --rm --device nvidia.com/gpu=0 --network host \
  -e RUN_ID="iso_1_nvdec_local" -e RUN_SECONDS=30 \
  -e RTSP_URL="/app/4k_40mbps.mp4" -e DECODE_BACKEND="nvdec" \
  -e ANONYMIZATION_MODE="PASSTHROUGH" -e ENCODE=0 -e OUT_SINK="null" \
  -v "$(pwd)":/app:Z pod-yolo

# 2. NVDEC Decode + Live RTSP Ingest (no encode) -> tests B & C with network ingest
podman run --rm --device nvidia.com/gpu=0 --network host \
  -e RUN_ID="iso_2_nvdec_rtsp" -e RUN_SECONDS=30 \
  -e RTSP_URL="rtsp://localhost:8554/live/theta" -e DECODE_BACKEND="nvdec" \
  -e ANONYMIZATION_MODE="PASSTHROUGH" -e ENCODE=0 -e OUT_SINK="null" \
  -v "$(pwd)":/app:Z pod-yolo

# 3. Decode + x264 Encode Only (no outbound RTMP) -> tests A & F encode ceiling
podman run --rm --device nvidia.com/gpu=0 --network host \
  -e RUN_ID="iso_3_encode_null" -e RUN_SECONDS=30 \
  -e RTSP_URL="rtsp://localhost:8554/live/theta" -e DECODE_BACKEND="nvdec" \
  -e ANONYMIZATION_MODE="PASSTHROUGH" -e ENCODE=1 -e OUT_SINK="null" -e OUT_BITRATE="40M" \
  -v "$(pwd)":/app:Z pod-yolo

# 4. Full End-to-End Run (YOLO / YOLO-PERSON / YUNET / RTDETR) with blur or green index box -> tests A, D, F, G, H
podman run --rm --device nvidia.com/gpu=0 --network host \
  -e RUN_ID="run_4k_yolo_640" -e RUN_SECONDS=60 \
  -e RTSP_URL="rtsp://localhost:8554/live/theta" -e OUT_RTMP="rtmp://localhost:1935/live/theta_blurred" \
  -e DECODE_BACKEND="nvdec" -e ANONYMIZATION_MODE="YOLO" -e IMGSZ=640 \
  -e MASK_STYLE="blur" -e ENCODE=1 -e OUT_SINK="rtmp" -e OUT_BITRATE="40M" \
  -v "$(pwd)":/app:Z pod-yolo
"""

import csv
import json
import logging
import math
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

# Core configuration via environment variables
RTSP_IN = os.getenv("RTSP_URL", "rtsp://localhost:8554/live/theta")
RTMP_OUT = os.getenv("OUT_RTMP", "rtmp://localhost:1935/live/theta_blurred")
MODE = os.getenv("ANONYMIZATION_MODE", "YOLO").upper()
MODEL_PATHS = {
    "YOLO": "yolov8n-face.pt",
    "YOLO-PERSON": "yolo26n.pt",
    "YUNET": "face_detection_yunet_2023mar.onnx",
    "RTDETR": "rtdetr_v2_r18vd",
    "PASSTHROUGH": None,
}
MODEL_PATH = os.getenv("MODEL", MODEL_PATHS.get(MODE))
DECODE_BACKEND = os.getenv("DECODE_BACKEND", "nvdec").lower()   # nvdec | software
ENCODE = os.getenv("ENCODE", "1") == "1"                        # 1 = libx264, 0 = decode-only
OUT_SINK = os.getenv("OUT_SINK", "rtmp").lower()                # rtmp | null
MASK_STYLE = os.getenv("MASK_STYLE", "blur").lower()            # blur | box
IMGSZ = int(os.getenv("IMGSZ", "640"))
TARGET_BITRATE = os.getenv("OUT_BITRATE", "40M")
CUDA_DEVICE = int(os.getenv("CUDA_DEVICE", "0"))
CV2_THREADS = int(os.getenv("CV2_THREADS", "4"))
RUN_SECONDS = float(os.getenv("RUN_SECONDS", "0"))
RUN_ID = os.getenv("RUN_ID") or time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(os.getenv("OUT_DIR", "/app/output")) / RUN_ID

CONF_THRESH = float(os.getenv("CONF_THRESH", "0.2"))
PERSON_MODE = MODE in {"YOLO-PERSON", "RTDETR"}
BOX_MARGIN = float(os.getenv("BOX_MARGIN", "0.001" if PERSON_MODE else "0.23"))
HEAD_RATIO = float(os.getenv("HEAD_RATIO", "0.35" if PERSON_MODE else "0.0"))
IO_TIMEOUT = 10
FPS_WINDOW_NS = 1_000_000_000
MIB = 1024 ** 2

CSV_COLUMNS = (
    "schema_version timestamp_ns mono_ns event frame_idx acq_frame_id acq_timestamp_ns acq_utc_timestamp_ns "
    "t_frame_read_ms t_queue_wait_ms t_infer_ms t_mask_ms t_pipe_write_ms "
    "T_app_post_acquisition_ms T_app_with_acquisition_ms app_received_fps app_processed_fps "
    "frames_read frames_processed frames_dropped_queue frames_read_failed frames_inference_failed frames_written "
    "ffmpeg_frames_output ffmpeg_frames_duplicated ffmpeg_frames_dropped ffmpeg_out_time_us "
    "mode decode_backend encode out_sink mask_style imgsz source_width source_height input_width input_height "
    "boxes_count inference_failed full_frame_masked"
).split()

LOG = logging.getLogger(__name__)


# 1. Single-slot latest-frame reader using zero-copy readinto().
class FreshFrameReader:
    def __init__(self, cmd, width, height):
        self.shape = (height, width, 3)
        self.cond = threading.Condition()
        self.frame = None
        self.stopping = False
        self.finished = False
        self.error = None
        self.frames_read = 0
        self.frames_dropped_queue = 0
        self.frames_read_failed = 0
        self.received_times = deque()

        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, start_new_session=True)
        self.started_ns = time.perf_counter_ns()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        try:
            while not self.stopping:
                frame = np.empty(self.shape, dtype=np.uint8)
                read_start = time.perf_counter_ns()
                size = self.proc.stdout.readinto(frame)
                read_end = time.perf_counter_ns()
                utc_ns = time.time_ns()

                if size != frame.nbytes:
                    if self.stopping:
                        break
                    if size:
                        raise RuntimeError(f"Partial frame from decoder ({size}/{frame.nbytes} bytes)")
                    code = self.proc.wait(timeout=IO_TIMEOUT)
                    if code:
                        raise RuntimeError(f"Decoder exited with code {code}. Check ffmpeg_dec.log")
                    break

                with self.cond:
                    if self.stopping:
                        break
                    if self.frame is not None:
                        self.frames_dropped_queue += 1
                    self.frames_read += 1
                    self.received_times.append(read_end)
                    while self.received_times[0] <= read_end - FPS_WINDOW_NS:
                        self.received_times.popleft()
                    self.frame = (frame, self.frames_read, utc_ns, read_start, read_end, (read_end - read_start) / 1e6)
                    self.cond.notify_all()
        except Exception as exc:
            with self.cond:
                if not self.stopping:
                    self.frames_read_failed += 1
                    self.error = exc
        finally:
            with self.cond:
                self.finished = True
                self.cond.notify_all()

    def read_latest(self, deadline=None):
        with self.cond:
            while self.frame is None and not self.finished and not self.stopping:
                if deadline is None:
                    self.cond.wait(timeout=IO_TIMEOUT)
                    if self.frame is None and not self.finished and not self.stopping:
                        self.frames_read_failed += 1
                        self.stopping = True
                        raise TimeoutError(f"No decoded frame received for {IO_TIMEOUT}s")
                else:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        return None
                    self.cond.wait(timeout=rem)

            if self.stopping:
                return None
            if self.frame is not None:
                item = self.frame
                self.frame = None
                return item
            if self.error is not None:
                raise RuntimeError(str(self.error)) from self.error
            return None

    def snapshot(self):
        with self.cond:
            now = time.perf_counter_ns()
            while self.received_times and self.received_times[0] <= now - FPS_WINDOW_NS:
                self.received_times.popleft()
            return now, len(self.received_times), self.frames_read, self.frames_dropped_queue, self.frames_read_failed

    def stop(self):
        with self.cond:
            self.stopping = True
            self.cond.notify_all()

    def release(self):
        self.stop()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.thread.join()
        self.proc.stdout.close()


# 2. Stream probing, unified preprocessing, and 2-mode masking.
def probe_input(src, input_options):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", *input_options, "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,codec_name",
        "-of", "json", src,
    ], text=True, timeout=15)
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise ValueError("Input has no video stream")
    stream = streams[0]
    width, height = stream.get("width", 0), stream.get("height", 0)
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError(f"Even positive dimensions required, got {width}x{height}")

    for field in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = Fraction(stream.get(field, "0"))
            if 1 <= fps <= 120:
                return stream, fps
        except (ValueError, ZeroDivisionError):
            continue
    return stream, Fraction(os.getenv("STREAM_FPS", "30"))


def adjust_box(box, width, height):
    x1, y1, x2, y2 = box
    if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
        return None
    if HEAD_RATIO > 0.0:
        y2 = y1 + (y2 - y1) * HEAD_RATIO
    dx, dy = (x2 - x1) * BOX_MARGIN, (y2 - y1) * BOX_MARGIN
    x1, y1 = max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy))
    x2, y2 = min(width, math.ceil(x2 + dx)), min(height, math.ceil(y2 + dy))
    return (x1, y1, x2, y2) if (x2 > x1 and y2 > y1) else None


def apply_mask(frame, box, idx):
    x1, y1, x2, y2 = box
    if MASK_STYLE == "box":
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, str(idx), (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        # Fastest CPU anonymization: 8x8 pixelation in-place
        roi = frame[y1:y2, x1:x2]
        small = cv2.resize(roi, (min(8, x2 - x1), min(8, y2 - y1)), interpolation=cv2.INTER_NEAREST)
        roi[:] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def read_encoder_progress(stream, stats):
    fields = {
        "frame": "ffmpeg_frames_output", "dup_frames": "ffmpeg_frames_duplicated",
        "drop_frames": "ffmpeg_frames_dropped", "out_time_us": "ffmpeg_out_time_us",
    }
    pending = {}
    for line in stream:
        key, _, val = line.decode("ascii", errors="replace").partition("=")
        val = val.strip()
        if key in fields and val.lstrip("-").isdigit():
            pending[fields[key]] = int(val)
        elif key == "progress":
            stats.update(pending)
            pending.clear()


def write_frame(stream, frame):
    data = memoryview(frame).cast("B")
    deadline = time.perf_counter() + IO_TIMEOUT
    while data:
        try:
            written = stream.write(data)
            if written:
                data = data[written:]
        except BlockingIOError:
            pass
        if data:
            rem = deadline - time.perf_counter()
            if rem <= 0 or not select.select([], [stream], [], rem)[1]:
                raise TimeoutError(f"FFmpeg encoder pipe stalled for {IO_TIMEOUT}s")


# 3. Background 1 Hz resource sampler (decoupled from hot frame loop).
class ResourceSampler(threading.Thread):
    def __init__(self, decoder_proc, encoder_proc):
        super().__init__(daemon=True)
        self.decoder_proc = decoder_proc
        self.encoder_proc = encoder_proc
        self.stopped = threading.Event()

    def run(self):
        nvml = gpu_handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            nvml = pynvml
            visible = os.getenv("CUDA_VISIBLE_DEVICES")
            gpu_id = str(CUDA_DEVICE) if visible is None else visible.split(",")[CUDA_DEVICE].strip()
            gpu_handle = (nvml.nvmlDeviceGetHandleByIndex(int(gpu_id)) if gpu_id.isdecimal()
                          else nvml.nvmlDeviceGetHandleByUUID(gpu_id))
        except Exception as exc:
            LOG.warning("NVML GPU telemetry unavailable: %s", exc)

        procs = {"python": psutil.Process()}
        for name, child in (("ffmpeg_dec", self.decoder_proc), ("ffmpeg_enc", self.encoder_proc)):
            if child is not None:
                try:
                    procs[name] = psutil.Process(child.pid)
                except psutil.Error:
                    pass

        psutil.cpu_percent()
        for p in procs.values():
            try:
                p.cpu_percent()
            except psutil.Error:
                pass

        with (OUT_DIR / "resources.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("mono_ns", "timestamp_ns", "metric", "value"))
            next_t = time.perf_counter() + 1.0
            while not self.stopped.wait(max(0.0, next_t - time.perf_counter())):
                mono_ns, ts_ns = time.perf_counter_ns(), time.time_ns()
                metrics = {"host.cpu_mean_pct": psutil.cpu_percent()}
                for name, p in procs.items():
                    try:
                        metrics[f"{name}.cpu_pct"] = p.cpu_percent()
                        if name == "python":
                            metrics["python.rss_mb"] = p.memory_info().rss / MIB
                    except psutil.Error:
                        pass
                if gpu_handle is not None:
                    for m, fn in (
                        ("gpu.util_pct", lambda: nvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu),
                        ("gpu.decoder_pct", lambda: nvml.nvmlDeviceGetDecoderUtilization(gpu_handle)[0]),
                        ("gpu.mem_used_mb", lambda: nvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / MIB),
                    ):
                        try:
                            metrics[m] = fn()
                        except nvml.NVMLError:
                            pass
                writer.writerows((mono_ns, ts_ns, k, v) for k, v in metrics.items())
                f.flush()
                next_t += 1.0

        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass


def main():
    if MODE not in MODEL_PATHS:
        raise ValueError(f"Unknown ANONYMIZATION_MODE: {MODE}")
    if DECODE_BACKEND not in {"nvdec", "software"} or OUT_SINK not in {"rtmp", "null"} or MASK_STYLE not in {"blur", "box"}:
        raise ValueError("Invalid DECODE_BACKEND, OUT_SINK, or MASK_STYLE")
    if not ENCODE and OUT_SINK != "null":
        raise ValueError("ENCODE=0 requires OUT_SINK=null")

    cv2.setNumThreads(CV2_THREADS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    is_rtsp = RTSP_IN.startswith(("rtsp://", "rtsps://"))
    input_opts = ["-rtsp_transport", "tcp", "-timeout", "5000000"] if is_rtsp else []

    source, fps = probe_input(RTSP_IN, input_opts)
    width, height = source["width"], source["height"]
    # Always preserve native aspect ratio (fixes 2:1 stretching bug)
    input_h = IMGSZ
    input_w = max(1, round(width * IMGSZ / height))
    gop = max(1, round(fps))

    # Build decoder command (NVDEC cuvid or CPU software)
    cuvid_map = {"h264": "h264_cuvid", "hevc": "hevc_cuvid"}
    dec_input_flags = ["-c:v", cuvid_map.get(source.get("codec_name", "h264"), "h264_cuvid"), "-gpu", str(CUDA_DEVICE)] if DECODE_BACKEND == "nvdec" else []
    decoder_cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "warning",
        *input_opts, *dec_input_flags, "-i", RTSP_IN,
        "-map", "0:v:0", "-an", "-fps_mode", "passthrough", "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
    ]

    # Build encoder command (only used when ENCODE=1)
    output_pts = "settb=1/1000,setpts='if(eq(N,0),0,max(PREV_OUTPTS+1,(RTCTIME-RTCSTART)/1000))'"
    encoder_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-nostats", "-y",
        "-progress", "pipe:1", "-stats_period", "0.5",
        "-probesize", "32", "-analyzeduration", "1", "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
        "-vf", output_pts, "-fps_mode", "vfr", "-enc_time_base", "1:1000",
        "-c:v", "libx264", "-b:v", TARGET_BITRATE, "-maxrate", TARGET_BITRATE, "-bufsize", TARGET_BITRATE,
        "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-g", str(gop),
        "-force_key_frames", "expr:if(isnan(prev_forced_t),1,gte(t,prev_forced_t+1))",
        "-flush_packets", "1",
    ]
    if OUT_SINK == "rtmp":
        encoder_cmd += ["-flvflags", "no_duration_filesize", "-rw_timeout", "5000000", "-f", "flv", RTMP_OUT]
    else:
        encoder_cmd += ["-f", "null", "-"]

    # Load model BEFORE starting the live stream reader so Frame 1 is never stale
    use_cuda = torch.cuda.is_available() and MODE in {"YOLO", "YOLO-PERSON", "RTDETR"}
    device = f"cuda:{CUDA_DEVICE}" if use_cuda else "cpu"
    if MODE in {"YOLO", "YOLO-PERSON"}:
        from ultralytics import YOLO
        model = YOLO(MODEL_PATH)
        stride = int(max(model.model.stride)) if hasattr(model.model, "stride") else 32
        yolo_size = (input_h + (-input_h % stride), input_w + (-input_w % stride))
    elif MODE == "RTDETR":
        from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
        processor = RTDetrImageProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
        model = RTDetrV2ForObjectDetection.from_pretrained(MODEL_PATH, local_files_only=True).to(device).eval()
        person_id = model.config.label2id["person"]
        stride = max(model.config.feat_strides)
        tensor_w = (input_w + stride - 1) // stride * stride
        tensor_h = (input_h + stride - 1) // stride * stride
        target_sizes = torch.tensor([[tensor_h, tensor_w]], device=device)
    elif MODE == "YUNET":
        model = cv2.FaceDetectorYN.create(
            MODEL_PATH, "", (input_w, input_h), CONF_THRESH, 0.3, 5000,
            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
        )

    def detect_boxes(frame):
        if MODE == "PASSTHROUGH":
            return []
        if MODE in {"YOLO", "YOLO-PERSON"}:
            res = model.predict(frame, imgsz=yolo_size, conf=CONF_THRESH, classes=[0], device=device, verbose=False)
            return res[0].boxes.xyxy.cpu().tolist() if (res and res[0].boxes is not None) else []

        resized = cv2.resize(frame, (input_w, input_h))
        sx, sy = width / input_w, height / input_h
        if MODE == "YUNET":
            _, faces = model.detect(resized)
            if faces is None:
                return []
            return [(x * sx, y * sy, (x + w) * sx, (y + h) * sy) for x, y, w, h in faces[:, :4]]

        # Unified fast resize + GPU normalize for RT-DETRv2 (avoids slow CPU PIL resize)
        padded = cv2.copyMakeBorder(resized, 0, tensor_h - input_h, 0, tensor_w - input_w, cv2.BORDER_CONSTANT)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])).to(device).float().div_(255.0)
        with torch.inference_mode():
            outputs = model(pixel_values=tensor)
            res = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=CONF_THRESH)[0]
        boxes = res["boxes"][res["labels"] == person_id].cpu().tolist()
        return [(max(0, x1) * sx, max(0, y1) * sy, min(input_w, x2) * sx, min(input_h, y2) * sy) for x1, y1, x2, y2 in boxes]

    if MODE != "PASSTHROUGH":
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(10):
            detect_boxes(dummy)
        if use_cuda:
            torch.cuda.synchronize(device)

    manifest = {
        "run_id": RUN_ID, "mode": MODE, "model": MODEL_PATH, "decode_backend": DECODE_BACKEND,
        "encode": ENCODE, "out_sink": OUT_SINK, "mask_style": MASK_STYLE, "imgsz": IMGSZ,
        "stream": {"width": width, "height": height, "fps": float(fps), "codec": source.get("codec_name")},
        "model_input": {"width": input_w, "height": input_h},
        "versions": {"pytorch": torch.__version__, "cuda": torch.version.cuda, "opencv": cv2.__version__},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    LOG.info("[%s] %dx%d @ %.2f FPS | decode=%s encode=%s sink=%s mode=%s (%dx%d) mask=%s",
             RUN_ID, width, height, float(fps), DECODE_BACKEND, int(ENCODE), OUT_SINK, MODE, input_w, input_h, MASK_STYLE)

    reader = pipe = progress_thread = sampler = None
    encoder_stats = {}
    frames_processed = frames_written = frames_infer_failed = 0
    processed_times = deque()
    stop_requested = False

    def handle_sig(_s, _f):
        nonlocal stop_requested
        stop_requested = True
        if reader:
            reader.stop()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    dec_log = (OUT_DIR / "ffmpeg_dec.log").open("wb")
    enc_log = (OUT_DIR / "ffmpeg_enc.log").open("wb")
    try:
        reader = FreshFrameReader(decoder_cmd, width, height)
        # Swap decoder stderr to file via Popen redirection
        reader.release()
        reader.proc = subprocess.Popen(decoder_cmd, stdout=subprocess.PIPE, stderr=dec_log, start_new_session=True)
        reader.stopping = reader.finished = False
        reader.frames_read = reader.frames_dropped_queue = reader.frames_read_failed = 0
        reader.received_times.clear()
        reader.started_ns = time.perf_counter_ns()
        reader.thread = threading.Thread(target=reader._update, daemon=True)
        reader.thread.start()

        if ENCODE:
            pipe = subprocess.Popen(encoder_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=enc_log,
                                    bufsize=0, start_new_session=True)
            os.set_blocking(pipe.stdin.fileno(), False)
            progress_thread = threading.Thread(target=read_encoder_progress, args=(pipe.stdout, encoder_stats), daemon=True)
            progress_thread.start()

        sampler = ResourceSampler(reader.proc, pipe)
        sampler.start()

        started_sec = time.perf_counter()
        deadline = started_sec + RUN_SECONDS if RUN_SECONDS > 0 else None
        frame_idx = 0

        with (OUT_DIR / "telemetry.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, CSV_COLUMNS)
            writer.writeheader()

            while not stop_requested:
                captured = reader.read_latest(deadline)
                if captured is None:
                    break
                frame, acq_id, acq_utc_ns, read_start_ns, read_end_ns, read_ms = captured
                frame_idx += 1
                dequeue_ns = time.perf_counter_ns()

                infer_failed = False
                boxes = []
                if MODE != "PASSTHROUGH":
                    try:
                        boxes = detect_boxes(frame)
                        if use_cuda:
                            torch.cuda.synchronize(device)
                    except Exception:
                        infer_failed = True
                        frames_infer_failed += 1
                        LOG.exception("Inference failed on frame %d", acq_id)
                infer_end_ns = time.perf_counter_ns()

                valid_boxes = []
                if infer_failed:
                    frame.fill(0)
                else:
                    for raw_b in boxes:
                        b = adjust_box(raw_b, width, height)
                        if b is not None:
                            apply_mask(frame, b, len(valid_boxes))
                            valid_boxes.append(b)
                mask_end_ns = time.perf_counter_ns()
                frames_processed += 1
                processed_times.append(mask_end_ns)

                if ENCODE:
                    write_frame(pipe.stdin, frame)
                    frames_written += 1
                done_ns = time.perf_counter_ns()

                now, recv_cnt, f_read, f_drop, f_fail = reader.snapshot()
                while processed_times and processed_times[0] <= now - FPS_WINDOW_NS:
                    processed_times.popleft()
                win_s = min(FPS_WINDOW_NS, now - reader.started_ns) / 1e9

                writer.writerow({
                    "schema_version": 2, "timestamp_ns": time.time_ns(), "mono_ns": now, "event": "frame",
                    "frame_idx": frame_idx, "acq_frame_id": acq_id, "acq_timestamp_ns": read_end_ns,
                    "acq_utc_timestamp_ns": acq_utc_ns,
                    "t_frame_read_ms": round(read_ms, 3),
                    "t_queue_wait_ms": round((dequeue_ns - read_end_ns) / 1e6, 3),
                    "t_infer_ms": round((infer_end_ns - dequeue_ns) / 1e6, 3) if MODE != "PASSTHROUGH" else 0.0,
                    "t_mask_ms": round((mask_end_ns - infer_end_ns) / 1e6, 3),
                    "t_pipe_write_ms": round((done_ns - mask_end_ns) / 1e6, 3) if ENCODE else 0.0,
                    "T_app_post_acquisition_ms": round((done_ns - read_end_ns) / 1e6, 3),
                    "T_app_with_acquisition_ms": round((done_ns - read_start_ns) / 1e6, 3),
                    "app_received_fps": round(recv_cnt / win_s, 2) if win_s > 0 else 0.0,
                    "app_processed_fps": round(len(processed_times) / win_s, 2) if win_s > 0 else 0.0,
                    "frames_read": f_read, "frames_processed": frames_processed, "frames_dropped_queue": f_drop,
                    "frames_read_failed": f_fail, "frames_inference_failed": frames_infer_failed,
                    "frames_written": frames_written, **encoder_stats,
                    "mode": MODE, "decode_backend": DECODE_BACKEND, "encode": int(ENCODE), "out_sink": OUT_SINK,
                    "mask_style": MASK_STYLE, "imgsz": IMGSZ, "source_width": width, "source_height": height,
                    "input_width": input_w, "input_height": input_h,
                    "boxes_count": 0 if infer_failed else len(valid_boxes),
                    "inference_failed": int(infer_failed), "full_frame_masked": int(infer_failed),
                })
                if frame_idx % 30 == 0:
                    f.flush()
                if deadline is not None and time.perf_counter() >= deadline:
                    break
    finally:
        if sampler:
            sampler.stopped.set()
            sampler.join()
        if reader:
            reader.release()
        if pipe:
            try:
                pipe.stdin.close()
            except OSError:
                pass
            try:
                pipe.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pipe.kill()
                pipe.wait()
            if progress_thread:
                progress_thread.join()
            pipe.stdout.close()
        dec_log.close()
        enc_log.close()

    LOG.info("Done [%s]: read=%d processed=%d dropped_queue=%d written=%d -> %s",
             RUN_ID, f_read, frames_processed, f_drop, frames_written, OUT_DIR)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)