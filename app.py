import csv
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
import psutil
import torch

# Configuration via environment variables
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
IMGSZ = int(os.getenv("IMGSZ", "640"))
CUDA_DEVICE = int(os.getenv("CUDA_DEVICE", "0"))
DECODE_BACKEND = os.getenv("DECODE_BACKEND", "opencv").lower()
ASPECT_MODE = os.getenv("ASPECT_MODE", "native").lower()
MASK_STYLES = {"pixelate", "gaussian_blur", "opaque"}
BURN_IN_TS = os.getenv("BURN_IN_TS", "0") == "1"
ACTIVE_POLICY_JSON = os.getenv("ACTIVE_POLICY_JSON", f"/run/user/{os.getuid()}/anon_control/active_policy.json")
FFMPEG_PROGRESS_LOG = os.getenv("FFMPEG_PROGRESS_LOG", "ffmpeg_progress.log")
FFMPEG_STDERR_LOG = os.getenv("FFMPEG_STDERR_LOG", "ffmpeg_stderr.log")
TARGET_BITRATE = os.getenv("OUT_BITRATE", "16M")
FPS_WINDOW_NS = 1_000_000_000

CSV_COLUMNS = (
    "schema_version timestamp_ns mono_ns event frame_idx acq_frame_id acq_timestamp_ns acq_utc_timestamp_ns "
    "t_read_start_ns t_read_end_ns t_dequeue_ns t_infer_start_ns t_infer_end_ns t_blur_end_ns t_pipe_write_end_ns "
    "T_app_post_acquisition_ms T_app_with_acquisition_ms t_frame_read_ms t_queue_wait_ms "
    "inter_frame_interval_ms app_received_fps app_processed_fps "
    "frames_read frames_read_failed frames_enqueued frames_dequeued frames_dropped_queue "
    "frames_inference_failed frames_processed frames_pipe_written queue_size queue_capacity queue_max_depth "
    "t_preprocess_ms t_h2d_ms t_model_forward_ms t_d2h_ms t_postprocess_ms t_filter_ms t_bbox_mapping_ms "
    "t_inference_pipeline_ms t_blur_ms t_frame_serialize_ms t_pipe_write_ms "
    "mode imgsz aspect_mode decode_backend mask_style mask_hold_frames fail_closed inference_failed "
    "full_frame_masked boxes_count source_width source_height resized_width resized_height "
    "model_tensor_width model_tensor_height resize_scale_x resize_scale_y pad_x pad_y "
    "process_rss_mb ffmpeg_rss_mb cpu_pct_raw cpu_pct_normalized system_cpu_pct process_num_threads "
    "torch_allocated_vram_mb torch_reserved_vram_mb gpu_device_util_pct gpu_decoder_util_pct gpu_device_memory_used_mb"
).split()
MIB = 1024 ** 2
LOG = logging.getLogger(__name__)


# 1. Threaded video capture with a single latest-frame slot.
class FreshFrameReader:
    def __init__(self, src, ffmpeg_stderr):
        self.cap = None
        self.decoder = None
        self.cond = threading.Condition()
        self.running = True
        self.frame = None
        self.read_failure = None
        self.counters = dict.fromkeys(
            ("frames_read", "frames_read_failed", "frames_enqueued", "frames_dequeued",
             "frames_dropped_queue", "queue_max_depth"), 0
        )
        self.received_times = deque()

        if DECODE_BACKEND == "opencv":
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            self.cap = cv2.VideoCapture(
                src, cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
            )
            if not self.cap.isOpened():
                self.cap.release()
                raise RuntimeError("Unable to open OpenCV video input")
            self.raw_fps = self.cap.get(cv2.CAP_PROP_FPS)
        else:
            # Raw BGR has no headers. Probe the stream before opening the decoder pipe.
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", src],
                stdout=subprocess.PIPE, stderr=ffmpeg_stderr, check=True, timeout=10,
            )
            streams = json.loads(probe.stdout).get("streams", [])
            if not streams or streams[0]["width"] <= 0 or streams[0]["height"] <= 0:
                raise RuntimeError("Could not determine NVDEC stream dimensions")
            stream = streams[0]
            width, height = stream["width"], stream["height"]
            self.shape = (height, width, 3)
            self.frame_bytes = width * height * 3
            num, den = map(int, stream.get("avg_frame_rate", "0/0").split("/"))
            self.raw_fps = num / den if den else 0
            version = subprocess.check_output(["ffmpeg", "-version"], timeout=5).split()[2].lstrip(b"n")
            major, _, minor = version.partition(b".")
            legacy_rtsp = major.isdigit() and int(major) < 5
            legacy_sync = legacy_rtsp or (major == b"5" and minor[:1] == b"0")
            timeout_option = "-stimeout" if legacy_rtsp else "-timeout"
            sync_options = ["-vsync", "0"] if legacy_sync else ["-fps_mode", "passthrough"]
            self.decoder = subprocess.Popen(
                ["ffmpeg", "-nostdin", "-rtsp_transport", "tcp", timeout_option, "5000000",
                 "-hwaccel", "cuda", "-hwaccel_device", str(CUDA_DEVICE), "-c:v", "h264_cuvid",
                 "-i", src, "-map", "0:v:0", "-an", *sync_options, "-s", f"{width}x{height}",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                stdout=subprocess.PIPE, stderr=ffmpeg_stderr,
            )

        self.started_ns = time.perf_counter_ns()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        previous_read_ns = None
        while self.running:
            read_start_ns = time.perf_counter_ns()
            try:
                if self.cap is not None:
                    success, frame = self.cap.read()
                    read_end_ns, acq_utc_ns = time.perf_counter_ns(), time.time_ns()
                else:
                    raw_frame = self.decoder.stdout.read(self.frame_bytes)
                    read_end_ns, acq_utc_ns = time.perf_counter_ns(), time.time_ns()
                    success = len(raw_frame) == self.frame_bytes
                    frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(self.shape) if success else None
            except Exception:
                read_end_ns, acq_utc_ns = time.perf_counter_ns(), time.time_ns()
                LOG.exception("Frame read failed")
                success, frame = False, None

            timing = {
                "t_read_start_ns": read_start_ns,
                "t_read_end_ns": read_end_ns,
                "t_frame_read_ms": (read_end_ns - read_start_ns) / 1e6,
            }
            with self.cond:
                if not self.running:
                    break
                if not success or frame is None or frame.size == 0:
                    self.counters["frames_read_failed"] += 1
                    self.read_failure = timing
                    self.running = False
                    self.cond.notify_all()
                    break

                self.counters["frames_read"] += 1
                timing.update(
                    acq_frame_id=self.counters["frames_read"],
                    acq_timestamp_ns=read_end_ns,
                    acq_utc_timestamp_ns=acq_utc_ns,
                    inter_frame_interval_ms=(read_end_ns - previous_read_ns) / 1e6 if previous_read_ns else None,
                )
                previous_read_ns = read_end_ns

                if self.frame is not None:
                    self.counters["frames_dropped_queue"] += 1
                self.frame = (frame, timing)
                self.counters["frames_enqueued"] += 1
                self.counters["queue_max_depth"] = 1
                self.received_times.append(read_end_ns)
                while self.received_times[0] <= read_end_ns - FPS_WINDOW_NS:
                    self.received_times.popleft()
                self.cond.notify_all()

    def read_latest(self):
        with self.cond:
            while self.frame is None and self.running:
                self.cond.wait(timeout=0.1)
            if self.frame is None:
                failure, self.read_failure = self.read_failure, None
                return None, failure

            frame, timing = self.frame
            self.frame = None
            timing["t_dequeue_ns"] = time.perf_counter_ns()
            timing["t_queue_wait_ms"] = (timing["t_dequeue_ns"] - timing["acq_timestamp_ns"]) / 1e6
            self.counters["frames_dequeued"] += 1
            return frame, timing

    def snapshot(self):
        with self.cond:
            now = time.perf_counter_ns()
            while self.received_times and self.received_times[0] <= now - FPS_WINDOW_NS:
                self.received_times.popleft()
            return now, len(self.received_times), {
                **self.counters, "queue_size": int(self.frame is not None), "queue_capacity": 1,
            }

    def release(self):
        with self.cond:
            self.running = False
            self.cond.notify_all()
        if self.decoder is not None and self.decoder.poll() is None:
            self.decoder.terminate()
            try:
                self.decoder.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.decoder.kill()
                self.decoder.wait()
        self.thread.join()
        if self.decoder is not None:
            self.decoder.stdout.close()
        if self.cap is not None:
            self.cap.release()


# 2. Load the selected detector and time its individual stages.
def load_model(mode, input_w, input_h):
    model_path = os.getenv("MODEL", MODEL_PATHS[mode]) if mode == MODE else MODEL_PATHS[mode]
    person = mode in {"YOLO-PERSON", "RTDETR"}
    conf = float(os.getenv("CONF_THRESH", "0.2"))
    margin = float(os.getenv("BOX_MARGIN", "0.001" if person else "0.23"))
    head_ratio = float(os.getenv("HEAD_RATIO", "0.35" if person else "0.0"))
    if not 0 <= conf <= 1 or not math.isfinite(margin) or margin < 0 or not 0 <= head_ratio <= 1:
        raise ValueError("Invalid confidence threshold, box margin, or head ratio")

    processor, device = None, "cpu"
    model = None
    if mode == "YUNET":
        if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > CUDA_DEVICE:
            device = f"cuda:{CUDA_DEVICE}"
            cv2.cuda.setDevice(CUDA_DEVICE)
        backend = cv2.dnn.DNN_BACKEND_CUDA if device != "cpu" else cv2.dnn.DNN_BACKEND_OPENCV
        target = cv2.dnn.DNN_TARGET_CUDA if device != "cpu" else cv2.dnn.DNN_TARGET_CPU
        model = cv2.FaceDetectorYN.create(model_path, "", (input_w, input_h), conf, 0.3, 5000, backend, target)
    elif mode != "PASSTHROUGH":
        device = f"cuda:{CUDA_DEVICE}" if torch.cuda.is_available() else "cpu"
        if mode in {"YOLO", "YOLO-PERSON"}:
            from ultralytics import YOLO
            from ultralytics.models.yolo.detect import DetectionPredictor

            yolo = YOLO(model_path)
            model = DetectionPredictor(overrides={
                "task": "detect", "mode": "predict", "device": torch.device(device), "conf": conf,
                "classes": [0], "verbose": False, "save": False,
            })
            model.setup_model(model=yolo.model, verbose=False)
            model.batch = (["frame"],)
        elif mode == "RTDETR":
            from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

            processor = RTDetrImageProcessor.from_pretrained(
                model_path, local_files_only=True, size={"height": input_h, "width": input_w}
            )
            model = RTDetrV2ForObjectDetection.from_pretrained(model_path, local_files_only=True).to(device).eval()
    LOG.info("Mode %s, model %s, device %s, input %dx%d, confidence %g", mode, model_path, device,
             input_w, input_h, conf)
    return model, processor, device, conf, margin, head_ratio


def adjust_box(box, margin, head_ratio, max_w, max_h):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if head_ratio > 0.0:
        y2 = y1 + h * head_ratio
        h = y2 - y1

    dx, dy = w * margin, h * margin
    return (
        max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)),
        min(max_w, math.ceil(x2 + dx)), min(max_h, math.ceil(y2 + dy)),
    )


@torch.inference_mode()
def infer_boxes(frame, mode, detector, input_w, input_h, row):
    model, processor, device, conf, margin, head_ratio = detector
    width, height = row["source_width"], row["source_height"]
    tensor_w, tensor_h = input_w, input_h
    pad_x = pad_y = 0
    cuda = device.startswith("cuda:") and mode != "YUNET"

    start = time.perf_counter_ns()
    if mode in {"YOLO", "YOLO-PERSON"}:
        resized = cv2.resize(frame, (input_w, input_h))
        stride = int(model.model.stride)
        tensor_w = (input_w + stride - 1) // stride * stride
        tensor_h = (input_h + stride - 1) // stride * stride
        pad_x, pad_y = (tensor_w - input_w) // 2, (tensor_h - input_h) // 2
        padded = cv2.copyMakeBorder(
            resized, pad_y, tensor_h - input_h - pad_y, pad_x, tensor_w - input_w - pad_x,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        inputs = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
    elif mode == "RTDETR":
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # RT-DETR's feature pyramid needs stride-aligned dimensions. Pad on the right and bottom.
        stride = max(model.config.feat_strides)
        tensor_w = (input_w + stride - 1) // stride * stride
        tensor_h = (input_h + stride - 1) // stride * stride
        inputs = processor(
            images=rgb, return_tensors="pt", do_pad=(tensor_w, tensor_h) != (input_w, input_h),
            pad_size={"width": tensor_w, "height": tensor_h},
        )
        tensor_h, tensor_w = inputs["pixel_values"].shape[-2:]
    else:
        inputs = cv2.resize(frame, (input_w, input_h))

    row.update(model_tensor_width=tensor_w, model_tensor_height=tensor_h, pad_x=pad_x, pad_y=pad_y)
    tick = time.perf_counter_ns()
    row["t_preprocess_ms"] = (tick - start) / 1e6

    if mode == "YUNET":
        # OpenCV exposes one combined call for transfers, forward and detector postprocessing.
        start = tick
        _, faces = model.detect(inputs)
        tick = time.perf_counter_ns()
        row["t_model_forward_ms"] = (tick - start) / 1e6
        raw_boxes = np.empty((0, 4)) if faces is None else faces[:, :4].copy()
        raw_boxes[:, 2:] += raw_boxes[:, :2]
        labels = None
        row["t_postprocess_ms"] = (time.perf_counter_ns() - tick) / 1e6
    else:
        start = tick
        if cuda:
            inputs = inputs.to(device)
            torch.cuda.synchronize(device)
        tick = time.perf_counter_ns()
        row["t_h2d_ms"] = (tick - start) / 1e6 if cuda else 0.0

        if mode in {"YOLO", "YOLO-PERSON"}:
            inputs = (inputs.half() if model.model.fp16 else inputs.float()).div_(255)
            if cuda:
                torch.cuda.synchronize(device)
            start = time.perf_counter_ns()
            row["t_preprocess_ms"] += (start - tick) / 1e6
            outputs = model.model(inputs)
        else:
            start = tick
            outputs = model(**inputs)
        if cuda:
            torch.cuda.synchronize(device)
        tick = time.perf_counter_ns()
        row["t_model_forward_ms"] = (tick - start) / 1e6

        start = tick
        if mode in {"YOLO", "YOLO-PERSON"}:
            result = model.postprocess(outputs, inputs, [padded])[0]
            boxes, labels = result.boxes.xyxy, None
        else:
            result = processor.post_process_object_detection(
                outputs, target_sizes=[(tensor_h, tensor_w)], threshold=conf
            )[0]
            boxes, labels = result["boxes"], result["labels"]
        if cuda:
            torch.cuda.synchronize(device)
        tick = time.perf_counter_ns()
        row["t_postprocess_ms"] = (tick - start) / 1e6

        raw_boxes = boxes.cpu().numpy()
        if labels is not None:
            labels = labels.cpu().numpy()
        row["t_d2h_ms"] = (time.perf_counter_ns() - tick) / 1e6 if cuda else 0.0

    start = time.perf_counter_ns()
    if labels is not None:
        raw_boxes = raw_boxes[labels == 0]
    if not np.isfinite(raw_boxes).all():
        raise ValueError("Detector returned nonfinite box coordinates")
    # Remove detections entirely outside the resized image or with no area.
    x1, y1, x2, y2 = raw_boxes.T
    raw_boxes = raw_boxes[
        (x2 > x1) & (y2 > y1) & (x2 > pad_x) & (y2 > pad_y)
        & (x1 < pad_x + input_w) & (y1 < pad_y + input_h)
    ]
    tick = time.perf_counter_ns()
    row["t_filter_ms"] = (tick - start) / 1e6

    raw_boxes -= np.array([pad_x, pad_y, pad_x, pad_y], dtype=raw_boxes.dtype)
    raw_boxes[:, 0::2] *= width / input_w
    raw_boxes[:, 1::2] *= height / input_h
    np.clip(raw_boxes[:, 0::2], 0, width, out=raw_boxes[:, 0::2])
    np.clip(raw_boxes[:, 1::2], 0, height, out=raw_boxes[:, 1::2])
    boxes = [adjust_box(box, margin, head_ratio, width, height) for box in raw_boxes]
    row["t_bbox_mapping_ms"] = (time.perf_counter_ns() - tick) / 1e6
    return boxes


# 3. Privacy policy and masking.
def reload_policy(policy, mtime_ns):
    try:
        if os.stat(ACTIVE_POLICY_JSON).st_mtime_ns == mtime_ns:
            return policy, mtime_ns
        with open(ACTIVE_POLICY_JSON, encoding="utf-8") as file:
            mtime_ns = os.fstat(file.fileno()).st_mtime_ns
            updates = json.load(file)
            if os.fstat(file.fileno()).st_mtime_ns != mtime_ns:
                raise ValueError("Policy changed during read; publish it with an atomic rename")
        if not isinstance(updates, dict):
            raise ValueError("Policy must be a JSON object")
        candidate = policy.copy()
        for key in ("mode", "anonymization_mode"):
            if key in updates:
                value = updates[key].upper() if isinstance(updates[key], str) else None
                if value not in MODEL_PATHS or value == "PASSTHROUGH":
                    raise ValueError("Policy mode must be an anonymizing detector")
                candidate["mode"] = value
        if "mode" in updates and "anonymization_mode" in updates and (
            updates["mode"].upper() != updates["anonymization_mode"].upper()
        ):
            raise ValueError("Conflicting policy mode fields")
        for key in ("mask_style", "mask_hold_frames", "fail_closed"):
            if key in updates:
                candidate[key] = updates[key]
        if not isinstance(candidate["mask_style"], str) or candidate["mask_style"] not in MASK_STYLES:
            raise ValueError("Invalid policy mask_style")
        if type(candidate["mask_hold_frames"]) is not int or candidate["mask_hold_frames"] < 0:
            raise ValueError("Policy mask_hold_frames must be a nonnegative integer")
        if type(candidate["fail_closed"]) is not bool:
            raise ValueError("Policy fail_closed must be a boolean")
        return candidate, mtime_ns
    except FileNotFoundError:
        return policy, None
    except (OSError, ValueError):
        LOG.exception("Rejected active policy %s", ACTIVE_POLICY_JSON)
        return policy, mtime_ns


def apply_mask(frame, box, style):
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    if style == "opaque":
        roi.fill(0)
    elif style == "gaussian_blur":
        kernel = max(3, (min(roi.shape[:2]) // 4) | 1)
        roi[:] = cv2.GaussianBlur(roi, (kernel, kernel), 0)
    else:
        small = cv2.resize(roi, (min(8, x2 - x1), min(8, y2 - y1)), interpolation=cv2.INTER_AREA)
        roi[:] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def burn_timestamp(frame, row):
    utc_ms = row["acq_utc_timestamp_ns"] // 1_000_000
    label = f'#{row["acq_frame_id"]} UTC {utc_ms} ms'
    origin = (8, min(26, frame.shape[0] - 2))
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness, cv2.LINE_AA)


# 4. CPU quota and device telemetry.
def cpu_capacity():
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return os.cpu_count() or 1

    capacities = []
    for membership in memberships:
        _, controllers, relative = membership.split(":", 2)
        if not controllers:
            roots = (Path("/sys/fs/cgroup"),)
        elif "cpu" in controllers.split(","):
            roots = (Path("/sys/fs/cgroup/cpu"), Path("/sys/fs/cgroup/cpu,cpuacct"))
        else:
            continue

        for root in roots:
            path = root / relative.lstrip("/")
            for directory in (path, *path.parents):
                if directory != root and root not in directory.parents:
                    break
                try:
                    if not controllers:
                        quota, period = (directory / "cpu.max").read_text().split()
                        if quota == "max":
                            continue
                        quota, period = int(quota), int(period)
                    else:
                        quota = int((directory / "cpu.cfs_quota_us").read_text())
                        period = int((directory / "cpu.cfs_period_us").read_text())
                    if quota > 0 and period > 0:
                        capacities.append(quota / period)
                except (OSError, ValueError):
                    continue
    return min(capacities, default=os.cpu_count() or 1)


def run():
    if MODE not in MODEL_PATHS:
        raise ValueError(f"Unknown ANONYMIZATION_MODE: {MODE}")
    if IMGSZ <= 0 or CUDA_DEVICE < 0:
        raise ValueError("IMGSZ must be positive and CUDA_DEVICE must be nonnegative")
    if DECODE_BACKEND not in {"opencv", "ffmpeg_nvdec"} or ASPECT_MODE not in {"native", "stretch_2_1"}:
        raise ValueError("Invalid DECODE_BACKEND or ASPECT_MODE")
    policy = {
        "mode": MODE, "mask_style": os.getenv("MASK_STYLE", "pixelate").lower(),
        "mask_hold_frames": int(os.getenv("MASK_HOLD_FRAMES", "0")),
        "fail_closed": os.getenv("FAIL_CLOSED", "0").lower() in {"1", "true"},
    }
    if policy["mask_style"] not in MASK_STYLES or policy["mask_hold_frames"] < 0:
        raise ValueError("Invalid MASK_STYLE or MASK_HOLD_FRAMES")
    policy, policy_mtime_ns = reload_policy(policy, None)

    # PASSTHROUGH is an explicit benchmark mode for a separate destination.
    protected_output = any(
        part.lower().endswith("_blurred") for part in unquote(urlsplit(RTMP_OUT).path).split("/")
    )
    if policy["mode"] == "PASSTHROUGH" and protected_output:
        LOG.warning("PASSTHROUGH on a protected output will publish opaque frames")

    with open(FFMPEG_STDERR_LOG, "wb") as ffmpeg_stderr:
        reader = FreshFrameReader(RTSP_IN, ffmpeg_stderr)
        try:
            return stream(reader, ffmpeg_stderr, policy, policy_mtime_ns, protected_output)
        finally:
            reader.release()


def stream(reader, ffmpeg_stderr, policy, policy_mtime_ns, protected_output):
    frame, read_timing = reader.read_latest()
    if frame is None:
        LOG.error("No initial video frame received. See %s for FFmpeg diagnostics", FFMPEG_STDERR_LOG)
        return 1

    height, width = frame.shape[:2]
    input_h = IMGSZ
    input_w = max(1, int(round(IMGSZ * width / height))) if ASPECT_MODE == "native" else IMGSZ * 2
    fps = reader.raw_fps if 1.0 <= reader.raw_fps <= 120.0 else float(os.getenv("STREAM_FPS", "30.0"))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("STREAM_FPS must be finite and positive")
    telemetry_csv = os.getenv("TELEMETRY_CSV", f"pipeline_telemetry_{width}x{height}_{IMGSZ}.csv")
    LOG.info("Video input %dx%d at %.2f FPS via %s. Telemetry: %s", width, height, fps, DECODE_BACKEND, telemetry_csv)

    detector = None
    try:
        detector = load_model(policy["mode"], input_w, input_h)
    except Exception:
        LOG.exception("Could not load %s. Publishing opaque frames", policy["mode"])

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-nostats", "-stats_period", "1", "-progress", FFMPEG_PROGRESS_LOG,
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-framerate", str(fps),
        "-use_wallclock_as_timestamps", "1", "-i", "-",
        "-c:v", "libx264", "-b:v", TARGET_BITRATE, "-maxrate", TARGET_BITRATE, "-bufsize", TARGET_BITRATE,
        "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-f", "flv", RTMP_OUT,
    ]
    process = psutil.Process()
    cpu_count = cpu_capacity()
    process.cpu_percent()
    psutil.cpu_percent()
    has_torch_cuda = torch.cuda.is_available() and CUDA_DEVICE < torch.cuda.device_count()

    nvml = None
    gpu_handle = None
    try:
        import pynvml
    except ImportError:
        pass
    else:
        try:
            pynvml.nvmlInit()
            nvml = pynvml
            visible = os.getenv("CUDA_VISIBLE_DEVICES")
            gpu_id = str(CUDA_DEVICE) if visible is None else visible.split(",")[CUDA_DEVICE].strip()
            if gpu_id.isdecimal():
                gpu_handle = nvml.nvmlDeviceGetHandleByIndex(int(gpu_id))
            else:
                gpu_handle = nvml.nvmlDeviceGetHandleByUUID(gpu_id)
        except (pynvml.NVMLError, IndexError, OSError):
            pass

    frame_idx = 0
    counters = dict.fromkeys(("frames_inference_failed", "frames_processed", "frames_pipe_written"), 0)
    processed_times = deque()
    held_boxes = deque()
    pipe = None
    exit_code = 0
    try:
        with open(telemetry_csv, "w", encoding="utf-8", newline="") as log:
            writer = csv.DictWriter(log, CSV_COLUMNS)
            writer.writeheader()
            pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=ffmpeg_stderr)
            try:
                ffmpeg_process = psutil.Process(pipe.pid)
            except psutil.NoSuchProcess:
                ffmpeg_process = None
            next_flush_ns = time.perf_counter_ns() + FPS_WINDOW_NS

            while read_timing is not None:
                if frame is not None and frame_idx % 15 == 0 and frame_idx:
                    candidate, policy_mtime_ns = reload_policy(policy, policy_mtime_ns)
                    if candidate["mode"] != policy["mode"] or (candidate != policy and detector is None):
                        try:
                            new_detector = load_model(candidate["mode"], input_w, input_h)
                        except Exception:
                            LOG.exception("Rejected policy because its detector failed to load")
                            candidate = policy
                        else:
                            detector = new_detector
                            held_boxes.clear()
                    if candidate != policy:
                        policy = candidate
                        LOG.info("Applied active policy %s", policy)

                mode = policy["mode"]
                fail_closed = policy["fail_closed"] or (mode == "PASSTHROUGH" and protected_output)
                row = {
                    "schema_version": 2, "event": "frame" if frame is not None else "read_failed",
                    **policy, **read_timing, "fail_closed": int(fail_closed),
                    "imgsz": IMGSZ, "aspect_mode": ASPECT_MODE, "decode_backend": DECODE_BACKEND,
                    "source_width": width, "source_height": height,
                }

                if frame is not None:
                    frame_idx += 1
                    row["frame_idx"] = frame_idx
                    if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                        LOG.error("Video input changed format to %s %s. Stopping the encoder", frame.shape, frame.dtype)
                        row["source_height"], row["source_width"] = frame.shape[:2]
                        row["event"] = "format_changed"
                        exit_code = 1
                    else:
                        boxes = []
                        inference_failed = False
                        if mode != "PASSTHROUGH":
                            row.update(
                                resized_width=input_w, resized_height=input_h,
                                resize_scale_x=input_w / width, resize_scale_y=input_h / height,
                            )
                            row["t_infer_start_ns"] = time.perf_counter_ns()
                            if detector is None:
                                inference_failed = True
                            else:
                                try:
                                    boxes = infer_boxes(frame, mode, detector, input_w, input_h, row)
                                except Exception:
                                    inference_failed = True
                                    LOG.exception("%s inference failed for acquisition %d at %dx%d (input %dx%d)",
                                                  mode, row["acq_frame_id"], width, height, input_w, input_h)
                            row["t_infer_end_ns"] = time.perf_counter_ns()
                            row["t_inference_pipeline_ms"] = (row["t_infer_end_ns"] - row["t_infer_start_ns"]) / 1e6
                            counters["frames_inference_failed"] += int(inference_failed)

                        hold_frames = policy["mask_hold_frames"]
                        while held_boxes and frame_idx - held_boxes[0][0] > hold_frames:
                            held_boxes.popleft()
                        if boxes and hold_frames:
                            held_boxes.append((frame_idx, boxes))
                        if held_boxes:
                            boxes = list(dict.fromkeys(box for _, batch in held_boxes for box in batch))

                        mask_start_ns = time.perf_counter_ns()
                        full_mask = fail_closed or inference_failed
                        work_frame = np.zeros_like(frame) if full_mask else frame.copy()
                        if BURN_IN_TS:
                            burn_timestamp(work_frame, row)
                        if not full_mask:
                            try:
                                for box in boxes:
                                    apply_mask(work_frame, box, policy["mask_style"])
                            except Exception:
                                LOG.exception("Masking failed for acquisition %d", row["acq_frame_id"])
                                work_frame.fill(0)
                                if BURN_IN_TS:
                                    burn_timestamp(work_frame, row)
                                full_mask = True

                        blur_end_ns = time.perf_counter_ns()
                        counters["frames_processed"] += 1
                        processed_times.append(blur_end_ns)
                        row.update(
                            t_blur_end_ns=blur_end_ns, t_blur_ms=(blur_end_ns - mask_start_ns) / 1e6,
                            boxes_count=0 if full_mask else len(boxes), inference_failed=int(inference_failed),
                            full_frame_masked=int(full_mask),
                        )

                        serialize_start_ns = time.perf_counter_ns()
                        frame_bytes = work_frame.tobytes()
                        write_start_ns = time.perf_counter_ns()
                        row["t_frame_serialize_ms"] = (write_start_ns - serialize_start_ns) / 1e6
                        try:
                            pipe.stdin.write(frame_bytes)
                            pipe.stdin.flush()
                        except OSError:
                            LOG.exception("FFmpeg pipe write failed. See %s", FFMPEG_STDERR_LOG)
                            row["event"] = "pipe_write_failed"
                            exit_code = 1
                        else:
                            write_end_ns = time.perf_counter_ns()
                            counters["frames_pipe_written"] += 1
                            row.update(
                                t_pipe_write_end_ns=write_end_ns, t_pipe_write_ms=(write_end_ns - write_start_ns) / 1e6,
                                T_app_post_acquisition_ms=(write_end_ns - row["t_read_end_ns"]) / 1e6,
                                T_app_with_acquisition_ms=(write_end_ns - row["t_read_start_ns"]) / 1e6,
                            )

                now, received_count, capture_counters = reader.snapshot()
                timestamp_ns = time.time_ns()
                cutoff_ns = now - FPS_WINDOW_NS
                while processed_times and processed_times[0] <= cutoff_ns:
                    processed_times.popleft()
                elapsed_ns = min(FPS_WINDOW_NS, now - reader.started_ns)
                row.update(
                    **capture_counters, **counters, timestamp_ns=timestamp_ns, mono_ns=now,
                    app_received_fps=received_count * 1e9 / elapsed_ns,
                    app_processed_fps=len(processed_times) * 1e9 / elapsed_ns,
                    process_rss_mb=process.memory_info().rss / MIB,
                    system_cpu_pct=psutil.cpu_percent(), process_num_threads=process.num_threads(),
                    torch_allocated_vram_mb=torch.cuda.memory_allocated(CUDA_DEVICE) / MIB if has_torch_cuda else 0.0,
                    torch_reserved_vram_mb=torch.cuda.memory_reserved(CUDA_DEVICE) / MIB if has_torch_cuda else 0.0,
                )
                row["cpu_pct_raw"] = process.cpu_percent()
                row["cpu_pct_normalized"] = row["cpu_pct_raw"] / cpu_count
                if ffmpeg_process is not None:
                    try:
                        row["ffmpeg_rss_mb"] = ffmpeg_process.memory_info().rss / MIB
                    except psutil.Error:
                        pass
                if gpu_handle is not None:
                    for field, read_value in (
                        ("gpu_device_util_pct", lambda: nvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu),
                        ("gpu_decoder_util_pct", lambda: nvml.nvmlDeviceGetDecoderUtilization(gpu_handle)[0]),
                        ("gpu_device_memory_used_mb", lambda: nvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / MIB),
                    ):
                        try:
                            row[field] = read_value()
                        except nvml.NVMLError:
                            pass

                writer.writerow(row)
                if now >= next_flush_ns:
                    log.flush()
                    next_flush_ns = now + FPS_WINDOW_NS
                if exit_code or frame is None:
                    break
                frame, read_timing = reader.read_latest()
    finally:
        if pipe is not None:
            try:
                pipe.stdin.close()
            except BrokenPipeError:
                pass
            try:
                return_code = pipe.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pipe.kill()
                return_code = pipe.wait()
            if return_code:
                LOG.error("FFmpeg exited with status %d. See %s", return_code, FFMPEG_STDERR_LOG)
                exit_code = 1
        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except nvml.NVMLError:
                pass
    return exit_code


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        sys.exit(run())
    except KeyboardInterrupt:
        LOG.info("Stopped on user interrupt")
    except Exception:
        LOG.exception("Video pipeline stopped")
        sys.exit(1)
