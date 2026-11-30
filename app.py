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
MASK_STYLE = os.getenv("MASK_STYLE", "pixelate").lower()
RUN_ID = os.getenv("RUN_ID") or time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(os.getenv("OUT_DIR", "/app/output")) / RUN_ID
OUT_SINK = os.getenv("OUT_SINK", "rtmp").lower()
ENCODE = os.getenv("ENCODE", "1")
TARGET_BITRATE = os.getenv("OUT_BITRATE", "16M")
CV2_THREADS = int(os.getenv("CV2_THREADS", "4"))
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "4"))
X264_THREADS = int(os.getenv("X264_THREADS", "4"))
STREAM_FPS = float(os.getenv("STREAM_FPS", "30.0"))
MODEL_PATH = os.getenv("MODEL", MODEL_PATHS.get(MODE))
CONF_THRESH = float(os.getenv("CONF_THRESH", "0.2"))
PERSON_MODE = MODE in {"YOLO-PERSON", "RTDETR"}
BOX_MARGIN = float(os.getenv("BOX_MARGIN", "0.001" if PERSON_MODE else "0.23"))
HEAD_RATIO = float(os.getenv("HEAD_RATIO", "0.35" if PERSON_MODE else "0.0"))
RUN_SECONDS = float(os.getenv("RUN_SECONDS", "0"))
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
    "mode imgsz aspect_mode decode_backend mask_style inference_failed "
    "full_frame_masked boxes_count source_width source_height resized_width resized_height "
    "model_tensor_width model_tensor_height inference_pixels resize_scale_x resize_scale_y pad_x pad_y"
).split()
MIB = 1024 ** 2
LOG = logging.getLogger(__name__)

# 1. Threaded video capture with a single latest-frame slot.
class FreshFrameReader:
    def __init__(self, src, decoder_log, ffmpeg_version):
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
                stdout=subprocess.PIPE, stderr=decoder_log, check=True, timeout=10,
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
            version = ffmpeg_version.lstrip("n")
            major, _, minor = version.partition(".")
            legacy_rtsp = major.isdigit() and int(major) < 5
            legacy_sync = legacy_rtsp or (major == "5" and minor[:1] == "0")
            timeout_option = "-stimeout" if legacy_rtsp else "-timeout"
            sync_options = ["-vsync", "0"] if legacy_sync else ["-fps_mode", "passthrough"]
            self.decoder = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "warning", "-nostdin",
                 "-rtsp_transport", "tcp", timeout_option, "5000000", "-c:v", "h264_cuvid", "-gpu", str(CUDA_DEVICE),
                 "-i", src, "-map", "0:v:0", "-an", *sync_options, "-s", f"{width}x{height}",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                stdout=subprocess.PIPE, stderr=decoder_log,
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

    def read_latest(self, deadline=None):
        with self.cond:
            while self.frame is None and self.running:
                if deadline is None:
                    self.cond.wait()
                else:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        return None, None
                    self.cond.wait(timeout=remaining)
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
    processor, device = None, "cpu"
    model = None
    if mode == "YUNET":
        if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > CUDA_DEVICE:
            device = f"cuda:{CUDA_DEVICE}"
            cv2.cuda.setDevice(CUDA_DEVICE)
        backend = cv2.dnn.DNN_BACKEND_CUDA if device != "cpu" else cv2.dnn.DNN_BACKEND_OPENCV
        target = cv2.dnn.DNN_TARGET_CUDA if device != "cpu" else cv2.dnn.DNN_TARGET_CPU
        model = cv2.FaceDetectorYN.create(MODEL_PATH, "", (input_w, input_h), CONF_THRESH, 0.3, 5000, backend, target)
    elif mode != "PASSTHROUGH":
        device = f"cuda:{CUDA_DEVICE}" if torch.cuda.is_available() else "cpu"
        if mode in {"YOLO", "YOLO-PERSON"}:
            from ultralytics import YOLO
            from ultralytics.models.yolo.detect import DetectionPredictor

            yolo = YOLO(MODEL_PATH)
            model = DetectionPredictor(overrides={
                "task": "detect", "mode": "predict", "device": torch.device(device), "conf": CONF_THRESH,
                "classes": [0], "verbose": False, "save": False,
            })
            model.setup_model(model=yolo.model, verbose=False)
            model.batch = (["frame"],)
        elif mode == "RTDETR":
            from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

            processor = RTDetrImageProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
            model = RTDetrV2ForObjectDetection.from_pretrained(MODEL_PATH, local_files_only=True).to(device).eval()
    LOG.info("Mode %s, model %s, device %s, input %dx%d, confidence %g", mode, MODEL_PATH, device,
             input_w, input_h, CONF_THRESH)
    return model, processor, device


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
    model, processor, device = detector
    width, height = row["source_width"], row["source_height"]
    tensor_w, tensor_h = input_w, input_h
    pad_x = pad_y = 0
    cuda = device.startswith("cuda:") and mode != "YUNET"

    start = time.perf_counter_ns()
    resized = cv2.resize(frame, (input_w, input_h))
    if mode == "YUNET":
        inputs = resized
    else:
        stride = max(model.config.feat_strides) if mode == "RTDETR" else int(model.model.stride)
        tensor_w = (input_w + stride - 1) // stride * stride
        tensor_h = (input_h + stride - 1) // stride * stride
        pad_x, pad_y = (tensor_w - input_w) // 2, (tensor_h - input_h) // 2
        padded = cv2.copyMakeBorder(
            resized, pad_y, tensor_h - input_h - pad_y, pad_x, tensor_w - input_w - pad_x,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        inputs = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
    row.update(model_tensor_width=tensor_w, model_tensor_height=tensor_h,
               inference_pixels=tensor_w * tensor_h, pad_x=pad_x, pad_y=pad_y)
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

        fp16 = mode != "RTDETR" and model.model.fp16
        inputs = (inputs.half() if fp16 else inputs.float()).div_(255.0)
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        row["t_preprocess_ms"] += (start - tick) / 1e6
        outputs = model(pixel_values=inputs) if mode == "RTDETR" else model.model(inputs)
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
                outputs, target_sizes=[(tensor_h, tensor_w)], threshold=CONF_THRESH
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
    boxes = [adjust_box(box, BOX_MARGIN, HEAD_RATIO, width, height) for box in raw_boxes]
    row["t_bbox_mapping_ms"] = (time.perf_counter_ns() - tick) / 1e6
    return boxes


# 3. Apply the configured mask.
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


# 4. Sample host and process resources independently of frame processing.
class ResourceSampler(threading.Thread):
    def __init__(self, decoder, encoder):
        super().__init__(daemon=True)
        self.decoder = decoder
        self.encoder = encoder
        self.stopped = threading.Event()

    def run(self):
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

        try:
            processes = {"python": psutil.Process()}
            for name, child in (("ffmpeg_dec", self.decoder), ("ffmpeg_enc", self.encoder)):
                if child is not None:
                    try:
                        processes[name] = psutil.Process(child.pid)
                    except psutil.Error:
                        pass

            with (OUT_DIR / "resources.csv").open("w", encoding="utf-8", newline="") as log:
                writer = csv.writer(log)
                writer.writerow(("mono_ns", "timestamp_ns", "metric", "value"))
                log.flush()
                psutil.cpu_percent()
                for process in processes.values():
                    try:
                        process.cpu_percent()
                    except psutil.Error:
                        pass

                next_t = time.perf_counter() + 1.0
                while not self.stopped.wait(max(0, next_t - time.perf_counter())):
                    mono_ns, timestamp_ns = time.perf_counter_ns(), time.time_ns()
                    metrics = {"host.cpu_mean_pct": psutil.cpu_percent()}
                    for name, process in processes.items():
                        try:
                            metrics[f"{name}.cpu_pct"] = process.cpu_percent()
                            if name == "python":
                                metrics["python.rss_mb"] = process.memory_info().rss / MIB
                        except psutil.Error:
                            pass

                    if gpu_handle is not None:
                        for metric, read_value in (
                            ("gpu.util_pct", lambda: nvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu),
                            ("gpu.decoder_pct", lambda: nvml.nvmlDeviceGetDecoderUtilization(gpu_handle)[0]),
                            ("gpu.mem_used_mb", lambda: nvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / MIB),
                        ):
                            try:
                                metrics[metric] = read_value()
                            except nvml.NVMLError:
                                pass
                    writer.writerows((mono_ns, timestamp_ns, metric, value) for metric, value in metrics.items())
                    log.flush()
                    next_t += 1.0
        except Exception:
            LOG.exception("Resource sampling failed")
        finally:
            if nvml is not None:
                try:
                    nvml.nvmlShutdown()
                except nvml.NVMLError:
                    pass


def run():
    if MODE not in MODEL_PATHS:
        raise ValueError(f"Unknown ANONYMIZATION_MODE: {MODE}")
    if IMGSZ <= 0 or CUDA_DEVICE < 0:
        raise ValueError("IMGSZ must be positive and CUDA_DEVICE must be nonnegative")
    if DECODE_BACKEND not in {"opencv", "ffmpeg_nvdec"} or ASPECT_MODE not in {"native", "stretch_2_1"}:
        raise ValueError("Invalid DECODE_BACKEND or ASPECT_MODE")
    if MASK_STYLE not in {"pixelate", "gaussian_blur", "opaque"}:
        raise ValueError("Invalid MASK_STYLE")
    if OUT_SINK not in {"rtmp", "null", "file"} or ENCODE not in {"0", "1"}:
        raise ValueError("Invalid OUT_SINK or ENCODE")
    if ENCODE == "0" and OUT_SINK != "null":
        raise ValueError("ENCODE=0 requires OUT_SINK=null")
    if CV2_THREADS < 0 or TORCH_THREADS < 1 or X264_THREADS < 1:
        raise ValueError("CV2_THREADS must be nonnegative and TORCH_THREADS and X264_THREADS must be positive")
    if not math.isfinite(STREAM_FPS) or STREAM_FPS <= 0 or not math.isfinite(RUN_SECONDS) or RUN_SECONDS < 0:
        raise ValueError("STREAM_FPS must be positive and RUN_SECONDS must be finite and nonnegative")
    if not 0 <= CONF_THRESH <= 1 or not math.isfinite(BOX_MARGIN) or BOX_MARGIN < 0 or not 0 <= HEAD_RATIO <= 1:
        raise ValueError("Invalid confidence threshold, box margin, or head ratio")
    if Path(RUN_ID).name != RUN_ID or RUN_ID in {".", ".."}:
        raise ValueError("RUN_ID must be a single directory name")

    cv2.setNumThreads(CV2_THREADS)
    torch.set_num_threads(TORCH_THREADS)
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    LOG.info("Run output: %s", OUT_DIR)
    with (OUT_DIR / "ffmpeg_dec.log").open("wb") as decoder_log, (OUT_DIR / "ffmpeg_enc.log").open("wb") as encoder_log:
        ffmpeg_version = subprocess.check_output(
            ["ffmpeg", "-version"], stderr=encoder_log, text=True, timeout=5
        ).splitlines()[0].split()[2]
        manifest = {
            "env": {
                "RTSP_URL": RTSP_IN, "OUT_RTMP": RTMP_OUT, "ANONYMIZATION_MODE": MODE, "MODEL": MODEL_PATH,
                "IMGSZ": IMGSZ, "CUDA_DEVICE": CUDA_DEVICE, "DECODE_BACKEND": DECODE_BACKEND,
                "ASPECT_MODE": ASPECT_MODE, "MASK_STYLE": MASK_STYLE, "RUN_ID": RUN_ID,
                "OUT_DIR": str(OUT_DIR.parent), "OUT_SINK": OUT_SINK, "ENCODE": ENCODE, "OUT_BITRATE": TARGET_BITRATE,
                "CV2_THREADS": CV2_THREADS, "TORCH_THREADS": TORCH_THREADS, "X264_THREADS": X264_THREADS,
                "STREAM_FPS": STREAM_FPS, "CONF_THRESH": CONF_THRESH, "BOX_MARGIN": BOX_MARGIN, "HEAD_RATIO": HEAD_RATIO,
                "RUN_SECONDS": RUN_SECONDS, "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
                "NVIDIA_VISIBLE_DEVICES": os.getenv("NVIDIA_VISIBLE_DEVICES"),
                "NVIDIA_DRIVER_CAPABILITIES": os.getenv("NVIDIA_DRIVER_CAPABILITIES"),
            },
            "versions": {"pytorch": torch.__version__, "cuda": torch.version.cuda,
                         "opencv": cv2.__version__, "ffmpeg": ffmpeg_version},
            "stream": None,
        }
        (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        reader = FreshFrameReader(RTSP_IN, decoder_log, ffmpeg_version)
        try:
            return stream(reader, encoder_log, manifest)
        finally:
            reader.release()


def stream(reader, encoder_log, manifest):
    frame, read_timing = reader.read_latest()
    if frame is None:
        LOG.error("No initial video frame received. See %s", OUT_DIR / "ffmpeg_dec.log")
        return 1

    height, width = frame.shape[:2]
    input_h = IMGSZ
    input_w = max(1, int(round(IMGSZ * width / height))) if ASPECT_MODE == "native" else IMGSZ * 2
    fps = reader.raw_fps if 1.0 <= reader.raw_fps <= 120.0 else STREAM_FPS
    manifest["stream"] = {"width": width, "height": height, "fps": fps}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    LOG.info("Video input %dx%d at %.2f FPS via %s", width, height, fps, DECODE_BACKEND)

    detector = None
    if MODE != "PASSTHROUGH":
        try:
            detector = load_model(MODE, input_w, input_h)
        except Exception:
            LOG.exception("Could not load %s. Output frames will be opaque", MODE)
        else:
            try:
                dummy = np.zeros_like(frame)
                for _ in range(15):
                    infer_boxes(dummy, MODE, detector, input_w, input_h,
                                {"source_width": width, "source_height": height})
                if torch.cuda.is_available() and detector[2].startswith("cuda:"):
                    torch.cuda.synchronize(detector[2])
            except Exception:
                LOG.exception("%s warm-up failed", MODE)
        frame, read_timing = reader.read_latest()

    encoder_log_path = OUT_DIR / "ffmpeg_enc.log"
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-nostats", "-stats_period", "1", "-progress", str(OUT_DIR / "ffmpeg_enc_progress.log"),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-framerate", str(fps),
        "-use_wallclock_as_timestamps", "1", "-i", "-",
    ]
    if ENCODE == "1":
        ffmpeg_cmd.extend([
            "-c:v", "libx264", "-b:v", TARGET_BITRATE, "-maxrate", TARGET_BITRATE, "-bufsize", TARGET_BITRATE,
            "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
            "-force_key_frames", "expr:gte(t,n_forced*1)", "-sc_threshold", "0", "-threads", str(X264_THREADS),
        ])
    else:
        ffmpeg_cmd.extend(["-c:v", "copy"])
    if OUT_SINK == "rtmp":
        ffmpeg_cmd.extend(["-f", "flv", RTMP_OUT])
    elif OUT_SINK == "file":
        ffmpeg_cmd.extend(["-f", "mp4", str(OUT_DIR / "output.mp4")])
    else:
        ffmpeg_cmd.extend(["-f", "null", "-"])

    frame_idx = 0
    counters = dict.fromkeys(("frames_inference_failed", "frames_processed", "frames_pipe_written"), 0)
    processed_times = deque()
    pipe = None
    sampler = None
    exit_code = 0
    try:
        with (OUT_DIR / "telemetry.csv").open("w", encoding="utf-8", newline="") as log:
            writer = csv.DictWriter(log, CSV_COLUMNS)
            writer.writeheader()
            pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=encoder_log)
            sampler = ResourceSampler(reader.decoder, pipe)
            sampler.start()
            started_ns = time.perf_counter_ns()
            deadline = started_ns / 1e9 + RUN_SECONDS if RUN_SECONDS else None
            next_flush_ns = started_ns + FPS_WINDOW_NS

            while read_timing is not None:
                row = {
                    "schema_version": 2, "event": "frame" if frame is not None else "read_failed",
                    **read_timing, "mode": MODE, "mask_style": MASK_STYLE, "imgsz": IMGSZ,
                    "aspect_mode": ASPECT_MODE, "decode_backend": DECODE_BACKEND,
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
                        if MODE != "PASSTHROUGH":
                            row.update(
                                resized_width=input_w, resized_height=input_h,
                                resize_scale_x=input_w / width, resize_scale_y=input_h / height,
                            )
                            row["t_infer_start_ns"] = time.perf_counter_ns()
                            if detector is None:
                                inference_failed = True
                            else:
                                try:
                                    boxes = infer_boxes(frame, MODE, detector, input_w, input_h, row)
                                except Exception:
                                    inference_failed = True
                                    LOG.exception("%s inference failed for acquisition %d at %dx%d (input %dx%d)",
                                                  MODE, row["acq_frame_id"], width, height, input_w, input_h)
                            row["t_infer_end_ns"] = time.perf_counter_ns()
                            row["t_inference_pipeline_ms"] = (row["t_infer_end_ns"] - row["t_infer_start_ns"]) / 1e6
                            counters["frames_inference_failed"] += int(inference_failed)

                        mask_start_ns = time.perf_counter_ns()
                        full_mask = inference_failed
                        work_frame = np.zeros_like(frame) if full_mask else frame
                        if boxes:
                            work_frame = frame.copy()
                            try:
                                for box in boxes:
                                    apply_mask(work_frame, box, MASK_STYLE)
                            except Exception:
                                LOG.exception("Masking failed for acquisition %d", row["acq_frame_id"])
                                work_frame.fill(0)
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
                            LOG.exception("FFmpeg pipe write failed. See %s", encoder_log_path)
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
                cutoff_ns = now - FPS_WINDOW_NS
                while processed_times and processed_times[0] <= cutoff_ns:
                    processed_times.popleft()
                elapsed_ns = min(FPS_WINDOW_NS, now - reader.started_ns)
                row.update(
                    **capture_counters, **counters, timestamp_ns=time.time_ns(), mono_ns=now,
                    app_received_fps=received_count * 1e9 / elapsed_ns,
                    app_processed_fps=len(processed_times) * 1e9 / elapsed_ns,
                )

                writer.writerow(row)
                if now >= next_flush_ns:
                    log.flush()
                    next_flush_ns = now + FPS_WINDOW_NS
                if frame is None and deadline is not None and now / 1e9 < deadline:
                    LOG.error("Video input ended before the %.1fs run completed", RUN_SECONDS)
                    exit_code = 1
                if exit_code or frame is None or (deadline is not None and now / 1e9 >= deadline):
                    break
                frame, read_timing = reader.read_latest(deadline)
    finally:
        if sampler is not None and sampler.ident is not None:
            sampler.stopped.set()
            sampler.join()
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
                LOG.error("FFmpeg exited with status %d. See %s", return_code, encoder_log_path)
                exit_code = 1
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
