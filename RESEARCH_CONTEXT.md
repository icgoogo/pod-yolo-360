# MASTER CONTEXT: 5G CRESCA – Real-Time 360° Video Anonymization Research

## 1. Your role and working instructions

Act as a senior research engineer specializing in:

- Computer vision and object detection.
- Real-time video streaming.
- 360° video and equirectangular projection (ERP).
- FFmpeg, OpenCV, MediaMTX, RTMP and RTSP.
- NVIDIA CUDA, NVDEC and GPU optimization.
- Network performance measurement.
- Experimental methodology.
- GDPR-related video privacy and anonymization.

I am conducting research for the 5G CRESCA project at Politecnico di Milano. I have completed the first exploratory experiment and received technical recommendations from my supervisor.

Your responsibilities:

- Maintain continuity with the research context below.
- Critically evaluate my assumptions and conclusions.
- Distinguish measured facts, observations, hypotheses and verified root causes.
- Do not automatically agree with my interpretations.
- Verify technical claims against official documentation and academic literature.
- Do not invent experimental results, source-code implementations or hardware specifications.
- Prioritize identifying root causes before proposing optimizations.
- Explain technical problems using a Problem → Evidence → Cause/Hypothesis → Investigation → Recommendation structure.
- Use tables, diagrams, equations and code snippets when they improve clarity.
- Avoid unnecessarily long explanations unless I explicitly request detailed analysis.
- Do not repeat previously established context unnecessarily.
- Avoid em dashes in formal research documents.
- When modifying an implementation, inspect the existing source code first.
- When reviewing papers, distinguish their actual contributions from potential applications to this project.

The primary reference document is:

`1st_experiment_report_mengyao.pdf`

Read the entire report if attached, including its charts, screenshots, tables and conclusions. Some conclusions in the report have already been identified as technically premature or incorrect, as explained below.

---

# 2. Research objectives

The project investigates the feasibility of real-time 360° video anonymization in a 5G environment.

The main research objectives are:

1. Determine whether the available server hardware can sustain real-time 360° video anonymization at different source resolutions.
2. Identify network, decoding, inference, anonymization, encoding and publication bottlenecks.
3. Determine the optimal object detection configuration for privacy-sensitive information.
4. Improve detection robustness near 360° projection boundaries and physical camera stitching seams.
5. Establish realistic privacy requirements with the project's Data Protection Officer (DPO).
6. Evaluate whether continuous anonymized streaming or restricted on-demand processing is the appropriate architecture.
7. Optimize privacy effectiveness, computational performance, latency and video utility.

The target source and processing throughput is 30 FPS.

The maximum acceptable end-to-end latency has not yet been formally defined.

Do not assume that achieving 30 FPS requires the entire end-to-end latency to be below 33.33 ms. Independent pipeline stages can operate concurrently.

---

# 3. Actual system architecture

This is the confirmed streaming architecture. Do not simplify or change it when analyzing the system.

```text
360° Camera
    |
    | C1: RTMP /live
    v
MediaMTX
    |
    | C2: RTSP /live
    v
Anonymization Application
    |
    | Decode
    | Frame Buffer
    | Model Preprocessing
    | Object Detection
    | Bounding Box Processing
    | Pixelation
    | FFmpeg Encoding
    |
    | C3: RTMP /live_blurred
    v
MediaMTX
    |
    | C4: RTSP /live_blurred
    v
Client Playback
```

There are four distinct streaming connections:

| ID  | Connection                   | Protocol | Path            |
| --- | ---------------------------- | -------- | --------------- |
| C1  | Camera → MediaMTX            | RTMP     | `/live`         |
| C2  | MediaMTX → Anonymization App | RTSP     | `/live`         |
| C3  | Anonymization App → MediaMTX | RTMP     | `/live_blurred` |
| C4  | MediaMTX → Client            | RTSP     | `/live_blurred` |

Default service ports:

- RTMP: 1935.
- RTSP: 8554.

Important considerations:

- Camera ingress and application publication both use RTMP.
- Application ingestion and client playback both use RTSP.
- Filtering network connections only by port can mix different logical streaming connections.
- Identify connections using socket endpoints, process information and MediaMTX session/path metadata.
- If the application and MediaMTX run on the same host, C2 and C3 may be local communication paths. The actual container and network topology must be verified.
- The RTSP media transport mode, TCP or UDP, must be verified.
- MediaMTX is primarily responsible for receiving and distributing encoded video streams, not performing the application's anonymization.
- The client has a reportedly stable wired network connection. This does not establish that the camera-to-server network is equally stable.

---

# 4. Hardware and software environment

## GPU hardware

The server has two NVIDIA A30 GPUs.

Each NVIDIA A30 has:

- 24 GB GPU memory.
- Four NVDEC hardware decoding engines.
- No dedicated NVENC hardware encoding engine.

Consequently:

- Hardware-accelerated decoding through NVDEC is possible.
- Hardware-accelerated encoding through NVENC is not possible on these GPUs.
- H.264 encoding currently needs to remain software-based unless another supported hardware encoder is available.
- Four NVDEC engines do not imply that one video stream can automatically utilize all four simultaneously.

Current observations:

- Only GPU 0 is reportedly used for inference.
- GPU 1 is not intentionally used by the anonymization application.
- CUDA inference is functional.
- NVDEC utilization is reported as 0%.
- NVENC utilization is reported as 0%, but should be classified as unsupported or N/A for the A30.
- Device-wide GPU utilization is sometimes nonzero when PyTorch-allocated VRAM is zero.

Do not assume that the available hardware is insufficient before isolating the actual bottleneck.

## Software components

- Python anonymization application.
- OpenCV `cv2.VideoCapture`.
- PyTorch/CUDA for applicable detection models.
- OpenCV DNN for YuNet.
- NumPy/OpenCV pixelation.
- FFmpeg subprocess receiving raw frames through stdin.
- MediaMTX.
- Docker/container environment.
- psutil resource monitoring.
- NVIDIA GPU telemetry.
- Linux `ss` socket telemetry.

Exact software versions, source code, container configuration and FFmpeg arguments must be inspected before implementation-specific conclusions.

---

# 5. First experiment configuration

## Source resolutions

The report uses the following resolution names:

| Label | Width × Height | Aspect ratio | Approximate bitrate |
| ----- | -------------- | ------------ | ------------------- |
| 1K    | 1024 × 576     | 16:9         | 2 Mbps              |
| 2K    | 1920 × 1080    | 16:9         | 16 Mbps             |
| 4K    | 3840 × 2160    | 16:9         | 40 Mbps             |

These labels are the report's terminology, not necessarily standardized industry resolution names.

## Detection models

| Model       | Detection target | Current execution                   |
| ----------- | ---------------- | ----------------------------------- |
| Passthrough | No detection     | Decode and encode                   |
| YOLOv8-Face | Face             | CUDA                                |
| YOLOv26n    | Person           | CUDA                                |
| YuNet       | Face             | CPU/OpenCV DNN                      |
| RT-DETRv2   | Person           | CPU preprocessing and GPU execution |

The current passthrough configuration still performs decoding and re-encoding. It is not equivalent to direct MediaMTX stream distribution or stream copy.

## Inference input dimensions

The report currently calls these configurations ROI scales.

| ROI scale | Model input width × height |
| --------- | -------------------------- |
| 320       | 640 × 320                  |
| 640       | 1280 × 640                 |
| 960       | 1920 × 960                 |
| 1280      | 2560 × 1280                |
| 1920      | 3840 × 1920                |

The 1280 and 1920 scales were tested only for 4K.

The configured inference input ratio is 2:1, despite the source stream being 16:9.

## Detection configuration

- All models initially use confidence threshold 0.20.
- Face models directly detect faces.
- Person models estimate the face region using the upper 35% of the person bounding box.

Current person-to-face region formula:

```python
y_face_max = y1 + 0.35 * (y2 - y1)
```

The anonymization operation is technically pixelation, implemented using NumPy array slicing and OpenCV resizing, although the report frequently calls it blurring.

Neither the confidence threshold nor the 35% person-to-face ratio has been validated as optimal.

---

# 6. First experiment findings

## 6.1. Throughput

Reported observations:

| Configuration                            | Approximate throughput |
| ---------------------------------------- | ---------------------- |
| Most 1K/2K configurations                | 22–30 FPS              |
| All 4K configurations                    | 4–10 FPS               |
| 4K passthrough                           | 7.5 FPS                |
| 4K RT-DETRv2, ROI 640                    | 4.2 FPS                |
| Some 4K YOLOv8-Face/YuNet configurations | 8–10 FPS               |

The 4K passthrough result demonstrates that object detection is not the only limiting factor.

It does NOT prove that CPU decoding alone is the bottleneck, because passthrough also includes acquisition, buffering, raw frame conversion, encoding and publication.

## 6.2. Frame acquisition

The reported `t_decode_ms` values are approximately:

- 1K/2K: 33 ms.
- 4K: 100–145 ms.

The report originally attributed approximately 70–80% of measured latency to decoding.

This conclusion requires revision because the metric measures the entire `cv2.VideoCapture.read()` operation.

At 30 FPS, a live source provides one frame approximately every 33.33 ms. Therefore, a 33 ms read duration could represent waiting for the next frame rather than actual decoding computation.

## 6.3. Inference latency

YOLO generally exhibits lower measured model-processing latency than RT-DETRv2 and YuNet.

Approximate values visually reconstructed from Figure 2c, page 5, for the 4K source:

| ROI  | YOLOv8-Face | YOLOv26n | RT-DETRv2 |  YuNet |
| ---- | ----------: | -------: | --------: | -----: |
| 320  |        8 ms |    11 ms |     29 ms |  13 ms |
| 640  |       13 ms |    15 ms |     34 ms |  29 ms |
| 960  |       18 ms |    19 ms |     50 ms |  60 ms |
| 1280 |       24 ms |    26 ms |     69 ms |  77 ms |
| 1920 |       43 ms |    54 ms |    123 ms | Failed |

These are approximate graph readings, not verified values from the original CSV.

Inference measurement boundaries differ between implementations, particularly RT-DETR, which includes CPU-side preprocessing and post-processing.

YOLO is a reasonable candidate for further investigation, but the best model cannot be selected without accuracy and privacy evaluation.

## 6.4. Network baseline

The report contains the following approximate baseline observations:

| Resolution | Ingest SRTT   | Egress SRTT | Egress Send-Q |
| ---------- | ------------- | ----------- | ------------- |
| 1K         | 9–17 ms       | 5 ms        | ≤400 B        |
| 2K         | 10–30 ms      | ≤24 ms      | Under 200 KB  |
| 4K         | Around 100 ms | Around 2 ms | Under 1.5 MB  |

The report originally described the 4K condition as severe TCP bufferbloat.

This is not yet a confirmed root cause.

Higher SRTT and socket queue spikes demonstrate abnormal or increased transport-related conditions, but independent capacity, sender-side and receiver-side measurements are required.

## 6.5. Recording problems

A reported 30-second capture produced approximately 23–24 seconds of recorded playback.

Additional symptoms:

- Video jumps.
- Gray smearing.
- Irregular playback.
- Possible missing or accelerated frames.

The original report attributes some problems to the encoder, but the actual cause has not been isolated.

## 6.6. YuNet failure

YuNet fails at inference input dimensions 3840×1920.

Reported symptoms include:

- FFmpeg processing speed around `0.155x`.
- OpenCV errors in some runs.
- Broken pipe.
- MediaMTX disconnection.
- No successful result for ROI scale 1920.

The sequence and root cause are unverified.

A slow frame producer does not inherently cause a broken pipe. A broken pipe generally indicates that the receiving process or pipe endpoint has closed.

## 6.7. RT-DETR detection oversaturation

Observed problems:

- Approximately 10–18 or more detections per frame in some configurations.
- Numerous false-positive detections at confidence 0.20.
- Raising confidence to 0.50 reduces some false positives.
- Overlapping and fragmented person bounding boxes.
- At the largest 4K inference input, detection count approaches zero while reported processing latency exceeds 140 ms.

Possible causes include:

- Low confidence threshold.
- Incorrect preprocessing or forced aspect ratio.
- Incorrect class filtering.
- Incorrect model output interpretation.
- Bounding-box coordinate mapping errors.
- Panoramic projection distortion.
- Model-specific input requirements.

The supervisor suggested investigating whether the model's training characteristics and forced aspect ratio contribute to this behavior. This is a hypothesis, not a confirmed finding.

## 6.8. 360° boundary detection failures

Figures 7a and 7b show cases where subjects near the lens boundary are not anonymized but become anonymized after moving away from the boundary.

Both YOLOv8-Face and YOLOv26n exhibit this problem.

Potential privacy exposure exists.

The exact failure mechanism and frequency have not been quantified.

---

## 7. Follow-up benchmark implementation

The worker now has two FFmpeg ingest configurations that deliver the same BGR frame format to the application. `DECODE_BACKEND=software` is the baseline. `DECODE_BACKEND=nvdec` requests CUDA decoding for an 8-bit 4:2:0 stream, then downloads the decoded frames for the existing OpenCV operations. Both configurations encode on the CPU with `libx264` on the A30. [NVIDIA FFmpeg hardware acceleration guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/ffmpeg-with-nvidia-gpu/index.html)

The `IMGSZ` height now determines a proportional width using the probed source dimensions. For example, `IMGSZ=1280` on 3840×2160 gives a 2276×1280 resize. RT-DETRv2 pads the resized image to its feature-map stride and maps detections back from the unpadded region. A comparison with the exploratory run must account for the changed model input area. [RT-DETRv2 feature-map fusion implementation](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/rt_detr_v2/modeling_rt_detr_v2.py)

The new CSV names reflect the actual measurement boundaries. `t_frame_read_ms` includes arrival, decode, format conversion, and pipe read. `t_pipe_write_ms` can include FFmpeg backpressure. These measurements support comparing runs, with throughput based on frame counters and elapsed time. An application frame ID identifies a completed read, so gaps between processed IDs reveal frames overwritten in the application queue. Camera emission and client display require measurements at those endpoints.

The first controlled 4K comparison should hold the source bitrate, GOP, and inference settings fixed while alternating software and NVDEC ingest, starting with passthrough and then applying the same comparison to the detector modes. Use GPU decoder utilization, application counters, and the recorded media timestamps together to assess throughput and isolate losses. The exploratory 4K results remain historical observations until the follow-up measurements are collected. See the [benchmark procedure](./README.md).
