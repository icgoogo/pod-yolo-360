# pod-yolo-360

The worker reads an RTSP video stream from MediaMTX, pixelates detections, and publishes H.264 over RTMP. It supports YuNet, YOLOv8-Face, YOLO26n-Person, and RT-DETRv2.

## Run on the NVIDIA A30 server

Build the image on the Linux Podman host. The bundled FFmpeg uses NVDEC for hardware decoding and `libx264` for encoding. The A30 has four NVDEC engines and no NVENC engine. [NVIDIA A30 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/products/a30-gpu/pdf/a30-datasheet.pdf)

```sh
podman build --layers -t pod-yolo .
RUN="output/$(date -u +%Y%m%dT%H%M%SZ)_yunet_nvdec"
WORKER="pod-yolo-360-$(basename "$RUN")"
mkdir -p "$RUN"
```

1. Start network telemetry on the MediaMTX host. The logger samples TCP sockets on both sides of ports 1935 and 8554 at 10 Hz by default.

   ```sh
   python3 net_logger.py --out-csv "$RUN/net_raw.csv" &
   NET_PID=$!
   ```

2. Start the camera publish and launch the worker with GPU 0. Wait for `[READY]` in `pipeline.log` before starting GPU telemetry. This run checks model warm-up, output from the first acquired frame, and a decoded frame read back from MediaMTX. If startup fails, the log contains the error.

   ```sh
   podman run --rm --name "$WORKER" --device nvidia.com/gpu=0 --network host \
     -e ANONYMIZATION_MODE=YUNET -e CUDA_VISIBLE_DEVICES=0 -e DECODE_BACKEND=nvdec \
     -e OUT_BITRATE=40M -e IMGSZ=1280 -e GOP_SIZE=30 \
     -e RTSP_URL=rtsp://localhost:8554/live/theta \
     -e OUT_RTMP=rtmp://localhost:1935/live/theta_blurred \
     -e READY_CHECK_URL=rtsp://localhost:8554/live/theta_blurred \
     -e TELEMETRY_CSV=/app/output/pipeline.csv \
     -v "$PWD/$RUN:/app/output:Z" pod-yolo > "$RUN/pipeline.log" 2>&1 &
   WORKER_PID=$!
   tail -f "$RUN/pipeline.log"
   ```

   Press Ctrl+C to exit `tail` after the readiness message. Rootless Podman uses the host's NVIDIA CDI device specification. It must expose the video driver library `libnvcuvid.so.1` for NVDEC. [NVIDIA Container Toolkit CDI guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

3. Start GPU 0 telemetry at 1 Hz. Interpret the encoder field on an A30 as unsupported.

   ```sh
   nvidia-smi -i 0 \
     --query-gpu=timestamp,index,utilization.gpu,utilization.encoder,utilization.decoder,memory.used,memory.total,clocks.sm,temperature.gpu \
     --format=csv -l 1 > "$RUN/gpu_engine_telemetry.csv" &
   GPU_PID=$!
   ```

4. Start a 90-second recording. This copies the blurred RTSP bitstream to MP4 and saves FFmpeg stderr alongside it. The recorder reports packet-derived media duration and the elapsed wall-clock capture window.

   ```sh
   python3 record_incoming.py 90 10.79.23.50 blurred --output-dir "$RUN" > "$RUN/recording.log" 2>&1 &
   RECORD_PID=$!
   ```

5. Open `rtmp://10.79.23.50/live/theta_blurred` in PotPlayer or use the configured WebRTC player. Check playback continuity and visible pixelation.

6. Let the recording finish, then stop the camera and the loggers. If the worker is still running after camera shutdown, stop it so it can flush its final counters.

   ```sh
   wait "$RECORD_PID"
   podman container exists "$WORKER" && podman stop -t 15 "$WORKER"
   wait "$WORKER_PID"
   kill -TERM "$GPU_PID" "$NET_PID"
   wait "$GPU_PID" "$NET_PID"
   ```

## Benchmark settings

| Setting | Behavior |
| --- | --- |
| `ANONYMIZATION_MODE` | `YOLO` (YOLOv8-Face, default), `YOLO-PERSON` (YOLO26n), `YUNET`, `RTDETR`, or `PASSTHROUGH` |
| `DECODE_BACKEND` | `software` (default) or `nvdec`, using FFmpeg CUDA device 0 for 8-bit 4:2:0 sources |
| `IMGSZ` | Detection resize height, default 640. Width follows the source aspect ratio. YOLO and RT-DETRv2 may pad to model stride. |
| `YUNET_THREADS` | OpenCV CPU thread count for YuNet, default 4 |
| `YUNET_IMGSZ` | Optional YuNet maximum input long side, without upscaling. Takes precedence over `IMGSZ` for YuNet sizing. |
| `GOP_SIZE` | Maximum frames between keyframes, default rounded nominal input FPS. The encoder also requests a keyframe after approximately one second of output time. |
| `READY_CHECK_URL` | Optional output read URL. The worker waits for a decoded frame from this URL before reporting `[READY]`. |
| `MODEL`, `CONF_THRESH` | Optional model path and detection score threshold. Default score threshold is 0.20. `YUNET_MODEL` also works for YuNet. |

For an A/B decode comparison, run the 4K stream with the same camera settings, model, input size, and encoder configuration, changing `DECODE_BACKEND` between `software` and `nvdec`. Repeat at 1024×576 and 1920×1080 for the lower-resolution comparisons. `PASSTHROUGH` measures the decode and encode path and publishes the original image content. Use a separate output path for this baseline.

## Read the measurements

- `pipeline.csv` schema 2 timestamps are Unix nanoseconds (`timestamp_ns`, `read_timestamp_ns)) and local monotonic nanoseconds (`mono_ns`, `read_mono_ns`). The `ready` and `end` rows mark the live measurement window and final counters.
- `t_frame_read_ms` includes waiting for a complete BGR frame from the decoder. `t_queue_wait_ms` ends when the main thread picks up that frame. `t_infer_ms` includes model preprocessing and detection extraction. `t_pipe_write_ms` measures accepting a full frame into FFmpeg stdin. `t_processing_ms` covers dequeue through the completed pipe write.
- `app_received_fps` counts complete reads. `pipeline_fps` counts full writes to FFmpeg. Use `frames_read`, `frames_processed`, `frames_written`, `frames_dropped_queue`, and `frames_read_failed` to attribute losses. FFmpeg's progress counters track emitted frames, drops, and duplicates downstream of the pipe. On an interrupted run, a frame can still be pending in the reader.
- `cpu_pct` and `ram_mb` describe the Python process. `torch_reserved_vram_mb` describes PyTorch's reserved CUDA memory. The GPU CSV supplies device-wide memory and engine utilization.
- `net_raw.csv` keeps each socket's raw `ss` line, including both endpoints, queues, and TCP details. Match the endpoints and MediaMTX session paths to identify the camera, worker, and client connections.
- Output timestamps use elapsed time at the encoder input. Compare the MP4's media duration and playback with the recording window, FFmpeg logs, and frame counters to investigate jumps or smearing.

The original experiment and its measurement limitations are summarized in [RESEARCH_CONTEXT.md](./RESEARCH_CONTEXT.md).
