# 1. Zero-AI 4K Passthrough Baseline (decode + libx264 encode floor on NYC crowd motion)
yes "" | RUN_ID=nyc_4k_iso_rtsp MODE=PASSTHROUGH DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh
sleep 3

# 2. Lower-Bound Latency Floor: YOLO Face @ IMGSZ=320 (minimum latency, foreground faces only)
yes "" | RUN_ID=nyc_4k_yolo_320_blur MODE=YOLO IMGSZ=320 MASK_STYLE=blur DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh
sleep 3

# 3. Standard Baseline: YOLO Face @ IMGSZ=640
yes "" | RUN_ID=nyc_4k_yolo_640_blur MODE=YOLO IMGSZ=640 MASK_STYLE=blur DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh
sleep 3

# 4. Crowd Recall Step-Up: YOLO Face @ IMGSZ=960 (captures medium/distant faces)
yes "" | RUN_ID=nyc_4k_yolo_960_blur MODE=YOLO IMGSZ=960 MASK_STYLE=blur DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh
sleep 3

# 5. High-Recall Upper Bound: YOLO Face @ IMGSZ=1280 (maximum small-face recall, tests queue drops)
yes "" | RUN_ID=nyc_4k_yolo_1280_blur MODE=YOLO IMGSZ=1280 MASK_STYLE=blur DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh
sleep 3

# 6. Crowd Person/Head Stress: YOLO-PERSON @ IMGSZ=640 (multi-person crowd scaling)
yes "" | RUN_ID=nyc_4k_yolop_640_blur MODE=YOLO-PERSON IMGSZ=640 MASK_STYLE=blur DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh
sleep 3

# 7. CPU Face Detector Crowd Stress: YuNet @ IMGSZ=640 (CV2_THREADS=4 under dense crowd)
yes "" | RUN_ID=nyc_4k_yunet_640_blur MODE=YUNET IMGSZ=640 CV2_THREADS=4 MASK_STYLE=blur DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh
sleep 3

# 8. Transformer Detector Crowd Stress: RT-DETRv2 @ IMGSZ=640
yes "" | RUN_ID=nyc_4k_rtdetr_640_blur MODE=RTDETR IMGSZ=640 MASK_STYLE=blur DECODE_BACKEND=nvdec ENCODE=1 OUT_SINK=rtmp RUN_SECONDS=45 ./automated_script.sh