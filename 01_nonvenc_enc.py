#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Windows: THETA USB UVC -> FFmpeg Intel QSV -> local MediaMTX -> RTMP native forward.
One self-contained executable. Python 3.8+ and psutil. No speculative TCP columns.
"""
import csv
import datetime
import json
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

try:
    import psutil
except ImportError:
    raise SystemExit('Install psutil: py -m pip install psutil')

FRAME_RE = re.compile(r'\b(?:Parsed_showinfo_\d+|showinfo)\b.*?\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*([-+\d.eE]+)')
WARN_RE = re.compile(r'real.time buffer|rtbufsize|buffer.*(?:too full|overflow)|dropp?ing.*frames?|frames? dropp?ed', re.I)
METRIC_RE = re.compile(r'^([a-zA-Z_]\w*)(?:\{([^}]*)\})?\s+([-+\d.eE]+)(?:\s|$)')
LABEL_RE = re.compile(r'(\w+)="((?:\\.|[^"])*)"')


def time_fields(wall_start, wall_end, elapsed, duration):
    stamp = datetime.datetime.fromtimestamp(wall_end, datetime.timezone.utc)
    return dict(timestamp_utc=stamp.isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
                timestamp_unix_ms=int(wall_end*1000),
                time_bucket_1s=int(wall_end),
                sample_start_unix_ms=int(wall_start*1000),
                sample_end_unix_ms=int(wall_end*1000),
                sample_duration_s=round(duration, 6), elapsed_s=round(elapsed, 3))


def find_nic(ip):
    for name, addrs in psutil.net_if_addrs().items():
        if any(addr.address == ip for addr in addrs):
            if name in psutil.net_io_counters(pernic=True):
                return name
    raise RuntimeError('No NIC owns IP {}. Check: Get-NetIPAddress -IPAddress {}'.format(ip, ip))


def get_forward(url, path):
    with urllib.request.urlopen(url, timeout=1.5) as f:
        raw = f.read().decode('utf-8', 'replace')
    count, sent = 0, 0
    for line in raw.splitlines():
        match = METRIC_RE.match(line)
        if not match:
            continue
        metric, raw_labels, val = match.groups()
        labels = dict(LABEL_RE.findall(raw_labels or ''))
        if labels.get('path') != path or labels.get('type', labels.get('protocol')) != 'rtmp':
            continue
        if metric == 'forward_dests_outbound_bytes':
            sent += int(float(val))
        elif metric == 'forward_dests':
            count += int(float(val))
    return count, sent


class Capture:
    def __init__(self, fps):
        self.threshold = 1.5 / float(fps)
        self.lock = threading.Lock()
        self.frames = 0
        self.warnings = 0
        self.pts_anomalies = 0
        self.prev_pts = None
        self.index = -1
        self.progress = {}
        self.last_ffmpeg_message = ''
        self.first_frame = threading.Event()

    def ingest_log(self, line):
        m = FRAME_RE.search(line)
        with self.lock:
            if m:
                idx = int(m.group(1))
                if idx <= self.index:
                    return
                self.index = idx
                pts = float(m.group(3))
                self.frames += 1
                if self.prev_pts is not None and (pts <= self.prev_pts or pts-self.prev_pts > self.threshold):
                    # Check gaps against the nominal capture rate.
                    self.pts_anomalies += 1
                self.prev_pts = pts
                self.first_frame.set()
            elif WARN_RE.search(line):
                self.warnings += 1
            if 'Error' in line or 'Failed' in line or 'Conversion failed' in line:
                self.last_ffmpeg_message = line.strip()[:400]

    def set_progress(self, progress):
        with self.lock:
            self.progress = dict(progress)

    def snapshot(self):
        with self.lock:
            return self.frames, self.warnings, self.pts_anomalies, dict(self.progress), self.last_ffmpeg_message


def read_stderr(proc, outfile, mon):
    with outfile.open('w', encoding='utf-8', errors='replace', buffering=1) as log:
        for line in proc.stderr:
            log.write(line)
            mon.ingest_log(line)


def read_stdout(proc, mon):
    block = {}
    for line in proc.stdout:
        line = line.strip()
        if '=' not in line:
            continue
        k, v = line.split('=', 1)
        block[k] = v
        if k == 'progress':
            mon.set_progress(block)
            block = {}


def main():
    # ============ EXPERIMENT CONFIG ============
    PC_IP = '10.79.23.115'
    CAMERA = 'RICOH THETA UVC'
    SIZE = '3840x1920'
    FPS = 30                        # DirectShow capture rate
    QSV_FPS = 30                    # Set to 24 for a lower-load encode
    BITRATE = '40M'
    BUFFER_SIZE = '24M'
    ENCODER = 'h264_qsv'             # h264_qsv (Intel iGPU), h264_nvenc, or libx264 (CPU)
    OUTPUT_FOLDER = f"pc_{SIZE}_{BITRATE}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    DURATION_S = 600
    INTERVAL_S = 1.0
    MEDIA_URL = 'rtsp://127.0.0.1:8554/camera'
    # MEDIA_URL = 'rtsp://10.79.23.50:9554/live/theta'
    METRICS_URL = 'http://127.0.0.1:9998/metrics'
    PATH_NAME = 'camera'
    FFMPEG = r'C:\Users\web\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin\ffmpeg.exe'
    # ===========================================
    if DURATION_S <= 0 or INTERVAL_S <= 0:
        raise ValueError('Duration and interval must be > 0')
    if ENCODER not in ('h264_qsv', 'h264_nvenc', 'libx264'):
        raise ValueError('Unsupported encoder')
    target_fps = QSV_FPS if ENCODER == 'h264_qsv' else FPS
    if not 0 < target_fps <= FPS:
        raise ValueError('Target frame rate must be > 0 and <= the capture frame rate')
    nic_name = find_nic(PC_IP)
    print('PC Ethernet NIC:', nic_name, flush=True)
    # Fail fast if metrics service unavailable; a zero stream counter is valid before publishing.
    get_forward(METRICS_URL, PATH_NAME)
    output = Path(OUTPUT_FOLDER)
    output.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, '-hide_banner', '-nostdin', '-loglevel', 'info', '-nostats',
           '-stats_period', '1', '-progress', 'pipe:1']
    video_filters = ['showinfo']
    capture_options = ['-f', 'dshow', '-rtbufsize', '128M', '-pixel_format', 'nv12',
                       '-video_size', SIZE, '-framerate', str(FPS)]
    if ENCODER == 'h264_qsv':
        cmd += ['-init_hw_device', 'd3d11va=dx11', '-init_hw_device', 'qsv=qs@dx11',
                '-filter_hw_device', 'qs']
        # THETA device timestamps can advance more slowly than frames arrive.
        capture_options += ['-use_video_device_timestamps', 'false']
        video_filters = ['showinfo=checksum=0']
        if target_fps < FPS:
            # Keep one frame per output timestamp slot and leave capture gaps unfilled.
            slot = '*{}+0.5'.format(target_fps)
            video_filters += ["select='isnan(prev_selected_t)+gt(floor(t{}),floor(prev_selected_t{}))'".format(slot, slot),
                              'settb=1/{}'.format(target_fps)]
        # UHD 620 rejects the fixed NV12 texture array created by direct QSV upload.
        # Reuse D3D11 surfaces from the upload pool and map them into QSV video memory.
        video_filters += ['hwupload=derive_device=d3d11va', 'hwmap=derive_device=qsv', 'format=qsv']
    cmd += capture_options + ['-i', 'video='+CAMERA, '-an', '-vf', ','.join(video_filters),
                             '-c:v', ENCODER]
    if ENCODER == 'h264_qsv':
        cmd += ['-preset', '7', '-bf', '0', '-async_depth', '1', '-look_ahead', '0',
                '-pix_fmt', 'qsv', '-fps_mode', 'passthrough', '-enc_time_base', 'filter']
    elif ENCODER == 'h264_nvenc':
        cmd += ['-preset', 'p4', '-tune', 'll', '-rc', 'cbr', '-pix_fmt', 'yuv420p']
    else:
        cmd += ['-preset', 'ultrafast', '-tune', 'zerolatency', '-pix_fmt', 'yuv420p']
    cmd += ['-b:v', BITRATE, '-maxrate', BITRATE, '-bufsize', BUFFER_SIZE,
            '-g', str(target_fps),
            '-f', 'rtsp', '-rtsp_transport', 'tcp', MEDIA_URL]
    meta = dict(node='pc', pc_ip=PC_IP, nic=nic_name, camera=CAMERA,
                video_size=SIZE, capture_fps=FPS, target_fps=target_fps, target_bitrate=BITRATE, encoder=ENCODER,
                command=cmd, interval_s=INTERVAL_S, duration_s=DURATION_S,
                scopes={'usb_fps': 'frames entering FFmpeg showinfo filter per wall-second; NOT USB bus FPS',
                        'encode_fps': 'delta of FFmpeg -progress frame count / wall time',
                        'rtmp_forward_mbps': 'native MediaMTX RTMP forward outbound bytes / wall time',
                        'nic_tx_mbps_host': 'whole Ethernet NIC, including non-stream traffic',
                        'pts_anomalies': 'timestamp discontinuity count, NOT USB packet loss'})
    (output/'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    fields = ['timestamp_utc', 'timestamp_unix_ms', 'time_bucket_1s', 'sample_start_unix_ms',
              'sample_end_unix_ms', 'sample_duration_s', 'elapsed_s',
              'usb_filter_input_frames_total', 'usb_filter_input_fps',
              'usb_pts_anomalies_delta', 'usb_buffer_warnings_delta',
              'encoded_frames_total', 'encode_output_fps', 'encode_progress_speed_x',
              'rtmp_forward_active', 'rtmp_forward_mbps', 'rtmp_forward_total_bytes',
              'nic_tx_mbps_host', 'nic_rx_mbps_host',
              'host_cpu_pct', 'host_ram_used_pct', 'host_ram_available_gb',
              'ffmpeg_rss_mb', 'ffmpeg_alive']
    print('Capture command: '+subprocess.list2cmdline(cmd), flush=True)
    mon = Capture(FPS)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, universal_newlines=True, bufsize=1,
                            errors='replace')
    threading.Thread(target=read_stderr, args=(proc, output/'ffmpeg.log', mon), daemon=True).start()
    threading.Thread(target=read_stdout, args=(proc, mon), daemon=True).start()
    psutil.cpu_percent(interval=None)
    # Live stream may need a few seconds to initialize: don't fill rows with startup empties.
    if not mon.first_frame.wait(timeout=30):
        proc.terminate()
        raise RuntimeError('No frames received within 30 seconds; inspect ffmpeg.log')
    print('First USB filter frame received: trial clock starts', flush=True)
    begin = last = time.monotonic()
    wall_prev = time.time()
    nic_prev = psutil.net_io_counters(pernic=True)[nic_name]
    forward_prev = get_forward(METRICS_URL, PATH_NAME)[1]
    f_prev, w_prev, a_prev, _, _ = mon.snapshot()
    out_prev = 0
    no_forward_samples = 0
    try:
        with (output/'pc_metrics.csv').open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, fieldnames=fields)
            writer.writeheader()
            sample_index = 0
            while time.monotonic() - begin < DURATION_S:
                deadline = begin + (sample_index+1)*INTERVAL_S
                time.sleep(max(0, deadline-time.monotonic()))
                current = time.monotonic()
                window_s = max(0.001, current-last)
                cur_wall = time.time()
                f, warnings, anomalies, progress, err = mon.snapshot()
                try:
                    output_frames = int(progress.get('frame', '0'))
                except ValueError:
                    output_frames = out_prev
                active, forward_bytes = get_forward(METRICS_URL, PATH_NAME)
                nic_now = psutil.net_io_counters(pernic=True)[nic_name]
                vm = psutil.virtual_memory()
                try:
                    ffmpeg_rss = psutil.Process(proc.pid).memory_info().rss/(1024*1024)
                except (psutil.Error, OSError):
                    ffmpeg_rss = 0.0
                try:
                    speed = float(progress.get('speed', '0').strip('xN/A'))
                except (TypeError, ValueError):
                    speed = 0.0
                delta_bytes = forward_bytes-forward_prev if forward_bytes >= forward_prev else forward_bytes
                row = dict(
                    usb_filter_input_frames_total=f,
                    usb_filter_input_fps=round((f-f_prev)/window_s, 3),
                    usb_pts_anomalies_delta=anomalies-a_prev,
                    usb_buffer_warnings_delta=warnings-w_prev,
                    encoded_frames_total=output_frames,
                    encode_output_fps=round(max(0, output_frames-out_prev)/window_s, 3),
                    encode_progress_speed_x=speed,
                    rtmp_forward_active=active,
                    rtmp_forward_mbps=round(delta_bytes*8/window_s/1e6, 4),
                    rtmp_forward_total_bytes=forward_bytes,
                    nic_tx_mbps_host=round(max(0, nic_now.bytes_sent-nic_prev.bytes_sent)*8/window_s/1e6, 4),
                    nic_rx_mbps_host=round(max(0, nic_now.bytes_recv-nic_prev.bytes_recv)*8/window_s/1e6, 4),
                    host_cpu_pct=round(psutil.cpu_percent(interval=None), 2),
                    host_ram_used_pct=round(vm.percent, 2),
                    host_ram_available_gb=round(vm.available/(1024**3), 3),
                    ffmpeg_rss_mb=round(ffmpeg_rss, 2),
                    ffmpeg_alive=int(proc.poll() is None))
                row.update(time_fields(wall_prev, cur_wall, current-begin, window_s))
                if output_frames > 30 and output_frames > out_prev and delta_bytes == 0:
                    no_forward_samples += 1
                else:
                    no_forward_samples = 0
                if no_forward_samples >= 6:
                    raise RuntimeError('Encoded frames exist, but RTMP Forward bytes are not increasing for 6 samples. Check PC/Server MediaMTX logs.')
                writer.writerow(row)
                fp.flush()
                if sample_index % 5 == 0:
                    print('PC {:5.0f}s | USB {:.1f} fps | encoded {:.1f} fps | forward {:.2f} Mbps | RAM {:.1f}%'.format(
                          current-begin, row['usb_filter_input_fps'], row['encode_output_fps'],
                          row['rtmp_forward_mbps'], row['host_ram_used_pct']), flush=True)
                nic_prev = nic_now; forward_prev = forward_bytes
                f_prev = f; w_prev = warnings; a_prev = anomalies; out_prev = output_frames
                last = current; wall_prev = cur_wall; sample_index += 1
                if proc.poll() is not None:
                    print('FFmpeg stopped. Exit={}, last error: {}. See ffmpeg.log'.format(proc.returncode, err), flush=True)
                    break
    except KeyboardInterrupt:
        print('Stopping trial', flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
        print('Saved:', (output/'pc_metrics.csv').resolve(), flush=True)


if __name__ == '__main__':
    main()
