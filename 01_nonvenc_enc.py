#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Windows: THETA USB UVC -> FFmpeg Intel QSV -> local MediaMTX -> RTMP native forward.
One self-contained executable. Python 3.8+ and psutil. No speculative TCP columns.
"""
import argparse
import csv
import ctypes
import datetime
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit

try:
    import psutil
except ImportError:
    raise SystemExit('Install psutil: py -m pip install psutil')

FRAME_RE = re.compile(r'\b(Parsed_showinfo_\d+|showinfo(?:@after_select)?)\b.*?\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*([-+\d.eE]+)')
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
    try:
        with urllib.request.urlopen(url, timeout=0.5) as f:
            raw = f.read().decode('utf-8', 'replace')
    except (OSError, HTTPException):
        return None
    dests, inbound = {}, None
    for line in raw.splitlines():
        match = METRIC_RE.match(line)
        if not match:
            continue
        metric, raw_labels, val = match.groups()
        labels = dict(LABEL_RE.findall(raw_labels or ''))
        if metric == 'paths_inbound_bytes' and labels.get('name') == path:
            inbound = int(float(val))
        if (metric in ('forward_dests', 'forward_dests_outbound_bytes') and labels.get('path') == path
                and labels.get('type', labels.get('protocol')) == 'rtmp'):
            dest_id = labels.get('id', '')
            dest = dests.setdefault(labels.get('pos') or dest_id, [dest_id, labels.get('state', 'unknown'), None])
            if metric == 'forward_dests_outbound_bytes':
                dest[2] = int(float(val))
    return dests, inbound, time.monotonic()


def forward_fields(scrape, previous, consecutive):
    row = dict(metrics_scrape_ok=int(scrape is not None))
    if scrape is None:
        return row
    dests, inbound, stamp = scrape
    row.update(rtmp_forward_active=sum(state == 'forwarding' for _, state, _ in dests.values()),
               forward_state=json.dumps({pos: state for pos, (_, state, _) in dests.items()}, sort_keys=True),
               local_path_inbound_bytes=inbound)
    counts = [d[2] for d in dests.values()]
    if None not in counts:
        row['rtmp_forward_total_bytes'] = sum(counts)
    if previous is not None:
        prior_dests, _, prior_stamp = previous
        reset = any(pos not in dests or dests[pos][0] != dest_id or
                    (sent is not None and dests[pos][2] is not None and dests[pos][2] < sent)
                    for pos, (dest_id, _, sent) in prior_dests.items())
        row['forward_counter_reset'] = int(reset)
        prior_counts = [d[2] for d in prior_dests.values()]
        if (consecutive and stamp > prior_stamp and not reset and dests.keys() == prior_dests.keys()
                and None not in counts + prior_counts):
            row['rtmp_forward_mbps'] = round((sum(counts)-sum(prior_counts))*8/(stamp-prior_stamp)/1e6, 4)
    return row


class GpuCounters:
    # PDH's formatted wildcard items contain a name, a status and a double value.
    class Item(ctypes.Structure):
        _fields_ = [('name', ctypes.c_wchar_p), ('status', ctypes.c_uint32), ('value', ctypes.c_double)]

    def __init__(self, pid):
        self.prefix = 'pid_{}_'.format(pid)
        self.pdh = ctypes.WinDLL('pdh.dll')
        self.query = ctypes.c_void_p()
        self.counters = {}
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) == 0:
            for name, path in (('engine', r'\GPU Engine(*)\Utilization Percentage'),
                               ('memory', r'\GPU Process Memory(*)\Total Committed')):
                handle = ctypes.c_void_p()
                if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(handle)) == 0:
                    self.counters[name] = handle
            self.pdh.PdhCollectQueryData(self.query)

    def values(self, name):
        counter = self.counters.get(name)
        if counter is None:
            return None
        size, count = ctypes.c_uint32(), ctypes.c_uint32()
        read = self.pdh.PdhGetFormattedCounterArrayW
        status = read(counter, 0x200, ctypes.byref(size), ctypes.byref(count), None)
        if (status & 0xFFFFFFFF) != 0x800007D2:  # PDH_MORE_DATA
            return None
        buf = ctypes.create_string_buffer(size.value)
        if read(counter, 0x200, ctypes.byref(size), ctypes.byref(count), buf) != 0:
            return None
        items = ctypes.cast(buf, ctypes.POINTER(self.Item))
        return [(item.name, item.value) for item in (items[i] for i in range(count.value))
                if item.status in (0, 1) and item.name.startswith(self.prefix)]

    def sample(self):
        if not self.query or self.pdh.PdhCollectQueryData(self.query) != 0:
            return {}
        row = {}
        engines = self.values('engine')
        if engines is not None:
            for kind, column in (('VideoEncode', 'gpu_video_encode_pct'), ('VideoDecode', 'gpu_video_decode_pct'),
                                 ('3D', 'gpu_3d_pct')):
                values = [v for n, v in engines if n.endswith('_engtype_'+kind)]
                if values:
                    row[column] = round(max(values), 2)
        memory = self.values('memory')
        if memory is not None:
            row['gpu_memory_used_mb'] = round(sum(v for _, v in memory)/1024**2, 2)
        return row

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)


def progress_int(progress, key):
    value = progress.get(key, '')
    return int(value) if value.lstrip('-').isdigit() else None


class Capture:
    def __init__(self, fps):
        self.threshold = 1.5 / float(fps)
        self.lock = threading.Lock()
        self.frames = 0
        self.frames_after_select = 0
        self.warnings = 0
        self.pts_anomalies = 0
        self.prev_pts = None
        self.index = -1
        self.progress = {}
        self.progress_ns = None
        self.last_ffmpeg_message = ''
        self.first_output = threading.Event()

    def ingest_log(self, line):
        m = FRAME_RE.search(line)
        with self.lock:
            if m:
                idx = int(m.group(2))
                if m.group(1) == 'showinfo@after_select':
                    self.frames_after_select += 1
                    return
                if idx <= self.index:
                    return
                self.index = idx
                pts = float(m.group(4))
                self.frames += 1
                if self.prev_pts is not None and (pts <= self.prev_pts or pts-self.prev_pts > self.threshold):
                    # Check gaps against the nominal capture rate.
                    self.pts_anomalies += 1
                self.prev_pts = pts
            elif WARN_RE.search(line):
                self.warnings += 1
            if 'Error' in line or 'Failed' in line or 'Conversion failed' in line:
                self.last_ffmpeg_message = line.strip()[:400]

    def set_progress(self, progress):
        with self.lock:
            self.progress = dict(progress)
            self.progress_ns = time.monotonic_ns()
            if progress_int(progress, 'frame'):
                self.first_output.set()

    def snapshot(self):
        with self.lock:
            return (self.frames, self.warnings, self.pts_anomalies, self.frames_after_select,
                    self.progress, self.progress_ns, self.last_ffmpeg_message)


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
    resolutions = {
        # Native capture, encoded output
        '1k': ('1920x960', '960x480'),
        '2k': ('1920x960', '1920x960'),
        '4k': ('3840x1920', '3840x1920'),
    }
    parser = argparse.ArgumentParser(description='Measure the THETA capture, encode and publish stages')
    parser.add_argument('stage', nargs='?', default='PC04', choices=('PC01', 'PC02', 'PC03', 'PC04'),
                        help='PC01 capture, PC02 encode, PC03 local publish, PC04 publish with forwarding')
    parser.add_argument('--size', type=str.lower, choices=resolutions, default='1k', help='experiment resolution')
    parser.add_argument('--seconds', type=int, default=600, help='trial duration in seconds')
    args = parser.parse_args()
    capture_only = args.stage == 'PC01'
    publishing = args.stage in ('PC03', 'PC04')
    # ============ EXPERIMENT CONFIG ============
    PC_IP = '10.79.23.115'
    CAMERA = 'RICOH THETA UVC'
    CAPTURE_SIZE, SIZE = resolutions[args.size]
    FPS = 30                        # DirectShow capture rate
    QSV_FPS = 30                    # Set to 24 for a lower-load encode
    BITRATE = '40M'
    BUFFER_SIZE = '80M'
    ENCODER = 'h264_qsv'             # h264_qsv (Intel iGPU), h264_nvenc, or libx264 (CPU)
    RUN_ID = os.getenv('RUN_ID') or datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
    OUTPUT_FOLDER = f'pc_{SIZE}_{BITRATE}_{RUN_ID}_{args.stage}'
    DURATION_S = args.seconds
    INTERVAL_S = 1.0    
    MEDIA_URL = os.getenv('PC_MEDIA_URL') or 'rtsp://127.0.0.1:8554/' + ('camera_local' if args.stage == 'PC03' else 'camera')
    METRICS_URL = os.getenv('PC_METRICS_URL') or 'http://127.0.0.1:9998/metrics'
    PATH_NAME = urlsplit(MEDIA_URL).path.strip('/')
    FFMPEG = r'C:\Users\web\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin\ffmpeg.exe'
    # ===========================================
    if DURATION_S <= 0 or INTERVAL_S <= 0:
        raise ValueError('Duration and interval must be > 0')
    if ENCODER not in ('h264_qsv', 'h264_nvenc', 'libx264'):
        raise ValueError('Unsupported encoder')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', RUN_ID):
        raise ValueError('RUN_ID may contain only letters, digits, dots, underscores or hyphens')
    encoder = 'wrapped_avframe' if capture_only else ENCODER
    target_fps = QSV_FPS if encoder == 'h264_qsv' else FPS
    if not 0 < target_fps <= FPS:
        raise ValueError('Target frame rate must be > 0 and <= the capture frame rate')
    try:
        nic_name = find_nic(PC_IP)
        print('PC Ethernet NIC:', nic_name, flush=True)
    except RuntimeError as err:
        nic_name = None
        print(err, flush=True)
    output = Path(OUTPUT_FOLDER)
    output.mkdir(parents=True)
    cmd = [FFMPEG, '-hide_banner', '-nostdin', '-loglevel', 'info', '-nostats',
           '-stats_period', '0.25', '-progress', 'pipe:1']
    video_filters = ['showinfo=checksum=0']
    capture_options = ['-f', 'dshow', '-rtbufsize', '128M', '-pixel_format', 'nv12',
                       '-video_size', CAPTURE_SIZE, '-framerate', str(FPS), '-use_video_device_timestamps', 'false']
    if target_fps < FPS:
        # Keep one frame per output timestamp slot and leave capture gaps unfilled.
        slot = '*{}+0.5'.format(target_fps)
        video_filters += ["select='isnan(prev_selected_t)+gt(floor(t{}),floor(prev_selected_t{}))'".format(slot, slot),
                          'showinfo@after_select=checksum=0', 'settb=1/{}'.format(target_fps)]
    if not capture_only and SIZE != CAPTURE_SIZE:
        video_filters += [
            f'scale={SIZE.replace("x", ":")}',
            'setsar=1'
        ]

    if encoder == 'h264_qsv':
        cmd += ['-init_hw_device', 'd3d11va=dx11', '-init_hw_device', 'qsv=qs@dx11',
                '-filter_hw_device', 'qs']
        # UHD 620 rejects the fixed NV12 texture array created by direct QSV upload.
        # Reuse D3D11 surfaces from the upload pool and map them into QSV video memory.
        video_filters += ['hwupload=derive_device=d3d11va', 'hwmap=derive_device=qsv', 'format=qsv']
    cmd += capture_options + ['-i', 'video='+CAMERA, '-an', '-vf', ','.join(video_filters),
                             '-c:v', encoder, '-fps_mode', 'passthrough', '-enc_time_base', 'filter']
    if encoder == 'h264_qsv':
        cmd += ['-preset', '7', '-bf', '0', '-async_depth', '1', '-look_ahead', '0',
                '-pix_fmt', 'qsv']
    elif encoder == 'h264_nvenc':
        cmd += ['-preset', 'p4', '-tune', 'll', '-rc', 'cbr', '-pix_fmt', 'yuv420p']
    elif encoder == 'libx264':
        cmd += ['-preset', 'ultrafast', '-tune', 'zerolatency', '-pix_fmt', 'yuv420p']
    if not capture_only:
        cmd += ['-b:v', BITRATE, '-maxrate', BITRATE, '-bufsize', BUFFER_SIZE, '-g', str(target_fps)]
    cmd += ['-f', 'rtsp', '-rtsp_transport', 'tcp', MEDIA_URL] if publishing else ['-f', 'null', '-']
    try:
        clock = subprocess.run(['w32tm', '/query', '/status'], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors='replace', timeout=3)
        clock_status = {'exit_code': clock.returncode, 'status': clock.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as err:
        clock_status = {'error': str(err)}
    meta = dict(node='pc', run_id=RUN_ID, stage=args.stage, schema_version=2,
                pc_ip=PC_IP, nic=nic_name, camera=CAMERA, pc_clock_status=clock_status,
                capture_size=CAPTURE_SIZE, video_size=CAPTURE_SIZE if capture_only else SIZE,
                capture_fps=FPS, target_fps=target_fps, target_bitrate=None if capture_only else BITRATE, encoder=encoder,
                command=cmd, interval_s=INTERVAL_S, duration_s=DURATION_S,
                scopes={'usb_fps': 'frames entering FFmpeg showinfo filter per wall-second; NOT USB bus FPS',
                        'encode_fps': 'FFmpeg output frame delta / monotonic time between received progress blocks',
                        'rtmp_forward_mbps': 'native MediaMTX RTMP outbound byte delta / time between valid scrapes',
                        'gpu': 'FFmpeg PID PDH engine labels as exposed by the driver; blank if absent. Memory is total committed.',
                        'frames_intentionally_dropped': 'cumulative difference between input and post-select counts at sample time',
                        'sample_valid': 'fresh progress and live FFmpeg; publish stages also require a metrics scrape and PC03 requires zero destinations',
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
              'ffmpeg_rss_mb', 'ffmpeg_alive', 'run_id', 'stage', 'sample_index', 'schema_version',
              'monotonic_ns', 'progress_timestamp_ns', 'progress_age_ms', 'ffmpeg_output_frames_total',
              'frames_after_select_total', 'frames_intentionally_dropped', 'ffmpeg_dup_frames', 'ffmpeg_drop_frames',
              'ffmpeg_out_time_us', 'ffmpeg_cpu_pct', 'gpu_video_encode_pct', 'gpu_video_decode_pct',
              'gpu_3d_pct', 'gpu_memory_used_mb',
              'forward_state', 'forward_counter_reset', 'local_path_inbound_bytes', 'metrics_scrape_ok',
              'sample_valid', 'ffmpeg_exit_code']
    print('Capture command: '+subprocess.list2cmdline(cmd), flush=True)
    mon = Capture(FPS)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, universal_newlines=True, bufsize=1,
                            errors='replace')
    readers = [threading.Thread(target=read_stderr, args=(proc, output/'ffmpeg.log', mon), daemon=True),
               threading.Thread(target=read_stdout, args=(proc, mon), daemon=True)]
    for reader in readers:
        reader.start()
    gpu = None
    stop_reason = 'logger_error'
    sample_index = 0
    try:
        startup_deadline = time.monotonic() + 30
        while not mon.first_output.wait(timeout=0.1):
            if proc.poll() is not None:
                stop_reason = 'ffmpeg_exited'
                raise RuntimeError(f'FFmpeg exited with {proc.returncode}; inspect ffmpeg.log')
            if time.monotonic() >= startup_deadline:
                stop_reason = 'startup_timeout'
                raise RuntimeError('No FFmpeg output within 30 seconds; inspect ffmpeg.log')
        ffmpeg = psutil.Process(proc.pid)
        ffmpeg.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        try:
            gpu = GpuCounters(proc.pid)
        except OSError as err:
            print('Windows GPU counters unavailable:', err, flush=True)
        forward_prev = get_forward(METRICS_URL, PATH_NAME) if publishing else None
        forward_consecutive = forward_prev is not None
        nic_prev = psutil.net_io_counters(pernic=True).get(nic_name) if nic_name else None
        f_prev, w_prev, a_prev, _, progress, progress_prev_ns, _ = mon.snapshot()
        out_prev = progress_int(progress, 'frame')
        begin = last = time.monotonic()
        wall_prev = time.time()
        print(f'{RUN_ID} {args.stage} | First FFmpeg output received, trial clock starts', flush=True)
        with (output/'pc_metrics.csv').open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, fieldnames=fields)
            writer.writeheader()
            while time.monotonic() - begin < DURATION_S:
                deadline = begin + (sample_index+1)*INTERVAL_S
                time.sleep(max(0, deadline-time.monotonic()))
                f, warnings, anomalies, selected, progress, progress_ns, err = mon.snapshot()
                current_ns = time.monotonic_ns()
                current = current_ns / 1e9
                window_s = max(0.001, current-last)
                cur_wall = time.time()
                output_frames = progress_int(progress, 'frame')
                output_fps = None
                if (progress_ns is not None and progress_prev_ns is not None and progress_ns > progress_prev_ns
                        and output_frames is not None and out_prev is not None and output_frames >= out_prev):
                    output_fps = round((output_frames-out_prev)*1e9/(progress_ns-progress_prev_ns), 3)
                nic_now = psutil.net_io_counters(pernic=True).get(nic_name) if nic_name else None
                vm = psutil.virtual_memory()
                ffmpeg_rss = ffmpeg_cpu = None
                try:
                    ffmpeg_rss = round(ffmpeg.memory_info().rss/1024**2, 2)
                    ffmpeg_cpu = round(ffmpeg.cpu_percent(interval=None), 2)
                except (psutil.Error, OSError):
                    pass
                try:
                    speed = float(progress.get('speed', '').rstrip('x'))
                except ValueError:
                    speed = None
                gpu_row = gpu.sample() if gpu else {}
                scrape = get_forward(METRICS_URL, PATH_NAME) if publishing else None
                forward_row = forward_fields(scrape, forward_prev, forward_consecutive) if publishing else {}
                forward_consecutive = scrape is not None
                if scrape is not None:
                    forward_prev = scrape
                exit_code = proc.poll()
                selected = f if target_fps == FPS else selected
                row = dict(
                    run_id=RUN_ID, stage=args.stage, sample_index=sample_index, schema_version=2,
                    monotonic_ns=current_ns, progress_timestamp_ns=progress_ns,
                    progress_age_ms=round((current_ns-progress_ns)/1e6, 3) if progress_ns is not None else None,
                    usb_filter_input_frames_total=f,
                    usb_filter_input_fps=round((f-f_prev)/window_s, 3),
                    usb_pts_anomalies_delta=anomalies-a_prev,
                    usb_buffer_warnings_delta=warnings-w_prev,
                    frames_after_select_total=selected, frames_intentionally_dropped=f-selected,
                    ffmpeg_output_frames_total=output_frames,
                    ffmpeg_dup_frames=progress_int(progress, 'dup_frames'),
                    ffmpeg_drop_frames=progress_int(progress, 'drop_frames'),
                    ffmpeg_out_time_us=progress_int(progress, 'out_time_us'),
                    encoded_frames_total=None if capture_only else output_frames,
                    encode_output_fps=None if capture_only else output_fps,
                    encode_progress_speed_x=None if capture_only else speed,
                    host_cpu_pct=round(psutil.cpu_percent(interval=None), 2),
                    host_ram_used_pct=round(vm.percent, 2),
                    host_ram_available_gb=round(vm.available/(1024**3), 3),
                    ffmpeg_rss_mb=ffmpeg_rss, ffmpeg_cpu_pct=ffmpeg_cpu,
                    ffmpeg_alive=int(exit_code is None), ffmpeg_exit_code=exit_code,
                    sample_valid=int(output_fps is not None and exit_code is None and
                                     (not publishing or (scrape is not None and scrape[1] is not None)) and
                                     (args.stage != 'PC03' or not scrape[0])))
                row.update(time_fields(wall_prev, cur_wall, current-begin, window_s))
                row.update(gpu_row)
                row.update(forward_row)
                if nic_now is not None and nic_prev is not None:
                    row.update(nic_tx_mbps_host=round(max(0, nic_now.bytes_sent-nic_prev.bytes_sent)*8/window_s/1e6, 4),
                               nic_rx_mbps_host=round(max(0, nic_now.bytes_recv-nic_prev.bytes_recv)*8/window_s/1e6, 4))
                writer.writerow(row)
                fp.flush()
                if sample_index % 5 == 0:
                    forward_rate = row.get('rtmp_forward_mbps')
                    print('PC {:5.0f}s | USB {:.1f} fps | output {} fps | forward {} Mbps | RAM {:.1f}%'.format(
                          current-begin, row['usb_filter_input_fps'], 'n/a' if output_fps is None else output_fps,
                          'n/a' if forward_rate is None else forward_rate, row['host_ram_used_pct']), flush=True)
                nic_prev = nic_now
                f_prev, w_prev, a_prev = f, warnings, anomalies
                out_prev, progress_prev_ns = output_frames, progress_ns
                last = current; wall_prev = cur_wall; sample_index += 1
                if exit_code is not None:
                    stop_reason = 'ffmpeg_exited'
                    raise RuntimeError('FFmpeg stopped. Exit={}, last error: {}. See ffmpeg.log'.format(exit_code, err))
        stop_reason = 'duration_reached'
    except KeyboardInterrupt:
        stop_reason = 'keyboard_interrupt'
        print('Stopping trial', flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for reader in readers:
            reader.join(timeout=1)
        if gpu:
            gpu.close()
        meta.update(stop_reason=stop_reason, ffmpeg_exit_code=proc.returncode, samples_written=sample_index)
        (output/'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Saved:', (output/'pc_metrics.csv').resolve(), flush=True)


if __name__ == '__main__':
    main()
