#!/usr/bin/env python3
# Record both raw (RTMP) and blurred (RTSP) for 30 wall-clock seconds into your run folder:
# python3 record_diag.py 30 10.79.23.50 both --out-dir output/run_yolo_640
"""Diagnostic bitstream recorder (pure -c copy) with wall-clock timing & ffprobe check."""

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path


def probe_capture(mp4_path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,nb_frames,duration:format=duration",
        "-of", "json", str(mp4_path),
    ]
    info = json.loads(subprocess.check_output(cmd, text=True, timeout=15))
    stream = info["streams"][0]
    frames = int(stream.get("nb_frames") or 0)
    dur = stream.get("duration")
    media_s = float(dur if dur not in (None, "N/A") else info["format"]["duration"])

    # Count I-frames (keyframes) to verify GOP / recovery interval
    pkt_cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=flags", "-of", "csv=p=0", str(mp4_path),
    ]
    packets = subprocess.check_output(pkt_cmd, text=True, timeout=15).splitlines()
    keyframes = sum(1 for p in packets if "K" in p)
    return {
        "codec": stream.get("codec_name", "?"),
        "res": f"{stream.get('width', 0)}x{stream.get('height', 0)}",
        "frames": frames,
        "keyframes": keyframes,
        "media_s": media_s,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("duration", type=float, nargs="?", default=30.0, help="Wall-clock seconds")
    parser.add_argument("host", nargs="?", default="10.79.23.50", help="MediaMTX host/IP")
    parser.add_argument("target", type=str.lower, choices=["both", "raw", "blurred"], nargs="?", default="blurred")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    streams = {
        "blurred": (f"rtsp://{args.host}:8554/live/theta_blurred", ["-rtsp_transport", "tcp"]),
        "raw": (f"rtmp://{args.host}:1935/live/theta", ["-rw_timeout", "5000000"]),
    }

    stamp = time.strftime("%Y%m%d_%H%M%S")
    procs = []
    for name, (url, transport) in streams.items():
        if args.target not in {"both", name}:
            continue
        out_mp4 = args.out_dir / f"diag_{name}_{int(args.duration)}s_{stamp}.mp4"
        log_file = out_mp4.with_suffix(".log")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-nostdin", "-nostats",
            *transport, "-i", url,
            "-map", "0:v:0", "-c:v", "copy", str(out_mp4),
        ]
        print(f"[*] Recording {name}: {url} -> {out_mp4}", flush=True)
        lf = log_file.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=lf)
        procs.append((name, proc, out_mp4, log_file, lf))

    started = time.monotonic()
    try:
        while time.monotonic() - started < args.duration:
            if all(p.poll() is not None for _, p, _, _, _ in procs):
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[!] Interrupted early, finalizing MP4 headers...", flush=True)

    elapsed = time.monotonic() - started
    for _, proc, _, _, _ in procs:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)  # Clean MP4 moov atom flush
    for _, proc, _, _, lf in procs:
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        lf.close()

    print("-" * 65)
    for name, _, out_mp4, log_file, _ in procs:
        if not out_mp4.exists() or out_mp4.stat().st_size == 0:
            out_mp4.unlink(missing_ok=True)
            tail = " | ".join(log_file.read_text().strip().splitlines()[-3:])
            print(f"[-] {name.upper()} FAILED: {tail or 'No stream data'} (see {log_file})")
            continue
        try:
            stats = probe_capture(out_mp4)
            eff_fps = stats["frames"] / elapsed if elapsed > 0 else 0.0
            kf_interval = (stats["media_s"] / stats["keyframes"]) if stats["keyframes"] else 0.0
            print(
                f"[+] {name.upper()} OK ({stats['codec']} {stats['res']}): "
                f"{stats['frames']} frames ({eff_fps:.2f} FPS), "
                f"media={stats['media_s']:.2f}s vs wall={elapsed:.2f}s, "
                f"keyframes={stats['keyframes']} (~{kf_interval:.2f}s GOP) -> {out_mp4}"
            )
        except Exception as exc:
            print(f"[-] {name.upper()} invalid MP4 ({exc}). Check {log_file}")


if __name__ == "__main__":
    main()