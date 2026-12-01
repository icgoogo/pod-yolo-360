import argparse
import csv
import math
import shutil
import signal
import subprocess
import sys
import time

perf_counter_ns = getattr(time, "perf_counter_ns", lambda: int(time.perf_counter() * 1e9))
time_ns = getattr(time, "time_ns", lambda: int(time.time() * 1e9))


def main():
    parser = argparse.ArgumentParser(description="Capture raw Linux ss socket telemetry.")
    parser.add_argument("--out-csv", default=f"net_raw_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--ports", default="1935,8554")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    if not math.isfinite(args.hz) or args.hz <= 0 or not math.isfinite(1.0 / args.hz):
        parser.error("--hz must be a positive, finite polling rate")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be positive and finite")
    try:
        ports = [int(p.strip()) for p in args.ports.split(",")]
    except ValueError:
        parser.error("--ports must be a comma-separated list of TCP port numbers")
    if not all(1 <= p <= 65535 for p in ports):
        parser.error("--ports must be between 1 and 65535")
    if shutil.which("ss") is None:
        parser.exit(1, "Linux ss is required (iproute2). Run this logger on the MediaMTX host.\n")

    port_filter = " or ".join(f"sport = :{p} or dport = :{p}" for p in ports)
    cmd = ["ss", "-Htinp", f"( {port_filter} )"]

    period = 1.0 / args.hz
    poll_idx = 0
    total_rows = 0
    rows = []

    print(f"[*] Listening on ports {ports} at {args.hz} Hz -> {args.out_csv} (waiting for packets...)", flush=True)

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["schema_version", "timestamp_ns", "mono_ns", "poll_idx", "raw_ss_line"])
        f.flush()

        start = time.perf_counter()
        next_t = start
        last_flush = start
        was_waiting = True

        try:
            while True:
                tick = time.perf_counter()
                elapsed = tick - start
                if args.duration is not None and elapsed >= args.duration:
                    break

                mono_ns = perf_counter_ns()
                timestamp_ns = time_ns()
                try:
                    out = subprocess.check_output(cmd, universal_newlines=True, stderr=subprocess.PIPE, timeout=1.0)
                except (OSError, subprocess.SubprocessError) as exc:
                    detail = (exc.stderr or "").strip() if isinstance(exc, subprocess.CalledProcessError) else ""
                    rows.append([2, timestamp_ns, mono_ns, poll_idx, f"ERROR: {detail or exc}"])
                    out = None

                entry = []
                matched = 0
                for line in (out or "").splitlines():
                    if not line:
                        continue
                    if not line[0].isspace():
                        if entry:
                            rows.append([2, timestamp_ns, mono_ns, poll_idx, " | ".join(entry)])
                            matched += 1
                        entry = [line]
                    elif entry:
                        entry.append(line.strip())
                if entry:
                    rows.append([2, timestamp_ns, mono_ns, poll_idx, " | ".join(entry)])
                    matched += 1

                if matched > 0 and was_waiting:
                    print(f"\n[+] Traffic detected at {elapsed:.1f}s ({matched} active socket(s)). Logging...", flush=True)
                    was_waiting = False
                elif out is not None and matched == 0 and not was_waiting:
                    print(f"\n[!] All sockets closed at {elapsed:.1f}s. Waiting for packets...", flush=True)
                    was_waiting = True

                if (tick - last_flush) >= 1.0:
                    if rows:
                        writer.writerows(rows)
                        f.flush()
                        total_rows += len(rows)
                        rows.clear()
                    if was_waiting:
                        sys.stdout.write(f"\r[.] Waiting for packets on ports {ports}... ({elapsed:.0f}s elapsed)")
                    else:
                        sys.stdout.write(f"\r[+] Capturing: {total_rows} rows logged ({elapsed:.0f}s elapsed)   ")
                    sys.stdout.flush()
                    last_flush = tick

                poll_idx += 1
                next_t += period
                now = time.perf_counter()
                if period > 0 and next_t < now:
                    next_t += (int((now - next_t) / period) + 1) * period
                sleep_time = next_t - now
                if args.duration is not None:
                    sleep_time = min(sleep_time, start + args.duration - now)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        except KeyboardInterrupt:
            pass
        finally:
            if rows:
                writer.writerows(rows)
                f.flush()
                total_rows += len(rows)
            print(f"\n[+] Stopped. Total rows saved: {total_rows} -> {args.out_csv}", flush=True)


def stop_on_sigterm(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    main()
