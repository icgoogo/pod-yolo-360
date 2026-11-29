import argparse
import csv
import math
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Capture raw Linux ss socket telemetry.")
    parser.add_argument("--out-csv", default="net_raw.csv")
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--ports", default="1935,8554")
    parser.add_argument("--duration", type=float, help="Capture duration in seconds")
    args = parser.parse_args()

    if not math.isfinite(args.hz) or args.hz <= 0 or not math.isfinite(1 / args.hz):
        parser.error("--hz must be a finite, positive polling rate")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration < 0):
        parser.error("--duration must be a finite, nonnegative number of seconds")
    try:
        ports = tuple(dict.fromkeys(int(port) for port in args.ports.split(",")))
        if any(not 1 <= port <= 65535 for port in ports):
            raise ValueError
    except ValueError:
        parser.error("--ports must be a comma-separated list of ports from 1 to 65535")

    # Let ss match source and destination ports without inspecting its output fields.
    port_filter = " or ".join(f"sport = :{port} or dport = :{port}" for port in ports)
    cmd = ["ss", "-Htinp", f"( {port_filter} )"]
    period = 1 / args.hz
    poll_idx = 0
    rows = []

    with open(args.out_csv, "w", encoding="utf-8", errors="surrogateescape", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(("schema_version", "timestamp_ns", "mono_ns", "poll_idx", "raw_ss_line"))
        log.flush()
        start = time.perf_counter()
        end = start + args.duration if args.duration is not None else math.inf
        next_poll, next_flush = start, start + 1

        try:
            while (now := time.perf_counter()) < end:
                if now >= next_flush:
                    writer.writerows(rows)
                    log.flush()
                    rows.clear()
                    next_flush = now + 1
                if now < next_poll:
                    time.sleep(max(0, min(next_poll, next_flush, end) - time.perf_counter()))
                    continue

                mono_ns, timestamp_ns = time.perf_counter_ns(), time.time_ns()
                try:
                    output = subprocess.run(
                        cmd, capture_output=True, check=True, timeout=min(1.0, end - now)
                    ).stdout.decode("utf-8", errors="surrogateescape")
                except FileNotFoundError:
                    print("[-] 'ss' was not found. This logger requires Linux iproute2.", file=sys.stderr)
                    return 1
                except subprocess.CalledProcessError as exc:
                    print(f"[!] ss exited {exc.returncode}: {exc.stderr.decode(errors='replace').rstrip()}",
                          file=sys.stderr)
                except subprocess.TimeoutExpired:
                    print("[!] ss polling timed out.", file=sys.stderr)
                else:
                    entry = []
                    for line in output.split("\n"):
                        if not line:
                            continue
                        if not line[0].isspace():
                            if entry:
                                rows.append((2, timestamp_ns, mono_ns, poll_idx, "|".join(entry)))
                            entry = [line]
                        elif entry:
                            entry.append(line)
                    if entry:
                        rows.append((2, timestamp_ns, mono_ns, poll_idx, "|".join(entry)))

                poll_idx += 1
                next_poll = max(next_poll + period, time.perf_counter())
        except KeyboardInterrupt:
            print("[+] Telemetry logging stopped cleanly.")
        finally:
            writer.writerows(rows)
            log.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
