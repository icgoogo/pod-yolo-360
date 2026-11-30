import argparse
import csv
import subprocess
import time

perf_counter_ns = getattr(time, "perf_counter_ns", lambda: int(time.perf_counter() * 1e9))
time_ns = getattr(time, "time_ns", lambda: int(time.time() * 1e9))


def main():
    parser = argparse.ArgumentParser(description="Capture raw Linux ss socket telemetry.")
    parser.add_argument("--out-csv", default="net_raw.csv")
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--ports", default="1935,8554")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
    port_filter = " or ".join(f"sport = :{p} or dport = :{p}" for p in ports)
    cmd = ["ss", "-Htinp", f"( {port_filter} )"]

    period = 1.0 / args.hz
    poll_idx = 0
    rows = []

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["schema_version", "timestamp_ns", "mono_ns", "poll_idx", "raw_ss_line"])
        f.flush()

        start = time.perf_counter()
        last_flush = start

        try:
            while True:
                tick = time.perf_counter()
                if args.duration is not None and (tick - start) >= args.duration:
                    break

                mono_ns = perf_counter_ns()
                timestamp_ns = time_ns()
                out = subprocess.check_output(cmd, universal_newlines=True, timeout=1.0)

                entry = []
                for line in out.splitlines():
                    if not line:
                        continue
                    if not line[0].isspace():
                        if entry:
                            rows.append([2, timestamp_ns, mono_ns, poll_idx, " | ".join(entry)])
                        entry = [line]
                    elif entry:
                        entry.append(line.strip())
                if entry:
                    rows.append([2, timestamp_ns, mono_ns, poll_idx, " | ".join(entry)])

                if (tick - last_flush) >= 1.0 and rows:
                    writer.writerows(rows)
                    f.flush()
                    rows.clear()
                    last_flush = tick

                poll_idx += 1
                sleep_time = period - (time.perf_counter() - tick)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        except KeyboardInterrupt:
            pass
        finally:
            if rows:
                writer.writerows(rows)
                f.flush()


if __name__ == "__main__":
    main()