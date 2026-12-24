"""Inventory the Nha Be IRIS RAW archive using only Python's standard library."""

import argparse
import csv
import re
import struct
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "2025 Pro-Raw T08"
OUT = ROOT / "outputs"


def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def inspect(path, root):
    row = dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
               name_time="", header_time="", zone="", task="", status="ok")
    try:
        stamp = re.fullmatch(r"NHB(\d{12})\.RAW\w+", path.name)
        if not stamp:
            raise ValueError("unexpected filename")
        named = datetime.strptime(stamp[1], "%y%m%d%H%M%S")
        row["name_time"] = named.isoformat()
        with path.open("rb") as stream:
            data = stream.read(12288)
        if len(data) != 12288 or struct.unpack_from("<hh", data) != (27, 8):
            raise ValueError("unexpected IRIS product header")
        if struct.unpack_from("<I", data, 4)[0] != row["bytes"] or row["bytes"] % 6144:
            raise ValueError("unexpected file length")
        # IRIS product_configuration.ingest_time, task_name and time_zone name.
        secs, bits, year, month, day = struct.unpack_from("<IHHHH", data, 44)
        start = datetime(year, month, day) + timedelta(seconds=secs, milliseconds=bits & 1023)
        row.update(header_time=start.isoformat(timespec="milliseconds"),
                   zone=data[624:632].strip(b"\x00 ").decode("ascii"),
                   task=data[86:98].strip(b"\x00 ").decode("ascii"))
        if start.replace(microsecond=0) != named or path.parent.name != named.strftime("%d"):
            raise ValueError("filename/header/folder time mismatch")
        if row["zone"] != "UTC" or row["task"] not in ("CD1", "CD2"):
            raise ValueError("unexpected zone/task")
    except (OSError, ValueError, struct.error) as exc:
        row["status"] = str(exc)
    return row


def inventory(root, out):
    files = sorted(p for p in root.glob("*/*") if p.is_file())
    if not files:
        raise SystemExit(f"No radar files under {root}")
    rows = [inspect(p, root) for p in files]
    counts = Counter((r["header_time"], r["task"]) for r in rows if r["header_time"])
    for r in rows:
        if r["header_time"] and counts[r["header_time"], r["task"]] > 1:
            r["status"] += "|duplicate time/task"
    save_csv(out / "inventory.csv", rows, rows[0].keys())
    # The ordinary schedule observed in this archive has two tasks per ten minutes.
    slots = Counter((r["task"], r["name_time"][:16]) for r in rows if r["status"] == "ok")
    missing = []
    for day in range(1, 32):
        for hour in range(24):
            for minute in range(0, 60, 10):
                for task, offset in (("CD1", 0), ("CD2", 3)):
                    time = datetime(2025, 8, day, hour, minute + offset)
                    if (task, time.isoformat(timespec="minutes")) not in slots:
                        missing.append(dict(expected_minute=time.isoformat(timespec="minutes"), task=task))
    save_csv(out / "missing_slots.csv", missing, ["expected_minute", "task"])
    print(f"{len(rows)} files, {sum(r['bytes'] for r in rows)/1024**3:.2f} GiB")
    print(Counter(r["task"] for r in rows), Counter(r["status"] for r in rows))
    print(f"{len(missing)} empty nominal slots. See {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    inventory(args.raw, args.out)
