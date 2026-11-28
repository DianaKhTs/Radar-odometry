"""Download the MSC raw radar/navigation exports with bounded transfer and resumable receipts."""

import argparse
import hashlib
import json
import re
import shutil
import struct
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = {}
        self.current = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and "/file/d/" in a.get("href", ""):
            self.current = a["href"].split("/file/d/")[1].split("/")[0]

    def handle_data(self, value):
        if self.current and re.fullmatch(r"\d{6}\.pcd", value.strip()):
            self.files[value.strip()] = self.current
            self.current = None


def validate(path, expected, suffix=None):
    data = path.read_bytes()
    if expected is not None and len(data) != expected:
        raise ValueError(f"Size mismatch: {path}")
    if (suffix or path.suffix) == ".pcd":
        marker = b"DATA binary_compressed\n"
        end = data.find(marker)
        if end < 0:
            raise ValueError(f"Expected compressed PCD: {path}")
        offset = end + len(marker)
        compressed, uncompressed = struct.unpack_from("<II", data, offset)
        if compressed != len(data) - offset - 8 or uncompressed <= 0:
            raise ValueError(f"Truncated PCD payload: {path}")
    elif b"<html" in data[:512].lower() or not data:
        raise ValueError(f"Download returned HTML/empty content: {path}")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", type=Path, required=True)
    ap.add_argument("--listing", type=Path)
    ap.add_argument("--sequence", choices=["urban", "loop"], default="urban")
    ap.add_argument("--recording", help="Exact manifest label for a non-A0 recording")
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--timestamps", type=Path)
    ap.add_argument("--cap-gib", type=float, default=1.0)
    ap.add_argument("--output", type=Path, default=Path("data/raw/mscrad4r/URBAN_A0"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not 1 <= args.workers <= 16 or not 0 < args.cap_gib <= 3:
        raise ValueError("Use one to sixteen I/O workers and a positive cap no greater than 3 GiB")
    sequence = args.recording or args.sequence.upper() + "_A0"
    info = json.loads(args.inventory.read_text())
    parser = Links()
    entries = []
    if not args.metadata_only:
        if args.listing is None:
            raise ValueError("Full acquisition requires a complete listing")
        parser.feed(args.listing.read_text())
        stamps = args.timestamps or args.inventory.parent / "probe/timestamp-radar.txt"
        expected = {f"{line.split()[0]}.pcd" for line in stamps.read_text().splitlines()}
        if set(parser.files) != expected:
            raise ValueError("Complete Drive listing must match all radar timestamps")
        known = {f["name"]: f["size_bytes"] for f in info["folders"][args.sequence + "-pcd"]}
        entries = [
            {"path": "3_RADAR/PCD/" + name, "id": fid, "expected_bytes": known.get(name)}
            for name, fid in sorted(parser.files.items())
        ]
    for folder, prefix in [
        (args.sequence + "-radar", "3_RADAR"),
        (args.sequence + "-navigation", "4_NAVIGATION"),
        (args.sequence + "-parameters", "5_CALIBRATION_" + args.sequence.upper()),
    ]:
        entries += [
            {"path": prefix + "/" + f["name"], "id": f["id"], "expected_bytes": f["size_bytes"]}
            for f in info["folders"][folder]
            if f["mime_type"] != "application/vnd.google-apps.folder"
        ]
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / (
        "metadata_manifest.json" if args.metadata_only else "download_manifest.json"
    )
    report = (
        json.loads(receipt.read_text())
        if receipt.exists()
        else {
            "sequence": sequence,
            "source": "https://mscrad4r.github.io/" + args.sequence + "/overall/",
            "listing_sha256": hashlib.sha256(args.listing.read_bytes()).hexdigest()
            if args.listing
            else None,
            "cap_bytes": int(args.cap_gib * 1024**3),
            "files": {},
            "complete": False,
        }
    )
    if report["sequence"] != sequence:
        raise ValueError("Existing manifest belongs to a different recording")
    (args.output / "source_inventory.json").write_text(json.dumps(entries, indent=2) + "\n")
    cap = report["cap_bytes"]
    lock = threading.Lock()
    transferred = sum(v["bytes"] for v in report["files"].values())
    started = time.monotonic()

    def read_url(url):
        nonlocal transferred
        with urllib.request.urlopen(url, timeout=30) as response:
            chunks = []
            size = 0
            while chunk := response.read(65536):
                size += len(chunk)
                if size > 20_000_000:
                    raise ValueError("Per-file 20 MB limit reached")
                with lock:
                    transferred += len(chunk)
                    if transferred > cap:
                        raise ValueError("Authorized transfer cap reached")
                chunks.append(chunk)
            return b"".join(chunks)

    def download(entry):
        if time.monotonic() - started > 25 * 60:
            raise ValueError("25 minute job limit reached; resume from manifest")
        path = args.output / entry["path"]
        if path.exists():
            result = validate(path, entry["expected_bytes"])
            if (
                entry["path"] in report["files"]
                and result["sha256"] != report["files"][entry["path"]]["sha256"]
            ):
                raise ValueError(f"Existing raw file hash changed: {path}")
            return entry, result
        free = shutil.disk_usage(args.output)
        if free.free < max(10 * 1024**3, free.total * 0.1):
            raise ValueError("Filesystem reserve reached")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        url = "https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(
            {"id": entry["id"], "export": "download", "confirm": "t"}
        )
        last = None
        for attempt in range(3):
            try:
                data = read_url(url)
                part.write_bytes(data)
                result = validate(part, entry["expected_bytes"], path.suffix)
                part.rename(path)
                return entry, result
            except (OSError, ValueError) as e:
                last = e
                if isinstance(e, ValueError) and ("cap" in str(e) or "limit" in str(e)):
                    raise
                time.sleep(1 + attempt)
        raise RuntimeError(f"Failed {entry['path']}: {last}")

    def checkpoint():
        report["complete"] = len(report["files"]) == len(entries)
        report["file_count"] = len(entries)
        report["stored_bytes"] = sum(v["bytes"] for v in report["files"].values())
        report["transfer_bytes_this_run_including_preexisting"] = transferred
        tmp = receipt.with_suffix(".json.part")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(receipt)

    print(
        f"Inventory verified: {len(parser.files)} radar scans; {len(entries)} total files",
        flush=True,
    )
    checkpoint()
    last_checkpoint_count = len(report["files"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(download, e) for e in entries]
        try:
            for job in as_completed(jobs):
                entry, result = job.result()
                report["files"][entry["path"]] = {**entry, **result}
                if len(report["files"]) >= last_checkpoint_count + 25:
                    checkpoint()
                    last_checkpoint_count = len(report["files"])
                    print(
                        f"{len(report['files'])}/{len(entries)} files; "
                        f"{report['stored_bytes'] / 1e6:.1f} MB",
                        flush=True,
                    )
        except BaseException:
            for job in jobs:
                job.cancel()
            checkpoint()
            raise
    checkpoint()
    print(
        f"Complete: {report['stored_bytes']} bytes; {time.monotonic() - started:.1f} s", flush=True
    )


if __name__ == "__main__":
    main()
