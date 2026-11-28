"""Verify a supplied SNAIL ZIP and selectively extract immutable estimator inputs."""

import argparse
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from dsp_project.audit import sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/snail"))
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        members = archive.infolist()
        names = [i.filename for i in members]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive paths")
        for entry in members:
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                raise ValueError("Unsafe archive path")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlink unsupported")
        text = archive.read("tf_static.launch").decode()
        identity = re.search(r"sensors of (\d{8}/data\d+)", text)
        if identity is None:
            raise ValueError("Calibration lacks unambiguous sequence identity")
        sequence = identity.group(1)
        date, run = sequence.split("/")
        radar = [
            i.filename
            for i in members
            if i.filename.startswith("ars548/points/") and i.filename.endswith(".pcd")
        ]
        times = sorted(float(PurePosixPath(name).stem) for name in radar)
        if not times or any(
            datetime.fromtimestamp(t, UTC).strftime("%Y%m%d") != date for t in [times[0], times[-1]]
        ):
            raise ValueError("Radar timestamps disagree with calibration identity")
        selected = [
            i
            for i in members
            if not i.is_dir()
            and (
                i.filename.startswith("ars548/points/")
                or i.filename
                in {
                    "mti3dk/imu.txt",
                    "x36d/imu.txt",
                    "zed2i/imu.txt",
                    "tf_static.launch",
                    "frame_ids.txt",
                }
            )
        ]
        destination = args.data_root / sequence
        original = args.data_root / "archives" / f"{date}-{run}.zip"
        manifest_path = original.with_suffix(".manifest.json")
        if destination.exists() or original.exists() or manifest_path.exists():
            raise FileExistsError("Sequence/archive/manifest destination already exists")
        extracted_bytes = sum(i.file_size for i in selected)
        storage = shutil.disk_usage(args.archive.parent)
        reserve = max(storage.total // 10, 10 * 1024**3)
        if storage.free - extracted_bytes - 256 * 1024**2 < reserve:
            raise ValueError("Insufficient space with retained archive and result reserve")
        digest = sha256(args.archive)
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError("Archive CRC failed: " + bad_member)
        destination.mkdir(parents=True, exist_ok=False)
        file_hashes = {}
        for entry in selected:
            target = destination / entry.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024**2)
            file_hashes[entry.filename] = sha256(target)
        manifest = {
            "sequence": sequence,
            "archive": str(original),
            "sha256": digest,
            "archive_bytes": args.archive.stat().st_size,
            "full_expanded_bytes": sum(i.file_size for i in members),
            "extracted_bytes": extracted_bytes,
            "extracted_files": len(selected),
            "all_archive_crcs_verified": True,
            "crc_verified_during_extraction": True,
            "selection": (
                "ARS548 points/times, raw IMU text, calibration/frame IDs only; "
                "other data retained compressed"
            ),
            "extracted_sha256": file_hashes,
            "radar_time_range_unix_s": [times[0], times[-1]],
            "import_script_sha256": sha256(Path(__file__)),
        }
    original.parent.mkdir(parents=True, exist_ok=True)
    args.archive.rename(original)
    with manifest_path.open("x") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "extracted_sha256"}, indent=2))


if __name__ == "__main__":
    main()
