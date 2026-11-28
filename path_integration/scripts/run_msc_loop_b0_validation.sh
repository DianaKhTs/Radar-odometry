#!/usr/bin/env bash
# Frozen stages. A fresh run directory keeps any failure and its evidence intact.
set -euo pipefail

root=${1:?Usage: scripts/run_msc_loop_b0_validation.sh NEW_RESULT_DIRECTORY [FULL_AUDIT_DIRECTORY]}
audit_cache=${2:-results/20261118-msc-loop-b0-full-audit-01}
seq=data/raw/mscrad4r/LOOP_B0
cal=$seq/5_CALIBRATION_LOOP
protocol=configs/msc_loop_b0_validation.json

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=.cache/matplotlib

uv run --locked python - "$seq" <<'PY'
import json
import sys
from pathlib import Path

from dsp_project.audit import sha256
from dsp_project.cli import environment_report

root = Path(sys.argv[1])
storage = environment_report(root)["storage"]
if storage["free_bytes"] < storage["minimum_free_bytes"]:
    raise SystemExit("Disk reserve")
receipt = json.loads((root / "download_manifest.json").read_text())
files = receipt["files"]
clouds = {f"3_RADAR/PCD/{i:06d}.pcd" for i in range(3687)}
if receipt["sequence"] != "LOOP_B0" or not receipt["complete"] or not clouds <= files.keys():
    raise SystemExit("Incomplete or mismatched Loop B0 acquisition")
for name, entry in files.items():
    if sha256(root / name) != entry["sha256"]:
        raise SystemExit(f"Acquired file changed: {name}")
PY

mkdir "$root"
run() {
  uv run --locked python "scripts/$1.py" "${@:2}"
}

run audit_msc "$seq" --calibration "$cal" --max-scans 100 --max-iterations 200 --output "$root/audit-smoke"
if [[ -n "$audit_cache" && -f "$audit_cache/report.json" ]]; then
  uv run --locked python - "$audit_cache/report.json" <<'PY_AUDIT'
import json
import sys
from pathlib import Path

audit = json.loads(Path(sys.argv[1]).read_text())
if len(audit["radar_sha256"]) != 3687 or audit["max_iterations"] != 200:
    raise SystemExit("Cached audit differs from frozen full scan protocol")
PY_AUDIT
  ln -s "$(realpath "$audit_cache")" "$root/audit"
else
  run audit_msc "$seq" --calibration "$cal" --max-iterations 200 --output "$root/audit"
fi
if run evaluate_msc_velocity_recovery "$seq" --calibration "$cal" --audit "$root/audit" --method cascade --output "$root/strict" > "$root/strict.log" 2>&1; then
  ln -s strict "$root/recovery"
else
  rg -q 'Unchanged startup requires original converged fits|First moving gravity window failed' "$root/strict.log" || { cat "$root/strict.log"; exit 1; }
  delay=$(uv run --locked python -c 'import json,sys; print(json.load(open(sys.argv[1]))["startup_diagnostic_max_delay_s"])' "$protocol")
  run evaluate_msc_velocity_recovery "$seq" --calibration "$cal" --audit "$root/audit" --method cascade \
    --delayed-start-max-seconds "$delay" --output "$root/recovery"
fi
run evaluate_msc_offline "$seq" --cascade "$root/recovery" --nominal-only --output "$root/offline"
run evaluate_msc_velocity_bridge "$seq" --cascade "$root/recovery" --offline "$root/offline" --output "$root/bridge"
run evaluate_msc_doppler_hypotheses "$seq" --cascade "$root/recovery" --bridge "$root/bridge" --offline "$root/offline" --output "$root/hypotheses"
run evaluate_msc_stop_validation "$seq" --cascade "$root/recovery" --bridge "$root/bridge" --hypotheses "$root/hypotheses" --offline "$root/offline" --output "$root/stops"
run evaluate_msc_smoothing_transfer "$seq" --stages "$root" --output "$root/comparison"
