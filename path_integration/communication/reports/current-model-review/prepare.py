"""Prepare explanatory Cauchy curves and verify review source constants."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
files = [
    ROOT / "configs/msc_radar_imu_candidate.json",
    ROOT / "results/20261117-msc-initialization-02/horizontal_review.json",
    ROOT / "results/20261117-msc-loop-supported-prefix-01/horizontal_review.json",
    ROOT / "results/20261117-msc-study-closure-01/findings.md",
    *[
        ROOT / "src/dsp_project" / f
        for f in ["velocity.py", "mscrad4r.py", "trajectory.py", "tilt_aiding.py", "evaluation.py"]
    ],
    ROOT / "scripts/evaluate_msc_radar_imu.py",
    HERE / "main.tex",
    Path(__file__).resolve(),
]
cfg = json.loads(files[0].read_text())
assert cfg["base"]["bootstrap_s"] == 5
assert cfg["base"]["cauchy_scale_m_s"] == 0.25
assert cfg["base"]["max_irls_iterations"] == 200
assert cfg["base"]["bias_initialization"].startswith("zero gyro/accel bias")
x = np.linspace(-1.5, 1.5, 601)
c = 0.25
fig, axes = plt.subplots(1, 2, figsize=(10, 2.7), layout="constrained")
axes[0].plot(x, x * x, color="#89979D", label="Least squares: r²")
axes[0].plot(x, c * c * np.log1p((x / c) ** 2), color="#087F8C", label="Cauchy: c² log(1 + (r/c)²)")
axes[0].set(xlabel="Doppler residual r [m/s]", ylabel="Loss [m²/s²]")
axes[0].legend(frameon=False, fontsize=8)
axes[1].plot(x, 1 / (1 + (x / c) ** 2), color="#087F8C")
axes[1].axvline(c, color="#DB6A37", ls="--", lw=0.8)
axes[1].axvline(-c, color="#DB6A37", ls="--", lw=0.8)
axes[1].set(xlabel="Doppler residual r [m/s]", ylabel="IRLS weight", ylim=(0, 1.05))
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.15)
fig.savefig(HERE / "cauchy_explanation.pdf")
plt.close(fig)
# Check rounded report values against retained numerical JSON rather than inventing summaries.
for p in files[1:3]:
    d = json.loads(p.read_text())["matched_selected_metrics"]
    print(p.parent.name)
    for m in ["control_5s_1s", "full_prefix_20s_1s"]:
        q = d[m]
        print(
            m,
            {k: round(q[k], 3) for k in ["horizontal_rmse_m", "height_rmse_m", "endpoint_error_m"]},
        )
        for key in ["horizontal_rmse_m", "height_rmse_m", "endpoint_error_m"]:
            assert f"{q[key]:.3f}" in (HERE / "main.tex").read_text(), key
(HERE / "evidence_manifest.json").write_text(
    json.dumps(
        {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        indent=2,
    )
    + "\n"
)
