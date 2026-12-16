"""Plot fixed shared-frame camera-speed comparisons."""
import argparse
import csv
import numpy as np
from Audits.ego_velocity import score
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('frames', type=Path, help='frame_results.csv from compare_beamformer_velocity')
p.add_argument('--output', required=True, type=Path)
a = p.parse_args()
with a.frames.open(newline='') as stream:
    rows = list(csv.DictReader(stream))
methods = ('capon', 'music', 'esprit')
fig, ax = plt.subplots(figsize=(9, 4.8), layout='constrained')
x = range(len(methods))
reference = np.array([float(r['camera_speed_m_s']) for r in rows])
common = np.isfinite(reference)
for method in methods:
    common &= np.array([r[method+'_shared_valid'] == 'True' for r in rows])
metrics = {m: score(np.array([float(r[m+'_shared_speed']) for r in rows]), reference, common) for m in methods}
mae = [metrics[m]['mae'] for m in methods]
rmse = [metrics[m]['rmse'] for m in methods]
ax.bar([i-.18 for i in x], mae, .36, label='MAE', color='#416d9a')
ax.bar([i+.18 for i in x], rmse, .36, label='RMSE', color='#9bb9d5')
for i, (a1, a2) in enumerate(zip(mae,rmse,strict=True)):
    ax.text(i-.18,a1+.025,f'{a1:.3f}',ha='center',fontsize=10)
    ax.text(i+.18,a2+.025,f'{a2:.3f}',ha='center',fontsize=10)
ax.set_xticks(list(x), [m.upper() for m in methods]); ax.set_ylim(0,1.4)
ax.set_ylabel('Speed error vs provisional camera (m/s)')
ax.set_title(f'Identical detections and common test frames (n={int(common.sum())})')
ax.legend(ncols=2,loc='upper right');ax.grid(axis='y',alpha=.2)
fig.savefig(a.output,dpi=180);plt.close(fig)
