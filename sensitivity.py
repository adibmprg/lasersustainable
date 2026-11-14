#!/usr/bin/env python3
"""sensitivity.py - repeat the rigid registration with the common image scale changed by +/-0.5 %
and check whether the parameter trends change.  Usage: python sensitivity.py  (after laser_iou.py)."""
import json, csv, numpy as np, laser_iou as L
from scipy import stats
ref = L.Reference('reference/POLA_CUTTING_LOGOUNHAS.svg'); S = json.load(open('results/calibration.json'))['scale_px_per_mm']
rows = list(csv.DictReader(open('results/iou_results.csv'))); out = {}
for f in (0.995, 1.005):
    ious = []
    for r in rows:
        part = np.load(f"results/masks/P{r['power_pct']}_v{r['speed_mm_s']}_reg.npz")['part']
        ious.append(L.metrics(ref, part, L.register(ref, part, S * f, False, False))[0]['IoU'])
    y = np.array(ious); P = np.array([float(r['power_pct']) for r in rows]); v = np.array([float(r['speed_mm_s']) for r in rows])
    X = np.column_stack([np.ones(len(y)), P, v]); b = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ b
    out[f'{f:.3f}'] = dict(scale=S * f, iou_min=float(y.min()), iou_max=float(y.max()), iou_mean=float(y.mean()),
                           rho_power=float(stats.spearmanr(P, y)[0]), rho_speed=float(stats.spearmanr(v, y)[0]),
                           b_power=float(b[1]), b_speed=float(b[2]), R2=float(1 - res @ res / ((y - y.mean()) ** 2).sum()),
                           best=[int(P[y.argmax()]), int(v[y.argmax()])], worst=[int(P[y.argmin()]), int(v[y.argmin()])], iou=y.tolist())
    print(f, {k: v_ for k, v_ in out[f'{f:.3f}'].items() if k != 'iou'})
json.dump(out, open('results/sensitivity_scale.json', 'w'), indent=1)
