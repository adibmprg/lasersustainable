"""Synthetic validation of the pipeline.

Images are rendered from the design SVG at a known scale S, rotation and inward edge offset d
(simulating a uniform kerf), then blurred and corrupted with noise. The pipeline must recover
S and d, and the IoU it reports must match the IoU computed directly from the known geometry.

Run:  python -m pytest tests -q      (or)      python tests/test_synthetic.py
"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import laser_iou as L

SVG = os.path.join(os.path.dirname(__file__), '..', 'reference', 'POLA_CUTTING_LOGOUNHAS.svg')
REF = L.Reference(SVG)

def render(S, deg, d, shape=(2000, 1800), noise=4.0, seed=0):
    """Dark part (design offset inward by d mm) on light paper, rotated by deg, with blur and noise."""
    centre = np.array([shape[1] / 2, shape[0] / 2])
    sdf = REF.warp(shape, centre, S, np.radians(deg), 0.0, 0.0)
    occ = np.clip(0.5 - (sdf + d) * S, 0, 1)                    # anti-aliased part occupancy
    img = 200 - 180 * occ
    img = cv2.GaussianBlur(img.astype(np.float32), (5, 5), 1.0)
    img += np.random.default_rng(seed).normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    true_iou = (sdf < -d).sum() / (sdf < 0).sum()              # part is a subset of the design
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), true_iou

def run_case(S, deg, d):
    img, true_iou = render(S, deg, d)
    img, ang = L.align_photo(REF, img)
    part, _ = L.segment_part(img, area_mm2=REF.area_mm2)
    cal = L.register(REF, part, np.sqrt(part.sum() / REF.area_mm2), fit_scale=True, fit_offset=True)
    reg = L.register(REF, part, S, fit_scale=False, fit_offset=False)
    m, _, _ = L.metrics(REF, part, reg)
    return dict(S=S, deg=deg, d=d, ang=ang, s_fit=cal['s'], d_fit=cal['d'], iou=m['IoU'], true_iou=true_iou, dev=m['dev_mean_mm'])

CASES = [(38.0, 0.0, 0.00), (38.0, 3.5, 0.06), (38.0, -4.5, 0.12), (38.0, 2.0, 0.18), (33.0, -2.0, 0.10)]

def test_synthetic_recovery():
    for c in CASES:
        r = run_case(*c)
        assert abs(r['s_fit'] / r['S'] - 1) < 0.005, r          # scale within 0.5 %
        assert abs(r['d_fit'] - r['d']) < 0.02, r                # edge offset within 0.02 mm
        assert abs(r['iou'] - r['true_iou']) < 0.002, r          # IoU within 0.002
        assert abs(-r['dev'] - r['d']) < 0.02, r                 # mean edge deviation within 0.02 mm

if __name__ == '__main__':
    print(f"{'S':>5} {'rot':>5} {'d':>5} | {'S_fit':>7} {'d_fit':>6} | {'IoU':>7} {'IoU_true':>8} {'dev':>7}")
    for c in CASES:
        r = run_case(*c)
        print(f"{r['S']:5.1f} {r['deg']:5.1f} {r['d']:5.2f} | {r['s_fit']:7.3f} {r['d_fit']:6.3f} | {r['iou']:.4f} {r['true_iou']:.4f}   {r['dev']:+.3f}")
