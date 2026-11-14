#!/usr/bin/env python3
"""laser_iou.py - Geometric conformity of laser-cut parts from photographs.

Pipeline (one photograph per specimen):
  0. Alignment   : each photograph is straightened first: the part's rotation relative to the design is
                   estimated by a coarse registration and the photograph is rotated about the part centroid.
  1. Reference   : the cutting path is read from the design SVG (mm units) and converted into a
                   signed distance field (SDF, mm; negative inside the design contour).
  2. Segmentation: grayscale -> Gaussian blur -> Otsu threshold -> reflection removal -> largest outer
                   contour, filled (engraved labels or reflections fully inside the part are ignored).
                   Reflection removal: specular highlights on the cut edge are bright, so Otsu calls them
                   background; where they open to the paper only through gaps narrower than 2r
                   (r = 0.10 mm, a morphological opening of the bright mask) they are reassigned to the part.
  3. Calibration : for every photograph a similarity transform (translation, rotation, scale) and a
                   uniform edge offset d are fitted jointly by maximising the overlap with the
                   offset reference.  The common image scale S (px/mm) is the median of the fitted
                   scales (fixed camera).  No physical measurement of the parts is needed.
  4. Registration: rigid (translation + rotation) alignment at the common scale S that maximises IoU
                   with the nominal reference.
  5. Metrics     : IoU, Dice, area ratio, missing / excess area (mm^2), signed boundary deviation
                   (mean, mean absolute, 95th percentile; mm).  Two sensitivity variants are also
                   stored: IoU at each photo's own fitted scale and a scale-free "shape IoU".

Usage:  python laser_iou.py --photos photos --conditions conditions.csv \
               --svg reference/POLA_CUTTING_LOGOUNHAS.svg --out results
Requires: numpy, scipy, opencv-python.
"""
import argparse, csv, json, os, re
import numpy as np
import cv2
from scipy.optimize import minimize

REF_RES = 80.0      # px per mm of the reference SDF grid
REF_MARGIN = 4.0    # mm of margin around the design contour

# ----------------------------------------------------------------------------- reference
def svg_path_to_polygon(svg_file, n_bezier=40):
    """Return the closed design contour as an (N, 2) array in mm (SVG user units)."""
    txt = open(svg_file, encoding='utf-8').read()
    d = re.search(r'\sd="([^"]+)"', txt).group(1)
    m = re.search(r'transform="matrix\(([^)]+)\)"', txt)
    a, b, c, dd, e, f = [float(x) for x in re.split(r'[ ,]+', m.group(1).strip())] if m else (1, 0, 0, 1, 0, 0)
    vb = [float(x) for x in re.search(r'viewBox="([^"]+)"', txt).group(1).split()]
    tok = re.findall(r'[MLCZmlcz]|-?\d*\.?\d+(?:[eE][-+]?\d+)?', d)
    pts, i, cur, cmd = [], 0, np.zeros(2), None
    t = np.linspace(0, 1, n_bezier + 1)[1:, None]
    def num(k):
        nonlocal i
        v = np.array([float(x) for x in tok[i:i + 2 * k]]).reshape(k, 2); i += 2 * k; return v
    while i < len(tok):
        if re.match(r'[A-Za-z]', tok[i]): cmd = tok[i]; i += 1
        if cmd in 'Zz': continue
        rel = cur if cmd.islower() else 0
        if cmd in 'MmLl':
            cur = num(1)[0] + rel; pts.append(cur[None])
            if cmd in 'Mm': cmd = 'l' if cmd == 'm' else 'L'
        elif cmd in 'Cc':
            p1, p2, p3 = num(3) + rel; p0 = cur
            pts.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3); cur = p3
    P = np.vstack(pts)
    P = np.column_stack([a * P[:, 0] + c * P[:, 1] + e, b * P[:, 0] + dd * P[:, 1] + f])
    return P - np.array(vb[:2]), (vb[2], vb[3])          # origin at the viewBox corner

class Reference:
    def __init__(self, svg_file):
        self.poly, (self.width_mm, self.height_mm) = svg_path_to_polygon(svg_file)
        W = int(np.ceil((self.width_mm + 2 * REF_MARGIN) * REF_RES)); H = int(np.ceil((self.height_mm + 2 * REF_MARGIN) * REF_RES))
        q = np.round((self.poly + REF_MARGIN) * REF_RES * 16).astype(np.int32)
        mask = np.zeros((H, W), np.uint8); cv2.fillPoly(mask, [q], 1, lineType=cv2.LINE_8, shift=4)
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5); outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        self.sdf = ((outside - 0.5 * (outside > 0)) - (inside - 0.5 * (inside > 0))).astype(np.float32) / REF_RES   # mm, <0 inside
        x, y = self.poly[:, 0], self.poly[:, 1]
        self.area_mm2 = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        self.perimeter_mm = float(np.linalg.norm(np.diff(np.vstack([self.poly, self.poly[:1]]), axis=0), axis=1).sum())
        M = cv2.moments(mask, True); self.centroid_px = np.array([M['m10'] / M['m00'], M['m01'] / M['m00']])
        ys, xs = np.nonzero(mask)                         # principal-axis orientation for the initial guess
        self.height_design_mm = (ys.max() - ys.min() + 1) / REF_RES; self.width_design_mm = (xs.max() - xs.min() + 1) / REF_RES

    def warp(self, shape, centre, s, theta, tx, ty):
        """SDF (mm) resampled into an image frame.  Image pixel p maps to reference grid pixel
        (REF_RES / s) * R(-theta) * (p - centre - t) + reference centroid."""
        k = REF_RES / s; c, sn = np.cos(theta), np.sin(theta)
        A = k * np.array([[c, sn], [-sn, c]])
        off = self.centroid_px - A @ (np.asarray(centre) + np.array([tx, ty]))
        Mx = np.hstack([A, off[:, None]]).astype(np.float64)
        return cv2.warpAffine(self.sdf, Mx, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=float(self.sdf.max()))

# ----------------------------------------------------------------------------- segmentation
REFLECTION_R_MM = 0.10      # bottleneck radius for reflection removal (mm); 0 disables it

def remove_reflections(dark, r):
    """Reassign specular reflections on the cut edge to the part.
    Reflections are bright (so Otsu calls them background) but they sit inside the dark rim of the part and
    reach the true background only through gaps narrower than 2r. After a morphological opening of the bright
    (non-part) mask with a disc of radius r, the true background stays one region connected to the image border,
    while each reflection becomes an isolated pocket. Pockets, and the neck pixels closer to a pocket than to the
    background, are returned as part. Colour cannot be used: reflections and the edge shadow have the same Lab values."""
    if r < 1: return dark.copy(), np.zeros_like(dark)
    nb = (1 - dark).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    nb_open = cv2.morphologyEx(nb, cv2.MORPH_OPEN, k)
    n, lab = cv2.connectedComponents(nb_open, connectivity=8)
    if n <= 1: return dark.copy(), np.zeros_like(dark)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    main = np.isin(lab, list(border)).astype(np.uint8)
    pockets = ((lab > 0) & (main == 0)).astype(np.uint8)
    if pockets.sum() == 0: return dark.copy(), np.zeros_like(dark)
    d_p = cv2.distanceTransform(1 - pockets, cv2.DIST_L2, 5)
    d_m = cv2.distanceTransform(1 - main, cv2.DIST_L2, 5)
    refl = (nb == 1) & ((pockets == 1) | ((d_p <= r) & (d_p < d_m)))
    out = dark.copy(); out[refl] = 1
    return out, refl.astype(np.uint8)

def _largest_filled(m):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    f = np.zeros_like(m); cv2.drawContours(f, [c], -1, 1, -1)
    return f, c

def segment_part(image_bgr, pad=80, area_mm2=None, refl_r_mm=None):
    """Binary mask (uint8 0/1) of the cut part, cropped with a margin, plus diagnostics.
    Steps: Gaussian 5x5 + Otsu (dark part on light paper) -> crop -> reflection removal -> largest outer contour, filled."""
    refl_r_mm = REFLECTION_R_MM if refl_r_mm is None else refl_r_mm
    gray = cv2.GaussianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    thr, m = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(m.shape[1], x + w + pad), min(m.shape[0], y + h + pad)
    dark = m[y0:y1, x0:x1].copy()
    filled0, _ = _largest_filled(dark)
    refl = np.zeros_like(dark); r_px = 0
    if refl_r_mm > 0 and area_mm2:
        s_est = np.sqrt(filled0.sum() / area_mm2)            # approximate px/mm from area, only used to size r
        r_px = int(round(refl_r_mm * s_est))
        dark2, refl = remove_reflections(dark, r_px)
        filled, _ = _largest_filled(dark2)
    else:
        filled = filled0
    added = ((filled == 1) & (filled0 == 0)).astype(np.uint8)  # pixels the reflection step actually added to the part
    return filled, dict(otsu_threshold=float(thr), crop=(int(x0), int(y0), int(x1), int(y1)), bbox_px=(int(w), int(h)),
                        refl_r_px=r_px, refl_px=int(added.sum()), refl_mask=added)

# ----------------------------------------------------------------------------- registration
def soft_ref(sdf_img, s, d=0.0):
    """Anti-aliased occupancy of the reference offset inward by d (mm)."""
    return np.clip(0.5 - (sdf_img + d) * s, 0.0, 1.0)

def soft_iou(part_f, ref_occ):
    inter = np.minimum(part_f, ref_occ).sum(); union = np.maximum(part_f, ref_occ).sum()
    return inter / union

def register(ref, part, s0, fit_scale, fit_offset, coarse=4, refine=True):
    """Maximise overlap between the part mask and the (optionally offset) reference.
    Coarse-to-fine: Powell search on a 1/coarse-resolution image, Nelder-Mead refinement at full resolution.
    Returns dict(s, theta, tx, ty, d, iou_soft, centre)."""
    M = cv2.moments(part, True); centre = np.array([M['m10'] / M['m00'], M['m01'] / M['m00']])
    full = part.astype(np.float32)
    h, w = part.shape[0] // coarse, part.shape[1] // coarse
    small = cv2.resize(full[:h * coarse, :w * coarse], (w, h), interpolation=cv2.INTER_AREA)
    def unpack(p):
        tx, ty, th = p[0], p[1], p[2] * 0.01; k = 3
        s = s0 * (1 + p[k] * 0.01) if fit_scale else s0; k += fit_scale
        d = p[k] * 0.05 if fit_offset else 0.0
        return s, th, tx, ty, d
    def cost(p, img=full, f=1.0):
        s, th, tx, ty, d = unpack(p)
        c = (centre + 0.5) / f - 0.5                      # pixel-centre convention under downsampling
        return 1.0 - soft_iou(img, soft_ref(ref.warp(img.shape, c, s / f, th, tx / f, ty / f), s / f, d))
    n = 3 + fit_scale + fit_offset; best = None
    for deg in np.arange(-12, 12.01, 1.0):                # coarse rotation search
        p = np.zeros(n); p[2] = np.radians(deg) / 0.01; c = cost(p, small, coarse)
        if best is None or c < best[0]: best = (c, p)
    r = minimize(cost, best[1], args=(small, coarse), method='Powell', options=dict(xtol=1e-3, ftol=1e-8, maxfev=3000))
    if refine: r = minimize(cost, r.x, method='Nelder-Mead', options=dict(xatol=2e-3, fatol=1e-8, maxfev=60 * n,
                 initial_simplex=r.x + np.vstack([np.zeros(n), 0.15 * np.eye(n)])))
    s, th, tx, ty, d = unpack(r.x)
    return dict(s=float(s), theta=float(th), tx=float(tx), ty=float(ty), d=float(d), iou_soft=float(1 - r.fun), centre=centre)

# ----------------------------------------------------------------------------- metrics
def metrics(ref, part, reg):
    s = reg['s']; sdf = ref.warp(part.shape, reg['centre'], s, reg['theta'], reg['tx'], reg['ty'])
    R = (sdf < 0).astype(np.uint8); B = part
    inter = int((R & B).sum()); union = int((R | B).sum()); px2 = 1.0 / s ** 2
    cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)[:, 0, :]
    dev = sdf[c[:, 1], c[:, 0]] + 0.5 / s                 # signed distance of the part edge from the design contour (mm); + outside
    return dict(IoU=inter / union, Dice=2 * inter / (int(R.sum()) + int(B.sum())),
                area_part_mm2=float(B.sum() * px2), area_ratio=float(B.sum() * px2 / ref.area_mm2),
                missing_mm2=float(((R == 1) & (B == 0)).sum() * px2), excess_mm2=float(((R == 0) & (B == 1)).sum() * px2),
                dev_mean_mm=float(dev.mean()), dev_abs_mean_mm=float(np.abs(dev).mean()), dev_p95_mm=float(np.percentile(np.abs(dev), 95)),
                rotation_deg=float(np.degrees(reg['theta']))), R, sdf

def overlay_image(R, B):
    ov = np.full(R.shape + (3,), 255, np.uint8)
    ov[(R == 1) & (B == 1)] = (170, 170, 170)
    ov[(R == 1) & (B == 0)] = (150, 90, 31)               # BGR: blue  = missing material (design only)
    ov[(R == 0) & (B == 1)] = (77, 80, 192)               # BGR: red   = excess material (part only)
    return ov

# ----------------------------------------------------------------------------- alignment
def align_photo(ref, image_bgr):
    """Straighten a photograph so that the part has the same orientation as the design.
    The part is segmented, its rotation relative to the design is estimated by a coarse
    registration, and the whole photograph is rotated (bicubic) about the part centroid.
    Segmentation is then repeated on the straightened photograph."""
    part, info = segment_part(image_bgr, area_mm2=ref.area_mm2)
    reg = register(ref, part, np.sqrt(part.sum() / ref.area_mm2), fit_scale=True, fit_offset=False, refine=False)
    x0, y0 = info['crop'][:2]; cx, cy = reg['centre'] + np.array([x0, y0])
    R = cv2.getRotationMatrix2D((float(cx), float(cy)), float(np.degrees(reg['theta'])), 1.0)
    rotated = cv2.warpAffine(image_bgr, R, (image_bgr.shape[1], image_bgr.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, float(np.degrees(reg['theta']))

# ----------------------------------------------------------------------------- driver
def run(photos, conditions, svg, out, scale=None):
    os.makedirs(os.path.join(out, 'masks'), exist_ok=True); os.makedirs(os.path.join(out, 'overlays'), exist_ok=True); os.makedirs(os.path.join(out, 'aligned'), exist_ok=True)
    ref = Reference(svg); rows = list(csv.DictReader(open(conditions)))
    parts = []
    for r in rows:
        img = cv2.imread(os.path.join(photos, r['file']))
        if img is None: raise SystemExit('cannot read ' + r['file'])
        img, ang = align_photo(ref, img)                                   # step 0: straighten the photograph
        cv2.imwrite(os.path.join(out, 'aligned', f"P{r['power_pct']}_v{r['speed_mm_s']}_aligned.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        part, info = segment_part(img, area_mm2=ref.area_mm2); info['align_deg'] = ang; parts.append((part, info))
    # --- stage 1: self-calibration of the image scale (similarity transform + uniform edge offset)
    calib = []
    for (part, info) in parts:
        s_area = np.sqrt(part.sum() / ref.area_mm2)
        calib.append(register(ref, part, s_area, fit_scale=True, fit_offset=True))
    s_fit = np.array([c['s'] for c in calib])
    S = float(np.median(s_fit)) if scale is None else float(scale)
    # --- stage 2: rigid registration at the common scale and metrics
    results = []
    for r, (part, info), c in zip(rows, parts, calib):
        reg = register(ref, part, S, fit_scale=False, fit_offset=False)
        m, R, sdf = metrics(ref, part, reg)
        free = register(ref, part, c['s'], fit_scale=True, fit_offset=False)       # scale-free comparison
        own = register(ref, part, c['s'], fit_scale=False, fit_offset=False)       # rigid registration at the photo's own fitted scale
        m.update(IoU_own_scale=float(metrics(ref, part, own)[0]['IoU']),
                 IoU_shape=float(metrics(ref, part, free)[0]['IoU']), scale_fit_px_mm=c['s'], offset_fit_mm=c['d'],
                 scale_area_px_mm=float(np.sqrt(part.sum() / ref.area_mm2)), otsu_threshold=info['otsu_threshold'], align_deg=info['align_deg'],
                 reflection_px=info['refl_px'], reflection_mm2=float(info['refl_px'] / S ** 2), reflection_r_px=info['refl_r_px'])
        tag = f"P{r['power_pct']}_v{r['speed_mm_s']}"
        cv2.imwrite(os.path.join(out, 'masks', tag + '_mask.png'), part * 255)
        cv2.imwrite(os.path.join(out, 'masks', tag + '_reflection.png'), info['refl_mask'] * 255)
        cv2.imwrite(os.path.join(out, 'overlays', tag + '_overlay.png'), overlay_image(R, part))
        np.savez_compressed(os.path.join(out, 'masks', tag + '_reg.npz'), part=part, ref=R, crop=np.array(info['crop']))
        results.append({**r, **m})
        print(f"{tag:10s} IoU={m['IoU']:.4f} shapeIoU={m['IoU_shape']:.4f} area={m['area_ratio']:.4f} dev={m['dev_mean_mm']:+.3f} mm "
              f"|dev|={m['dev_abs_mean_mm']:.3f} p95={m['dev_p95_mm']:.3f} rot={m['rotation_deg']:+.2f} s_fit={c['s']:.3f} d_fit={c['d']:+.3f}")
    keys = list(results[0].keys())
    with open(os.path.join(out, 'iou_results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(results)
    summary = dict(n=len(results), scale_px_per_mm=S, mm_per_px=1 / S, scale_fit_min=float(s_fit.min()), scale_fit_max=float(s_fit.max()),
                   scale_fit_cv_pct=float(100 * s_fit.std(ddof=1) / s_fit.mean()), design_width_mm=ref.width_design_mm,
                   design_height_mm=ref.height_design_mm, design_area_mm2=ref.area_mm2, design_perimeter_mm=ref.perimeter_mm,
                   part_height_px_at_scale=ref.height_design_mm * S, part_width_px_at_scale=ref.width_design_mm * S)
    json.dump(summary, open(os.path.join(out, 'calibration.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1)); return results, summary

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--photos', default='photos'); ap.add_argument('--conditions', default='conditions.csv')
    ap.add_argument('--svg', default='reference/POLA_CUTTING_LOGOUNHAS.svg'); ap.add_argument('--out', default='results')
    ap.add_argument('--scale', type=float, default=None, help='fix the image scale (px/mm) instead of self-calibrating')
    ap.add_argument('--reflection-r', type=float, default=REFLECTION_R_MM, help='reflection-removal radius in mm (0 disables)')
    a = ap.parse_args(); REFLECTION_R_MM = a.reflection_r; run(a.photos, a.conditions, a.svg, a.out, a.scale)
