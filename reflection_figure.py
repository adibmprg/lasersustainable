"""Before/after figure of the reflection-removal step (80% power, 10 mm/s)."""
import cv2, numpy as np, laser_iou as L
ref = L.Reference('reference/POLA_CUTTING_LOGOUNHAS.svg')
img = cv2.imread('results/aligned/P80_v10_aligned.jpg')
cols = []
for r_mm, title in ((0, 'Without reflection removal'), (L.REFLECTION_R_MM, 'With reflection removal')):
    p, i = L.segment_part(img, area_mm2=ref.area_mm2, refl_r_mm=r_mm)
    reg = L.register(ref, p, 38.0886, False, False); m, R, _ = L.metrics(ref, p, reg)
    x0, y0, x1, y1 = i['crop']; c = img[y0:y1, x0:x1].copy(); h, w = p.shape
    v = c.copy(); v[(R == 1) & (p == 0)] = (200, 110, 30); v[i['refl_mask'] == 1] = (0, 0, 230)
    v = v[int(h*.12):int(h*.62), 0:int(w*.42)]
    bar = np.full((70, v.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.putText(bar, f"IoU = {m['IoU']:.4f}   missing = {m['missing_mm2']:.2f} mm2", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2)
    cols.append(np.vstack([bar, v]))
leg = np.full((40, cols[0].shape[1]*2 + 10, 3), 255, np.uint8)
cv2.putText(leg, "blue = missing material,  red = reflection reassigned to the part", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
out = np.vstack([np.hstack([cols[0], np.full((cols[0].shape[0], 10, 3), 255, np.uint8), cols[1]]), leg])
cv2.imwrite('figures/S1_reflection_removal.png', out); print('written')
