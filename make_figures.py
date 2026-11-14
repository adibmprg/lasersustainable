import os
#!/usr/bin/env python3
"""make_figures.py - all manuscript figures, generated directly from results/ (run laser_iou.py and analyze.py first).
Font: Arial (falls back to the metric-compatible Liberation Sans when Arial is not installed)."""
import json, csv, os, numpy as np, cv2, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch, Polygon
from matplotlib.ticker import FormatStrFormatter
from scipy import stats
import glob as _g, matplotlib.font_manager as _fm
for _f in _g.glob(os.environ.get('ARIAL_DIR', '/System/Library/Fonts/Supplemental') + '/Arial*.ttf'): _fm.fontManager.addfont(_f)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Arial Unicode MS'], 'font.size': 10, 'axes.titlesize': 10,
    'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5, 'svg.fonttype': 'none',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8, 'savefig.dpi': 600,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial'})
RES, OUT = 'results', 'figures'; os.makedirs(OUT, exist_ok=True)
rows = list(csv.DictReader(open(f'{RES}/iou_results.csv'))); st = json.load(open(f'{RES}/statistics.json')); cal = json.load(open(f'{RES}/calibration.json'))
P = np.array([float(r['power_pct']) for r in rows]); v = np.array([float(r['speed_mm_s']) for r in rows])
y = np.array([float(r['IoU']) for r in rows]); dev = np.array([float(r['dev_mean_mm']) for r in rows]); S = cal['scale_px_per_mm']
pw = [10, 20, 40, 60, 80]; sp = [10, 25, 50, 100, 200, 250]; C1, C2, GREY = '#1f5a96', '#c0504d', '#666666'
cs = plt.get_cmap('viridis')(np.linspace(0.05, 0.85, 5)); mk = ['o', 's', '^', 'D', 'v']
def save(f, name):
    f.savefig(f'{OUT}/{name}.png', bbox_inches='tight'); f.savefig(f'{OUT}/{name}.svg', bbox_inches='tight'); plt.close(f)

# ---------------- Figure 1: workflow
f, ax = plt.subplots(figsize=(7.0, 3.9)); ax.set_xlim(0, 100); ax.set_ylim(-2, 54); ax.axis('off'); W, H = 21.5, 7.8
def box(x, yy, t, hi=False):
    ax.add_patch(FancyBboxPatch((x - W / 2, yy - H / 2), W, H, boxstyle='round,pad=0.3,rounding_size=1.2', fc='#fdf1e6' if hi else '#eef3f9', ec=C2 if hi else C1, lw=1))
    ax.text(x, yy, t, ha='center', va='center', fontsize=7.6, fontweight='bold' if hi else 'normal', linespacing=1.15, fontfamily='Arial Unicode MS' if '∪' in t else 'Arial')
def arr(pts):
    for a, b in zip(pts[:-2], pts[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], c='#333333', lw=1)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=9, lw=1, color='#333333', shrinkA=0, shrinkB=0))
cols = [(11.5, 'A. Design\nreference', ['Read cutting path\nfrom design SVG (mm)', 'Fill closed contour', 'Signed distance\nfield of design (A)']),
        (37, 'B. Specimen images\n(28 conditions)', ['Photograph part\n(fixed camera)', 'Align photo to\ndesign orientation', 'Otsu threshold;\nreflection removal;\nfilled part mask (B)']),
        (63, 'C. Calibration and\nregistration', ['Self-calibrate scale\n(similarity + offset fit)', 'Rigid registration at\ncommon scale (px/mm)', 'IoU = |A ∩ B| / |A ∪ B|\n+ edge deviation (mm)']),
        (89, 'D. Statistical\nanalysis', ['Spearman ρ,\none-way ANOVA', 'OLS regression +\nresidual checks', 'Sensitivity checks;\nparameter comparison'])]
ys = [38, 25, 12]
for x, title, items in cols:
    ax.text(x, 49.5, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color=C1, linespacing=1.1)
    for i, (yy, t) in enumerate(zip(ys, items)):
        box(x, yy, t, hi=(x == 63 and i == 2))
        if i < 2: arr([(x, yy - H / 2 - 0.4), (x, ys[i + 1] + H / 2 + 0.4)])
arr([(37 + W / 2 + 0.4, 12), (50, 12), (50, 38), (63 - W / 2 - 0.4, 38)])
arr([(11.5, 12 - H / 2 - 0.4), (11.5, 2), (63, 2), (63, 12 - H / 2 - 0.4)])
arr([(63 + W / 2 + 0.4, 12), (76.2, 12), (76.2, 38), (89 - W / 2 - 0.4, 38)])
ax.text(37, 3.2, 'design reference A', fontsize=7.5, color=GREY, ha='center'); save(f, 'Fig1_workflow')

# ---------------- Figure 2: image -> mask -> reference -> overlay for the highest- and lowest-IoU specimens
def panels(p, s_):
    r = [q for q in rows if int(q['power_pct']) == p and int(q['speed_mm_s']) == s_][0]
    z = np.load(f'{RES}/masks/P{p}_v{s_}_reg.npz'); x0, y0, x1, y1 = z['crop']
    img = cv2.cvtColor(cv2.imread(f'{RES}/aligned/P{p}_v{s_}_aligned.jpg'), cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
    B, R = z['part'], z['ref']; ov = np.full(B.shape + (3,), 255, np.uint8)
    ov[(R == 1) & (B == 1)] = (175, 175, 175); ov[(R == 1) & (B == 0)] = (31, 90, 150); ov[(R == 0) & (B == 1)] = (192, 80, 77)
    return img, B, R, ov, float(r['IoU'])
f, axs = plt.subplots(2, 4, figsize=(7.2, 4.6))
for i, (p, s_) in enumerate([tuple(st['IoU']['descriptive']['argmax']), tuple(st['IoU']['descriptive']['argmin'])]):
    img, B, R, ov, iou = panels(p, s_)
    for j, (im, t) in enumerate([(img, 'Aligned photograph'), (B, 'Part mask $B$'), (R, 'Registered design mask $A$'), (ov, f'Overlay (IoU = {iou:.4f})')]):
        a = axs[i, j]; a.imshow(im, cmap='gray_r' if im.ndim == 2 else None, vmin=0, vmax=1 if im.ndim == 2 else None); a.set_xticks([]); a.set_yticks([])
        for sp_ in a.spines.values(): sp_.set_visible(True); sp_.set_linewidth(0.5); sp_.set_color('#999999')
        a.set_title(f'({"abcdefgh"[i * 4 + j]}) {t}', fontsize=8, loc='left')
    axs[i, 0].set_ylabel(f'{p}% power, {s_} mm/s', fontsize=8.5)
    a = axs[i, 3]; L = 5 * S; hh, ww = ov.shape[:2]; a.plot([ww - 40 - L, ww - 40], [hh - 40, hh - 40], c='k', lw=2); a.text(ww - 40 - L / 2, hh - 55, '5 mm', ha='center', va='bottom', fontsize=7)
f.legend(handles=[Patch(color=np.array((175, 175, 175)) / 255, label='Overlap ($A$ ∩ $B$)'), Patch(color=np.array((31, 90, 150)) / 255, label='Missing material ($A$ only)'),
                  Patch(color=np.array((192, 80, 77)) / 255, label='Excess material ($B$ only)')], loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.03))
f.tight_layout(rect=(0, 0.02, 1, 1)); save(f, 'Fig2_example_overlay')

# ---------------- Figure 3: heatmap
M = np.full((5, 6), np.nan)
for p_, v_, y_ in zip(P, v, y): M[pw.index(int(p_)), sp.index(int(v_))] = y_
f, ax = plt.subplots(figsize=(5.6, 3.4)); cm = plt.get_cmap('viridis').copy(); cm.set_bad('white')
im = ax.imshow(M, origin='lower', cmap=cm, aspect='auto')
for i in range(5):
    for j in range(6):
        if np.isnan(M[i, j]):
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch='///', ec='#999999', lw=0)); ax.text(j, i, 'No\nthrough-cut', ha='center', va='center', fontsize=6.8, color='#444444')
        else: ax.text(j, i, f'{M[i, j]:.4f}', ha='center', va='center', fontsize=7.5, color='white' if M[i, j] < np.nanmean(M) else 'black')
ax.set_xticks(range(6), sp); ax.set_yticks(range(5), pw); ax.set_xlabel('Cutting speed (mm/s)'); ax.set_ylabel('Laser power (%)')
cb = f.colorbar(im, ax=ax, pad=0.02); cb.set_label('IoU (–)'); cb.ax.tick_params(labelsize=8)
for s_ in ax.spines.values(): s_.set_visible(True)
save(f, 'Fig3_heatmap')

# ---------------- Figure 4: power vs IoU
f, ax = plt.subplots(figsize=(4.6, 3.2))
ax.scatter(P + np.random.default_rng(1).uniform(-1, 1, len(P)), y, s=22, c=C1, alpha=.75, edgecolors='none', label='Individual specimen')
mu = [y[P == p].mean() for p in pw]; sd = [y[P == p].std(ddof=1) for p in pw]
ax.errorbar(pw, mu, yerr=sd, fmt='s-', c=C2, ms=5, capsize=3, lw=1.2, label='Mean ± SD'); ax.set_xlabel('Laser power (%)'); ax.set_ylabel('IoU (–)'); ax.set_xticks(pw)
ax.legend(frameon=False, loc='lower left'); ax.grid(alpha=.25, lw=.5); ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f')); save(f, 'Fig4_power_IoU')

# ---------------- Figure 5: speed vs IoU by power
f, ax = plt.subplots(figsize=(4.8, 3.2))
for k, p in enumerate(pw):
    m = P == p; o = np.argsort(v[m]); ax.plot(v[m][o], y[m][o], marker=mk[k], ms=4.5, lw=1, c=cs[k], label=f'{p}%')
ax.set_xlabel('Cutting speed (mm/s)'); ax.set_ylabel('IoU (–)'); ax.set_xticks(sp); ax.tick_params(axis='x', labelsize=8)
ax.legend(title='Laser power', frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.17), columnspacing=0.8, handlelength=1.5, title_fontsize=8.5)
ax.grid(alpha=.25, lw=.5); ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f')); save(f, 'Fig5_speed_IoU')

# ---------------- Figure 6: residual diagnostics of the additive OLS model
o = st['IoU']['ols_additive']; fit = np.array(o['fitted']); r = np.array(o['resid']); i = int(np.abs(r).argmax())
f, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
a1.scatter(fit, r * 1e3, s=20, c=C1); a1.axhline(0, c=GREY, lw=.8, ls='--'); a1.set_xlabel('Fitted IoU (–)'); a1.set_ylabel(r'Residual ($\times 10^{-3}$)')
a1.set_title('(a) Residuals vs fitted values', loc='left'); a1.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
a1.annotate(f'{int(P[i])}%, {int(v[i])} mm/s', (fit[i], r[i] * 1e3), xytext=(18, 4), textcoords='offset points', fontsize=7.5, color=GREY, arrowprops=dict(arrowstyle='-', color=GREY, lw=.6))
(osm, osr), (sl, ic, _) = stats.probplot(r, dist='norm')
a2.scatter(osm, osr * 1e3, s=20, c=C1); a2.plot(osm, (sl * osm + ic) * 1e3, c=C2, lw=1); a2.set_xlabel('Theoretical normal quantile'); a2.set_ylabel(r'Ordered residual ($\times 10^{-3}$)')
a2.set_title('(b) Normal Q–Q plot', loc='left')
for a in (a1, a2): a.grid(alpha=.25, lw=.5)
f.tight_layout(); save(f, 'Fig6_residuals')

# ---------------- Figure 7: IoU vs mean signed edge deviation
f, ax = plt.subplots(figsize=(4.6, 3.2)); b = np.polyfit(dev, y, 1); xx = np.linspace(dev.min() - .005, dev.max() + .005, 10)
ax.plot(xx, np.polyval(b, xx), c=GREY, lw=1, ls='--', label=f'Linear fit ($r$ = {np.corrcoef(dev, y)[0, 1]:.3f})')
for k, p in enumerate(pw): ax.scatter(dev[P == p], y[P == p], marker=mk[k], s=24, color=cs[k], label=f'{p}% power')
ax.set_xlabel('Mean signed edge deviation (mm)'); ax.set_ylabel('IoU (–)'); ax.legend(frameon=False, fontsize=7.5, loc='upper left'); ax.grid(alpha=.25, lw=.5)
ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f')); save(f, 'Fig7_IoU_vs_deviation')

# ---------------- Graphical abstract
f = plt.figure(figsize=(8.2, 3.0))
axA = f.add_axes([0.0, 0.05, 0.30, 0.85]); axA.set_xlim(0, 10); axA.set_ylim(0, 10); axA.axis('off'); axA.set_aspect('equal')
star = lambda cx, cy, R_, r_, n=7, ph=0: np.array([[cx + (R_ if k % 2 == 0 else r_) * np.cos(ph + np.pi * k / n), cy + (R_ if k % 2 == 0 else r_) * np.sin(ph + np.pi * k / n)] for k in range(2 * n)])
axA.add_patch(Polygon(star(5, 5.2, 3.7, 2.0), fc=C1, alpha=.45, ec=C1, lw=1.2, label='Design (A)'))
axA.add_patch(Polygon(star(5, 5.2, 3.35, 1.8), fc=C2, alpha=.40, ec=C2, lw=1.2, label='Cut part (B)'))
axA.text(5, 0.4, 'Registered pixel overlap', ha='center', fontsize=9); axA.legend(loc='upper center', bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=8, handlelength=1)
axB = f.add_axes([0.30, 0.05, 0.16, 0.85]); axB.set_xlim(0, 1); axB.set_ylim(0, 1); axB.axis('off')
axB.text(0.20, 0.62, 'IoU =', ha='center', va='center', fontsize=12)
axB.text(0.66, 0.69, '|A ∩ B|', ha='center', va='center', fontsize=12, fontfamily='Arial Unicode MS'); axB.text(0.66, 0.55, '|A ∪ B|', ha='center', va='center', fontsize=12, fontfamily='Arial Unicode MS')
axB.plot([0.47, 0.85], [0.62, 0.62], c='k', lw=1)
axB.text(0.5, 0.40, '28 power–speed\nconditions, 2 mm PMMA,\n30 W CO$_2$ laser', ha='center', va='center', fontsize=8.5, color=GREY)
axB.annotate('', (0.98, 0.22), (0.70, 0.22), arrowprops=dict(arrowstyle='-|>', lw=1.2, color='#333333'), xycoords='axes fraction')
axC = f.add_axes([0.52, 0.17, 0.27, 0.70]); PP, VV = np.meshgrid(np.linspace(10, 80, 60), np.linspace(10, 250, 60)); bb = o['coef']
cf = axC.contourf(PP, VV, bb[0] + bb[1] * PP + bb[2] * VV, levels=12, cmap='viridis'); axC.scatter(P, v, s=9, c='white', edgecolors='k', linewidths=.4)
axC.set_xlabel('Laser power (%)', fontsize=8.5); axC.set_ylabel('Cutting speed (mm/s)', fontsize=8.5); axC.tick_params(labelsize=7.5); axC.set_title(f'OLS-fitted IoU (R² = {o["R2"]:.3f})', fontsize=9)
cbx = f.add_axes([0.80, 0.17, 0.012, 0.70]); cbb = f.colorbar(cf, cax=cbx); cbb.ax.tick_params(labelsize=7); cbb.formatter = FormatStrFormatter('%.3f'); cbb.update_ticks()
f.text(0.935, 0.72, 'Power ↑\nIoU ↓', ha='center', va='center', fontsize=8.5, color=C1, fontweight='bold')
f.text(0.935, 0.40, 'Speed ↑\nIoU ↑\n(at fixed\npower)', ha='center', va='center', fontsize=8.5, color=C2, fontweight='bold')
f.savefig(f'{OUT}/Graphical_abstract.png', dpi=600); f.savefig(f'{OUT}/Graphical_abstract.svg'); plt.close(f)
print('figures written to', OUT)
