#!/usr/bin/env python3
"""analyze.py - statistics for the IoU results (numpy/scipy only).
Usage: python analyze.py [results/iou_results.csv] -> results/statistics.json and a printed report."""
import sys, json, csv, os
import numpy as np
from scipy import stats

def load(path):
    rows = list(csv.DictReader(open(path))); cols = {}
    for k in rows[0]:
        try: cols[k] = np.array([float(r[k]) for r in rows])
        except ValueError: cols[k] = [r[k] for r in rows]
    return cols

def ols(Xcols, y, names):
    n = len(y); X = np.column_stack([np.ones(n)] + Xcols); k = X.shape[1]
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; r = y - X @ b; sse = r @ r; s2 = sse / (n - k)
    se = np.sqrt(np.diag(XtXi) * s2); t = b / se; p = 2 * stats.t.sf(abs(t), n - k); tc = stats.t.ppf(.975, n - k)
    sst = ((y - y.mean()) ** 2).sum(); R2 = 1 - sse / sst; F = ((sst - sse) / (k - 1)) / s2
    h = np.einsum('ij,jk,ik->i', X, XtXi, X); V3 = XtXi @ (X.T * (r / (1 - h)) ** 2) @ X @ XtXi; se3 = np.sqrt(np.diag(V3))
    e2 = r ** 2; g = np.linalg.lstsq(X, e2, rcond=None)[0]; R2a = 1 - ((e2 - X @ g) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
    stud = r / np.sqrt(s2 * (1 - h)); cook = stud ** 2 * h / (k * (1 - h)); sw = stats.shapiro(r)
    vif = []
    for j in range(1, k):
        others = np.delete(X, j, axis=1); gj = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        rj = X[:, j] - others @ gj; vif.append(float(((X[:, j] - X[:, j].mean()) ** 2).sum() / (rj @ rj)))
    return dict(n=n, df_resid=n - k, names=['Intercept'] + names, coef=b.tolist(), se=se.tolist(), t=t.tolist(), p=p.tolist(),
                ci_low=(b - tc * se).tolist(), ci_high=(b + tc * se).tolist(), se_hc3=se3.tolist(),
                p_hc3=(2 * stats.t.sf(abs(b / se3), n - k)).tolist(), vif=[None] + vif, R2=float(R2),
                adjR2=float(1 - (1 - R2) * (n - 1) / (n - k)), F=float(F), F_p=float(stats.f.sf(F, k - 1, n - k)), rse=float(np.sqrt(s2)),
                aic=float(n * np.log(sse / n) + 2 * k), bp_lm=float(n * R2a), bp_p=float(stats.chi2.sf(n * R2a, k - 1)),
                shapiro_W=float(sw[0]), shapiro_p=float(sw[1]), max_abs_studentized=float(abs(stud).max()),
                idx_max_resid=int(abs(stud).argmax()), max_cook=float(cook.max()), fitted=(X @ b).tolist(), resid=r.tolist())

def analyse(P, v, y):
    out = {}
    sp = lambda a, b: dict(rho=float(stats.spearmanr(a, b)[0]), p=float(stats.spearmanr(a, b)[1]))
    out['spearman_power'] = sp(P, y); out['spearman_speed'] = sp(v, y); out['spearman_P_v'] = sp(P, v)
    out['pearson_P_v'] = float(stats.pearsonr(P, v)[0]); out['spearman_line_energy'] = sp(P / v, y)
    from scipy.stats import rankdata
    def resid(a, b): Xb = np.column_stack([np.ones(len(a)), b]); return a - Xb @ np.linalg.lstsq(Xb, a, rcond=None)[0]
    pr = stats.pearsonr(resid(rankdata(v), rankdata(P)), resid(rankdata(y), rankdata(P)))
    n = len(y); tpar = pr[0] * np.sqrt((n - 3) / (1 - pr[0] ** 2))
    out['partial_spearman_speed_given_power'] = dict(rho=float(pr[0]), p=float(2 * stats.t.sf(abs(tpar), n - 3)))
    levels = sorted(set(P)); g = [y[P == p] for p in levels]; N = len(y); K = len(g)
    F, pF = stats.f_oneway(*g); ssb = sum(len(x) * (x.mean() - y.mean()) ** 2 for x in g); ssw = sum(((x - x.mean()) ** 2).sum() for x in g)
    out['anova_power'] = dict(F=float(F), p=float(pF), df_between=K - 1, df_within=N - K, ss_between=float(ssb), ss_within=float(ssw),
                              ms_between=float(ssb / (K - 1)), ms_within=float(ssw / (N - K)), eta2=float(ssb / (ssb + ssw)),
                              levene_p=float(stats.levene(*g)[1]), kruskal_H=float(stats.kruskal(*g)[0]), kruskal_p=float(stats.kruskal(*g)[1]))
    out['by_power'] = {int(p): dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=len(x), min=float(x.min()), max=float(x.max()),
                                     spearman_speed=float(stats.spearmanr(v[P == p], x)[0])) for p, x in zip(levels, g)}
    out['by_speed'] = {int(s): dict(mean=float(y[v == s].mean()), n=int((v == s).sum())) for s in sorted(set(v))}
    out['ols_additive'] = ols([P, v], y, ['P', 'v'])
    out['ols_speed_only'] = ols([v], y, ['v'])
    out['ols_interaction'] = ols([P, v, P * v], y, ['P', 'v', 'PxV'])
    out['ols_log_speed'] = ols([P, np.log(v)], y, ['P', 'ln_v'])
    out['ols_log_speed_interaction'] = ols([P, np.log(v), P * np.log(v)], y, ['P', 'ln_v', 'Pxln_v'])
    out['ols_log_line_energy'] = ols([np.log(P / v)], y, ['ln_P_over_v'])
    m = P >= 20
    out['balanced_subset'] = dict(spearman_speed=sp(v[m], y[m]), ols=ols([P[m], v[m]], y[m], ['P', 'v']))
    return out

if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'results/iou_results.csv'
    d = load(path); P, v = d['power_pct'], d['speed_mm_s']
    res = {}
    for key in ['IoU', 'IoU_own_scale', 'IoU_shape', 'dev_mean_mm', 'dev_abs_mean_mm', 'dev_p95_mm', 'area_ratio', 'missing_mm2', 'excess_mm2', 'offset_fit_mm']:
        res[key] = analyse(P, v, d[key])
        res[key]['descriptive'] = dict(min=float(d[key].min()), max=float(d[key].max()), mean=float(d[key].mean()), sd=float(d[key].std(ddof=1)),
                                       argmin=[int(P[d[key].argmin()]), int(v[d[key].argmin()])], argmax=[int(P[d[key].argmax()]), int(v[d[key].argmax()])])
    res['correlations_between_metrics'] = {k: float(stats.spearmanr(d['IoU'], d[k])[0]) for k in ['IoU_own_scale', 'IoU_shape', 'dev_mean_mm', 'dev_abs_mean_mm', 'area_ratio']}
    json.dump(res, open(os.path.join(os.path.dirname(path), 'statistics.json'), 'w'), indent=1)
    for key in ['IoU', 'IoU_own_scale', 'IoU_shape', 'dev_mean_mm']:
        r = res[key]; a = r['ols_additive']; print(f"\n=== {key}: {r['descriptive']}")
        print('Spearman P %.3f (p=%.2g) | v %.3f (p=%.2g) | partial v|P %.3f (p=%.2g) | P-v rho %.3f' % (r['spearman_power']['rho'], r['spearman_power']['p'],
              r['spearman_speed']['rho'], r['spearman_speed']['p'], r['partial_spearman_speed_given_power']['rho'], r['partial_spearman_speed_given_power']['p'], r['spearman_P_v']['rho']))
        an = r['anova_power']; print('ANOVA F(%d,%d)=%.2f p=%.2g eta2=%.3f Levene p=%.3f KW H=%.2f p=%.2g' % (an['df_between'], an['df_within'], an['F'], an['p'], an['eta2'], an['levene_p'], an['kruskal_H'], an['kruskal_p']))
        for mname in ['ols_additive', 'ols_interaction', 'ols_log_speed', 'ols_log_speed_interaction', 'ols_log_line_energy']:
            m = r[mname]; print(f"{mname}: R2={m['R2']:.3f} adj={m['adjR2']:.3f} AIC={m['aic']:.1f} F p={m['F_p']:.2g} BP p={m['bp_p']:.3f} SW p={m['shapiro_p']:.3f} maxStud={m['max_abs_studentized']:.2f} cook={m['max_cook']:.2f}")
            for i, nm in enumerate(m['names']): print(f"    {nm:8s} b={m['coef'][i]: .4e} se={m['se'][i]:.3e} t={m['t'][i]: .2f} p={m['p'][i]:.2g} CI=[{m['ci_low'][i]:.4e},{m['ci_high'][i]:.4e}] pHC3={m['p_hc3'][i]:.2g} VIF={m['vif'][i]}")
        b = r['balanced_subset']; print('balanced: rho_v=%.3f p=%.3g; OLS v b=%.3e p=%.2g' % (b['spearman_speed']['rho'], b['spearman_speed']['p'], b['ols']['coef'][2], b['ols']['p'][2]))
        print('by power', {k: (round(x['mean'], 4), round(x['sd'], 4), round(x['spearman_speed'], 2)) for k, x in r['by_power'].items()})
