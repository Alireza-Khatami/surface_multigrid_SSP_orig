"""Where does the noise of the coarse -> fine correspondence come from?

Reads a run's
  coarse_subdiv_c2f_clamp_<stem>.csv  per subdivided vertex: fine face, and the
                                      chart quality met along its walk
  c2f_charts_<stem>.csv               per collapse chart: flipped triangles, area distortion
and the seed / coarse / fine meshes, and reports
  1. folded seed triangles measured against the coarse face (as before) and
     against the fine surface (a fold that only comes from the fine sheet bending
     under a coarse face is not counted by the second);
  2. fold rate of seed triangles whose vertices passed through a flipped chart
     triangle vs. not, and by the walk's largest one-step area change;
  3. how well the walk's total area scaling predicts the seed's uneven spacing.
Formulas: md_files/c2f_correspondence_noise/c2f_chart_diagnostics.md.

usage: python c2f_chart_vs_folds.py <run_dir>
"""
import sys

import numpy as np

from relax_metrics_common import (coarse_face_of, coarse_mesh, find, folded, load_obj, seed_positions,
                                  tri_normals)

if len(sys.argv) != 2:
    sys.exit(__doc__)
run = sys.argv[1]
d = np.genfromtxt(find(run, 'coarse_subdiv_c2f_clamp_*.csv'), delimiter=',', names=True)
ch = np.genfromtxt(find(run, 'c2f_charts_*.csv'), delimiter=',', names=True)
Vc, F = coarse_mesh(run)
best = coarse_face_of(run, Vc, F)
Vs = seed_positions(run)
VO, FO = load_obj(find(run, 'oriented_*.obj'))
nC = int(best.max()) + 1


def majority_disagree(sign):
    """Triangles whose sign disagrees with the majority of their coarse face."""
    pos = np.bincount(best, sign > 0, nC)
    neg = np.bincount(best, sign < 0, nC)
    return sign != np.where(pos >= neg, 1, -1)[best]


# ---------------------------------------------------------------- 1. charts
print('== 1. collapse charts (all collapses, every sheet) ==')
n = len(ch)
for side in ('pre', 'post'):
    fl = ch[f'flipped_{side}'] > 0
    dist = ch[f'max_abs_log_dist_{side}']
    print(f'  {side:4s}: {n} charts, {int(fl.sum())} with a flipped/degenerate triangle ({100 * fl.mean():.2f}%), '
          f'{int(ch[f"flipped_{side}"].sum())} such triangles; smallest rel area: min {ch[f"min_rel_{side}"].min():.3g}, '
          f'p1 {np.percentile(ch[f"min_rel_{side}"], 1):.3g}; max |log area distortion|: median {np.median(dist):.3g}, '
          f'p90 {np.percentile(dist, 90):.3g}, max {dist.max():.3g}')

# ---------------------------------------------------------------- 2. folds, two references
print('\n== 2. folded seed triangles: coarse-face reference vs fine-surface reference ==')
fold_c = folded(Vs, F, Vc, best)
ns = tri_normals(Vs, F)
ff = d['fine_face'].astype(int)
nf = tri_normals(VO, FO)
ref = np.zeros_like(ns)
for c in range(3):
    fc = ff[F[:, c]]
    ok = fc >= 0
    ref[ok] += nf[fc[ok]] / np.linalg.norm(nf[fc[ok]], axis=1, keepdims=True)
fold_f = majority_disagree(np.sign(np.einsum('ij,ij->i', ns, ref)))
print(f'  triangles {len(F)}')
print(f'  folded vs coarse face : {int(fold_c.sum()):6d}')
print(f'  folded vs fine surface: {int(fold_f.sum()):6d}')
print(f'  both: {int((fold_c & fold_f).sum())}, only coarse: {int((fold_c & ~fold_f).sum())} '
      f'(fine sheet bends under the coarse face), only fine: {int((~fold_c & fold_f).sum())}')

# ---------------------------------------------------------------- 3. folds vs chart quality on the walk
print('\n== 3. seed folds vs chart quality met by the vertices\' walks ==')
flipped_v = (d['flipped_steps'] > 0)
tri_fl = flipped_v[F].any(1)
for name, fold in (('coarse ref', fold_c), ('fine ref', fold_f)):
    print(f'  [{name}] touching a vertex that crossed a flipped chart triangle: {int(tri_fl.sum())} triangles, '
          f'folded {100 * fold[tri_fl].mean() if tri_fl.any() else 0:.2f}%; others: '
          f'{100 * fold[~tri_fl].mean():.2f}%')
step = d['max_abs_log_area'][F].max(1)
print('  by the largest one-step |log area change| at the triangle\'s vertices:')
for a, b in [(0, 0.1), (0.1, 0.5), (0.5, 1), (1, 2), (2, np.inf)]:
    m = (step >= a) & (step < b)
    if m.any():
        print(f'    [{a:g}, {b:g}): {int(m.sum()):7d} triangles, folded {100 * fold_c[m].mean():.2f}% (coarse ref), '
              f'{100 * fold_f[m].mean():.2f}% (fine ref)')

# ---------------------------------------------------------------- 4. spacing vs total area scaling
print('\n== 4. uneven spacing vs the walk\'s total area scaling ==')
a_seed = np.linalg.norm(ns, axis=1) / 2
a_coarse = np.linalg.norm(tri_normals(Vc, F), axis=1) / 2
ok = (a_seed > 0) & (a_coarse > 0)
actual = np.log(a_seed[ok] / a_coarse[ok])
pred = d['sum_log_area'][F].mean(1)[ok]
r = np.corrcoef(actual, pred)[0, 1]
print(f'  log(seed area / coarse area) per triangle: std {actual.std():.3f} (spread of the seed spacing)')
print(f'  predicted by the mean total log area scaling of its vertices: correlation r = {r:.3f}, '
      f'r^2 = {r * r:.3f}')
print(f'  total log area scaling per vertex: std {d["sum_log_area"][d["mapped"] > 0].std():.3f}, '
      f'min {d["sum_log_area"].min():.3f}, max {d["sum_log_area"].max():.3f}')
