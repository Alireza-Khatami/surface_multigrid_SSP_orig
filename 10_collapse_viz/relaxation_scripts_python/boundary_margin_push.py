"""Optional rule for the momentum relaxation (run_relax.py --boundary_margin_push), OFF by default. Doc: md_files/boundary_margin_push_2026-12-07/boundary_margin_push.md
Before the relaxation, once: d_i0 = distance of every free sheet vertex's ORIGINAL position (its seed on the original MAT face) to the closest open boundary edge, u_i = unit direction away from
that edge, w_i = exp(-d_i0 / (LAMBDA x median edge)). Both stay fixed. Each iteration the momentum candidate p_i moves by ALPHA x median edge x w_i along u_i and is clipped to the vertex's
fine triangle (barycentric address b clamped to the simplex, position = projector.interp3 of b). Boundary, edge-carrier and junction vertices are not touched."""
import numpy as np
import scipy.spatial as sp

import relax_momentum as RM

ALPHA, LAMBDA, CUTOFF = 0.15, 1.0, 0.02      # push in median edges at distance 0, decay length in median edges, vertices with a weight below CUTOFF are not pushed
CUR = {}


def boundary_samples(F, X, step):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True); b = u[c == 1]
    if not len(b): return np.zeros((0, 3))
    a, bb = X[b[:, 0]], X[b[:, 1]]; n = np.maximum(1, np.ceil(np.linalg.norm(bb - a, axis=1) / step).astype(int))
    t = np.concatenate([(np.arange(k) + 0.5) / k for k in n]); r = np.repeat(np.arange(len(b)), n)
    return a[r] + t[:, None] * (bb - a)[r]


def interp(Tr, b):
    """projector.interp3 operation order (the relaxer's consistency check compares positions exactly); Tr (K,3,3), b (K,3)"""
    return (b[:, 0:1] * Tr[:, 0] + b[:, 1:2] * Tr[:, 1]) + b[:, 2:3] * Tr[:, 2]


def setup(R, alpha, lam):
    T = R.X[R.Fi]; med = float(np.median(np.linalg.norm(T[:, 0] - T[:, 1], axis=1))); bs = boundary_samples(R.Fi, R.X, 0.5 * med)
    lst = R.lst[(R.nEdge[R.lst] < 0) & (R.nFace[R.lst] >= 0)]
    d, k = sp.cKDTree(bs).query(R.X[lst]); w = np.exp(-d / (lam * med)); u = R.X[lst] - bs[k]; nu = np.linalg.norm(u, axis=1)
    ok = (w >= CUTOFF) & (nu > 1e-12 * med); lst, d, w, u, nu = lst[ok], d[ok], w[ok], u[ok], nu[ok]
    CUR.update(med=med, lst=lst, step=(alpha * med * w)[:, None] * (u / nu[:, None]))
    print(f"[boundary_margin] fixed once from the original positions: {len(bs)} boundary samples, {len(lst)} of {len(R.lst)} free vertices pushed (distance p50 {np.median(d) / med:.3g} max {d.max() / med:.3g} median edges, "
          f"push {alpha} x exp(-d / ({lam} x median edge)) median edges, p50 {np.median(alpha * w):.3g}), median edge {med:.4g}", flush=True)


def push(R):
    lst, step = CUR["lst"], CUR["step"]
    for a in range(0, len(lst), 20000):
        s = slice(a, a + 20000); i = lst[s]; Tr = R.proj.VO[R.proj.FO[R.nFace[i]]]; e1, e2 = Tr[:, 1] - Tr[:, 0], Tr[:, 2] - Tr[:, 0]
        g11, g12, g22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1); r1, r2 = (e1 * step[s]).sum(1), (e2 * step[s]).sum(1); det = g11 * g22 - g12 ** 2
        ok = det > 1e-300; det = np.where(ok, det, 1.0)
        d1, d2 = np.where(ok, (g22 * r1 - g12 * r2) / det, 0.0), np.where(ok, (g11 * r2 - g12 * r1) / det, 0.0)      # in-plane barycentric change of the step
        b = R.nBary[i].copy(); b[:, 1] += d1; b[:, 2] += d2; b[:, 0] -= d1 + d2
        b = np.maximum(b, 0.0); b /= b.sum(1, keepdims=True)
        R.nBary[i] = b; R.nX[i] = interp(Tr, b)
    R.move[lst] = np.linalg.norm(R.nX[lst] - R.X[lst], axis=1)


def install(alpha=ALPHA, lam=LAMBDA):
    orig = RM.MomentumRelaxer._propose

    def propose(self, trace):
        orig(self, trace)
        if "lst" not in CUR: setup(self, alpha, lam)
        before = self.nX[CUR["lst"]].copy(); push(self); mv = np.linalg.norm(self.nX[CUR["lst"]] - before, axis=1) / CUR["med"]
        if self.it in (1, 2, 5, 10, 50, 100, 200, 300):
            print(f"[boundary_margin] it {self.it}: move of the candidate / median edge: p50 {np.median(mv):.3g} p90 {np.percentile(mv, 90):.3g} max {mv.max():.3g}", flush=True)
    RM.MomentumRelaxer._propose = propose
