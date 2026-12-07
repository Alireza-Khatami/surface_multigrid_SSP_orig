"""Optional rule for the momentum relaxation (run_relax.py --boundary_margin_push), OFF by default.
Each iteration, after the momentum candidate p_i of a free sheet vertex is known: d_i = distance of p_i to the closest open boundary edge of the mesh, u_i = unit direction away from it,
m_i = ALPHA x median edge x exp(-d_i / (LAMBDA x median edge)). The vertex takes the cell of its fine triangle (grid GN) nearest to p_i with u_i . (x - p_i) >= m_i (the cell with the largest
u_i . (x - p_i) if none). With d_i, u_i frozen the constraint is linear in the position, so it is linear in the barycentric address (the half-space of the QP in 4.18 of
md_files/centre_outside_unfixed_2026-12-06/centre_outside_unfixed.md). Boundary and edge-carrier vertices are not touched."""
import time
import numpy as np
import scipy.spatial as sp

import relax_momentum as RM
from inside_laplacian_push import G, interp

ALPHA, LAMBDA, CUTOFF = 0.5, 2.0, 0.02      # push (median edges) at d = 0, decay length (median edges), weights below CUTOFF are skipped
CUR = {}


def boundary_samples(F, X, step):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True); b = u[c == 1]
    if not len(b): return np.zeros((0, 3))
    a, bb = X[b[:, 0]], X[b[:, 1]]; n = np.maximum(1, np.ceil(np.linalg.norm(bb - a, axis=1) / step).astype(int))
    t = np.concatenate([(np.arange(k) + 0.5) / k for k in n]); r = np.repeat(np.arange(len(b)), n)
    return a[r] + t[:, None] * (bb - a)[r]


def push(R, alpha, lam):
    if "med" not in CUR:
        T = R.X[R.Fi]; CUR["med"] = float(np.median(np.linalg.norm(T[:, 0] - T[:, 1], axis=1)))
    med = CUR["med"]; bs = boundary_samples(R.Fi, R.X, 0.5 * med)
    if not len(bs): return
    lst = R.lst[(R.nEdge[R.lst] < 0) & (R.nFace[R.lst] >= 0)]; P = R.nX[lst]
    tree = sp.cKDTree(bs); d, k = tree.query(P)
    sel = d < lam * med * np.log(1.0 / CUTOFF)
    lst, P, d, k = lst[sel], P[sel], d[sel], k[sel]
    if not len(lst): CUR["n"] = 0; return
    u = P - bs[k]; nu = np.linalg.norm(u, axis=1); ok = nu > 1e-12 * med; lst, P, d, u, nu = lst[ok], P[ok], d[ok], u[ok], nu[ok]; u /= nu[:, None]
    m = alpha * med * np.exp(-d / (lam * med)); moved = np.zeros(len(lst)); nofeas = 0
    Tr = R.proj.VO[R.proj.FO[R.nFace[lst]]]                                   # (K, 3, 3) corners of each vertex's fine triangle
    for j, i in enumerate(lst):
        pos = interp(Tr[j], G)     # (NG, 3)
        s = (pos - P[j]) @ u[j]; feas = s >= m[j]
        if feas.any():
            v = np.flatnonzero(feas); c = v[((pos[v] - P[j]) ** 2).sum(1).argmin()]
        else: c = int(s.argmax()); nofeas += 1
        R.nBary[i] = G[c]; R.nX[i] = pos[c]; moved[j] = np.linalg.norm(pos[c] - P[j]) / med
    R.move[lst] = np.linalg.norm(R.nX[lst] - R.X[lst], axis=1)
    CUR.update(n=len(lst), nofeas=nofeas, moved=moved, d=d / med)


def install(alpha=ALPHA, lam=LAMBDA):
    orig = RM.MomentumRelaxer._propose

    def propose(self, trace):
        orig(self, trace); t0 = time.time(); push(self, alpha, lam)
        if self.it in (1, 2, 5, 10, 50, 100, 200, 300):
            mv = CUR.get("moved", np.zeros(0))
            print(f"[boundary_margin] it {self.it}: vertices within the cutoff {CUR.get('n')}, no feasible cell {CUR.get('nofeas')}, move / median edge: "
                  + ("p50 %.3g p90 %.3g max %.3g" % (*np.percentile(mv, [50, 90]), mv.max()) if len(mv) else "none") + f" ({time.time() - t0:.1f}s)", flush=True)
    RM.MomentumRelaxer._propose = propose
