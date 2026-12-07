"""Optional rule for the momentum relaxation (run_relax.py --inside_laplacian_push <surface obj>), OFF by default.
A free sheet vertex whose candidate lies in a clearly-outside cell of its refined fine triangle moves to the valid cell nearest the mean of its neighbours' candidates
(spacing SEP x median edge, no coincident samples); the no-new-folds hold-back is lifted only for faces touching such a vertex. --inside_laplacian_flip adds a flip pass
on the long edge of each degenerate face. Rationale and tests: md_files/centre_outside_unfixed_2026-12-06/centre_outside_unfixed.md (4.15). Tested in chord mode (no --sharp_features) only."""
import collections, glob, os, re, shutil, time
import numpy as np
import scipy.spatial as sp
import trimesh

import relax_momentum as RM
import relax_explicit as RE
import run_relax
from obj_io import read_obj, write_obj

GN, SEP = 16, 0.05
G = np.array([(i / GN, j / GN, (GN - i - j) / GN) for i in range(GN + 1) for j in range(GN + 1 - i)])
NG = len(G)
GD2 = ((G[:, None] - G[None]) ** 2).sum(2)
NB = GD2 <= 2.02 / GN ** 2
CUR = {}
LOGIT = {1, 2, 5, 10, 50, 100, 200, 300}


def interp(Tr, b):
    """projector.interp3 operation order (the relaxer's consistency check compares positions exactly)"""
    return (b[..., 0:1] * Tr[0] + b[..., 1:2] * Tr[1]) + b[..., 2:3] * Tr[2]


class Clip:
    def __init__(s, VO, FO, SV, SF):
        t0 = time.time()
        s.SV, s.SF, s.mesh = SV, SF, trimesh.Trimesh(SV, SF, process=False)
        s.diag = float(np.linalg.norm(SV.max(0) - SV.min(0)))
        s.VO, s.FO = np.asarray(VO, float), np.asarray(FO, np.int64)
        nF = len(s.FO); T = s.VO[s.FO]
        el = np.max([np.linalg.norm(T[:, i] - T[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
        cd = trimesh.proximity.closest_point(s.mesh, T.reshape(-1, 3))[1].reshape(-1, 3); cw = s.wnum(T.reshape(-1, 3)).reshape(-1, 3)
        cand = np.flatnonzero((cd.min(1) <= el) | (cw < 0.25).any(1))
        s.flag = np.zeros(nF, bool); s.valid = np.ones((nF, NG), bool); s.nearest = np.tile(np.arange(NG), (nF, 1)); s.whole = 0
        for f in cand:
            out_ = s.clearly_outside(G @ T[f])
            if not out_.any(): continue
            bad = NB[:, out_].any(1); s.flag[f] = True; s.valid[f] = ~bad
            if s.valid[f].any():
                v = np.flatnonzero(s.valid[f]); s.nearest[f] = v[GD2[:, v].argmin(1)]
            else: s.whole += 1
        print(f"[inside_laplacian] {len(cand)} candidate refined faces of {nF}, {int(s.flag.sum())} with a clearly-outside part (grid {GN}), {s.whole} entirely outside; setup {time.time() - t0:.0f}s", flush=True)

    def wnum(s, Pt, chunk=300):
        A, B, Cc = s.SV[s.SF[:, 0]], s.SV[s.SF[:, 1]], s.SV[s.SF[:, 2]]; w = np.empty(len(Pt))
        for i in range(0, len(Pt), chunk):
            p = Pt[i:i + chunk, None, :]; a, b, c = A - p, B - p, Cc - p
            la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c)); det = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
            den = la * lb * lc + np.einsum("ijk,ijk->ij", a, b) * lc + np.einsum("ijk,ijk->ij", b, c) * la + np.einsum("ijk,ijk->ij", c, a) * lb
            w[i:i + chunk] = np.arctan2(det, den).sum(1) / (2 * np.pi)
        return abs(w)

    def clearly_outside(s, Pt):
        o = s.wnum(Pt) < 0.25
        if o.any(): o[np.flatnonzero(o)] = trimesh.proximity.closest_point(s.mesh, Pt[o])[1] > 1e-6 * s.diag
        return o

    def invalid(s, face, bary, edge):
        out = np.zeros(len(face), bool); idx = np.flatnonzero(s.flag[face] & (edge < 0))
        for a in range(0, len(idx), 4000):
            i = idx[a:a + 4000]; g0 = ((bary[i][:, None, :] - G[None]) ** 2).sum(2).argmin(1); out[i] = ~s.valid[face[i], g0]
        return out


def solve(R, cl):
    lst = R.lst; cinv = cl.invalid(R.nFace[lst], R.nBary[lst], R.nEdge[lst]); xinv = cl.invalid(R.face[lst], R.bary[lst], R.edge[lst])
    S = lst[cinv]; band = np.zeros(len(R.X), bool); band[S] = True; band[lst[xinv]] = True
    CUR["n_cinv"] = int(len(S)); CUR["n_band"] = int(band.sum())
    if not len(S): return S, band
    if "eps" not in CUR:
        T = R.X[R.Fi]; CUR["eps"] = SEP * float(np.median(np.linalg.norm(T[:, 0] - T[:, 1], axis=1)))
    eps = CUR["eps"]; P = R.X.copy(); P[lst] = R.nX[lst]
    isS = np.zeros(len(R.X), bool); isS[S] = True; oth = np.flatnonzero(~isS); tree = sp.cKDTree(P[oth])
    ok = np.array([cl.valid[R.nFace[i]].any() for i in S]); CUR["n_novalid"] = int((~ok).sum()); S = S[ok]
    placed = np.zeros(len(R.X), bool); med = eps / SEP; cand0 = {int(i): R.nX[i].copy() for i in S}; push = {}
    for _ in range(3):
        for i in S:
            a, b = R.rowOffs[i], R.rowOffs[i + 1]; nb = R.cols[a:b]
            w = np.ones(len(nb)) if R.uniformRow[i] else R.wts[a:b]; t = (w[:, None] * P[nb]).sum(0) / w.sum()
            f = R.nFace[i]; v = np.flatnonzero(cl.valid[f]); Tr = cl.VO[cl.FO[f]]; pos = interp(Tr, G[v])
            d0 = np.linalg.norm(pos - cand0[int(i)], axis=1); order = np.argsort(((pos - t) ** 2).sum(1))
            for c in order:
                q = pos[c]
                if len(oth) and tree.query(q)[0] < eps: continue
                pl = np.flatnonzero(placed); pl = pl[pl != i]
                if len(pl) and np.linalg.norm(P[pl] - q, axis=1).min() < eps: continue
                break
            else: continue
            P[i] = q; R.nBary[i] = G[v[c]]; R.nX[i] = q; placed[i] = True; push[int(i)] = d0[c] / med
    CUR["push"] = np.array(list(push.values())); CUR["push_max"] = max(CUR.get("push_max", 0.0), float(CUR["push"].max()) if len(push) else 0.0)
    R.move[S] = np.linalg.norm(R.nX[S] - R.X[S], axis=1)
    return S, band


def install(surface_obj, matstruct_path, flip=False):
    SV, SF = read_obj(surface_obj); SV = np.asarray(SV, float)[:, :3]; SF = np.asarray(SF, np.int64)
    orig_propose, orig_hold, orig_step = RM.MomentumRelaxer._propose, RE._hold_back, RE.ExplicitRelaxer.step

    def propose(self, trace):
        orig_propose(self, trace)
        if not hasattr(self, "_clip"): self._clip = Clip(self.proj.VO, self.proj.FO, SV, SF)
        S, band = solve(self, self._clip); CUR.update(band=band, S=S)

    def hold_back(X, nX, F, newFold, isFree, face, edge, bary, nFace, nEdge, nBary, move):
        if "band" in CUR:
            bf = CUR["band"][F].any(1); CUR["spared_faces"] = CUR.get("spared_faces", 0) + int((newFold & bf).sum()); newFold = newFold & ~bf
        return orig_hold(X, nX, F, newFold, isFree, face, edge, bary, nFace, nEdge, nBary, move)

    def step(self, trace=None):
        m = orig_step(self, trace)
        if self.it in LOGIT or self.done:
            lst = self.lst; inv = int(self._clip.invalid(self.face[lst], self.bary[lst], self.edge[lst]).sum()); pu = CUR.get("push", [])
            print(f"[inside_laplacian] it {self.it}{' (FINAL)' if self.done else ''}: candidates in an invalid cell {CUR.get('n_cinv')} (no valid cell {CUR.get('n_novalid')}), band {CUR.get('n_band')}, "
                  f"free vertices in an invalid cell after the step {inv}, folded faces {self.count_folded(self.X)}, fold events spared {CUR.get('spared_faces', 0)} | push / median edge: "
                  + ("p50 %.3g p90 %.3g max %.3g" % (*np.percentile(pu, [50, 90]), pu.max()) if len(pu) else "none"), flush=True)
        return m

    RM.MomentumRelaxer._propose = propose; RE._hold_back = hold_back; RE.ExplicitRelaxer.step = step
    if flip: _install_flip(matstruct_path)


def _install_flip(ms_path):
    import delaunay_flip as DF
    from matstruct import load_matstruct
    exp = run_relax.export_relaxed_sdt

    def flip_then_export(path, B, C, sess, M, nReq):
        msobj = load_matstruct(ms_path, B.fineV, B.fineF); cur = DF.curve_ids_per_vertex(C.S, B, msobj)    # seam / boundary ids from the unrelaxed carriers
        DF.curve_ids_per_vertex = lambda S, B_, ms_, cms=None: cur
        S2 = C.S.copy(); S2.V = np.asarray(M.V, float).copy(); S2.F = np.asarray(M.F, np.int64).copy()
        od = os.path.dirname(os.path.abspath(path))
        ob = [o for o in glob.glob(od + "/*relaxed_momentum_nofold_global*.obj") if not re.search(r"_it\d+\.obj$|_preflip\.obj$", o)]
        if ob: shutil.copy(ob[0], ob[0][:-4] + "_preflip.obj")
        diag = float(np.linalg.norm(S2.V.max(0) - S2.V.min(0)))

        def degenerate():
            T = S2.V[S2.F]; nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); return np.flatnonzero(0.5 * np.linalg.norm(nrm, axis=1) <= 1e-14 * diag ** 2)

        class Seeds(collections.deque):      # only the seeded edges are tested
            def append(self, x): pass

        tot = collections.Counter()
        for rnd in range(5):
            dg = degenerate(); n0 = len(dg)
            if not n0: break
            seeds = []
            for f in dg:
                t = S2.F[f]; L = [np.linalg.norm(S2.V[t[k]] - S2.V[t[(k + 1) % 3]]) for k in range(3)]; k = int(np.argmax(L))
                a_, b_ = int(t[k]), int(t[(k + 1) % 3]); seeds.append((a_, b_) if a_ < b_ else (b_, a_))
            DF.deque = lambda it, seeds=seeds: Seeds(seeds)
            st = DF.delaunay_flip(S2, B, msobj, "sheet")
            for k_ in ("flips", "flipsInFace", "flipsAcross", "skipProtected", "skipScope", "skipOrientation", "skipExists", "skipCurveChord", "skipFold"): tot[k_] += st[k_]
            print(f"[inside_laplacian] flip round {rnd}: degenerate faces {n0} -> {len(degenerate())}, flips {st['flips']}", flush=True)
            if not st["flips"]: break
        M.F = S2.F; C.S.F = S2.F.copy(); C.S.faceOrig = S2.faceOrig.copy()
        if ob: write_obj(ob[0], M.V, M.F)
        print(f"[inside_laplacian] flip pass: {tot['flips']} flips, degenerate faces left {len(degenerate())}", flush=True)
        return exp(path, B, C, sess, M, nReq)
    run_relax.export_relaxed_sdt = flip_then_export
