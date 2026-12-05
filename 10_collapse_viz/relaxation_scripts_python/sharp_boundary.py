"""Boundary MAT edges follow the sharp edges of the surface mesh (md: md_files/centre_outside_2026-12-04/centre_outside.md).

The relaxation projects the samples of a BOUNDARY struct onto the fine MAT boundary edge, a chord between two boundary vertices, which
leaves the surface where the sharp edge is curved. Here the chord of every boundary edge (A, B) is replaced by the sharp polyline
A -> (surface vertices of the shortest path on the sharp-edge graph from .mesh_features) -> B, and the fine triangles on the edge become
a fan  (P_j, P_j+1, C)  (C = apex). Only the TARGET of the projection changes: the fine MAT vertices / faces / structs, the c2f seeds,
the palette and the struct ids stay those of the input; the refined mesh (VO, FO, ms) exists for the Projector and the relaxer only.

Map phi (fine triangle f with floor corners A, B, apex C, barycentrics (a, b, c) -> position):
    phi = c C + (1 - c) P(t),   t = b / (a + b),  P = the polyline at arc-length fraction t (from A)
Linear on each fan triangle; the chord's linear interpolation when P is the chord. to_refined / to_orig convert (face, bary) between the
input fine triangles and the fan triangles; the .sdt stays in input fine-triangle terms.
"""
import copy

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from matstruct import matstruct_edge_key
from obj_io import read_obj
from subdiv_mesh import subdiv_unique_edges

DUP_TOL = 1e-9   # x diag: polyline points closer than this to the previous one are dropped
SNAP_TOL = 1e-4  # x diag: interior polyline points this close to an end of an edge of a two / three boundary edge triangle are dropped
COLLAPSE = 1e-3  # a two / three boundary edge triangle whose polyline polygon has less than this x the triangle's area is collapsed onto the sharp curve


class SharpBoundaryError(RuntimeError):
    pass


def _split_triangle(f, cs, sides, Vall):
    """Triangle f (corners cs) with two or three sides replaced by sharp polylines. sides[i] = (image vertex ids, arc fractions) along side i
    (corner i -> corner i+1; a straight side is the two corner ids with fractions 0, 1). The domain is the input triangle: its boundary points are the
    corners and the polyline vertices at their arc fractions (barycentric rows). The polygon of those points is triangulated by ear clipping, always the
    ear whose IMAGE triangle (Vall positions) has the best shape, an ear only if its domain triangle is non-degenerate and positively oriented and
    its image has the normal of the input triangle (no flip); a COLLAPSED triangle (polygon area < COLLAPSE x the triangle's) has no such triangulation and
    is triangulated without the flip test. Returns ([(domain barycentrics (3, 3), vertex ids (3,))], collapsed), in the orientation of the input triangle. The map is linear on each sub-triangle: arc fractions on the polyline sides, the identity on the straight sides."""
    pts = []
    for i, (ids, frac) in enumerate(sides):
        for j in range(len(ids) - 1):
            t = float(frac[j]); w = np.zeros(3); w[i] = 1.0 - t; w[(i + 1) % 3] = t
            pts.append((int(ids[j]), w))
    nT = np.cross(Vall[cs[1]] - Vall[cs[0]], Vall[cs[2]] - Vall[cs[0]])
    loop = Vall[[p[0] for p in pts]]
    area = 0.5 * np.linalg.norm(sum(np.cross(a, b) for a, b in zip(loop, np.roll(loop, -1, axis=0))))
    collapsed = area < COLLAPSE * 0.5 * np.linalg.norm(nT)      # the corners lie on one sharp curve: the sides run back and forth along it, no positively oriented triangulation exists
    dead = set()

    def ears(L):
        n = len(L); out = []
        for i in range(n):
            a, b, c = L[i - 1], L[i], L[(i + 1) % n]
            dom = np.array([pts[a][1], pts[b][1], pts[c][1]])
            dd = np.linalg.det(dom)
            if dd <= 1e-12 or (n > 3 and dd >= 1.0 - 1e-9):      # degenerate / wrong orientation, or an ear that would leave nothing but collinear points
                continue
            ids = [pts[a][0], pts[b][0], pts[c][0]]; p = Vall[ids]
            nn = np.cross(p[1] - p[0], p[2] - p[0])
            if not collapsed and nn @ nT <= 1e-12 * (nT @ nT):   # flipped image
                continue
            q = np.linalg.norm(nn) / max(((p[1] - p[0]) ** 2).sum() + ((p[2] - p[1]) ** 2).sum() + ((p[0] - p[2]) ** 2).sum(), 1e-300)
            out.append((-q, i, dom, ids))
        return sorted(out, key=lambda t: (t[0], t[1]))             # best image shape first, deterministic

    def solve(L):
        key = tuple(L)
        if key in dead:
            return None
        for _, i, dom, ids in ears(L):
            if len(L) == 3:
                return [(dom, ids)]
            rest = solve(L[:i] + L[i + 1:])
            if rest is not None:
                return [(dom, ids)] + rest
        dead.add(key)
        return None

    subs = solve(list(range(len(pts))))
    if subs is None:
        raise SharpBoundaryError('fine triangle %d (two or three boundary MAT edges): no triangulation of its polyline polygon without a flipped triangle' % f)
    return subs, collapsed


def read_features(path):
    """.mesh_features: [convex] / [concave] sections of 'v0 v1' surface-mesh edges -> (n, 2) array"""
    E = []
    for ln in open(path):
        ln = ln.strip()
        if ln and not ln.startswith('['):
            E.append([int(x) for x in ln.split()])
    return np.array(E, dtype=np.int64).reshape(-1, 2)


class SharpBoundary:
    def __init__(self, B, ms, features_path, surface_obj, log, skip_ids=(), tol=1e-3, max_ratio=4.0):
        self.log = log
        VO = np.ascontiguousarray(B.fineV[:, :3], dtype=np.float64)
        FO = np.ascontiguousarray(B.fineF, dtype=np.int64)
        nV, nF = len(VO), len(FO)
        diag = float(np.linalg.norm(VO.max(0) - VO.min(0)))
        self.VO0, self.FO0, self.diag = VO, FO, diag
        SV, _ = read_obj(surface_obj)
        S = read_features(features_path)
        if S.max() >= len(SV):
            raise SharpBoundaryError('%s: edge vertex %d but the surface mesh has %d vertices' % (features_path, S.max(), len(SV)))
        Sa, Sb = SV[S[:, 0]], SV[S[:, 1]]
        n = len(SV)
        sl = np.linalg.norm(Sb - Sa, axis=1)
        G = coo_matrix((np.r_[sl, sl], (np.r_[S[:, 0], S[:, 1]], np.r_[S[:, 1], S[:, 0]])), shape=(n, n)).tocsr()

        def seg_closest(P):
            best = np.full(len(P), np.inf); bi = np.zeros(len(P), int); bp = np.zeros((len(P), 3))
            for j in range(len(S)):
                ab = Sb[j] - Sa[j]
                t = np.clip(((P - Sa[j]) @ ab) / (ab @ ab), 0, 1)
                q = Sa[j] + t[:, None] * ab
                dd = np.linalg.norm(P - q, axis=1)
                u = dd < best
                best[u], bi[u], bp[u] = dd[u], j, q[u]
            return bp, bi, best

        # boundary MAT edges (struct type 2, without the pseudo boundary)
        ed = sorted({(min(ms.maEdges[el]), max(ms.maEdges[el])) for st in ms.structs if st.type == 2 and st.id not in skip_ids
                     for el in st.elements})
        ed = np.array(ed, dtype=np.int64).reshape(-1, 2)
        pa, ia, da = seg_closest(VO[ed[:, 0]])
        pb, ib, db = seg_closest(VO[ed[:, 1]])
        far = np.maximum(da, db) > tol * diag
        if far.any():
            raise SharpBoundaryError('%d of %d boundary MAT edges have an endpoint more than %g x diag from every sharp edge (max %.3g)'
                                     % (int(far.sum()), len(ed), tol, float(np.maximum(da, db).max() / diag)))
        # boundary edges that no fine triangle contains (1-D parts of the MAT): no sample or face can lie on them, so they get no polyline / fan;
        # the check above (both ends on a sharp edge) still holds for them
        onface = {(min(int(FO[f, c]), int(FO[f, (c + 1) % 3])), max(int(FO[f, c]), int(FO[f, (c + 1) % 3]))) for f in range(nF) for c in range(3)}
        has_face = np.array([(int(a), int(b)) in onface for a, b in ed], dtype=bool)
        self.n_faceless = int((~has_face).sum())
        ed, ia, ib = ed[has_face], ia[has_face], ib[has_face]
        ends = np.unique(S[np.r_[ia, ib]].ravel())
        row = {int(v): k for k, v in enumerate(ends)}
        D, pred = dijkstra(G, indices=ends, directed=False, return_predecessors=True)

        def vpath(u, w):
            p = [w]
            while p[-1] != u:
                p.append(int(pred[row[u], p[-1]]))
            return p[::-1]

        self.poly = {}      # (a, b) a < b -> (points (k+1, 3) from a to b, arc fraction (k+1,))
        ratios = []
        for k, (a, b) in enumerate(ed):
            A_, B_ = VO[a], VO[b]
            if ia[k] == ib[k]:
                pts = [A_, B_]
            else:
                best = None
                for u in S[ia[k]]:
                    for w in S[ib[k]]:
                        tot = np.linalg.norm(A_ - SV[u]) + D[row[int(u)], w] + np.linalg.norm(SV[w] - B_)
                        if not np.isfinite(tot):
                            continue
                        if best is None or tot < best[0]:
                            best = (tot, int(u), int(w))
                if best is None:
                    raise SharpBoundaryError('boundary MAT edge (%d, %d): its endpoints are on different sharp-edge networks' % (a, b))
                pts = [A_] + [SV[v] for v in vpath(best[1], best[2])] + [B_]
            keep = [0]
            for i in range(1, len(pts) - 1):
                if np.linalg.norm(pts[i] - pts[keep[-1]]) > DUP_TOL * diag and np.linalg.norm(pts[i] - pts[-1]) > DUP_TOL * diag:
                    keep.append(i)
            keep.append(len(pts) - 1)
            pts = np.array([pts[i] for i in keep])
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum = np.r_[0.0, np.cumsum(seg)]
            ratio = cum[-1] / max(np.linalg.norm(A_ - B_), 1e-30)
            if ratio > max_ratio:
                raise SharpBoundaryError('boundary MAT edge (%d, %d): sharp polyline %.2f x the chord (> %g): wrong path?' % (a, b, ratio, max_ratio))
            ratios.append(ratio)
            self.poly[(int(a), int(b))] = (pts, cum / cum[-1])
        # triangles on a boundary edge
        key2f = {}
        for f in range(nF):
            for c in range(3):
                x, y = int(FO[f, c]), int(FO[f, (c + 1) % 3])
                key2f.setdefault((min(x, y), max(x, y)), []).append(f)
        self.tri = {}       # f -> dict(ka, kb, kc positions in FO[f], edge, swap, fans: list of (corner ids), flip)
        fedges = {}         # fine triangle -> its boundary edges that have a polyline
        for e in self.poly:
            for f in key2f.get(e, []):
                fedges.setdefault(f, []).append(e)
        # edges of triangles with two or three boundary edges: two polylines that meet at a corner start with the same sharp vertex (the corner is a MAT
        # vertex a hair off the curve), which pinches the polygon of the triangle to zero width. Interior polyline points closer than SNAP_TOL x diag to
        # an end are dropped (that is 10 x below the tolerance the ends are matched to the sharp edges with).
        for f, es in fedges.items():
            if len(es) > 1:
                for e in es:
                    pts, frac = self.poly[e]
                    keep = [0] + [i for i in range(1, len(pts) - 1) if np.linalg.norm(pts[i] - pts[0]) > SNAP_TOL * diag and np.linalg.norm(pts[i] - pts[-1]) > SNAP_TOL * diag] + [len(pts) - 1]
                    if len(keep) < len(pts):
                        pts = pts[keep]; cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
                        self.poly[e] = (pts, cum / cum[-1])
        newV = []
        self.edge_pts = {}  # edge -> vertex ids along it (A, new..., B)
        for e, (pts, frac) in self.poly.items():
            ids = [e[0]] + [nV + len(newV) + i for i in range(len(pts) - 2)] + [e[1]]
            newV.extend(pts[1:-1])
            self.edge_pts[e] = ids
        Vall = np.vstack([VO, np.array(newV).reshape(-1, 3)])
        self.multi = {}     # f -> dict(subs=[(domain barycentrics (3, 3), vertex ids (3,))], inv, faces): triangles with two or three boundary edges
        for f, es in fedges.items():
            cs = [int(x) for x in FO[f]]
            if len(es) == 1:
                e = es[0]
                ka, kb = cs.index(e[0]), cs.index(e[1])
                kc = 3 - ka - kb
                self.tri[f] = dict(ka=ka, kb=kb, kc=kc, e=e, odd=((kb - ka) % 3) == 2)   # [A, B, C] is an odd permutation of the corners
            else:
                sides = []
                for i in range(3):
                    p, q = cs[i], cs[(i + 1) % 3]
                    e = (min(p, q), max(p, q))
                    if e in self.poly:
                        ids, frac = list(self.edge_pts[e]), self.poly[e][1]
                        if p != e[0]:
                            ids, frac = ids[::-1], 1.0 - frac[::-1]
                        sides.append((ids, frac))
                    else:
                        sides.append(([p, q], np.array([0.0, 1.0])))
                subs, collapsed = _split_triangle(f, cs, sides, Vall)
                self.multi[f] = dict(subs=subs, inv=[np.linalg.inv(dom) for dom, _ in subs], collapsed=collapsed)
        self.nV, self.nF, self.newV = nV, nF, np.array(newV).reshape(-1, 3)
        # refined mesh: the first fan triangle keeps the slot of the parent face, the others are appended
        FOr = [list(map(int, f)) for f in FO]
        self.parent = list(range(nF))          # refined face -> parent face
        self.fan0 = {}                         # parent face -> list of refined faces (fan order from A to B)
        for f, d in self.tri.items():
            ids = self.edge_pts[d['e']]
            C = int(FO[f, d['kc']])
            lst = []
            for j in range(len(ids) - 1):
                p, q = ids[j], ids[j + 1]
                tri = [q, p, C] if d['odd'] else [p, q, C]
                if j == 0:
                    FOr[f] = tri; lst.append(f)
                else:
                    FOr.append(tri); self.parent.append(f); lst.append(len(FOr) - 1)
            self.fan0[f] = lst
        for f, d in self.multi.items():          # the first sub-triangle keeps the slot of the parent face
            lst = []
            for j, (dom, ids) in enumerate(d['subs']):
                if j == 0:
                    FOr[f] = list(ids); lst.append(f)
                else:
                    FOr.append(list(ids)); self.parent.append(f); lst.append(len(FOr) - 1)
            d['faces'] = lst
        self.VO = np.vstack([VO, self.newV]) if len(self.newV) else VO.copy()
        self.FO = np.array(FOr, dtype=np.int64)
        self.parent = np.array(self.parent, dtype=np.int64)
        self.E = subdiv_unique_edges(self.FO)
        self.E0 = subdiv_unique_edges(FO)
        e0 = {(int(a), int(b)): i for i, (a, b) in enumerate(self.E0.tolist())}
        # refined edge -> input edge index (a polyline piece -> its chord edge, an unchanged edge -> itself, a spoke -> -1)
        piece = {}
        for e, ids in self.edge_pts.items():
            for j in range(len(ids) - 1):
                p, q = ids[j], ids[j + 1]
                piece[(min(p, q), max(p, q))] = e0[e]
        self.edge_to_orig = np.array([piece.get((int(a), int(b)), e0.get((int(a), int(b)), -1)) for a, b in self.E.tolist()], dtype=np.int64)
        r = np.array(ratios)
        log('[sharp_boundary] %d boundary MAT edges on the sharp edges of %s (%d edges): polyline / chord median %.3f p95 %.3f max %.3f; '
            '%d fine triangles fanned (%d with two or three boundary edges, subdivided, %d of them collapsed onto the sharp curve) into %d, %d polyline vertices added; %d faceless boundary edges without polyline'
            % (len(ed), surface_obj, len(S), np.median(r), np.percentile(r, 95), r.max(), len(self.tri) + len(self.multi), len(self.multi), sum(d['collapsed'] for d in self.multi.values()),
               len(self.FO) - nF + len(self.tri) + len(self.multi), len(self.newV), self.n_faceless))

    # ---- structs of the refined mesh (for the Projector)
    def refined_ms(self, ms):
        """copy of ms with the refined faces / sub-edges / new vertices carrying the ids of their parents"""
        m = copy.deepcopy(ms)
        m.faceIds = list(m.faceIds) + [list(m.faceIds[p]) for p in self.parent[self.nF:]]
        for e, ids in self.edge_pts.items():
            eid = ms.edgeIds.get(matstruct_edge_key(*e), [])
            for j in range(len(ids) - 1):
                m.edgeIds[matstruct_edge_key(ids[j], ids[j + 1])] = list(eid)
            for v in ids[1:-1]:
                while len(m.vertexIds) <= v:
                    m.vertexIds.append(set())
                m.vertexIds[v] |= set(eid)
        return m

    # ---- (face, bary) conversion
    def _fan_of(self, f, t):
        frac = self.poly[self.tri[f]['e']][1]
        j = np.clip(np.searchsorted(frac, t, side='right') - 1, 0, len(frac) - 2)
        return j, frac

    def to_refined(self, ff, fb):
        """input fine (face, bary) -> fan (face, bary), same position under phi"""
        ff = np.asarray(ff).copy(); fb = np.asarray(fb, dtype=np.float64).copy()
        for f, d in self.tri.items():
            idx = np.nonzero(ff == f)[0]
            if not len(idx):
                continue
            a, b, c = fb[idx, d['ka']], fb[idx, d['kb']], fb[idx, d['kc']]
            t = np.where(a + b > 1e-300, b / np.maximum(a + b, 1e-300), 0.0)
            j, frac = self._fan_of(f, t)
            u = (t - frac[j]) / (frac[j + 1] - frac[j])
            w = np.stack([(1 - c) * (1 - u), (1 - c) * u, c], 1)          # on (P_j, P_j+1, C)
            if d['odd']:
                w = w[:, [1, 0, 2]]                                       # triangle stored as (P_j+1, P_j, C)
            ff[idx] = np.array(self.fan0[f])[j]
            fb[idx] = w
        for f, d in self.multi.items():
            idx = np.nonzero(ff == f)[0]
            if not len(idx):
                continue
            lam = np.stack([fb[idx] @ iv for iv in d['inv']], 1)         # (n, sub-triangles, 3): coordinates in every sub-triangle
            k = lam.min(2).argmax(1)                                      # the sub-triangle that contains the point
            L = np.clip(lam[np.arange(len(idx)), k], 0.0, None)
            ff[idx] = np.array(d['faces'])[k]
            fb[idx] = L / L.sum(1, keepdims=True)
        return ff, fb

    def to_orig(self, ff, fb):
        """fan (face, bary) -> input fine (face, bary) (inverse of to_refined)"""
        ff = np.asarray(ff).copy(); fb = np.asarray(fb, dtype=np.float64).copy()
        par = np.where(ff >= 0, self.parent[np.maximum(ff, 0)], -1)
        for f, d in self.tri.items():
            idx = np.nonzero(par == f)[0]
            if not len(idx):
                continue
            pos = {r: j for j, r in enumerate(self.fan0[f])}
            j = np.array([pos[int(r)] for r in ff[idx]])
            frac = self.poly[d['e']][1]
            w = fb[idx][:, [1, 0, 2]] if d['odd'] else fb[idx]
            c = w[:, 2]; s = w[:, 0] + w[:, 1]
            u = np.where(s > 1e-300, w[:, 1] / np.maximum(s, 1e-300), 0.0)
            t = frac[j] + u * (frac[j + 1] - frac[j])
            nb = np.zeros((len(idx), 3))
            nb[:, d['ka']] = s * (1 - t); nb[:, d['kb']] = s * t; nb[:, d['kc']] = c
            ff[idx] = f; fb[idx] = nb
        for f, d in self.multi.items():
            idx = np.nonzero(par == f)[0]
            if not len(idx):
                continue
            pos = {r: j for j, r in enumerate(d['faces'])}
            k = [pos[int(r)] for r in ff[idx]]
            ff[idx] = f
            fb[idx] = np.einsum('nk,nkj->nj', fb[idx], np.stack([d['subs'][j][0] for j in k]))
        return ff, fb

    def edge_orig(self, edge_idx):
        """refined edge index (curve carriers) -> input edge index (-1 stays -1)"""
        e = np.asarray(edge_idx)
        return np.where(e >= 0, self.edge_to_orig[np.maximum(e, 0)], -1)

    def phi(self, ff, fb, R):
        """positions (n, 3) and radii (n,) of input fine (face, bary) under phi; R: input fine radii (nV,)"""
        f2, b2 = self.to_refined(ff, fb)
        Rn = np.zeros(len(self.VO)); Rn[:self.nV] = R
        for e, ids in self.edge_pts.items():
            frac = self.poly[e][1]
            Rn[ids[1:-1]] = R[e[0]] * (1 - frac[1:-1]) + R[e[1]] * frac[1:-1]
        T = self.FO[f2]
        return np.einsum('nk,nkd->nd', b2, self.VO[T]), np.einsum('nk,nk->n', b2, Rn[T])


def orig_views(sess, M, refiner):
    """(session view, relaxed mesh) in the INPUT fine-triangle terms: fineFace / fineBary converted back, edge carriers mapped to the
    input edges, origEdges = the input edges. The positions M.V stay (they lie on the sharp polylines)."""
    from subdiv_mesh import SUBDIV_CARRIER_EDGE, SUBDIV_CARRIER_FACE

    def conv(X):
        Y = X.copy()
        Y.fineFace, Y.fineBary = refiner.to_orig(X.fineFace, X.fineBary)
        Y.origEdges = refiner.E0
        ct = np.asarray(X.carrierType)
        ci = np.asarray(X.carrierIndex).copy()
        e = ct == SUBDIV_CARRIER_EDGE
        ci[e] = refiner.edge_orig(ci[e])
        f = ct == SUBDIV_CARRIER_FACE
        ci[f] = np.where(ci[f] >= 0, refiner.parent[np.maximum(ci[f], 0)], -1)
        Y.carrierIndex = ci
        return Y

    class _Sess:
        pass
    v = _Sess()
    v.__dict__.update(sess.__dict__)
    v.M = conv(sess.M)
    return v, conv(M)
