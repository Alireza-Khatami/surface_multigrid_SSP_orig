"""Optional, OFF by default (run_relax.py --sharp_endpoint_snap, needs --sharp_features; build_s2p.py --sharp_endpoint_snap must match): the end points of the boundary MAT edges are
moved onto the sharp edges of the surface before the polylines and the fans of sharp_boundary.py are built, so the refined fine MAT (relaxation target AND phi of the dataset spheres)
has every boundary vertex on the sharp feature. Radii unchanged. install() patches SharpBoundary.__init__ in this process; relaxation and build_s2p must both run with it (one map)."""
import copy
import numpy as np


def install():
    import sharp_boundary as SBm
    if getattr(SBm.SharpBoundary, "_snapped", False): return
    orig = SBm.SharpBoundary.__init__

    def init(self, B, ms, features_path, surface_obj, log, skip_ids=(), tol=1e-3, max_ratio=4.0):
        fv = np.array(B.fineV, copy=True); SV, _ = SBm.read_obj(surface_obj); SV = np.asarray(SV, float)[:, :3]; S = SBm.read_features(features_path)
        ed = {(min(ms.maEdges[el]), max(ms.maEdges[el])) for st in ms.structs if st.type == 2 and st.id not in skip_ids for el in st.elements}
        vs = np.unique(np.array(sorted(ed), dtype=np.int64).ravel()); P = fv[vs, :3].astype(float); Sa, Sb = SV[S[:, 0]], SV[S[:, 1]]
        best = np.full(len(P), np.inf); q = P.copy()
        for j in range(len(S)):
            ab = Sb[j] - Sa[j]; t = np.clip(((P - Sa[j]) @ ab) / (ab @ ab), 0, 1); c = Sa[j] + t[:, None] * ab; d = np.linalg.norm(P - c, axis=1); u = d < best; best[u] = d[u]; q[u] = c[u]
        diag = float(np.linalg.norm(fv[:, :3].max(0) - fv[:, :3].min(0))); far = best > tol * diag
        q[far] = P[far]      # farther than the tolerance of the original check: leave it (the original check raises)
        fv[vs, :3] = q.astype(fv.dtype); B2 = copy.copy(B); B2.fineV = fv
        log("[sharp_endpoint_snap] %d boundary MAT-edge end vertices moved onto the sharp edges: move max %.3g x diag, mean %.3g" % (len(vs), float(np.linalg.norm(q - P, axis=1).max() / diag), float(np.linalg.norm(q - P, axis=1).mean() / diag)))
        orig(self, B2, ms, features_path, surface_obj, log, skip_ids, tol, max_ratio)

    SBm.SharpBoundary.__init__ = init; SBm.SharpBoundary._snapped = True
