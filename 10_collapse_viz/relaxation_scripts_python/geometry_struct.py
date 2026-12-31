"""Structure ids from the geometry of the fine mesh instead of the .ma_struct labels (run_relax.py --geometry_struct, OFF by default).

sheet     connected set of faces joined across edges with exactly 2 faces
boundary  edge with 1 face (or none: a faceless MAT edge)
seam      edge with 3 or more faces
junction  vertex where the number of curve edges is not 2, or where a boundary and a seam meet
Curve edges between two junctions (or a closed loop) form one curve id. Returns a MatStruct indexed like the fine mesh."""
import numpy as np

from log_util import log
from matstruct import MatStruct, MatStructEntry, matstruct_edge_key


def from_geometry(ms, FO):
    FO = np.asarray(FO, dtype=np.int64)
    nf = len(FO)
    out = MatStruct()
    out.nv, out.ne, out.nf = ms.nv, ms.ne, nf
    out.maEdges = list(ms.maEdges)
    out.hasStructSection = True
    ek = {}
    for f in range(nf):
        for c in range(3):
            ek.setdefault(matstruct_edge_key(FO[f, c], FO[f, (c + 1) % 3]), []).append(f)
    par = list(range(nf))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for fs in ek.values():
        if len(fs) == 2:
            par[find(fs[0])] = find(fs[1])
    comp = {}
    sheetOf = [comp.setdefault(find(f), len(comp)) for f in range(nf)]
    nextId = len(comp)
    for s in range(len(comp)):
        out.structs.append(MatStructEntry(id=s, type=0, elements=[f for f in range(nf) if sheetOf[f] == s]))
        out.structType[s] = 0
    curve = []   # (ma edge index, type 1 seam / 2 boundary)
    for i, (a, b) in enumerate(out.maEdges):
        n = len(ek.get(matstruct_edge_key(a, b), []))
        if n != 2:
            curve.append((i, 1 if n >= 3 else 2))
    inc = {}
    for i, t in curve:
        for v in out.maEdges[i]:
            inc.setdefault(v, []).append((i, t))
    junction = {v for v, l in inc.items() if len(l) != 2 or len({t for _, t in l}) > 1}
    seen = set()
    nCurve = 0

    def walk(i0, t, v0):
        chain, i, v = [], i0, v0
        while True:
            seen.add(i); chain.append(i)
            a, b = out.maEdges[i]; v = b if v == a else a
            if v in junction or v == v0:
                return chain
            nxt = [j for j, _ in inc[v] if j != i]
            if not nxt or nxt[0] in seen:
                return chain
            i = nxt[0]
    for v in sorted(junction):
        for i, t in inc[v]:
            if i in seen:
                continue
            chain = walk(i, t, v)
            out.structs.append(MatStructEntry(id=nextId, type=t, elements=chain)); out.structType[nextId] = t; nextId += 1; nCurve += 1
    for i, t in curve:
        if i in seen:
            continue
        a, _ = out.maEdges[i]
        chain = walk(i, t, a)
        out.structs.append(MatStructEntry(id=nextId, type=t, elements=chain)); out.structType[nextId] = t; nextId += 1; nCurve += 1
    for v in sorted(junction):
        out.structs.append(MatStructEntry(id=nextId, type=3, elements=[v])); out.structType[nextId] = 3; nextId += 1
    out.vertexIds = [set() for _ in range(out.nv)]
    out.faceIds = [[] for _ in range(nf)]
    for st in out.structs:
        for el in st.elements:
            if st.type == 0:
                out.faceIds[el].append(st.id)
                for c in range(3):
                    out.vertexIds[int(FO[el, c])].add(st.id)
            elif st.type in (1, 2):
                a, b = out.maEdges[el]
                out.vertexIds[a].add(st.id); out.vertexIds[b].add(st.id)
                out.edgeIds.setdefault(matstruct_edge_key(a, b), []).append(st.id)
            else:
                out.vertexIds[el].add(st.id)
    out.faceIds = [sorted(set(v)) for v in out.faceIds]
    out.edgeIds = {k: sorted(set(v)) for k, v in out.edgeIds.items()}
    out.nEdgesWithoutFace = sum(1 for i, _ in curve if matstruct_edge_key(*out.maEdges[i]) not in ek)
    log('[geometry_struct] %d sheets, %d curves (%d boundary edges, %d seam edges), %d junction vertices; labelled file had %d structs'
        % (len(comp), nCurve, sum(1 for _, t in curve if t == 2), sum(1 for _, t in curve if t == 1), len(junction), len(ms.structs)))
    return out
