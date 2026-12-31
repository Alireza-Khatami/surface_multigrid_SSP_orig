"""One structure type per coarse vertex, by priority: junction, boundary, seam, sheet.
Applied only to the coarse vertices whose IDs differ from the IDs of their fine vertex; the others are left as they are.

A coarse vertex carries the union of the struct IDs of the fine vertices merged into it
(struct_ids.coarse_matstruct). When that union covers several types (with the struct-ID gate
off a vertex can end up with the IDs of eight structures), it has no common place to project to.
With --struct_priority the vertex keeps only the IDs of the highest-priority type present.
Edge and face carriers are not touched.
"""
# .ma_struct type_id -> rank (lower = higher priority)
RANK = {3: 0, 2: 1, 1: 2, 0: 3}   # 3 junction, 2 boundary, 1 seam, 0 sheet
NAMES = {3: 'junction', 2: 'boundary', 1: 'seam', 0: 'sheet'}


def reduce_ids(ids, structType):
    """IDs of the highest-priority type in `ids`; ids of unknown type are dropped when a known type exists."""
    best = None
    for i in ids:
        t = structType.get(i, -1)
        if t in RANK and (best is None or RANK[t] < RANK[best]):
            best = t
    if best is None:
        return set(ids)
    return {i for i in ids if structType.get(i, -1) == best}


def apply_priority(cms, ms, vertices):
    """Reduce cms.vertexIds of `vertices` in place. Returns (n vertices changed, {winning type name: count})."""
    changed, wins = 0, {}
    for v in vertices:
        ids = cms.vertexIds[v]
        new = reduce_ids(ids, ms.structType)
        if new != ids:
            changed += 1
            t = NAMES.get(ms.structType.get(next(iter(new)), -1), '?') if new else '?'
            wins[t] = wins.get(t, 0) + 1
            cms.vertexIds[v] = new
    return changed, wins
