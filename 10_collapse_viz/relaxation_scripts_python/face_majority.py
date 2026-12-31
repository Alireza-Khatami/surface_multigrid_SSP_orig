"""A coarse face is labelled with the sheet that most of its samples map to (c2f image), instead of the sheet of the fine face faceMap points at.
Used from coarse_subdiv_relax.py when ENABLED (run_relax.py --face_majority; OFF by default)."""
import numpy as np
from collections import Counter

ENABLED = False


def relabel_faces(cms, B, C, ms, log):
    fsheet = np.full(len(B.fineF), -1)
    for s in ms.structs:
        if s.type == 0:
            fsheet[np.asarray(s.elements, int)] = s.id
    S = C.S; Ft = np.asarray(S.F); cf = np.asarray(S.faceOrig); ff = np.asarray(C.fineFace)
    changed = 0; moved = 0
    for f in range(len(cms.faceIds)):
        vs = np.unique(Ft[cf == f].ravel()); vs = vs[ff[vs] >= 0]
        if not len(vs):
            continue
        cnt = Counter(fsheet[ff[vs]].tolist()); cnt.pop(-1, None)
        if not cnt:
            continue
        top, n = cnt.most_common(1)[0]
        if top not in cms.faceIds[f]:
            log('[face_majority] coarse face %d: label %s -> sheet %d (%d of %d samples)' % (f, sorted(cms.faceIds[f]), top, n, len(vs)))
            cms.faceIds[f] = [top]; changed += 1
    log('[face_majority] %d of %d coarse faces relabelled' % (changed, len(cms.faceIds)))
