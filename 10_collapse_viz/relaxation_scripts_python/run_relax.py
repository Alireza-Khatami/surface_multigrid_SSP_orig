"""Run the explicit relaxation of the subdivided coarse mesh from a C++ run's
bundle (.c2f) and the fine .ma_struct, with the same flags as
collapse_viz_bin (main.cpp):

  python run_relax.py --bundle <run>/correspondence_<stem>.c2f \
      --matstruct_path <...>.ma_struct --output_dir <dir> \
      --coarse_subdiv_relax_method explicit [--coarse_subdiv_relax_no_new_folds] ...

--bundle / --matstruct_path default to ABC 00040057 decimated WITH validity checks
(output/relaxation_experiments/src_qslim200_valid) and its .ma_struct.

Relaxation flags (as in main.cpp):
  --coarse_subdiv_relax_method explicit   (ported from C++; C++ default: newton)
  --coarse_subdiv_relax_method momentum   Python-only: explicit + heavy-ball momentum (relax_momentum.py)
                                          --momentum_beta B (0.9), --momentum_no_restart
  --coarse_subdiv_relax_method implicit   Python-only: backward-Euler step, CG solve (relax_implicit.py)
                                          --implicit_tau T (10), --implicit_cg_tol (1e-8),
                                          --implicit_cg_max_iter (1000); symmetric graph only
  --coarse_subdiv_relax_per_face          hold vertices on coarse vertices / edges at their seeds
  --coarse_subdiv_relax_no_new_folds      no step may fold a triangle that is not folded
  --coarse_subdiv_relax_local_proj        newton only in C++ (only adds _local to the file name)
  --coarse_subdiv_relax_joint             newton only in C++ (makes the graph symmetric, adds _joint)
  --coarse_subdiv_relax_joint_solve       solve_project only in C++ (warning, adds _jointsolve)
  --explicit_lambda L                     default 0.5
  --explicit_max_iter N                   default 20000
  --explicit_tol T                        default 1e-7 (x diag)
  --explicit_global_proj                  global closest point projection (Python DEFAULT since
                                          2026-10-05; the C++ default is local)
  --explicit_local_proj                   local projection (the C++ default; Python-only flag)
  --explicit_directed_graph               curves pulled only by curve / junction neighbours (Python
                                          DEFAULT since 2026-10-11; the C++ default is symmetric)
  --explicit_symmetric_graph              two-sided mesh graph (the C++ default; Python-only flag;
                                          the implicit method always uses it)
  --coarse_subdiv_relax_weights W         uniform | cotan | meanvalue
  --n_coarse_subdiv_samples N             default 200000 (= the runs' --n_subdiv_samples)
  --subdiv_obj_max_verts N                default 2000000
Python-only extras:
  --stem S                  output stem (default: from the bundle name, correspondence_<stem>.c2f)
  --simplified_obj PATH     check the bundle's coarse mesh against this simplified_*.obj
  --log_every N             progress line every N iterations (C++: 100)
  --snapshot_iters a,b,...  OBJ snapshots at these iterations (C++: 1,10,100,1000,10000)
  --no_subdiv_objs          do not write coarse_subdiv_*.obj / coarse_subdiv_at_fine_pos_*.obj
  --description TEXT        written to experiment_config.txt
  --equal_area_levels K     equal-area mode (equal_area_refine.py): split the big coarse faces
                            (longest-edge bisection) into about |F| * 4^K faces of similar area
                            before the uniform subdivision (0 = off, the C++ behaviour)
  --equal_area_target A     same, with the target face area A given directly; 'min': the
                            smallest coarse face area
  --equal_area_samples N    split the largest face until the mesh has N vertices (no uniform
                            subdivision after it)
  --delaunay_flips          Delaunay edge flips on the subdivided mesh (delaunay_flip.py); seam /
                            boundary edges are never flipped
  --delaunay_scope S        sheet (default: also coarse edges inside a sheet) | face (only inside
                            one coarse face)
  (always written: coarse_subdiv_relaxed_<stem>.sdt, the relaxed coarse <-> fine correspondence
   in the collapse_viz_bin .sdt format; spec md_files/relaxations_md/coarse_subdiv_relaxed_sdt.md)
  --no_input_ply            do not write relax_input/*.ply (default: written, see relax_exports.py:
                            coarse mesh, equal-area refined mesh if on, subdivided mesh, its c2f
                            positions, and the relaxation input at the relaxer's initialization)
"""
import argparse
import dataclasses
import datetime
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import log_util  # noqa: E402
from bundle_io import load_bundle_flat  # noqa: E402
from c2f_walk import coarse_subdiv_c2f_build  # noqa: E402
from equal_area_refine import refine_from_args, target_arg, target_on  # noqa: E402
from relax_exports import export_relax_input  # noqa: E402
from sdt_io import export_relaxed_sdt, sliding_stats, sliding_text  # noqa: E402
from coarse_subdiv_relax import CoarseSubdivRelaxConfig, coarse_subdiv_relax_export, relaxed_obj_prefix  # noqa: E402
from matstruct import add_no_sheet_borders, load_matstruct  # noqa: E402
from obj_io import read_obj, write_obj  # noqa: E402
from projector import set_no_sheet_mode  # noqa: E402


# Default input of every experiment (2026-10-05): the decimation WITH validity checks and the
# struct gate (C++ run src_qslim200_valid: qslim to 200 faces, --validity-checks
# --mat_struct_check; it stops at 541 coarse faces) on ABC 00040057.
DEFAULT_SOURCE_RUN = 'src_qslim200_valid'
EXP_ROOT = os.path.normpath(os.path.join(HERE, '..', 'output', 'relaxation_experiments'))
DEFAULT_MS = ('D:/datasets/abc_full_10k/out_ABC_v6_knn_poission40_20_15_10/'
              '01_00040057_f8f78dbd17414efda75bc437_trimesh_000/mat/'
              'mat_01_00040057_f8f78dbd17414efda75bc437_trimesh_000.obj__2025-05-06_02_38_00.ma_struct')


def default_bundle(run=DEFAULT_SOURCE_RUN):
    import glob
    b = glob.glob(os.path.join(EXP_ROOT, run, 'correspondence_*.c2f'))
    return b[0] if b else None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bundle', default=default_bundle(),
                   help='default: the bundle of output/relaxation_experiments/%s (validity checks on)'
                   % DEFAULT_SOURCE_RUN)
    p.add_argument('--matstruct_path', default=DEFAULT_MS)
    p.add_argument('--output_dir', default='.')
    p.add_argument('--coarse_subdiv_relax_method', default='newton')
    p.add_argument('--coarse_subdiv_relax_per_face', action='store_true')
    p.add_argument('--coarse_subdiv_relax_no_new_folds', action='store_true')
    p.add_argument('--coarse_subdiv_relax_local_proj', action='store_true')
    p.add_argument('--coarse_subdiv_relax_joint', action='store_true')
    p.add_argument('--coarse_subdiv_relax_joint_solve', action='store_true')
    p.add_argument('--coarse_subdiv_relax_max_iter', type=int, default=-1)
    p.add_argument('--subdiv_relax_anchor_tol', type=float, default=3e-3)
    p.add_argument('--explicit_lambda', type=float, default=0.5)
    p.add_argument('--explicit_max_iter', type=int, default=20000)
    p.add_argument('--explicit_tol', type=float, default=1e-7)
    p.add_argument('--explicit_global_proj', action='store_true')  # the default; kept for the C++ flag set
    p.add_argument('--explicit_local_proj', action='store_true')
    p.add_argument('--explicit_directed_graph', action='store_true')  # the default; kept for the C++ flag set
    p.add_argument('--explicit_symmetric_graph', action='store_true')
    p.add_argument('--coarse_subdiv_relax_weights', default='uniform')
    p.add_argument('--n_coarse_subdiv_samples', type=int, default=200000)
    p.add_argument('--subdiv_obj_max_verts', type=int, default=2000000)
    p.add_argument('--stem', default=None)
    p.add_argument('--simplified_obj', default=None)
    p.add_argument('--log_every', type=int, default=100)
    p.add_argument('--snapshot_iters', default='1,10,100,1000,10000')
    p.add_argument('--no_subdiv_objs', action='store_true')
    p.add_argument('--description', default='')
    p.add_argument('--equal_area_levels', type=int, default=0)
    p.add_argument('--equal_area_target', type=target_arg, default=-1.0)
    p.add_argument('--equal_area_samples', type=int, default=0)
    p.add_argument('--delaunay_flips', action='store_true')
    p.add_argument('--momentum_beta', type=float, default=0.9)
    p.add_argument('--momentum_no_restart', action='store_true')
    p.add_argument('--implicit_tau', type=float, default=10.0)
    p.add_argument('--implicit_cg_tol', type=float, default=1e-8)
    p.add_argument('--implicit_cg_max_iter', type=int, default=1000)
    p.add_argument('--newton_cg_tol', type=float, default=1e-10)
    p.add_argument('--newton_cg_max_iter', type=int, default=20000)
    p.add_argument('--surface_mesh', default=None, help='surface mesh the MAT was computed from: validate the '
                   'interpolated radii after the relaxation (validate_radii.py); a failure fails the run')
    p.add_argument('--radii_tol_touch', type=float, default=1e-3)
    p.add_argument('--delaunay_scope', default='sheet', choices=['sheet', 'face'])
    p.add_argument('--no_input_ply', action='store_true')
    p.add_argument('--sharp_features', default=None, help='.mesh_features (MATStruct): project the samples of the boundary structs onto '
                   'the sharp polyline of the surface mesh instead of the MAT boundary chord (sharp_boundary.py); needs --sharp_surface')
    p.add_argument('--sharp_endpoint_snap', action='store_true', help='OFF by default; with --sharp_features: first move the end points of the boundary MAT edges onto the sharp edges (sharp_endpoint_snap.py); build_s2p.py needs the same flag')
    p.add_argument('--sharp_surface', default=None, help='the surface mesh the .mesh_features ids index (*_scaled_sf.obj), same frame as the MAT')
    p.add_argument('--inside_laplacian_push', default=None, metavar='SURFACE_OBJ', help='OFF by default. Push vertices whose candidate is outside the solid back inside along '
                   'a Laplacian choice of cell, folds allowed only in a band (inside_laplacian_push.py); the surface mesh the MAT was computed from')
    p.add_argument('--inside_laplacian_flip', action='store_true', help='with --inside_laplacian_push: flip the long edge of each degenerate face after the relaxation')
    p.add_argument('--boundary_margin_push', action='store_true', help='OFF by default. Push free sheet vertices away from the open boundary edges, the closer the more (exponential in the ORIGINAL distance, fixed once), clipped to the fine triangle (boundary_margin_push.py)')
    p.add_argument('--bmp_alpha', type=float, default=0.15, help='boundary_margin_push: push at distance 0, in median edges')
    p.add_argument('--bmp_lambda', type=float, default=1.0, help='boundary_margin_push: decay length of the exponential, in median edges')
    p.add_argument('--geometry_struct', action='store_true', help='OFF by default. Sheets, boundaries, seams and junctions come from the geometry of the fine mesh (geometry_struct.py), not from the .ma_struct labels.')
    p.add_argument('--face_majority', action='store_true', help='OFF by default. A coarse face is labelled with the sheet most of its samples map to (face_majority.py), not the sheet of its faceMap fine face.')
    p.add_argument('--struct_priority', action='store_true', help='OFF by default. A coarse vertex whose struct IDs (union over the merged fine '
                   'vertices) cover several types keeps only the IDs of the highest-priority type (junction, boundary, seam, sheet; struct_priority.py) '
                   'instead of raising on IDs that differ from its fine vertex')
    p.add_argument('--no_sheet_mode', default='sheet', choices=['sheet', 'fixed', 'global'],
                   help='samples with no sheet id (fine faces in no sheet): sheet = slide inside the no-sheet '
                   'faces only (default); fixed = never projected, kept at their seeds; global = project onto '
                   'all fine faces (old rule)')
    return p.parse_args(argv)


def bundle_stem(bundle):
    """correspondence_<stem>.c2f -> <stem>"""
    base = os.path.basename(bundle)
    stem = base[len('correspondence_'):] if base.startswith('correspondence_') else base
    return stem[:-4] if stem.endswith('.c2f') else stem


def build_c2f(B, a, ms=None):
    """Subdivided coarse mesh + c2f walk; with the equal-area mode, from the refined coarse
    mesh (--equal_area_samples N: split until N vertices, no uniform subdivision); with
    --delaunay_flips, Delaunay edge flips on the result (delaunay_flip.py; needs ms)."""
    samples = getattr(a, 'equal_area_samples', 0)
    R = refine_from_args(B.coarseV, B.coarseF, a.equal_area_levels, a.equal_area_target, samples)
    nTarget = samples if samples and samples > 0 else a.n_coarse_subdiv_samples
    C = coarse_subdiv_c2f_build(B, nTarget, refined=R)
    C.refined = R
    C.flipStats = None
    if getattr(a, 'delaunay_flips', False):
        if ms is None:
            raise SystemExit('--delaunay_flips needs the .ma_struct (build_c2f(B, a, ms))')
        from delaunay_flip import delaunay_flip
        C.Fbefore, C.faceOrigBefore = C.S.F.copy(), C.S.faceOrig.copy()  # for the before / after PLYs
        C.flipStats = delaunay_flip(C.S, B, ms, a.delaunay_scope)
    return C


def equal_area_text(a):
    flips = (', then Delaunay edge flips (scope %s)' % a.delaunay_scope) if getattr(a, 'delaunay_flips', False) else ''
    if getattr(a, 'equal_area_samples', 0) and a.equal_area_samples > 0:
        return 'on, largest face split until %d samples (no uniform subdivision)%s' % (a.equal_area_samples, flips)
    return _equal_area_text(a) + flips


def _equal_area_text(a):
    if a.equal_area_target == 'min':
        return 'on, target face area = the smallest coarse face area'
    if target_on(a.equal_area_target):
        return 'on, target face area %g' % a.equal_area_target
    if a.equal_area_levels > 0:
        return 'on, levels %d (about |F| x %d coarse faces of similar area)' % (a.equal_area_levels,
                                                                                 4 ** a.equal_area_levels)
    return 'off'


def config_from_args(a):
    c = CoarseSubdivRelaxConfig()
    c.method = a.coarse_subdiv_relax_method
    c.curveAnchorTol = a.subdiv_relax_anchor_tol
    c.maxIter = a.coarse_subdiv_relax_max_iter
    c.perCoarseFace = a.coarse_subdiv_relax_per_face
    c.noNewFolds = a.coarse_subdiv_relax_no_new_folds
    c.localProjection = a.coarse_subdiv_relax_local_proj
    c.jointPass = a.coarse_subdiv_relax_joint
    c.jointSolve = a.coarse_subdiv_relax_joint_solve
    c.explicitLambda = a.explicit_lambda
    c.explicitMaxIter = a.explicit_max_iter
    c.explicitTol = a.explicit_tol
    if a.explicit_global_proj and a.explicit_local_proj:
        raise SystemExit('--explicit_global_proj and --explicit_local_proj exclude each other')
    c.explicitGlobalProj = not a.explicit_local_proj  # global by default
    if a.explicit_directed_graph and a.explicit_symmetric_graph:
        raise SystemExit('--explicit_directed_graph and --explicit_symmetric_graph exclude each other')
    # directed by default; the implicit step needs the symmetric graph unless asked otherwise
    c.explicitDirected = a.explicit_directed_graph or not (a.explicit_symmetric_graph or c.method == 'implicit')
    c.weights = a.coarse_subdiv_relax_weights
    c.momentumBeta = a.momentum_beta
    c.momentumRestart = not a.momentum_no_restart
    c.implicitTau = a.implicit_tau
    c.implicitCgTol = a.implicit_cg_tol
    c.implicitCgMaxIter = a.implicit_cg_max_iter
    c.newtonCgTol = a.newton_cg_tol
    c.newtonCgMaxIter = a.newton_cg_max_iter
    c.logEvery = a.log_every
    c.snapshotIters = tuple(int(x) for x in a.snapshot_iters.split(',') if x.strip())
    return c


def write_clamp_csv(C, path):
    with open(path, 'w', newline='\n') as f:
        f.write('vid,mapped,steps,clamped_steps,far_steps,max_neg_bary,sum_neg_bary,max_snap_rel\n')
        for i in range(C.S.V.shape[0]):
            f.write('%d,%d,%d,%d,%d,%.9g,%.9g,%.9g\n' % (i, 1 if C.fineFace[i] >= 0 else 0, C.walkSteps[i],
                                                         C.clampedSteps[i], C.farSteps[i], C.maxNegBary[i],
                                                         C.sumNegBary[i], C.maxSnapRel[i]))


def main(argv=None):
    a = parse_args(argv)
    if a.face_majority:
        import face_majority
        face_majority.ENABLED = True
    if a.struct_priority:
        import struct_ids
        struct_ids.set_struct_priority(True)
    if a.inside_laplacian_push:
        import inside_laplacian_push
        inside_laplacian_push.install(a.inside_laplacian_push, a.matstruct_path, flip=a.inside_laplacian_flip)
    if a.boundary_margin_push:
        import boundary_margin_push
        boundary_margin_push.install(a.bmp_alpha, a.bmp_lambda)
    cfg = config_from_args(a)
    set_no_sheet_mode(a.no_sheet_mode)
    out_dir = a.output_dir
    os.makedirs(out_dir, exist_ok=True)
    stem = a.stem if a.stem is not None else bundle_stem(a.bundle)
    out = lambda prefix, ext: os.path.join(out_dir, prefix + stem + ext)
    objPath = out(relaxed_obj_prefix(cfg), '.obj')
    logPath = os.path.join(out_dir, 'run.log')
    logf = open(logPath, 'w', newline='\n')
    log_util.set_log_file(logf)
    log = log_util.log

    started = datetime.datetime.now()
    cmd = 'python ' + ' '.join([os.path.relpath(__file__)] + (argv if argv is not None else sys.argv[1:]))
    with open(os.path.join(out_dir, 'experiment_config.txt'), 'w', newline='\n') as f:
        f.write('experiment:   %s\n' % os.path.basename(os.path.normpath(out_dir)))
        f.write('description:  %s\n' % a.description)
        f.write('started:      %s\n' % started.strftime('%Y-%m-%d %H:%M:%S'))
        f.write('implementation: python (relaxation_scripts_python)\n')
        f.write('bundle:       %s\n' % a.bundle)
        f.write('matstruct:    %s\n' % a.matstruct_path)
        f.write('n_coarse_subdiv_samples: %d\n' % a.n_coarse_subdiv_samples)
        f.write('equal-area refinement: %s\n' % equal_area_text(a))
        f.write('input PLYs:   %s\n' % ('off' if a.no_input_ply else 'relax_input/ (coarse, equal-area if on, '
                                        'subdivided, c2f positions, relaxation input)'))
        f.write('relaxation:   method %s, lambda %g, max_iter %d, tol %g x diag, %s projection, %s graph, '
                '%s weights, no-new-folds %s, per coarse face %s\n'
                % (cfg.method, cfg.explicitLambda, cfg.explicitMaxIter, cfg.explicitTol,
                   'global' if cfg.explicitGlobalProj else 'local',
                   'directed' if cfg.explicitDirected and not cfg.jointPass else 'symmetric',
                   cfg.weights, 'on' if cfg.noNewFolds else 'off', 'on' if cfg.perCoarseFace else 'off'))
        f.write('no-sheet samples: %s\n' % {
            'sheet': 'sheet (no-sheet faces form one extra sheet; samples slide inside them only; '
                     'their unlabelled open edges form one pseudo boundary)',
            'fixed': 'fixed (no projection target; kept at their seeds)',
            'global': 'global (projected onto all fine faces)'}[a.no_sheet_mode])
        if cfg.method == 'momentum':
            f.write('method params: momentum beta %g, adaptive restart %s\n' % (cfg.momentumBeta, cfg.momentumRestart))
        if cfg.method == 'newton':
            f.write('method params: newton (C++ port), %s, tangent system by CG tol %g max %d, max %s iterations '
                    'per pass, %s projection\n'
                    % ('joint pass' if cfg.jointPass else 'curves then sheets (directed graph)', cfg.newtonCgTol,
                       cfg.newtonCgMaxIter, cfg.maxIter if cfg.maxIter > 0 else 100000,
                       'local' if cfg.localProjection else 'global'))
        if cfg.method == 'implicit':
            f.write('method params: implicit tau %g, CG tol %g, CG max %d iterations\n'
                    % (cfg.implicitTau, cfg.implicitCgTol, cfg.implicitCgMaxIter))
        f.write('output:       %s , log %s\n' % (out_dir, logPath))
        f.write('command:      %s\n' % cmd)

    t0 = time.perf_counter()
    B = load_bundle_flat(a.bundle)
    if a.simplified_obj:
        V, F = read_obj(a.simplified_obj)
        okF = F.shape == B.coarseF.shape and np.array_equal(F, B.coarseF)
        okV = V.shape == B.coarseV.shape and all(
            '%.15g' % x == '%.15g' % y for x, y in zip(V.ravel().tolist(), B.coarseV.ravel().tolist()))
        log('[run_relax] simplified mesh %s vs bundle coarse mesh: faces %s, vertices %s (15 digits)'
            % (a.simplified_obj, 'identical' if okF else 'DIFFER', 'identical' if okV else 'DIFFER'))
        if not (okF and okV):
            raise SystemExit('simplified mesh does not match the bundle')
    ms = load_matstruct(a.matstruct_path, B.fineV, B.fineF)
    if a.geometry_struct:
        import geometry_struct
        ms = geometry_struct.from_geometry(ms, B.fineF)
    C = build_c2f(B, a, ms)
    # sheet mode: unlabelled open edges of the no-sheet faces become one pseudo boundary
    # (after the c2f build, so the seeds do not depend on it)
    a.noSheetBorder = (-1, 0)
    if a.no_sheet_mode == 'sheet':
        a.noSheetBorder = add_no_sheet_borders(ms, B.fineF)
        log('[run_relax] no-sheet faces: %d unlabelled open edges -> pseudo boundary id %d'
            % (a.noSheetBorder[1], a.noSheetBorder[0]))
    refiner = None
    if a.sharp_endpoint_snap and not a.sharp_features:
        raise SystemExit('--sharp_endpoint_snap needs --sharp_features')
    if a.sharp_features:
        if not a.sharp_surface:
            raise SystemExit('--sharp_features needs --sharp_surface')
        from sharp_boundary import SharpBoundary
        if a.sharp_endpoint_snap:
            import sharp_endpoint_snap; sharp_endpoint_snap.install()
        refiner = SharpBoundary(B, ms, a.sharp_features, a.sharp_surface, log, skip_ids=(a.noSheetBorder[0],))
    # is the coarse -> fine map bijective? (check_c2f_bijective.py; diagnostic, never fails the run)
    bij, bijRef, bijFold = {}, None, None
    try:
        from check_c2f_bijective import bijectivity_stats
        from coarse_subdiv_relax import _fold_ref
        bijFold = _fold_ref(np.ascontiguousarray(C.S.V), np.ascontiguousarray(C.P),
                            np.ascontiguousarray(C.S.F, dtype=np.int64),
                            np.ascontiguousarray(C.S.faceOrig, dtype=np.int64), B.coarseF.shape[0])
        bij['seeds'], bijRef = bijectivity_stats(B, C, C.P, C.fineFace, C.fineBary, 'c2f seeds', log,
                                                 foldRef=bijFold)
    except Exception as e:  # noqa: BLE001
        log('[bijectivity] check failed: %s' % e)
    if not a.no_subdiv_objs and C.S.V.shape[0] <= a.subdiv_obj_max_verts:
        write_obj(out('coarse_subdiv_', '.obj'), C.S.V, C.S.F)
        write_obj(out('coarse_subdiv_at_fine_pos_', '.obj'), C.P, C.S.F)
        log('[coarse_subdiv] subdivided coarse mesh -> %s' % out('coarse_subdiv_', '.obj'))
        log('[coarse_subdiv] subdivided coarse mesh at fine correspondences -> %s' % out('coarse_subdiv_at_fine_pos_', '.obj'))
    write_clamp_csv(C, out('coarse_subdiv_c2f_clamp_', '.csv'))
    status = 0
    try:
        held = {}

        def on_rel(sess, rel):
            held['sess'] = sess
            if refiner is not None and not a.no_input_ply:
                log('[run_relax] relax_input PLYs are not written with --sharp_features')
            elif not a.no_input_ply:
                export_relax_input(os.path.join(out_dir, 'relax_input'), '_' + stem, B, C, sess, rel,
                                   'experiment %s' % os.path.basename(os.path.normpath(out_dir)))
        M, R, q0, q1 = coarse_subdiv_relax_export(B, C, ms, cfg, a.subdiv_obj_max_verts, objPath, log,
                                                  on_relaxer=on_rel, refiner=refiner)
        sess = held['sess']
        if refiner is not None:   # back to the input fine triangles for the .sdt and the statistics
            from sharp_boundary import orig_views
            sess, M = orig_views(sess, M, refiner)
        held['sess'] = sess
        # the relaxed correspondence in the collapse_viz_bin .sdt format (sdt_io.py)
        sdtPath = out('coarse_subdiv_relaxed_', '.sdt')
        nReq = a.equal_area_samples if a.equal_area_samples > 0 else a.n_coarse_subdiv_samples
        nb = export_relaxed_sdt(sdtPath, B, C, held['sess'], M, nReq)
        log('[run_relax] relaxed coarse <-> fine correspondence -> %s (%.1f MB)' % (sdtPath, nb / 1048576.0))
        slide = sliding_stats(B, held['sess'], M)
        if bijRef is not None:
            try:
                bij['relaxed'], _ = bijectivity_stats(B, C, M.V, M.fineFace, M.fineBary, 'relaxed', log,
                                                      ref=bijRef, foldRef=bijFold)
            except Exception as e:  # noqa: BLE001
                log('[bijectivity] check of the relaxed mesh failed: %s' % e)
        log('[run_relax] ' + sliding_text(slide))
        radii = None
        if a.surface_mesh:
            # interpolated radii vs the surface (touch, two contacts, bbox); raises on failure
            from validate_radii import validate
            radii = validate(sdtPath, a.matstruct_path, a.surface_mesh, B.fineF, a.radii_tol_touch)
        result = [
            '[relax_explicit] %s after %d iterations (last max move %.3g x diag) | move max %.3g mean %.3g (x diag) | '
            'folded %d -> %d, moves held back %d' % ('converged' if R.converged else 'NOT CONVERGED', R.itersSheet,
                                                     R.deltaSheet, R.maxMove, R.meanMove, R.foldedSeed,
                                                     R.foldedResult, R.foldReverts),
            'quality before -> after: edge CV %.4f -> %.4f | min angle p1 %.3f -> %.3f, p5 %.3f -> %.3f, median '
            '%.3f -> %.3f deg | degenerate %d -> %d | flipped vs seed %d'
            % (q0.edgeCV, q1.edgeCV, q0.p1, q1.p1, q0.p5, q1.p5, q0.median, q1.median, q0.degenerate,
               q1.degenerate, q1.flippedVsRef),
            sliding_text(slide)] + [
            'bijectivity (%s): %s | coincident %d, flipped triangles %d, degenerate %d, one-ring fold %d, wrap %d '
            'of %d sheet-interior vertices'
            % (k, 'locally bijective' if v['locally_bijective'] else 'NOT bijective', v['coincident_exact'],
               v['tri_flipped'], v['tri_degenerate'], v['onering_fold'], v['onering_wrap'], v['interior_vertices'])
            for k, v in bij.items()]
        res = dict(folder=os.path.basename(os.path.normpath(out_dir)), config=dataclasses.asdict(cfg),
                   equal_area=equal_area_text(a), n_subdiv_verts=int(C.S.V.shape[0]), flips=C.flipStats,
                   sliding=slide, radii=radii, bijectivity=bij,
                   n_subdiv_faces=int(C.S.F.shape[0]),
                   report=dataclasses.asdict(R), quality_before=dataclasses.asdict(q0),
                   quality_after=dataclasses.asdict(q1), seconds=time.perf_counter() - t0, relaxed_obj=objPath)
        with open(os.path.join(out_dir, 'results.json'), 'w') as f:
            json.dump(res, f, indent=1, default=float)
    except Exception as e:  # noqa: BLE001
        log('[run_relax] FAILED: %s' % e)
        result = ['FAILED: %s' % e]
        status = 1
    with open(os.path.join(out_dir, 'experiment_config.txt'), 'a', newline='\n') as f:
        f.write('finished:     %s (exit code %d, %.1f s)\n'
                % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), status, time.perf_counter() - t0))
        f.write('result lines:\n')
        nsb = getattr(a, 'noSheetBorder', (-1, 0))
        if nsb[1]:
            f.write('  no-sheet pseudo boundary: id %d, %d unlabelled open edges\n' % nsb)
        for s in result:
            f.write('  ' + s + '\n')
    log_util.set_log_file(None)
    logf.close()
    return status


if __name__ == '__main__':
    sys.exit(main())
