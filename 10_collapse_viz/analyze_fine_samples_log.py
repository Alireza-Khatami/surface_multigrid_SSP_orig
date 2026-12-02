#!/usr/bin/env python3
"""
Analyze fine_samples_log.txt to determine whether UV drift is real.

Columns:
  0  collapse_idx
  1  fine_vertex_id
  2  vertex_in_new_face   (1 = one-hot preserved, 0 = one-hot lost)
  3  pre_bc0
  4  pre_bc1
  5  pre_bc2
  6  post_bc0
  7  post_bc1
  8  post_bc2
  9  expected_x
  10 expected_y
  11 expected_z
  12 actual_x
  13 actual_y
  14 actual_z
  15 drift
"""

import numpy as np
import sys
import os

LOG = os.path.join(os.path.dirname(__file__), "fine_samples_log.txt")

data = np.loadtxt(LOG, comments="#")
if data.ndim == 1:
    data = data[None, :]

ci          = data[:, 0].astype(int)
fv          = data[:, 1].astype(int)
in_face     = data[:, 2].astype(int)
pre_bc      = data[:, 3:6]
post_bc     = data[:, 6:9]
drift       = data[:, 15]

total       = len(data)
lost        = (in_face == 0)
kept        = (in_face == 1)

print("=" * 60)
print(f"Total vertex-sample remaps logged : {total}")
print(f"  one-hot preserved (in_face=1)   : {kept.sum()}")
print(f"  one-hot LOST      (in_face=0)   : {lost.sum()}  ({100*lost.sum()/total:.1f}%)")
print()

# --- drift analysis ---
print("--- Drift (|actual - expected| in 3D) ---")
print(f"  All remaps:  max={drift.max():.6f}  mean={drift.mean():.6f}  "
      f"nonzero(>1e-9)={( drift > 1e-9).sum()}")
print(f"  in_face=1 :  max={drift[kept].max():.6f}  mean={drift[kept].mean():.6f}")
if lost.sum():
    print(f"  in_face=0 :  max={drift[lost].max():.6f}  mean={drift[lost].mean():.6f}")
print()

# --- are in_face=1 remaps always zero drift? ---
kept_nonzero = kept & (drift > 1e-9)
print(f"in_face=1 but drift > 1e-9: {kept_nonzero.sum()} cases")
if kept_nonzero.sum():
    rows = data[kept_nonzero]
    print("  (first 5)")
    for r in rows[:5]:
        print(f"    ci={int(r[0])} fv={int(r[1])} drift={r[15]:.6f}")
print()

# --- are in_face=0 remaps always nonzero drift? ---
lost_zero = lost & (drift <= 1e-9)
print(f"in_face=0 but drift == 0  : {lost_zero.sum()} cases")
print()

# --- per-vertex: how many times does each vertex lose its one-hot? ---
if lost.sum():
    fv_lost = fv[lost]
    unique, counts = np.unique(fv_lost, return_counts=True)
    order = np.argsort(-counts)
    print("Top 10 vertices by one-hot-loss count:")
    for i in order[:10]:
        print(f"  fv={unique[i]}  lost {counts[i]} times")
    print()

# --- first vs last collapse where a given vertex loses one-hot ---
if lost.sum():
    fv_lost_ci = ci[lost]
    print(f"Collapses where loss occurs: min={fv_lost_ci.min()}  max={fv_lost_ci.max()}")
    print()

# --- drift accumulation: does drift grow across collapse index? ---
# bucket by collapse_idx in 10 equal bins
if lost.sum():
    ci_lost = ci[lost]
    drift_lost = drift[lost]
    bins = np.linspace(ci_lost.min(), ci_lost.max()+1, 11)
    print("Drift (in_face=0) vs collapse progress (10 bins):")
    for b in range(10):
        mask = (ci_lost >= bins[b]) & (ci_lost < bins[b+1])
        if mask.sum() == 0:
            continue
        print(f"  ci [{int(bins[b]):4d}-{int(bins[b+1]):4d}):  "
              f"n={mask.sum():4d}  max_drift={drift_lost[mask].max():.6f}  "
              f"mean_drift={drift_lost[mask].mean():.6f}")
    print()

# --- summary verdict ---
print("=" * 60)
print("VERDICT:")
if lost.sum() == 0:
    print("  No one-hot loss detected — drift is not an issue.")
elif drift[lost].max() < 1e-6:
    print("  One-hot is lost in some remaps, but drift is negligible (<1e-6).")
    print("  UV parametrization is tight enough; no fix needed.")
else:
    print(f"  One-hot is lost in {lost.sum()} remaps with max drift {drift[lost].max():.6f}.")
    print("  Drift IS real — the snap-back fix is warranted.")
print("=" * 60)
