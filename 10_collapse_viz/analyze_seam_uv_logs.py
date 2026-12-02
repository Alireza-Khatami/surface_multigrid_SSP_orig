#!/usr/bin/env python3
"""
analyze_seam_uv_logs.py
Parses the two seam UV pinning-fix diagnostic logs produced by
10_collapse_viz (see md_files/seam_uv_pinning_fix.md and
md_files/seam_uv_consistency_findings.md) and prints the summary stats
used throughout that investigation:

  seam_uv_pinned_<stem>.txt      — [SEAM-PIN-PASS/FAIL/SKIP] lines from
                                    joint_lscm_seam_pinned() (joint_lscm_pinned.cpp)
  seam_uv_consistency_<stem>.txt — [SEAM-UV-MISMATCH] lines from the
                                    per-collapse cross-sheet UV consistency
                                    check in src/SSP_collapse_edge.cpp

Either log can be omitted (pass an empty string / omit the flag) if you only
have one of the two.

Usage:
    python analyze_seam_uv_logs.py --pinned <seam_uv_pinned_*.txt> \
                                    --consistency <seam_uv_consistency_*.txt>
    python analyze_seam_uv_logs.py --out-dir <dir> --stem <stem>
        # equivalent to --pinned <dir>/seam_uv_pinned_<stem>.txt
        #              --consistency <dir>/seam_uv_consistency_<stem>.txt
"""

import argparse
import os
import re
import sys
from collections import Counter, defaultdict

PASS_RE = re.compile(
    r"\[SEAM-PIN-PASS #(?P<idx>\d+)\] vi=(?P<vi>\d+) vj=(?P<vj>\d+)\s+"
    r"QCE_pre\(max=(?P<pre_max>[\d.]+) mean=(?P<pre_mean>[\d.]+)\)\s+"
    r"QCE_post\(max=(?P<post_max>[\d.]+) mean=(?P<post_mean>[\d.]+)\)"
)
FAIL_RE = re.compile(
    r"\[SEAM-PIN-FAIL #(?P<idx>\d+)\] vi=(?P<vi>\d+) vj=(?P<vj>\d+) "
    r"nFpre=(?P<nfpre>\d+) nFpost=(?P<nfpost>\d+) nV=(?P<nv>\d+) nan=(?P<nan>\d+)"
)
SKIP_RE = re.compile(r"\[SEAM-PIN-SKIP\]")

MISMATCH_RE = re.compile(
    r"\[SEAM-UV-MISMATCH\] collapse=#(?P<idx>\d+) e=\((?P<vi>\d+),(?P<vj>\d+)\) "
    r"point=(?P<point>\w+) sheet=(?P<sheet>\d+)\(sid=(?P<sid>-?\d+)\) "
    r"UV=\((?P<ux>[-\d.e+]+),(?P<uy>[-\d.e+]+)\)\s+"
    r"ref_sheet=(?P<ref_sheet>\d+)\(sid=(?P<ref_sid>-?\d+)\) "
    r"ref_UV=\((?P<rx>[-\d.e+]+),(?P<ry>[-\d.e+]+)\)\s+diff=(?P<diff>[\d.e+-]+)"
)

HIGH_DISTORTION_THRESHOLD = 3.0  # matches [DC-HIGH-DISTORTION] elsewhere in this codebase


def fmt(n):
    return f"{n:,}"


def pct(part, whole):
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def analyze_pinned(path):
    passes, fails, skips = [], [], 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = PASS_RE.search(line)
            if m:
                passes.append(m.groupdict())
                continue
            m = FAIL_RE.search(line)
            if m:
                fails.append(m.groupdict())
                continue
            if SKIP_RE.search(line):
                skips += 1

    total = len(passes) + len(fails) + skips
    print(f"\n=== seam_uv_pinned log: {path} ===")
    print(f"  total attempts : {fmt(total)}")
    print(f"  PASS           : {fmt(len(passes))}  ({pct(len(passes), total)})")
    print(f"  FAIL           : {fmt(len(fails))}  ({pct(len(fails), total)})")
    print(f"  SKIP           : {fmt(skips)}  ({pct(skips, total)})")

    distinct_collapses = len({p["idx"] for p in passes} | {p["idx"] for p in fails})
    print(f"  distinct collapses touched : {fmt(distinct_collapses)}")

    if fails:
        nan_fails = sum(1 for p in fails if p["nan"] == "1")
        nf = [int(p["nfpre"]) for p in fails] + [int(p["nfpost"]) for p in fails]
        print(f"  FAIL: nan=1 in {fmt(nan_fails)} / {fmt(len(fails))}")
        print(f"  FAIL: sheet face-count range nF=[{min(nf)}, {max(nf)}]")

    if passes:
        pre_max = [float(p["pre_max"]) for p in passes]
        post_max = [float(p["post_max"]) for p in passes]
        pre_mean = [float(p["pre_mean"]) for p in passes]
        post_mean = [float(p["post_mean"]) for p in passes]
        all_max = pre_max + post_max
        high = sum(1 for v in all_max if v > HIGH_DISTORTION_THRESHOLD)
        print(f"  PASS: QCE_pre  max  min/mean/max = "
              f"{min(pre_max):.3f} / {sum(pre_max)/len(pre_max):.3f} / {max(pre_max):.3f}")
        print(f"  PASS: QCE_post max  min/mean/max = "
              f"{min(post_max):.3f} / {sum(post_max)/len(post_max):.3f} / {max(post_max):.3f}")
        print(f"  PASS: QCE_pre  mean min/mean/max = "
              f"{min(pre_mean):.3f} / {sum(pre_mean)/len(pre_mean):.3f} / {max(pre_mean):.3f}")
        print(f"  PASS: entries with QCE max > {HIGH_DISTORTION_THRESHOLD} "
              f"(high-distortion): {fmt(high)} / {fmt(2*len(passes))}")

    return passes, fails


def analyze_consistency(path):
    entries = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = MISMATCH_RE.search(line)
            if m:
                entries.append(m.groupdict())

    print(f"\n=== seam_uv_consistency log: {path} ===")
    print(f"  total mismatch lines       : {fmt(len(entries))}")
    if not entries:
        print("  (no mismatches - every checked point agreed across sheets)")
        return entries

    distinct_collapses = len({e["idx"] for e in entries})
    print(f"  distinct collapses w/ mismatch : {fmt(distinct_collapses)}")

    by_point = Counter(e["point"] for e in entries)
    for point in sorted(by_point):
        print(f"  point={point:<3s} mismatches : {fmt(by_point[point])}")

    diffs = [float(e["diff"]) for e in entries]
    print(f"  diff min/mean/max          : "
          f"{min(diffs):.3e} / {sum(diffs)/len(diffs):.3e} / {max(diffs):.3e}")

    print(f"\n  --- top 5 worst mismatches ---")
    for e in sorted(entries, key=lambda e: float(e["diff"]), reverse=True)[:5]:
        print(f"  collapse=#{e['idx']} e=({e['vi']},{e['vj']}) point={e['point']}  "
              f"sheet={e['sheet']}(sid={e['sid']}) UV=({e['ux']},{e['uy']})  "
              f"ref_sheet={e['ref_sheet']}(sid={e['ref_sid']}) ref_UV=({e['rx']},{e['ry']})  "
              f"diff={float(e['diff']):.6e}")

    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pinned", default=None, help="path to seam_uv_pinned_<stem>.txt")
    ap.add_argument("--consistency", default=None, help="path to seam_uv_consistency_<stem>.txt")
    ap.add_argument("--out-dir", default=None, help="output dir (used with --stem)")
    ap.add_argument("--stem", default=None, help="mesh stem (used with --out-dir)")
    args = ap.parse_args()

    pinned_path = args.pinned
    consistency_path = args.consistency
    if args.out_dir and args.stem:
        pinned_path = pinned_path or os.path.join(args.out_dir, f"seam_uv_pinned_{args.stem}.txt")
        consistency_path = consistency_path or os.path.join(
            args.out_dir, f"seam_uv_consistency_{args.stem}.txt")

    if not pinned_path and not consistency_path:
        ap.error("give at least one of --pinned / --consistency (or --out-dir + --stem)")

    if pinned_path:
        if os.path.isfile(pinned_path):
            analyze_pinned(pinned_path)
        else:
            print(f"[skip] pinned log not found: {pinned_path}", file=sys.stderr)

    if consistency_path:
        if os.path.isfile(consistency_path):
            analyze_consistency(consistency_path)
        else:
            print(f"[skip] consistency log not found: {consistency_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
