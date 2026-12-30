#!/usr/bin/env python3
"""
analyze_rejection_log.py
Parses a collapse_rejections_*.txt log and prints a summary of LSCM-FAIL,
LSCM-DIAG, LINK-FAIL, QSLIM-REJECT, and UV-REJECT entries.

Usage:
    python analyze_rejection_log.py <log_file> [--ply-dir <joint_lscm_folder>]
"""

import re
import sys
import os
import argparse
from collections import Counter

# ── Descriptions for well-known failure reasons ──────────────────────────────
REASON_DESC = {
    "BAD_3D_QUAL(post_tri_q<0.3)": "post-collapse 3D triangles too degenerate",
    "NAN_UV":                       "UV solver produced NaN (DC solve likely singular)",
    "PRE_UV_FLIP":                  "pre-collapse UV already had negative-area faces",
    "POST_UV_FLIP":                 "post-collapse UV has negative-area faces",
    "PRE_UV_FOLD(angle_sum>2pi)":   "pre-collapse UV vertex angle sum exceeds 2π (fold-over)",
    "POST_UV_FOLD(angle_sum>2pi)":  "post-collapse UV fold-over",
    "PRE_UV_QUAL(<0.01)":           "pre-collapse UV triangles too degenerate",
    "POST_UV_QUAL(<0.01)":          "post-collapse UV triangles too degenerate",
    "EARLY_FAIL":                   "joint_lscm failed before the UV solve (3D quality OK)",
    "UNKNOWN":                      "unclassified failure",
}

CASE_DESC = {
    -1: "failed before case selection",
     0: "both endpoints interior",
     1: "one endpoint on boundary (double cover)",
     2: "both endpoints on seam boundary (double cover)",
}


def fmt(n):
    return f"{n:,}"


def col_widths(rows, headers):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    return widths


def print_table(headers, rows, indent=""):
    widths = col_widths(rows, headers)
    sep = "┼".join("─" * (w + 2) for w in widths)
    top = "┬".join("─" * (w + 2) for w in widths)
    bot = "┴".join("─" * (w + 2) for w in widths)
    mid = f"{indent}├{sep}┤"
    def row_line(cells):
        return indent + "│" + "│".join(f" {str(c):<{w}} " for c, w in zip(cells, widths)) + "│"
    print(f"{indent}┌{top}┐")
    print(row_line(headers))
    print(f"{indent}├{sep}┤")
    for i, row in enumerate(rows):
        print(row_line(row))
        if i < len(rows) - 1:
            print(mid)
    print(f"{indent}└{'┴'.join('─'*(w+2) for w in widths)}┘")


def parse(log_path):
    lscm_fail_cases   = Counter()   # case -> count
    lscm_diag_reasons = Counter()   # reason -> count
    link_fail_count   = 0
    qslim_reasons     = Counter()   # reason -> count
    uv_reject_count   = 0
    exhfull_summary   = None
    total_lines       = 0

    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            total_lines += 1
            line = line.rstrip()

            if "[LSCM-FAIL]" in line:
                m = re.search(r"case=(-?\d+)", line)
                case = int(m.group(1)) if m else None
                lscm_fail_cases[case] += 1

            elif "[LSCM-DIAG]" in line:
                m = re.search(r"reason=(\S+)", line)
                reason = m.group(1) if m else "UNKNOWN"
                lscm_diag_reasons[reason] += 1

            elif "[LINK-FAIL]" in line:
                link_fail_count += 1

            elif "[QSLIM-REJECT]" in line:
                m = re.search(r"reason=(\S+)", line)
                reason = m.group(1) if m else "unknown"
                qslim_reasons[reason] += 1

            elif "[UV-REJECT]" in line:
                uv_reject_count += 1

            elif "[EXHFULL-SUMMARY]" in line:
                exhfull_summary = line.strip()

    return {
        "lscm_fail_cases":   lscm_fail_cases,
        "lscm_diag_reasons": lscm_diag_reasons,
        "link_fail":         link_fail_count,
        "qslim_reasons":     qslim_reasons,
        "uv_reject":         uv_reject_count,
        "exhfull_summary":   exhfull_summary,
        "total_lines":       total_lines,
    }


def count_ply(ply_dir):
    if not ply_dir or not os.path.isdir(ply_dir):
        return None
    return sum(1 for f in os.listdir(ply_dir) if f.endswith(".ply"))


def print_report(stats, ply_dir=None):
    lscm_total  = sum(stats["lscm_fail_cases"].values())
    diag_total  = sum(stats["lscm_diag_reasons"].values())
    ply_count   = count_ply(ply_dir)
    qslim_total = sum(stats["qslim_reasons"].values())

    print()
    print("=" * 64)
    print("  Collapse Rejection Log — Summary")
    print("=" * 64)
    print(f"  Log lines parsed : {fmt(stats['total_lines'])}")
    print()

    # ── Top-level counts ─────────────────────────────────────────────
    ply_cell = fmt(ply_count) if ply_count is not None else "N/A (no --ply-dir)"
    rows = [
        ["[LSCM-FAIL] entries",    fmt(lscm_total)],
        ["[LSCM-DIAG] entries",    f"{fmt(diag_total)} (one per LSCM-FAIL)"],
        ["[LINK-FAIL] entries",    fmt(stats["link_fail"])],
        ["[QSLIM-REJECT] entries", fmt(qslim_total)],
        ["[UV-REJECT] entries",    fmt(stats["uv_reject"])],
        ["PLY files in joint_lscm/", ply_cell],
    ]
    print_table(["Category", "Count"], rows, indent="  ")

    # ── LSCM case breakdown ───────────────────────────────────────────
    if lscm_total > 0:
        print()
        print("  LSCM-FAIL case breakdown:")
        case_rows = []
        for case in sorted(stats["lscm_fail_cases"].keys(), key=lambda x: (x is None, x)):
            cnt  = stats["lscm_fail_cases"][case]
            desc = CASE_DESC.get(case, "unknown case")
            pct  = 100.0 * cnt / lscm_total
            case_rows.append([f"case={case}", fmt(cnt), f"{pct:.1f}%", desc])
        print_table(["Case", "Count", "%", "Description"], case_rows, indent="  ")

    # ── LSCM-DIAG reason breakdown ────────────────────────────────────
    if diag_total > 0:
        print()
        print("  LSCM-DIAG failure reason breakdown:")
        reason_rows = []
        for reason, cnt in sorted(stats["lscm_diag_reasons"].items(),
                                   key=lambda x: -x[1]):
            desc = REASON_DESC.get(reason, "")
            pct  = 100.0 * cnt / diag_total
            reason_rows.append([reason, fmt(cnt), f"{pct:.1f}%", desc])
        print_table(["Reason", "Count", "%", "Description"], reason_rows, indent="  ")

    # ── QSLIM-REJECT breakdown ────────────────────────────────────────
    if qslim_total > 0:
        print()
        print("  QSLIM-REJECT reason breakdown:")
        qrows = []
        for reason, cnt in sorted(stats["qslim_reasons"].items(), key=lambda x: -x[1]):
            pct = 100.0 * cnt / qslim_total
            qrows.append([reason, fmt(cnt), f"{pct:.1f}%"])
        print_table(["Reason", "Count", "%"], qrows, indent="  ")

    # ── EXHFULL summary ───────────────────────────────────────────────
    if stats["exhfull_summary"]:
        print()
        print("  Exhaustion full-diagnostic summary:")
        print(f"    {stats['exhfull_summary']}")

    print()
    print("=" * 64)
    print()


def main():
    ap = argparse.ArgumentParser(description="Summarise a collapse_rejections_*.txt log.")
    ap.add_argument("log_file", help="Path to the rejection log file")
    ap.add_argument("--ply-dir", default=None,
                    help="Path to joint_lscm/ folder to count saved PLY patches")
    args = ap.parse_args()

    if not os.path.isfile(args.log_file):
        print(f"Error: file not found: {args.log_file}", file=sys.stderr)
        sys.exit(1)

    # Auto-detect joint_lscm/ next to the log file if not given
    ply_dir = args.ply_dir
    if ply_dir is None:
        candidate = os.path.join(os.path.dirname(args.log_file), "joint_lscm")
        if os.path.isdir(candidate):
            ply_dir = candidate

    stats = parse(args.log_file)
    print_report(stats, ply_dir)


if __name__ == "__main__":
    main()
