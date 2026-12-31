// This file is part of libigl, a simple c++ geometry processing library.
//
// Copyright (C) 2016 Alec Jacobson <alecjacobson@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla Public License
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at http://mozilla.org/MPL/2.0/.
#include "SSP_qslim_optimal_collapse_edge_callbacks.h"
#include "SSP_collapse_edge.h"       // SSP_rej_log_file()
#include "SSP_rejection_detail.h"    // QslimRejDetail, SSP_rej_get_collapse_num
#include <igl/collapse_edge.h>       // IGL_COLLAPSE_EDGE_NULL
#include <Eigen/LU>
#include <cstdio>
#include <cmath>
#include <vector>

static bool s_qslim_log_enabled = false;
void SSP_qslim_enable_log(bool enable) { s_qslim_log_enabled = enable; }

// ── Rejection diagnostics (always active, no macro gate) ─────────────────
// File is owned by SSP_collapse_edge.cpp; opened via SSP_rej_log_open() in main.
static int s_cost_n      = 0;  // total cost_fn calls
static int s_finite_n    = 0;  // calls where cost was finite before validity checks
static int s_flip_rej_n  = 0;  // rejected by Euclidean face flip
double g_euclid_quality = 0.2;
static int s_qual_rej_n  = 0;  // rejected by skinny triangle quality
static int s_passed_n    = 0;  // passed all checks (finite cost kept)
static int s_inf_logged  = 0;  // degenerate-quadric edges logged (file-scope for reset)

// Reset all counters so the exhaustion-full-diagnostic pass starts with fresh caps.
void SSP_qslim_reset_counters() {
    s_cost_n = s_finite_n = s_flip_rej_n = s_qual_rej_n = s_passed_n = s_inf_logged = 0;
}

std::function<int(int,int,Eigen::RowVectorXd&,const Eigen::MatrixXd&)> SSP_placement_hook;
void SSP_qslim_optimal_collapse_edge_callbacks(
  Eigen::MatrixXi & E,
  std::vector<std::tuple<Eigen::MatrixXd,Eigen::RowVectorXd,double> > &
    quadrics,
  int & v1,
  int & v2,
  const std::vector<std::vector<int>> & VF,
  decimate_cost_and_placement_func & cost_and_placement,
  decimate_pre_collapse_func       & pre_collapse,
  decimate_post_collapse_func      & post_collapse)
{
  using namespace igl;
  typedef std::tuple<Eigen::MatrixXd,Eigen::RowVectorXd,double> Quadric;

  cost_and_placement = [&quadrics,&v1,&v2,&VF](
    const int e,
    const Eigen::MatrixXd & V,
    const Eigen::MatrixXi & F,
    const Eigen::MatrixXi & E,
    const Eigen::VectorXi & /*EMAP*/,
    const Eigen::MatrixXi & /*EF*/,
    const Eigen::MatrixXi & /*EI*/,
    double & cost,
    Eigen::RowVectorXd & p)
  {
    // Combined quadric
    Quadric quadric_p = quadrics[E(e,0)] + quadrics[E(e,1)];
    // Quadric: p'Ap + 2b'p + c  ->  optimal: pA = -b
    const auto & A = std::get<0>(quadric_p);
    const auto & b = std::get<1>(quadric_p);
    const auto & c = std::get<2>(quadric_p);
    p    = -b * A.inverse();
    cost = p.dot(p*A) + 2*p.dot(b) + c;

    // Fall back to midpoint when the quadric is degenerate (NaN/Inf) or when
    // the cost is so small the bowl is too flat to trust the unconstrained minimum.
    static const double kFlatCostThreshold = 1e-5;
    bool used_midpoint = false;
    if (std::isinf(cost) || cost != cost || cost < kFlatCostThreshold)
    {
      used_midpoint = true;
      p    = 0.5 * (V.row(E(e,0)) + V.row(E(e,1)));
      cost = p.dot(p*A) + 2*p.dot(b) + c;
      if (std::isinf(cost) || cost != cost)
      {
        cost = std::numeric_limits<double>::infinity();
        p.setConstant(0);
      }
    }

    if (SSP_placement_hook && !std::isinf(cost) && cost == cost)
    {
      const int r = SSP_placement_hook(E(e,0), E(e,1), p, V);
      if (r == 1) { cost = std::numeric_limits<double>::infinity(); }
      else cost = p.dot(p*A) + 2*p.dot(b) + c;
    }
// [QSLIM-INF] — always active (not gated on s_qslim_log_enabled) so it fires
// during the initial cost pass too, where degenerate-quadric edges first become ∞.
    {
      Eigen::RowVectorXd va = V.row(E(e,0));
      Eigen::RowVectorXd vb = V.row(E(e,1));
      if (std::isinf(cost) && !std::isinf(va(0)) && !std::isinf(vb(0)))
      {
        ++s_inf_logged;
        FILE* lf = SSP_rej_log_file();
        if (lf && s_inf_logged <= 500)
          fprintf(lf,
            "[QSLIM-INF] #%d e=%d  v=(%d,%d)"
            "  va=(%.4g,%.4g,%.4g)  vb=(%.4g,%.4g,%.4g)\n",
            s_inf_logged, e, E(e,0), E(e,1),
            va(0), va(1), va(2),
            vb(0), vb(1), vb(2));
        if (s_inf_logged <= 20)
          fprintf(stderr,
            "[QSLIM-INF] #%d e=%d  v=(%d,%d)"
            "  va=(%.4g,%.4g,%.4g)  vb=(%.4g,%.4g,%.4g)\n",
            s_inf_logged, e, E(e,0), E(e,1),
            va(0), va(1), va(2),
            vb(0), vb(1), vb(2));
      }
    }
// #ifdef ML_QEM_LOG (MIDPOINT-FALLBACK / OOB blocks kept for future use — not active)
// #endif

    // ── Paper validity checks (Neural Subdivision, Hsueh-Ti et al. 2020) ────────
    // Skipped when --no-validity-checks is passed on the command line.
    // §4: Euclidean Face Flips  — dot(n_pre, n_post) > δ=0.2
    // §4: Skinny Triangles       — Q > 0.2 for all neighboring faces (Euclidean)
    // UV-domain checks (UV face flips, UV angle sum) are enforced in
    // SSP_collapse_edge.cpp after joint_lscm, where UV_post is available.
    ++s_cost_n;
    if (!std::isinf(cost) && SSP_validity_checks_enabled())
    {
      ++s_finite_n;
      const Eigen::Vector3d optPos(p(0), p(1), p(2));
      const int va = E(e,0), vb = E(e,1);
      const double kFlipDelta = 0.2;
      const double kQualThr   = g_euclid_quality;
      bool reject = false;
      bool reject_was_flip = false;
      int  reject_fi = -1;
      double reject_dot = 0.0, reject_q = 0.0;

      for (int side = 0; side < 2 && !reject; ++side)
      {
        const int mv  = (side == 0) ? va : vb;
        const int opp = (side == 0) ? vb : va;
        if (mv >= (int)VF.size()) continue;
        for (int fi : VF[mv])
        {
          if (fi < 0 || fi >= F.rows()) continue;
          if (F(fi,0)==IGL_COLLAPSE_EDGE_NULL &&
              F(fi,1)==IGL_COLLAPSE_EDGE_NULL &&
              F(fi,2)==IGL_COLLAPSE_EDGE_NULL) continue;
          const int fv0=F(fi,0), fv1=F(fi,1), fv2=F(fi,2);
          if (fv0==opp || fv1==opp || fv2==opp) continue;
          if (std::isinf(V(fv0,0))||std::isinf(V(fv1,0))||std::isinf(V(fv2,0))) continue;

          auto pt = [&](int v) -> Eigen::Vector3d {
            return (v == mv) ? optPos : Eigen::Vector3d(V(v,0), V(v,1), V(v,2));
          };
          Eigen::Vector3d q0=pt(fv0), q1=pt(fv1), q2=pt(fv2);
          Eigen::Vector3d o0(V(fv0,0),V(fv0,1),V(fv0,2));
          Eigen::Vector3d o1(V(fv1,0),V(fv1,1),V(fv1,2));
          Eigen::Vector3d o2(V(fv2,0),V(fv2,1),V(fv2,2));

          // Euclidean face flip
          Eigen::Vector3d nPre  = (o1-o0).cross(o2-o0);
          Eigen::Vector3d nPost = (q1-q0).cross(q2-q0);
          double lPre = nPre.norm(), lPost = nPost.norm();
          double dot_val = (lPre > 1e-30 && lPost > 1e-30)
                           ? nPre.dot(nPost) / (lPre * lPost) : 1.0;
          if (dot_val <= kFlipDelta)
          { reject = true; reject_was_flip = true; reject_fi = fi; reject_dot = dot_val; break; }

          // Skinny triangle
          double sl0=(q1-q0).squaredNorm(), sl1=(q2-q1).squaredNorm(), sl2=(q0-q2).squaredNorm();
          double denom = sl0+sl1+sl2;
          double qPost = (denom > 1e-30) ?
              2.0*std::sqrt(3.0)*(q1-q0).cross(q2-q0).norm()/denom : 0.0;
          if (qPost < kQualThr)
          { reject = true; reject_fi = fi; reject_q = qPost; break; }
        }
      }

      if (reject)
      {
        if (reject_was_flip) ++s_flip_rej_n; else ++s_qual_rej_n;
        FILE* lf = SSP_rej_log_file();
        const int total_rej = s_flip_rej_n + s_qual_rej_n;

        // Short summary line (always written, capped at 500)
        if (lf && total_rej <= 500)
          fprintf(lf, "[QSLIM-REJECT] reason=%-10s  e=%d  va=%d  vb=%d  fi=%d"
                  "  dot=%.4f  q=%.4f  cost_before=%.6g\n",
                  reject_was_flip ? "face_flip" : "quality",
                  e, va, vb, reject_fi, reject_dot, reject_q, cost);
        if (total_rej <= 10)
          fprintf(stderr, "[QSLIM-REJECT] reason=%-10s  e=%d  va=%d  vb=%d  fi=%d"
                  "  dot=%.4f  q=%.4f\n",
                  reject_was_flip ? "face_flip" : "quality",
                  e, va, vb, reject_fi, reject_dot, reject_q);

        // Detailed struct (capped at 200 to file; first 5 also to stderr)
        if (lf && total_rej <= 200)
        {
          // Recover the rejecting face's geometry — all vars are still in scope
          // from the loop above (fv0,fv1,fv2, nPre, nPost, reject_fi).
          // We need to re-find the face's vertex indices; reject_fi is valid.
          const int fv0 = F(reject_fi,0), fv1 = F(reject_fi,1), fv2 = F(reject_fi,2);

          QslimRejDetail d;
          d.collapse_num  = SSP_rej_get_collapse_num();
          d.edge          = e;
          d.va            = va; d.vb = vb;
          d.pos_va        = V.row(va);
          d.pos_vb        = V.row(vb);
          d.pos_opt       = p;   // still holds optPos (or zero if we set constant below)
          // Note: pos_opt filled BEFORE p.setConstant(0) below — order matters
          d.cost          = cost;
          d.used_midpoint = used_midpoint;
          d.is_flip       = reject_was_flip;
          d.reject_fi     = reject_fi;
          d.dot           = reject_dot;
          d.q             = reject_q;
          d.fv0 = fv0; d.fv1 = fv1; d.fv2 = fv2;
          d.fv0_3d = V.row(fv0);
          d.fv1_3d = V.row(fv1);
          d.fv2_3d = V.row(fv2);

          // Re-compute normals for the rejecting face so they're in the detail
          {
            Eigen::Vector3d o0(V(fv0,0),V(fv0,1),V(fv0,2));
            Eigen::Vector3d o1(V(fv1,0),V(fv1,1),V(fv1,2));
            Eigen::Vector3d o2(V(fv2,0),V(fv2,1),V(fv2,2));
            d.n_pre = (o1-o0).cross(o2-o0);
            // Post: replace mv with optPos
            auto pt = [&](int v) -> Eigen::Vector3d {
              return (v == va || v == vb)
                ? Eigen::Vector3d(p(0), p(1), p(2))
                : Eigen::Vector3d(V(v,0), V(v,1), V(v,2));
            };
            Eigen::Vector3d q0=pt(fv0), q1=pt(fv1), q2=pt(fv2);
            d.n_post = (q1-q0).cross(q2-q0);
          }

          // One-ring (raw face lists — includes dead/degenerate faces; reader can filter)
          if (va < (int)VF.size())
            for (int fi : VF[va]) d.ring_va.push_back(fi);
          if (vb < (int)VF.size())
            for (int fi : VF[vb]) d.ring_vb.push_back(fi);

          d.write(lf);
          if (total_rej <= 5) d.write(stderr);
        }

        cost = std::numeric_limits<double>::infinity();
        p.setConstant(0);
      }
      else
      {
        ++s_passed_n;
      }
    }
    // periodic summary to stderr
    if (s_cost_n % 500 == 0)
      fprintf(stderr, "[QSLIM-STATS] calls=%d  finite=%d  flip_rej=%d  qual_rej=%d  passed=%d\n",
              s_cost_n, s_finite_n, s_flip_rej_n, s_qual_rej_n, s_passed_n);
  };

  // Remember endpoints.
  pre_collapse = [&v1,&v2](
    const Eigen::MatrixXd &                             ,/*V*/
    const Eigen::MatrixXi &                             ,/*F*/
    const Eigen::MatrixXi & E                           ,
    const Eigen::VectorXi &                             ,/*EMAP*/
    const Eigen::MatrixXi &                             ,/*EF*/
    const Eigen::MatrixXi &                             ,/*EI*/
    const igl::min_heap< std::tuple<double,int,int> > &  ,/*Q*/
    const Eigen::VectorXi &                             ,/*EQ*/
    const Eigen::MatrixXd &                             ,/*C*/
    const int e)->bool
  {
    v1 = E(e,0);
    v2 = E(e,1);
    return true;
  };

  // Update quadric after collapse.
  post_collapse = [&v1,&v2,&quadrics](
      const Eigen::MatrixXd &                             ,/*V*/
      const Eigen::MatrixXi &                             ,/*F*/
      const Eigen::MatrixXi &                             ,/*E*/
      const Eigen::VectorXi &                             ,/*EMAP*/
      const Eigen::MatrixXi &                             ,/*EF*/
      const Eigen::MatrixXi &                             ,/*EI*/
      const igl::min_heap< std::tuple<double,int,int> > &  ,/*Q*/
      const Eigen::VectorXi &                             ,/*EQ*/
      const Eigen::MatrixXd &                             ,/*C*/
      const int                                           ,/*e*/
      const int                                           ,/*e1*/
      const int                                           ,/*e2*/
      const int                                           ,/*f1*/
      const int                                           ,/*f2*/
      const bool collapsed)->void
  {
    if (collapsed)
      quadrics[SSP_last_collapse_sv()] = quadrics[v1] + quadrics[v2];   // survivor may be the larger index (SSP_SWAP_ROLES)
  };
}
