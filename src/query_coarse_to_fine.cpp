#include "query_coarse_to_fine.h"
#include <iostream>
#include <atomic>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <limits>

void query_coarse_to_fine(
  const std::vector<single_collapse_data> & decInfo,
  const Eigen::VectorXi & IM,
  const std::vector<std::vector<int>> & decIM,
  const Eigen::VectorXi & IMF,
  const Eigen::VectorXi & faceSheetID,
  Eigen::MatrixXd & BC,
  Eigen::MatrixXi & BF,
  Eigen::VectorXi & FIdx,
  C2FQueryStats * stats)
{
  using namespace std;
  using namespace Eigen;
  bool verbose = false;

  int numQuery = BF.rows();
  int decLength = decInfo.size();

  VectorXi queryCounts(BC.rows());
  queryCounts.setZero();

  std::atomic<int> cnt_early_exit{0};
  std::atomic<int> cnt_sheet_fallback{0};
  std::atomic<int> cnt_sheet_miss{0};
  std::atomic<int> cnt_pre_row_miss{0};

  if (stats) {
    stats->steps.setZero(numQuery);
    stats->clamped.setZero(numQuery);
    stats->farOutside.setZero(numQuery);
    stats->maxNegBary.setZero(numQuery);
    stats->sumNegBary.setZero(numQuery);
    stats->maxSnapRel.setZero(numQuery);
    stats->minPostRelArea.setConstant(numQuery, std::numeric_limits<double>::infinity());
    stats->minPreRelArea.setConstant(numQuery, std::numeric_limits<double>::infinity());
    stats->maxAbsLogArea.setZero(numQuery);
    stats->sumLogArea.setZero(numQuery);
    stats->flippedSteps.setZero(numQuery);
  }

#ifdef SSP_LSCM_LOG
  fprintf(stderr,
    "[query_coarse_to_fine START]  queries=%d  decInfo.size=%zu\n",
    numQuery, decInfo.size());
#endif

  // convert BF vertex indices from V to VO (fine mesh indices)
  {
    for (int r=0; r<BF.rows(); r++)
      for (int c=0; c<BF.cols(); c++)
        BF(r,c) = IM(BF(r,c));
  }

  // convert FIdx face indices from V to VO
  {
    for (int ii=0; ii<FIdx.size(); ii++)
      FIdx(ii) = IMF(FIdx(ii));
  }

  igl::parallel_for(
    numQuery,
    [&verbose, &FIdx, &BC, &BF, &decIM, &decInfo, &queryCounts, &faceSheetID,
     &cnt_early_exit, &cnt_sheet_fallback, &cnt_sheet_miss, &cnt_pre_row_miss, stats](const int qIdx)
  {
#ifdef SSP_LSCM_LOG
    // Per-query log buffer — flushed atomically so parallel output doesn't interleave.
    std::ostringstream log;
#endif

    int dIdx = decInfo.size();
    int walk_steps = 0;
    int initial_FIdx = FIdx(qIdx);

#ifdef SSP_LSCM_LOG
    log << "[WALK-START] qIdx=" << qIdx
        << "  initial_FIdx=" << initial_FIdx
        << "  initial_BF=(" << BF(qIdx,0) << "," << BF(qIdx,1) << "," << BF(qIdx,2) << ")"
        << "  initial_BC=(" << BC(qIdx,0) << "," << BC(qIdx,1) << "," << BC(qIdx,2) << ")\n";
#endif

    while (true)
    {
      int queryFIdx = FIdx(qIdx);

      // find the next collapse index to process (newest one older than dIdx)
      vector<int> dIdxList = decIM[queryFIdx];
      bool if_find_dIdx = false;
      for (int ii=dIdxList.size()-1; ii>-1; ii--)
      {
        if (dIdx > dIdxList[ii])
        {
          dIdx = dIdxList[ii];
          if_find_dIdx = true;
          break;
        }
      }

      if (!if_find_dIdx)
      {
        ++cnt_early_exit;
#ifdef SSP_LSCM_LOG
        log << "[WALK-EXIT] qIdx=" << qIdx
            << "  steps=" << walk_steps
            << "  exit_FIdx=" << (int)FIdx(qIdx)
            << "  dIdx_at_exit=" << dIdx
            << "  final_BF=(" << BF(qIdx,0) << "," << BF(qIdx,1) << "," << BF(qIdx,2) << ")"
            << "  final_BC=(" << BC(qIdx,0) << "," << BC(qIdx,1) << "," << BC(qIdx,2) << ")"
            << "  decIM=[";
        for (int e : decIM[(int)FIdx(qIdx)]) log << e << " ";
        log << "]\n";
#endif
        break;
      }

      if (verbose)
        cout << "qIdx: " << qIdx << ", dIdx: " << dIdx << endl;

      // Route to the correct sheet for this face
      const SheetData * sd_ptr = nullptr;
      int sid = (FIdx(qIdx) < faceSheetID.size()) ? faceSheetID(FIdx(qIdx)) : 0;
      {
        for (auto & sd : decInfo[dIdx].sheets)
          if (sd.global_sheet_id == sid) { sd_ptr = &sd; break; }
        if (!sd_ptr && !decInfo[dIdx].sheets.empty()) {
          if (decInfo[dIdx].sheets.size() == 1) {
            // Manifold collapse: single sheet, [0] is always the right one.
            ++cnt_sheet_fallback;
#ifdef SSP_LSCM_LOG
            log << "[SHEET-FALLBACK] qIdx=" << qIdx
                << "  FIdx=" << (int)FIdx(qIdx)
                << "  face_sheet=" << sid
                << "  dIdx=" << dIdx
                << "  available_sheets=[";
            for (auto & s : decInfo[dIdx].sheets) log << s.global_sheet_id << " ";
            log << "]\n";
#endif
            sd_ptr = &decInfo[dIdx].sheets[0];
          } else {
            // Seam collapse: no SheetData matched this face's sheet.
            // Using a different sheet's UV would corrupt the sample — skip.
            ++cnt_sheet_miss;
#ifdef SSP_LSCM_LOG
            log << "[SHEET-MISS] qIdx=" << qIdx
                << "  FIdx=" << (int)FIdx(qIdx)
                << "  face_sheet=" << sid
                << "  dIdx=" << dIdx
                << "  available_sheets=[";
            for (auto & s : decInfo[dIdx].sheets) log << s.global_sheet_id << " ";
            log << "]\n";
#endif
          }
        }
      }
      if (!sd_ptr) continue;
      const SheetData & sd = *sd_ptr;

      // Find the row in FIdx_pre that matches the current face
      int pre_row = -1;
      {
        for (int r = 0; r < (int)sd.FIdx_pre.size(); r++)
          if (sd.FIdx_pre(r) == queryFIdx) { pre_row = r; break; }
        if (pre_row < 0) {
          ++cnt_pre_row_miss;
#ifdef SSP_LSCM_LOG
          log << "[PRE-ROW-MISS] qIdx=" << qIdx
              << "  FIdx=" << (int)FIdx(qIdx)
              << "  dIdx=" << dIdx
              << "  sd.sheet=" << sd.global_sheet_id
              << "  FIdx_pre.size=" << (int)sd.FIdx_pre.size()
              << "\n";
#endif
          continue;
        }
      }

      int v0 = sd.FUV_pre(pre_row, 0);
      int v1 = sd.FUV_pre(pre_row, 1);
      int v2 = sd.FUV_pre(pre_row, 2);
      // BC is on the face AFTER the collapse, which has the survivor b(0) in the
      // column where FUV_pre has the absorbed b(1). UV_post.row(b(1)) is still
      // b(1)'s pre-collapse UV, so read the survivor's row instead.
      // (10_collapse_viz/md_files/c2f_query_stale_uv_post.md)
      if (sd.b.size() >= 2) {
        if (v0 == sd.b(1)) v0 = sd.b(0);
        if (v1 == sd.b(1)) v1 = sd.b(0);
        if (v2 == sd.b(1)) v2 = sd.b(0);
      }

      // Project current BC into UV_post to get the query point
      VectorXd queryUV =
          BC(qIdx,0) * sd.UV_post.row(v0)
        + BC(qIdx,1) * sd.UV_post.row(v1)
        + BC(qIdx,2) * sd.UV_post.row(v2);

      Eigen::MatrixXd B;
      {
        compute_barycentric(queryUV, sd.UV_pre, sd.FUV_pre, B);
        if (verbose)
          cout << "B: \n" << B << endl;
      }

      // Pick the face in UV_pre whose barycentric coords are most "inside"
      VectorXd distToValid = -B.rowwise().minCoeff();
      double minD = 1.0;
      int idxToFUV = 0;
      for (int bb=0; bb<distToValid.size(); bb++)
      {
        if (distToValid(bb) < minD)
        {
          minD = distToValid(bb);
          idxToFUV = bb;
        }
      }

      // Clamp small negatives from numerical error
      const double negBary = -B.row(idxToFUV).minCoeff();  // > 0: outside the chosen triangle
      B(idxToFUV, 0) = max(0.0, B(idxToFUV, 0));
      B(idxToFUV, 1) = max(0.0, B(idxToFUV, 1));
      B(idxToFUV, 2) = max(0.0, B(idxToFUV, 2));
      B.row(idxToFUV) = B.row(idxToFUV).array() / B.row(idxToFUV).sum();

      if (stats) {
        ++stats->steps(qIdx);
        if (distToValid(idxToFUV) >= 1.0) ++stats->farOutside(qIdx);
        if (negBary > 1e-12) {
          ++stats->clamped(qIdx);
          stats->maxNegBary(qIdx) = max(stats->maxNegBary(qIdx), negBary);
          stats->sumNegBary(qIdx) += negBary;
          // Snap distance in the pre-collapse chart, relative to the triangle size.
          Eigen::Vector2d corner[3], snapped = Eigen::Vector2d::Zero();
          for (int c = 0; c < 3; c++) {
            corner[c] = sd.UV_pre.row(sd.FUV_pre(idxToFUV, c)).transpose().head<2>();
            snapped += B(idxToFUV, c) * corner[c];
          }
          const Eigen::Vector2d q2(queryUV(0), queryUV(1));
          const double edge = max({ (corner[1] - corner[0]).norm(), (corner[2] - corner[1]).norm(),
                                    (corner[0] - corner[2]).norm() });
          if (edge > 0)
            stats->maxSnapRel(qIdx) = max(stats->maxSnapRel(qIdx), (q2 - snapped).norm() / edge);
        }

        // Chart quality: post triangle (v0,v1,v2 in UV_post / V_post) and the pre
        // triangle the point lands in (row idxToFUV in UV_pre / V_pre).
        auto uv_area = [](const Eigen::MatrixXd & UV, int a, int b, int c) {
          return 0.5 * ((UV(b,0) - UV(a,0)) * (UV(c,1) - UV(a,1)) - (UV(c,0) - UV(a,0)) * (UV(b,1) - UV(a,1)));
        };
        auto area3 = [](const Eigen::MatrixXd & V, int a, int b, int c) {
          const Eigen::Vector3d A = V.row(a).head<3>().transpose(), Bv = V.row(b).head<3>().transpose(),
                                C = V.row(c).head<3>().transpose();
          return 0.5 * (Bv - A).cross(C - A).norm();
        };
        // orientation sign and mean |area| of a chart (UV, F)
        auto chart_ref = [&](const Eigen::MatrixXd & UV, const Eigen::MatrixXi & F, double & sigma, double & meanAbs) {
          double tot = 0.0, absSum = 0.0;
          for (int r = 0; r < F.rows(); r++) {
            const double a = uv_area(UV, F(r,0), F(r,1), F(r,2));
            tot += a; absSum += std::abs(a);
          }
          sigma = tot >= 0 ? 1.0 : -1.0;
          meanAbs = F.rows() ? absSum / F.rows() : 0.0;
        };
        const bool have3 = sd.V_pre.rows() == sd.UV_pre.rows() && sd.V_post.rows() == sd.UV_post.rows();
        double sPre, mPre, sPost, mPost;
        chart_ref(sd.UV_pre, sd.FUV_pre, sPre, mPre);
        chart_ref(sd.UV_post, sd.FUV_post, sPost, mPost);
        const int p0 = sd.FUV_pre(idxToFUV,0), p1 = sd.FUV_pre(idxToFUV,1), p2 = sd.FUV_pre(idxToFUV,2);
        const double aPost = uv_area(sd.UV_post, v0, v1, v2), aPre = uv_area(sd.UV_pre, p0, p1, p2);
        const double relPost = mPost > 0 ? sPost * aPost / mPost : 0.0;
        const double relPre  = mPre  > 0 ? sPre  * aPre  / mPre  : 0.0;
        stats->minPostRelArea(qIdx) = min(stats->minPostRelArea(qIdx), relPost);
        stats->minPreRelArea(qIdx)  = min(stats->minPreRelArea(qIdx), relPre);
        if (relPost <= 0 || relPre <= 0) ++stats->flippedSteps(qIdx);
        if (have3) {
          const double a3Post = area3(sd.V_post, v0, v1, v2), a3Pre = area3(sd.V_pre, p0, p1, p2);
          if (a3Post > 0 && a3Pre > 0 && aPost != 0 && aPre != 0) {
            const double step = std::log((a3Pre / std::abs(aPre)) / (a3Post / std::abs(aPost)));
            stats->sumLogArea(qIdx) += step;
            stats->maxAbsLogArea(qIdx) = max(stats->maxAbsLogArea(qIdx), std::abs(step));
          }
        }
      }

      int new_FIdx = sd.FIdx_pre(idxToFUV);
      int new_v0   = sd.subsetVIdx(sd.FUV_pre(idxToFUV,0));
      int new_v1   = sd.subsetVIdx(sd.FUV_pre(idxToFUV,1));
      int new_v2   = sd.subsetVIdx(sd.FUV_pre(idxToFUV,2));

#ifdef SSP_LSCM_LOG
      log << "[WALK-STEP] qIdx=" << qIdx
          << "  step=" << walk_steps
          << "  from_FIdx=" << queryFIdx
          << "  dIdx=" << dIdx
          << "  sheet=" << sd.global_sheet_id
          << "  uv_post_corner=(" << sd.UV_post.row(v0) << " | " << sd.UV_post.row(v1) << " | " << sd.UV_post.row(v2) << ")"
          << "  queryUV=(" << queryUV(0) << "," << queryUV(1) << ")"
          << "  best_row=" << idxToFUV
          << "  new_FIdx=" << new_FIdx
          << "  new_BF=(" << new_v0 << "," << new_v1 << "," << new_v2 << ")"
          << "  new_BC=(" << B(idxToFUV,0) << "," << B(idxToFUV,1) << "," << B(idxToFUV,2) << ")"
          << "\n";
#endif

      walk_steps++;
      BC.row(qIdx)  = B.row(idxToFUV);
      BF(qIdx, 0)   = new_v0;
      BF(qIdx, 1)   = new_v1;
      BF(qIdx, 2)   = new_v2;
      FIdx(qIdx)    = new_FIdx;
    }

#ifdef SSP_LSCM_LOG
    // Flush the entire per-query trace atomically
    fprintf(stderr, "%s", log.str().c_str());
#endif
  }, 1000);

#ifdef SSP_LSCM_LOG
  fprintf(stderr,
    "[query_coarse_to_fine SUMMARY]  queries=%d  early_exits=%d  "
    "sheet_fallbacks=%d  sheet_misses=%d  pre_row_misses=%d\n",
    numQuery, cnt_early_exit.load(), cnt_sheet_fallback.load(),
    cnt_sheet_miss.load(), cnt_pre_row_miss.load());
#endif

  if (verbose)
    cout << "finish query points\n";
}
