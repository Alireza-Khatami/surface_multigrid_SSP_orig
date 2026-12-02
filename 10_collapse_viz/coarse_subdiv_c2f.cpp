#include "coarse_subdiv_c2f.h"
#include "subdiv_sample_tracker/subdiv_relax.h"  // subdiv_long_path

#include <query_coarse_to_fine.h>
#include <single_collapse_data.h>

#include <igl/writeOBJ.h>
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <vector>

using namespace Eigen;

// ---- globals from main.cpp ----
extern MatrixXd gV;
extern MatrixXd gVO;
extern MatrixXi gF;
extern MatrixXi gFO;
extern VectorXi gFaceSheetID;
extern std::vector<std::vector<int>> gDecIM;
extern std::vector<single_collapse_data> gDecInfo;

static void write_obj(const std::string & path, const MatrixXd & V, const MatrixXi & F, const char * what)
{
    if (!igl::writeOBJ(subdiv_long_path(path), V, F))
        fprintf(stderr, "[coarse_subdiv] writeOBJ failed: %s\n", path.c_str());
    else
        fprintf(stderr, "[coarse_subdiv] %s -> %s\n", what, path.c_str());
}

CoarseSubdivC2F coarse_subdiv_c2f_build(const CoarseMeshCompaction & cmc, int64_t nTarget)
{
    CoarseSubdivC2F C;
    C.S = build_subdiv_mesh(cmc.Vbase, cmc.Fout, nTarget);
    const SubdivMesh & S = C.S;
    const int n    = (int)S.V.rows();
    const int nDec = (int)gDecInfo.size();

    // One query per subdivided vertex on a coarse face: gF row + bary, with the
    // bary in the FUV_pre column order of the last collapse that touched the
    // face (what query_coarse_to_fine expects), or in gF order if no collapse did.
    std::vector<int> qVert;
    MatrixXd BC(n, 3);
    MatrixXi BF(n, 3);
    VectorXi FIdx(n);
    int nUnmatched = 0;
    for (int i = 0; i < n; ++i) {
        const int cf = S.fineFace[i];
        if (cf < 0) continue;
        const int fi = cmc.faceOrigIdx(cf);
        int cur[3];
        for (int c = 0; c < 3; ++c) cur[c] = cmc.newToOld(cmc.Fout(cf, c));

        int dIdx = -1;
        if (fi < (int)gDecIM.size())
            for (int k = (int)gDecIM[fi].size() - 1; k >= 0; --k)
                if (gDecIM[fi][k] < nDec) { dIdx = gDecIM[fi][k]; break; }

        const int q = (int)qVert.size();
        if (dIdx < 0) {
            for (int c = 0; c < 3; ++c) { BF(q, c) = cur[c]; BC(q, c) = S.fineBary(i, c); }
        } else {
            const int sid = fi < gFaceSheetID.size() ? gFaceSheetID(fi) : 0;
            const SheetData * sd = nullptr;
            for (const SheetData & s : gDecInfo[dIdx].sheets)
                if (s.global_sheet_id == sid) { sd = &s; break; }
            if (!sd && gDecInfo[dIdx].sheets.size() == 1) sd = &gDecInfo[dIdx].sheets[0];
            int row = -1;
            if (sd && sd->b.size() >= 2)
                for (int r = 0; r < (int)sd->FIdx_pre.size(); ++r)
                    if (sd->FIdx_pre(r) == fi) { row = r; break; }
            bool ok = row >= 0;
            if (ok) {
                // After collapse dIdx the face has the survivor where FUV_pre has the absorbed vertex.
                const int gs = sd->subsetVIdx(sd->b(0)), gd = sd->subsetVIdx(sd->b(1));
                for (int c = 0; c < 3 && ok; ++c) {
                    const int g = sd->subsetVIdx(sd->FUV_pre(row, c));
                    const int post = (g == gd) ? gs : g;
                    int k = 0;
                    while (k < 3 && cur[k] != post) ++k;
                    if (k == 3) { ok = false; break; }
                    BF(q, c) = g;
                    BC(q, c) = S.fineBary(i, k);
                }
            }
            if (!ok) { ++nUnmatched; continue; }
        }
        FIdx(q) = fi;
        qVert.push_back(i);
    }
    const int nq = (int)qVert.size();
    BC.conservativeResize(nq, 3);
    BF.conservativeResize(nq, 3);
    FIdx.conservativeResize(nq);

    // SSP never renumbers vertices or faces: identity maps.
    const VectorXi IM  = VectorXi::LinSpaced((int)gV.rows(), 0, (int)gV.rows() - 1);
    const VectorXi IMF = VectorXi::LinSpaced((int)gF.rows(), 0, (int)gF.rows() - 1);
    C2FQueryStats qs;
    query_coarse_to_fine(gDecInfo, IM, gDecIM, IMF, gFaceSheetID, BC, BF, FIdx, &qs);

    // Clamp statistics per subdivided vertex, and a summary.
    C.walkSteps.setZero(n);  C.clampedSteps.setZero(n); C.farSteps.setZero(n);
    C.maxNegBary.setZero(n); C.sumNegBary.setZero(n);   C.maxSnapRel.setZero(n);
    C.minPostRelArea.setZero(n); C.minPreRelArea.setZero(n); C.maxAbsLogArea.setZero(n);
    C.sumLogArea.setZero(n);     C.flippedSteps.setZero(n);
    {
        int64_t steps = 0, clamped = 0, far = 0, qClamped = 0;
        std::vector<double> neg, snap;
        for (int q = 0; q < nq; ++q) {
            const int i = qVert[q];
            C.walkSteps(i) = qs.steps(q);       C.clampedSteps(i) = qs.clamped(q); C.farSteps(i) = qs.farOutside(q);
            C.maxNegBary(i) = qs.maxNegBary(q); C.sumNegBary(i) = qs.sumNegBary(q); C.maxSnapRel(i) = qs.maxSnapRel(q);
            C.minPostRelArea(i) = std::isfinite(qs.minPostRelArea(q)) ? qs.minPostRelArea(q) : 1.0;
            C.minPreRelArea(i)  = std::isfinite(qs.minPreRelArea(q))  ? qs.minPreRelArea(q)  : 1.0;
            C.maxAbsLogArea(i) = qs.maxAbsLogArea(q); C.sumLogArea(i) = qs.sumLogArea(q);
            C.flippedSteps(i) = qs.flippedSteps(q);
            steps += qs.steps(q); clamped += qs.clamped(q); far += qs.farOutside(q);
            if (qs.clamped(q) > 0) { ++qClamped; neg.push_back(qs.maxNegBary(q)); snap.push_back(qs.maxSnapRel(q)); }
        }
        auto pct = [](std::vector<double> v, double p) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[(size_t)std::min<double>((double)v.size() - 1, p * v.size())];
        };
        fprintf(stderr,
            "[coarse_subdiv] c2f clamp: %d queries, %lld walk steps (%.1f per query); %lld steps clamped (%.2f%%), "
            "%lld far outside; %lld queries clamped at least once (%.1f%%); per clamped query, largest negative "
            "barycentric median %.3g p90 %.3g max %.3g, largest snap / triangle edge median %.3g p90 %.3g max %.3g\n",
            nq, (long long)steps, nq ? (double)steps / nq : 0.0, (long long)clamped,
            steps ? 100.0 * clamped / steps : 0.0, (long long)far, (long long)qClamped,
            nq ? 100.0 * qClamped / nq : 0.0, pct(neg, 0.5), pct(neg, 0.9), pct(neg, 1.0),
            pct(snap, 0.5), pct(snap, 0.9), pct(snap, 1.0));
    }

    // Fine positions; vertices not queried keep their coarse position.
    C.P = S.V;
    C.fineFace.assign(n, -1);
    C.fineBary = MatrixXd::Zero(n, 3);
    int nOffFace = 0;  // query ended with corners that are not its fine face's corners
    for (int q = 0; q < nq; ++q) {
        const int i = qVert[q];
        C.P.row(i) = BC(q, 0) * gVO.row(BF(q, 0)).leftCols(3)
                   + BC(q, 1) * gVO.row(BF(q, 1)).leftCols(3)
                   + BC(q, 2) * gVO.row(BF(q, 2)).leftCols(3);
        const bool onFace = FIdx(q) >= 0 && FIdx(q) < gFO.rows() &&
                            BF(q, 0) == gFO(FIdx(q), 0) && BF(q, 1) == gFO(FIdx(q), 1) && BF(q, 2) == gFO(FIdx(q), 2);
        if (!onFace) { ++nOffFace; continue; }
        C.fineFace[i] = FIdx(q);
        C.fineBary.row(i) = BC.row(q);
    }

    fprintf(stderr,
        "[coarse_subdiv] %d levels: |V| %lld -> %d, |F| %lld -> %lld (target %lld); "
        "%d mapped to fine, %d on no coarse face, %d unmatched, %d ended off their fine face\n",
        S.nLevels, (long long)cmc.Vbase.rows(), n, (long long)cmc.Fout.rows(), (long long)S.F.rows(),
        (long long)nTarget, nq, n - nq - nUnmatched, nUnmatched, nOffFace);
    return C;
}

void coarse_subdiv_c2f_write_clamp_csv(const CoarseSubdivC2F & C, const std::string & csvPath)
{
    FILE * f = fopen(subdiv_long_path(csvPath).c_str(), "w");
    if (!f) { fprintf(stderr, "[coarse_subdiv] cannot write %s\n", csvPath.c_str()); return; }
    fprintf(f, "vid,mapped,fine_face,steps,clamped_steps,far_steps,max_neg_bary,sum_neg_bary,max_snap_rel,"
               "min_post_rel_area,min_pre_rel_area,flipped_steps,max_abs_log_area,sum_log_area\n");
    for (int64_t i = 0; i < C.S.V.rows(); ++i)
        fprintf(f, "%lld,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%.9g,%.9g\n", (long long)i,
                C.fineFace[i] >= 0 ? 1 : 0, C.fineFace[i],
                C.walkSteps(i), C.clampedSteps(i), C.farSteps(i), C.maxNegBary(i), C.sumNegBary(i), C.maxSnapRel(i),
                C.minPostRelArea(i), C.minPreRelArea(i), C.flippedSteps(i), C.maxAbsLogArea(i), C.sumLogArea(i));
    fclose(f);
    fprintf(stderr, "[coarse_subdiv] c2f clamp statistics per vertex -> %s\n", csvPath.c_str());
}

void c2f_chart_diagnostics(const std::string & csvPath)
{
    FILE * f = fopen(subdiv_long_path(csvPath).c_str(), "w");
    if (!f) { fprintf(stderr, "[c2f charts] cannot write %s\n", csvPath.c_str()); return; }
    fprintf(f, "k,sheet,n_pre,n_post,flipped_pre,flipped_post,min_rel_pre,min_rel_post,"
               "max_abs_log_dist_pre,max_abs_log_dist_post\n");
    auto uv_area = [](const MatrixXd & UV, int a, int b, int c) {
        return 0.5 * ((UV(b, 0) - UV(a, 0)) * (UV(c, 1) - UV(a, 1)) - (UV(c, 0) - UV(a, 0)) * (UV(b, 1) - UV(a, 1)));
    };
    auto area3 = [](const MatrixXd & V, int a, int b, int c) {
        const Vector3d A = V.row(a).head<3>().transpose(), B = V.row(b).head<3>().transpose(),
                       Cc = V.row(c).head<3>().transpose();
        return 0.5 * (B - A).cross(Cc - A).norm();
    };
    // One chart (UV, F, V): flipped count, smallest rel area, largest |log area distortion|.
    auto chart = [&](const MatrixXd & UV, const MatrixXi & F, const MatrixXd & V,
                     int & flipped, double & minRel, double & maxDist) {
        flipped = 0; minRel = std::numeric_limits<double>::infinity(); maxDist = 0.0;
        if (F.rows() == 0) return;
        std::vector<double> a(F.rows()), a3(F.rows());
        double tot = 0.0, absSum = 0.0, uvSum = 0.0, s3 = 0.0;
        const bool have3 = V.rows() == UV.rows();
        for (int r = 0; r < F.rows(); ++r) {
            a[r] = uv_area(UV, F(r, 0), F(r, 1), F(r, 2));
            tot += a[r]; absSum += std::abs(a[r]);
            a3[r] = have3 ? area3(V, F(r, 0), F(r, 1), F(r, 2)) : 0.0;
            s3 += a3[r];
        }
        uvSum = absSum;
        const double sigma = tot >= 0 ? 1.0 : -1.0, mean = absSum / F.rows();
        for (int r = 0; r < F.rows(); ++r) {
            const double rel = mean > 0 ? sigma * a[r] / mean : 0.0;
            if (rel <= 0) ++flipped;
            minRel = std::min(minRel, rel);
            if (have3 && s3 > 0 && uvSum > 0 && a3[r] > 0 && a[r] != 0)
                maxDist = std::max(maxDist, std::abs(std::log((std::abs(a[r]) / uvSum) / (a3[r] / s3))));
        }
    };
    int64_t nCharts = 0, chartsFlippedPre = 0, chartsFlippedPost = 0, trisFlippedPre = 0, trisFlippedPost = 0;
    std::vector<double> distPost;
    for (size_t k = 0; k < gDecInfo.size(); ++k)
        for (const SheetData & sd : gDecInfo[k].sheets) {
            int fPre, fPost;
            double mPre, mPost, dPre, dPost;
            chart(sd.UV_pre, sd.FUV_pre, sd.V_pre, fPre, mPre, dPre);
            chart(sd.UV_post, sd.FUV_post, sd.V_post, fPost, mPost, dPost);
            fprintf(f, "%zu,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g\n", k, sd.global_sheet_id, (int)sd.FUV_pre.rows(),
                    (int)sd.FUV_post.rows(), fPre, fPost, mPre, mPost, dPre, dPost);
            ++nCharts;
            chartsFlippedPre += fPre > 0; chartsFlippedPost += fPost > 0;
            trisFlippedPre += fPre;       trisFlippedPost += fPost;
            distPost.push_back(dPost);
        }
    fclose(f);
    std::sort(distPost.begin(), distPost.end());
    auto pct = [&](double p) { return distPost.empty() ? 0.0 : distPost[(size_t)std::min<double>(distPost.size() - 1, p * distPost.size())]; };
    fprintf(stderr,
        "[c2f charts] %lld charts (%zu collapses): with a flipped/degenerate triangle: pre %lld, post %lld "
        "(triangles: pre %lld, post %lld); post-chart max |log area distortion|: median %.3g, p90 %.3g, max %.3g "
        "-> %s\n",
        (long long)nCharts, gDecInfo.size(), (long long)chartsFlippedPre, (long long)chartsFlippedPost,
        (long long)trisFlippedPre, (long long)trisFlippedPost, pct(0.5), pct(0.9), pct(1.0), csvPath.c_str());
}

void coarse_subdiv_c2f_write(const CoarseSubdivC2F & C, int64_t maxObjVerts,
                             const std::string & coarseObjPath, const std::string & fineObjPath)
{
    const int64_t n = C.S.V.rows();
    if (n > maxObjVerts) {
        fprintf(stderr, "[coarse_subdiv] skipping OBJs: %lld vertices > %lld\n", (long long)n, (long long)maxObjVerts);
        return;
    }
    write_obj(coarseObjPath, C.S.V, C.S.F, "subdivided coarse mesh");
    write_obj(fineObjPath,   C.P,   C.S.F, "subdivided coarse mesh at fine correspondences");
}
