#include "SSP_collapse_edge.h"
#include "SSP_rejection_detail.h"   // UvFlipRejDetail, UvAngleRejDetail
#include <igl/edge_collapse_is_valid.h>
#ifdef SSP_SEAM_UV_PINNING
#include "joint_lscm_pinned.h"   // 10_collapse_viz-only; see md_files/seam_uv_pinning_fix.md
#endif
#include <always_try_never_care.h>
#include <vector>
#include <map>
#include <set>
#include <queue>
#include <sstream>
#include <cstdio>
#include <cmath>
#include <filesystem>

// ---- Seam-edge diagnostic log ----
// Call SSP_seam_log_open(path) once from main; all [SEAM-*] lines go there.
// Falls back to stderr if no file is open.
static FILE * s_seam_log = nullptr;
void SSP_seam_log_open(const char * path) {
  if (s_seam_log) fclose(s_seam_log);
  s_seam_log = path ? fopen(path, "w") : nullptr;
}
void SSP_seam_log_close() {
  if (s_seam_log) { fclose(s_seam_log); s_seam_log = nullptr; }
}

// ---- Seam UV-consistency diagnostic log ----
// See SSP_collapse_edge.h for what this checks.
static FILE * s_seam_uv_log = nullptr;
void SSP_seam_uv_log_open(const char * path) {
  if (s_seam_uv_log) fclose(s_seam_uv_log);
  s_seam_uv_log = path ? fopen(path, "w") : nullptr;
}
void SSP_seam_uv_log_close() {
  if (s_seam_uv_log) { fclose(s_seam_uv_log); s_seam_uv_log = nullptr; }
}
#define SEAM_UV_LOG(fmt, ...) fprintf(s_seam_uv_log ? s_seam_uv_log : stderr, fmt, __VA_ARGS__)

// ---- Validity checks toggle ----
static bool s_validity_checks = false;
void SSP_validity_checks_enable(bool e) { s_validity_checks = e; }
bool SSP_validity_checks_enabled()      { return s_validity_checks; }

// ---- Rejection log (UV + qslim cost rejections) ----
// Call SSP_rej_log_open(path) once from main (after out_dir is known).
// SSP_rej_log_file() is also used by SSP_qslim_optimal_collapse_edge_callbacks.
static FILE * s_rej_log = nullptr;
void SSP_rej_log_open(const char * path) {
  if (s_rej_log) fclose(s_rej_log);
  s_rej_log = path ? fopen(path, "w") : nullptr;
}
void SSP_rej_log_close() {
  if (s_rej_log) { fclose(s_rej_log); s_rej_log = nullptr; }
}
FILE * SSP_rej_log_file() { return s_rej_log; }
FILE * SSP_rej_log_swap(FILE * f) { FILE * old = s_rej_log; s_rej_log = f; return old; }
#define SEAM_LOG(fmt, ...) fprintf(s_seam_log ? s_seam_log : stderr, fmt, __VA_ARGS__)

// ---- UV rejection counters (file-scope so SSP_reset_uv_rej_caps() can reset them) ----
static int s_uv_flip_rej_count = 0;
static int s_angle_rej_count   = 0;
void SSP_reset_uv_rej_caps() { s_uv_flip_rej_count = 0; s_angle_rej_count = 0; }

// ---- LSCM failure debug output directory ----
// Set once from main via SSP_lscm_fail_dir_set(out_dir + "joint_lscm").
// PLY saves are capped at kMaxLscmPly to avoid flooding disk.
static std::string s_lscm_fail_dir;
static int s_lscm_ply_count = 0;
static constexpr int kMaxLscmPly = 60000;
void SSP_lscm_fail_dir_set(const std::string & dir) {
    s_lscm_fail_dir = dir;
    s_lscm_ply_count = 0;
}

void SSP_lscm_write_readme() {
    if (s_lscm_fail_dir.empty()) return;
    std::error_code ec;
    if (!std::filesystem::is_directory(s_lscm_fail_dir, ec)) return;

    const std::string path = s_lscm_fail_dir + "/README.txt";
    FILE* f = fopen(path.c_str(), "w");
    if (!f) return;

    fprintf(f,
"joint_lscm/  --  LSCM failure diagnostic patches\n"
"==================================================\n"
"\n"
"Each .ply file is the pre-collapse 3D one-ring patch that caused\n"
"joint_lscm() to return false for that edge.\n"
"\n"
"File naming:  collapse_<N>_sid_<SID>_vi_<VI>_vj_<VJ>_case_<C>.ply\n"
"\n"
"  N    --  Timeline marker: the most recent SUCCESSFUL collapse at the moment\n"
"           this failure occurred. It does NOT identify which collapse failed.\n"
"           The failed attempt has no number of its own because it never succeeded.\n"
"\n"
"           Example: collapse_1_sid_0_vi_1381_vj_1470_case_0.ply\n"
"             - Collapse #1 had just succeeded (ImGui counter shows 1).\n"
"             - The edge (vi=1381, vj=1470) on sheet 0 was then tried and\n"
"               rejected by joint_lscm. That failing edge's one-ring is what\n"
"               this PLY holds.\n"
"             - The PLY has nothing to do with collapse #1 geometrically.\n"
"\n"
"           N = -1 means the failure happened before ANY successful collapse\n"
"           (counter not yet set; these are very early-run failures).\n"
"\n"
"  SID  --  Local BFS sheet id of the failing edge's patch.\n"
"  VI   --  Global index of the surviving vertex (vi) of the failing edge.\n"
"  VJ   --  Global index of the absorbed vertex (vj) of the failing edge.\n"
"\n"
"  Cross-referencing with the rejection log:\n"
"    Each PLY maps exactly to one [LSCM-FAIL] line in the log:\n"
"      collapse_1_sid_0_vi_1381_vj_1470_case_0.ply\n"
"        <-->  [LSCM-FAIL] collapse=#1  sid=0  e=(1470,1381)  vi=1381  vj=1470  case=0\n"
"    The [LSCM-DIAG] line immediately after gives the failure reason.\n"
"\n"
"  IMPORTANT: the PLY content is the pre-collapse one-ring patch of the FAILING\n"
"  edge (vi, vj), not of collapse N. Open it in MeshLab to see the exact 3D\n"
"  geometry that joint_lscm could not handle.\n"
"\n"
"  C  --  LSCM case that was attempted when joint_lscm returned false:\n"
"\n"
"    case = -1   Failed BEFORE the case switch was reached.\n"
"                joint_lscm never chose a UV strategy.\n"
"                Sub-reasons (see [LSCM-DIAG] in the rejection log):\n"
"                  BAD_3D_QUAL        Post-collapse 3D triangles too degenerate\n"
"                                     (quality below --tri_quality_3d, default 0.3).\n"
"                                     Collapse creates a sliver.\n"
"                  EARLY_FAIL         Any other failure before the case switch.\n"
"\n"
"    case =  0   Both edge endpoints are INTERIOR vertices.\n"
"                Standard LSCM solve on the local one-ring patch.\n"
"\n"
"    case =  1   One endpoint is on the UV/seam BOUNDARY.\n"
"                Uses a double-cover reflection to handle the boundary.\n"
"\n"
"    case =  2   Both endpoints are on the UV/seam BOUNDARY (seam collapse).\n"
"                Uses a double-cover with the seam as the mirror axis.\n"
"\n"
"After-UV-solve failure reasons (case = 0 / 1 / 2)\n"
"Logged as [LSCM-DIAG] lines in the rejection log:\n"
"\n"
"  NAN_UV                      UV solver produced NaN (singular linear system;\n"
"                              common in case 2 double-cover solves).\n"
"  PRE_UV_FLIP                 Pre-collapse UV face has negative signed area\n"
"                              (< 1e-10). The patch was already flipped.\n"
"  POST_UV_FLIP                Post-collapse UV face has negative signed area.\n"
"                              The collapse would introduce a UV inversion.\n"
"  PRE_UV_FOLD(angle_sum>2pi)  Vertex angle sum in pre-collapse UV exceeds 2*pi\n"
"                              -- there is already a fold-over in the patch.\n"
"  POST_UV_FOLD(angle_sum>2pi) Same check on the post-collapse UV patch.\n"
"  PRE_UV_QUAL(<thr)           Pre-collapse UV triangle quality below --tri_quality_uv\n"
"                              (default 0.01, sliver). The label prints the value.\n"
"  POST_UV_QUAL(<thr)          Post-collapse UV triangle quality below --tri_quality_uv.\n"
"  UNKNOWN                     None of the above checks triggered.\n"
"                              Inspect the DC log for this collapse number.\n"
"\n"
"Run statistics\n"
"--------------\n"
"  PLY files saved : %d  (cap per run: %d)\n"
"  Failures beyond the cap are still logged in [LSCM-FAIL] / [LSCM-DIAG]\n"
"  lines in the rejection log -- only the PLY save is skipped.\n"
"\n"
"Related output files (same output directory)\n"
"  collapse_rejections_<mesh>.txt          Per-failure rejection log.\n"
"  dc_log_<mesh>.txt                       Double-cover solver diagnostics.\n"
"  exhausted_queue_full_rejections.log     Post-exhaustion diagnostic run.\n"
"\n"
"Statistical breakdown:\n"
"  python analyze_rejection_log.py collapse_rejections_<mesh>.txt\n",
        s_lscm_ply_count, kMaxLscmPly);

    fclose(f);
}

// ---- DC-fail snapshot (last sheet whose DC solve failed) ----
static DCFailSnap s_dc_fail_snap;
const DCFailSnap & SSP_get_dc_fail_snap()  { return s_dc_fail_snap; }
void              SSP_clear_dc_fail_snap() { s_dc_fail_snap = DCFailSnap{}; }

static BDSnap s_bd_snap;
const BDSnap & SSP_get_bd_snap()  { return s_bd_snap; }
void           SSP_clear_bd_snap() { s_bd_snap = BDSnap{}; }

// Last collapse survivor (smaller index) and absorbed (larger index) —
// set in the outer overload before kill_edge(e) destroys gE(e,*).
std::function<void(int,int)> SSP_merge_hook;
extern std::function<int(int,int,Eigen::RowVectorXd&,const Eigen::MatrixXd&)> SSP_placement_hook;
static int s_last_sv = -1;
static int s_last_dv = -1;
// Retry a NON-ACTIVE-FACE rejection with the endpoints' roles swapped (the larger index survives).
// Env SSP_SWAP_ROLES: unset/0 = off (default), 1 = all collapses, 2 = non-seam collapses only.
static bool g_swap_roles = false, g_swap_done = false;
static const int kSwapMode = getenv("SSP_SWAP_ROLES") ? atoi(getenv("SSP_SWAP_ROLES")) : 0;
int SSP_last_collapse_sv() { return s_last_sv; }
int SSP_last_collapse_dv() { return s_last_dv; }

// ============================================================
// Inner overload
// Performs per-sheet UV computation and VF-based topology update.
// EF/EI are left stale after the first collapse; only EMAP and E are maintained.
// ============================================================
bool SSP_collapse_edge(
  const int e,
  const Eigen::RowVectorXd & p,
  /*const*/ std::vector<int> & Nsv,
  const std::vector<int> & Nsf,
  /*const*/ std::vector<int> & Ndv,
  const std::vector<int> & Ndf,
  Eigen::MatrixXd & V,
  Eigen::MatrixXi & F,
  Eigen::MatrixXi & E,
  Eigen::VectorXi & EMAP,
  Eigen::MatrixXi & EF,
  Eigen::MatrixXi & EI,
  int & a_e1,
  int & a_e2,
  int & a_f1,
  int & a_f2,
  std::vector<single_collapse_data> & decInfo,
  std::vector<std::vector<int>> & decIM,
  single_collapse_data & data,
  Eigen::VectorXi & FIdx_onering_pre,
  const Eigen::VectorXi & faceSheetID,
  const std::vector<std::vector<int>> & VF,
  Eigen::VectorXi & EQ)
{
  using namespace Eigen;
  using namespace std;
  using namespace igl;

  if ((decInfo.size()+1) % 100000 == 0)
    fprintf(stderr, "#collapses: %zu\n", decInfo.size()+1);

  const bool swp = g_swap_roles;
  const int eflip = E(e,0) > E(e,1);
  const int dIsE0 = swp ? !eflip : eflip;  // 1: absorbed d is E(e,0)
  const int s = dIsE0 ? E(e,1) : E(e,0);
  const int d = dIsE0 ? E(e,0) : E(e,1);
  const int vi = s;
  const int vj = d;

  assert((swp || s < d) && "s should be less than d");
  if (SSP_placement_hook) { Eigen::RowVectorXd _pp = p; if (SSP_placement_hook(E(e,0), E(e,1), _pp, V) == 1) return false; }

  // Validity check.
  // Manifold edges (≤2 shared real faces): apply igl's link condition.
  // Non-manifold seam edges (>2 shared real faces): skip it — igl's check always
  // fails for seam edges because it expects exactly 2 shared vertices, but seam
  // edges have one per incident face.  The per-sheet LSCM loop below is the
  // correct validity gate for non-manifold topology.
  {
    const int _nOrig = (int)faceSheetID.size();
    auto _isnull = [&](int f) {
      return F(f,0)==IGL_COLLAPSE_EDGE_NULL && F(f,1)==IGL_COLLAPSE_EDGE_NULL
          && F(f,2)==IGL_COLLAPSE_EDGE_NULL; };
    set<int> _s;
    for (int f : Nsf) if (!_isnull(f) && f < _nOrig) _s.insert(f);
    int _sh = 0;
    for (int f : Ndf) if (!_isnull(f) && f < _nOrig && _s.count(f)) _sh++;

    if (_sh <= 2) {
      vector<int> Nsv_alec = Nsv;
      vector<int> Ndv_alec = Ndv;
      if (!igl::edge_collapse_is_valid(Nsv_alec, Ndv_alec)) {
        if (FILE* lf = SSP_rej_log_file())
          fprintf(lf, "[LINK-FAIL] collapse=#%d  e=(%d,%d)  vi=%d  vj=%d\n",
                  SSP_rej_get_collapse_num(), E(e,0), E(e,1), vi, vj);
        return false;
      }
    }
    // _sh > 2: seam edge — skip link condition, proceed to per-sheet loop.
  }

  const int m             = F.rows();
  const int infVtx        = (int)V.rows() - 1;
  const int numOrigFaces  = (int)faceSheetID.size();

  // ---- helpers ----

  auto null_face = [&](int f) -> bool {
    return F(f,0) == IGL_COLLAPSE_EDGE_NULL &&
           F(f,1) == IGL_COLLAPSE_EDGE_NULL &&
           F(f,2) == IGL_COLLAPSE_EDGE_NULL;
  };

  // fan_walk_local
  // Walks the face fan around 'center', ending at 'end_vtx', in face-adjacency order.
  // face_list = real faces of this sheet + adjacent infinity faces (for boundary detection).
  // Returns local indices via svIdx; infVtx maps to -1 (joint_lscm boundary sentinel).
  // Last element is always local(end_vtx) — required by joint_lscm.
  auto fan_walk_local = [&](
      const int center,
      const int end_vtx,
      const vector<int> & face_list,
      const VectorXi & svIdx) -> vector<int>
  {
    // Filter null faces; keep infinity faces (boundary detection)
    vector<int> faces;
    faces.reserve(face_list.size());
    for (int f : face_list)
      if (!null_face(f)) faces.push_back(f);
    if (faces.empty()) return {};

    const int sz = svIdx.size();
    auto to_local = [&](int gv) -> int {
      if (gv == infVtx) return -1;
      for (int i = 0; i < sz; i++)
        if (svIdx(i) == gv) return i;
      return -1;
    };

    // Count face appearances per neighbor to detect boundary vertices (count == 1)
    map<int,int> nb_count;
    for (int f : faces)
      for (int c = 0; c < 3; c++)
        if (F(f,c) != center) nb_count[F(f,c)]++;

    // Start vertex: boundary vertex != end_vtx; for closed fan pick CCW neighbor of end_vtx
    int start_vtx = -1;
    for (auto & kv : nb_count)
      if (kv.second == 1 && kv.first != end_vtx) { start_vtx = kv.first; break; }

#ifdef SSP_LSCM_LOG
    // [fan_walk DEBUG] fire whenever infVtx appears in the face list (= open fan).
    if (nb_count.count(infVtx)) {
      const char * method = (start_vtx != -1) ? "count-1" : "closed-fallback";
      fprintf(stderr,
        "[fan_walk OPEN] center=%d end=%d  infVtx_count=%d  "
        "start_method=%s  start=%d%s\n",
        center, end_vtx, nb_count.at(infVtx), method, start_vtx,
        (start_vtx == infVtx) ? " *** INF-AS-START ***" : "");
      fprintf(stderr, "  nb count-1 (excl end=%d): [", end_vtx);
      for (auto & kv : nb_count)
        if (kv.second == 1 && kv.first != end_vtx)
          fprintf(stderr, "%d%s ", kv.first, kv.first == infVtx ? "(INF)" : "");
      fprintf(stderr, "]\n");
    }
#endif

    if (start_vtx == -1) {
      // Closed fan: pick third vertex of any face containing (center, end_vtx)
      for (int f : faces) {
        bool hc = false, he = false;
        for (int c = 0; c < 3; c++) {
          if (F(f,c) == center)  hc = true;
          if (F(f,c) == end_vtx) he = true;
        }
        if (!hc || !he) continue;
        for (int c = 0; c < 3; c++) {
          int v = F(f,c);
          if (v != center && v != end_vtx) { start_vtx = v; break; }
        }
        if (start_vtx != -1) break;
      }
    }
    if (start_vtx == -1) return {};

    // Walk: start_vtx → … → end_vtx (one step per face)
    vector<int> walk;
    walk.push_back(start_vtx);
    int prev_f = -1, cur = start_vtx;
    const int max_steps = (int)faces.size() + 2;

    for (int step = 0; step < max_steps && cur != end_vtx; step++) {
      int next_v = -1, next_f = -1;
      for (int f : faces) {
        if (f == prev_f) continue;
        bool hc = false, hcur = false;
        for (int c = 0; c < 3; c++) {
          if (F(f,c) == center) hc   = true;
          if (F(f,c) == cur)    hcur = true;
        }
        if (!hc || !hcur) continue;
        for (int c = 0; c < 3; c++) {
          int v = F(f,c);
          if (v != center && v != cur) { next_v = v; break; }
        }
        next_f = f;
        break;
      }
      if (next_f == -1) break;  // boundary dead-end
      prev_f = next_f;
      cur    = next_v;
      walk.push_back(cur);
    }

    vector<int> result;
    result.reserve(walk.size());
    for (int gv : walk) result.push_back(to_local(gv));

#ifdef SSP_LSCM_LOG
    if (nb_count.count(infVtx)) {
      fprintf(stderr, "  walk result (local): [");
      for (int v : result) fprintf(stderr, "%d,", v);
      int inf_pos = -1;
      for (int i = 0; i < (int)result.size(); i++)
        if (result[i] == -1) { inf_pos = i; break; }
      fprintf(stderr, "]  -1 at pos %d / %d\n", inf_pos, (int)result.size());
    }
#endif

    return result;
  };
  // ---- end fan_walk_local ----

  // ---- Local BFS sheet detection ----
  // Collect all real one-ring faces from both endpoints.
  vector<int> onering_vec;
  {
    set<int> tmp;
    for (int f : Nsf) if (!null_face(f) && f < numOrigFaces) tmp.insert(f);
    for (int f : Ndf) if (!null_face(f) && f < numOrigFaces) tmp.insert(f);
    onering_vec.assign(tmp.begin(), tmp.end());
  }

  // Build local edge → one-ring face list for BFS traversal.
  map<pair<int,int>, vector<int>> edge_local_faces;
  for (int f : onering_vec) {
    for (int k = 0; k < 3; k++) {
      int va = F(f,k), vb = F(f,(k+1)%3);
      if (va > vb) swap(va, vb);
      edge_local_faces[{va,vb}].push_back(f);
    }
  }

  // BFS: assign local sheet IDs; cross only edges whose current global valence == 2.
  // Global valence = number of live real faces containing the edge (via VF adjacency).
  map<int,int> face_localSheetID;
  int localSheetCount = 0;
  for (int seed : onering_vec) {
    if (face_localSheetID.count(seed)) continue;
    queue<int> bfsQ;
    bfsQ.push(seed);
    face_localSheetID[seed] = localSheetCount;
    while (!bfsQ.empty()) {
      int cur = bfsQ.front(); bfsQ.pop();
      for (int k = 0; k < 3; k++) {
        int va = F(cur,k), vb = F(cur,(k+1)%3);
        if (va > vb) swap(va, vb);
        auto it = edge_local_faces.find({va,vb});
        if (it == edge_local_faces.end()) continue;
        // Count global valence: all live real faces sharing this edge.
        int global_val = 0;
        for (int nf : VF[va]) {
          if (nf >= numOrigFaces || null_face(nf)) continue;
          for (int c = 0; c < 3; c++)
            if (F(nf,c) == vb) { global_val++; break; }
        }
        if (global_val != 2) continue; // seam (3+) or boundary (1) — don't cross
        for (int nf : it->second) {
          if (!face_localSheetID.count(nf)) {
            face_localSheetID[nf] = localSheetCount;
            bfsQ.push(nf);
          }
        }
      }
    }
    localSheetCount++;
  }

  // Map local sheet ID → a representative global faceSheetID (for display).
  map<int,int> local_to_global_sid;
  for (int f : onering_vec)
    if (!local_to_global_sid.count(face_localSheetID[f]))
      local_to_global_sid[face_localSheetID[f]] = faceSheetID(f);

  // Bucket Nsf/Ndf by local sheet ID.
  map<int, vector<int>> sheets_Nsf, sheets_Ndf;
  for (int f : onering_vec) {
    int lsid = face_localSheetID[f];
    bool in_nsf = find(Nsf.begin(), Nsf.end(), f) != Nsf.end();
    bool in_ndf = find(Ndf.begin(), Ndf.end(), f) != Ndf.end();
    if (in_nsf) sheets_Nsf[lsid].push_back(f);
    if (in_ndf) sheets_Ndf[lsid].push_back(f);
  }

  // Active sheets: only those where BOTH Nsf and Ndf have real faces.
  set<int> active_sheets;
  for (auto & kv : sheets_Nsf)
    if (sheets_Ndf.count(kv.first) && !sheets_Ndf[kv.first].empty())
      active_sheets.insert(kv.first);

  // Reject when d has a real face in a non-active local sheet (one without s).
  // That face would only get d's corner moved to p, with no joint LSCM of its
  // own, so its samples could not be tracked consistently.
  // Happens at non-manifold edges the .ma_struct does not tag (dangling fins).
  {
    const vector<int> & dfaces = (!dIsE0 ? Nsf : Ndf);
    for (int f : dfaces) {
      if (null_face(f) || f >= numOrigFaces) continue;
      const auto it = face_localSheetID.find(f);
      if (it != face_localSheetID.end() && active_sheets.count(it->second)) continue;
      bool inf = false;
      for (int c = 0; c < 3; c++) if (std::isinf(V(F(f,c), 0))) inf = true;
      if (inf) continue;
      if (!swp && (kSwapMode == 1 || (kSwapMode == 2 && active_sheets.size() <= 1))) {
        const vector<int> & sfaces = (!dIsE0 ? Ndf : Nsf);
        bool ok = true;
        for (int g : sfaces) {
          if (null_face(g) || g >= numOrigFaces) continue;
          const auto it2 = face_localSheetID.find(g);
          if (it2 != face_localSheetID.end() && active_sheets.count(it2->second)) continue;
          bool inf2 = false;
          for (int c = 0; c < 3; c++) if (std::isinf(V(F(g,c), 0))) inf2 = true;
          if (inf2) continue;
          ok = false; break;
        }
        if (ok) {
          g_swap_roles = true;
          const bool r = SSP_collapse_edge(e, p, Nsv, Nsf, Ndv, Ndf, V, F, E, EMAP, EF, EI,
              a_e1, a_e2, a_f1, a_f2, decInfo, decIM, data, FIdx_onering_pre, faceSheetID, VF, EQ);
          g_swap_roles = false;
          if (r) g_swap_done = true;
          if (FILE* lf = SSP_rej_log_file())
            fprintf(lf, "[SWAP-RETRY] collapse=#%d  e=(%d,%d)  result=%s\n", SSP_rej_get_collapse_num(), E(e,0), E(e,1), r ? "COLLAPSED" : "failed");
          return r;
        }
      }
      if (FILE* lf = SSP_rej_log_file())
        fprintf(lf, "[NON-ACTIVE-FACE] collapse=#%d  e=(%d,%d)  s=%d  d=%d  face=%d  sheet=%d\n",
                SSP_rej_get_collapse_num(), E(e,0), E(e,1), s, d, f, (int)faceSheetID(f));
      return false;
    }
  }

  const bool is_seam_collapse = (active_sheets.size() > 1);
  if (is_seam_collapse)
    SEAM_LOG("[SEAM-TRY]  e=(%d,%d) vi=%d vj=%d  active_sheets=%zu\n",
      E(e,0), E(e,1), vi, vj, active_sheets.size());

  // ---- Build one-ring seam diagnostic (stored on data for the canonical view button) ----
  {
    // All real one-ring faces: vi's faces (Nsf) + vj's faces (Ndf).
    set<int> onering_set;
    for (int f : Nsf) if (!null_face(f) && f < numOrigFaces) onering_set.insert(f);
    for (int f : Ndf) if (!null_face(f) && f < numOrigFaces) onering_set.insert(f);

    std::ostringstream ss;
    ss << "=== One-Ring Seam Diagnostic ===\n";
    ss << "e=(" << E(e,0) << "," << E(e,1) << ")  vi=" << vi << "  vj=" << vj << "\n";
    ss << "active_sheets (" << active_sheets.size() << "): [";
    for (int lsid : active_sheets)
      ss << "local" << lsid << "(global" << local_to_global_sid[lsid] << ") ";
    ss << "]\n\n";

    // Per-face: which side of the edge (vi/vj) + local BFS sheet ID + global sheet ID.
    ss << "Faces in one-ring (global_idx  local_sid  global_sid  side):\n";
    for (int f : onering_set) {
      bool in_nsf = std::find(Nsf.begin(), Nsf.end(), f) != Nsf.end();
      bool in_ndf = std::find(Ndf.begin(), Ndf.end(), f) != Ndf.end();
      const char * side = (in_nsf && in_ndf) ? "both" : (in_nsf ? "vi" : "vj");
      int lsid = face_localSheetID.count(f) ? face_localSheetID.at(f) : -1;
      int gsid = faceSheetID(f);
      bool is_active = active_sheets.count(lsid) > 0;
      ss << "  f=" << f << "  lsid=" << lsid << "  gsid=" << gsid
         << (is_active ? "  [ACTIVE]" : "  [naf]  ")
         << "  side=" << side << "\n";
    }

    // Seam edges: adjacent face pairs inside the one-ring with different sheet IDs.
    // Build edge → incident one-ring faces map.
    map<pair<int,int>, vector<int>> edge_faces;
    for (int f : onering_set) {
      for (int k = 0; k < 3; k++) {
        int va = F(f,k), vb = F(f,(k+1)%3);
        if (va > vb) swap(va, vb);
        edge_faces[{va,vb}].push_back(f);
      }
    }
    ss << "\nSeam edges within one-ring (adjacent faces with different sheet IDs):\n";
    bool any = false;
    for (auto & kv : edge_faces) {
      if ((int)kv.second.size() < 2) continue;
      // For non-manifold edges there can be >2 faces; check all pairs.
      for (int i = 0; i < (int)kv.second.size(); i++) {
        for (int j = i+1; j < (int)kv.second.size(); j++) {
          int f0 = kv.second[i], f1 = kv.second[j];
          int s0 = faceSheetID(f0), s1 = faceSheetID(f1);
          if (s0 != s1) {
            ss << "  edge=(" << kv.first.first << "," << kv.first.second
               << ")  f=" << f0 << "(sid=" << s0 << ") / f=" << f1 << "(sid=" << s1 << ")\n";
            any = true;
          }
        }
      }
    }
    if (!any) ss << "  (none — all adjacent one-ring face pairs share the same sheet ID)\n";

    // Sheet breakdown by local BFS ID (with representative global sheet ID shown).
    ss << "\nSheet breakdown (local BFS IDs):\n";
    map<int, vector<int>> by_local_sheet;
    for (int f : onering_set) {
      int lsid = face_localSheetID.count(f) ? face_localSheetID.at(f) : -1;
      by_local_sheet[lsid].push_back(f);
    }
    for (auto & kv : by_local_sheet) {
      bool is_active = active_sheets.count(kv.first) > 0;
      int gsid = local_to_global_sid.count(kv.first) ? local_to_global_sid.at(kv.first) : -1;
      ss << "  lsid=" << kv.first << "  gsid=" << gsid
         << (is_active ? " [ACTIVE]" : " [naf]  ")
         << "  nF=" << kv.second.size() << "  faces=[";
      for (int f : kv.second) ss << f << " ";
      ss << "]\n";
    }

    data.onering_seam_log = ss.str();
  }
  // ---- end seam diagnostic ----

  // Helper: is vtx referenced by any face in flist?
  auto vtx_in_flist = [&](const vector<int> & flist, int vtx) -> bool {
    for (int f : flist)
      for (int c = 0; c < 3; c++)
        if (F(f,c) == vtx) return true;
    return false;
  };

#ifdef SSP_LSCM_LOG
  {
    static int sheet_log = 0;
    if (sheet_log < 40) {
      sheet_log++;
      fprintf(stderr, "[sheets] collapse #%zu  e=(%d,%d) vi=%d vj=%d  active_sheets=%zu\n",
              decInfo.size(), E(e,0), E(e,1), vi, vj, active_sheets.size());
      for (int sid : active_sheets) {
        bool nsf_has_e0 = vtx_in_flist(sheets_Nsf[sid], E(e,0));
        bool ndf_has_e1 = vtx_in_flist(sheets_Ndf[sid], E(e,1));
        fprintf(stderr, "  sheet=%d  Nsf=%zu(end_vtx_E0_present=%d)  Ndf=%zu(end_vtx_E1_present=%d)%s\n",
                sid, sheets_Nsf[sid].size(), (int)nsf_has_e0,
                sheets_Ndf[sid].size(), (int)ndf_has_e1,
                (!nsf_has_e0 || !ndf_has_e1) ? "  <<< MISSING END_VTX — BUG CONFIRMED" : "");
      }
    }
  }
#endif

  // Walk face list builder: real faces of sheet si + adjacent infinity faces of vertex v
  auto get_walk_faces = [&](
      const vector<int> & all_faces,   // full Nsf or Ndf (real + infinity, from collect_onering)
      const vector<int> & real_si,     // real faces of sheet si for this vertex
      int center_v) -> vector<int>
  {
    vector<int> walk = real_si;
    set<int> vtx_set;
    for (int f : real_si)
      for (int c = 0; c < 3; c++) vtx_set.insert(F(f,c));
    // Attach adjacent infinity faces (boundary signal for fan_walk_local)
    for (int f : all_faces) {
      if (null_face(f) || f < numOrigFaces) continue;  // only infinity faces
      for (int c = 0; c < 3; c++) {
        int v = F(f,c);
        if (v == center_v || v == infVtx) continue;
        if (vtx_set.count(v)) { walk.push_back(f); break; }
      }
    }
    return walk;
  };

  // ---- Per-sheet UV loop ----
  bool    any_sheet_ok = false;
  set<int> FIdx_combined;
  data.sheets.clear();
  SSP_clear_dc_fail_snap();  // clear previous collapse's fail snap before this collapse runs

  for (int sid : active_sheets) {
    const vector<int> & Nsf_si = sheets_Nsf[sid];
    const vector<int> & Ndf_si = sheets_Ndf[sid];

    vector<int> Nsf_walk = get_walk_faces(Nsf, Nsf_si, E(e,1));
    vector<int> Ndf_walk = get_walk_faces(Ndf, Ndf_si, E(e,0));

    // One-ring faces for this sheet (filters null + infinity faces)
    VectorXi FIdx_pre_si, FIdx_post_si;
    MatrixXi F_ring_pre_si, F_ring_post_si;
    bool validEdge = get_collapse_onering_faces(
        V, F, vi, vj, Nsf_si, Ndf_si,
        FIdx_pre_si, FIdx_post_si, F_ring_pre_si, F_ring_post_si);
    if (!validEdge) {
      if (is_seam_collapse)
        SEAM_LOG("[SEAM-FAIL-ONERING]  sid=%d  e=(%d,%d) vi=%d vj=%d\n",
          sid, E(e,0), E(e,1), vi, vj);
      return false;
    }

    // Compact local mesh for this sheet
    MatrixXd V_pre_si;
    MatrixXi FUV_pre_si;
    VectorXi subsetVIdx_si;
    {
      map<int,int> IM_tmp;
      remove_unreferenced_lessF(V, F_ring_pre_si, V_pre_si, FUV_pre_si, IM_tmp, subsetVIdx_si);
    }

    if (FUV_pre_si.rows() <= 2) {
      if (is_seam_collapse) {
        SEAM_LOG("[SEAM-FAIL-FEW-FACES]  sid=%d  FUV_rows=%d  e=(%d,%d)\n",
          sid, FUV_pre_si.rows(), E(e,0), E(e,1));
        return false;
      }
      continue;
    }

    // Find local indices of vi and vj (subsetVIdx is sorted ascending, so vi<vj globally → local vi<vj)
    VectorXi b_si(2);
    b_si.setConstant(-1);
    for (int ii = 0; ii < subsetVIdx_si.size(); ii++) {
      if      (subsetVIdx_si(ii) == vi) b_si(0) = ii;
      else if (subsetVIdx_si(ii) == vj) b_si(1) = ii;
    }

    if (b_si(0) < 0 || b_si(1) < 0 || (swp ? b_si(0) == b_si(1) : b_si(0) >= b_si(1))) {
#ifdef SSP_LSCM_LOG
      static int b_fail = 0;
      if (b_fail < 5) {
        b_fail++;
        int ndf_real=0, ndf_inf=0, nsf_real=0, nsf_inf=0;
        for (int f : Ndf_si) (f>=numOrigFaces ? ndf_inf : ndf_real)++;
        for (int f : Nsf_si) (f>=numOrigFaces ? nsf_inf : nsf_real)++;
        fprintf(stderr,
          "[b_si FAIL] sid=%d vi=%d vj=%d b=(%d,%d)  "
          "Ndf: real=%d inf=%d  Nsf: real=%d inf=%d\n",
          sid, vi, vj, b_si(0), b_si(1),
          ndf_real, ndf_inf, nsf_real, nsf_inf);
        if (ndf_real == 0)
          fprintf(stderr, "  HYPOTHESIS: sheets_Ndf[sid] contains only infinity faces\n");
        if (nsf_real == 0)
          fprintf(stderr, "  HYPOTHESIS: sheets_Nsf[sid] contains only infinity faces\n");
      }
#endif
      if (is_seam_collapse) {
        SEAM_LOG("[SEAM-FAIL-BSI]  sid=%d  b=(%d,%d)  e=(%d,%d) vi=%d vj=%d\n",
          sid, b_si(0), b_si(1), E(e,0), E(e,1), vi, vj);
        return false;
      }
      continue;
    }

    // Build post-collapse local mesh
    MatrixXd V_post_si = V_pre_si;
    V_post_si.row(b_si(0)) = p;
    MatrixXi FUV_post_si;
    VectorXi FUV_pre_keep_si;
    get_post_faces(FUV_pre_si, b_si(0), b_si(1), FUV_pre_keep_si, FUV_post_si);

    // Winding-order neighbour lists for joint_lscm
    // fan_walk_local(center, end_vtx, walk_faces, svIdx) → local indices, end_vtx last
    vector<int> Nsv_local = fan_walk_local(E(e,1), E(e,0), Nsf_walk, subsetVIdx_si);
    vector<int> Ndv_local = fan_walk_local(E(e,0), E(e,1), Ndf_walk, subsetVIdx_si);

    if (Nsv_local.empty() || Ndv_local.empty()) {
#ifdef SSP_LSCM_LOG
      static int fw_empty = 0;
      if (fw_empty < 10) {
        fw_empty++;
        bool nsf_has_e0 = vtx_in_flist(Nsf_walk, E(e,0));
        bool ndf_has_e1 = vtx_in_flist(Ndf_walk, E(e,1));
        fprintf(stderr,
          "[fan_walk EMPTY] sid=%d  e=(%d,%d) vi=%d vj=%d\n"
          "  Nsf_walk=%zu faces  center=E(e,1)=%d  end_vtx=E(e,0)=%d  end_in_Nsf=%d  Nsv_local=%zu\n"
          "  Ndf_walk=%zu faces  center=E(e,0)=%d  end_vtx=E(e,1)=%d  end_in_Ndf=%d  Ndv_local=%zu\n",
          sid, E(e,0), E(e,1), vi, vj,
          Nsf_walk.size(), E(e,1), E(e,0), (int)nsf_has_e0, Nsv_local.size(),
          Ndf_walk.size(), E(e,0), E(e,1), (int)ndf_has_e1, Ndv_local.size());
        if (!nsf_has_e0 || !ndf_has_e1) {
          fprintf(stderr, "  <<< END_VTX MISSING — hypothesis confirmed\n");
          fprintf(stderr, "  Nsf_walk faces:");
          for (int f : Nsf_walk)
            fprintf(stderr, " [%d,%d,%d]", F(f,0), F(f,1), F(f,2));
          fprintf(stderr, "\n  Ndf_walk faces:");
          for (int f : Ndf_walk)
            fprintf(stderr, " [%d,%d,%d]", F(f,0), F(f,1), F(f,2));
          fprintf(stderr, "\n");
        }
      }
#endif
      if (is_seam_collapse) {
        SEAM_LOG("[SEAM-FAIL-FANWALK]  sid=%d  Nsv=%zu Ndv=%zu  e=(%d,%d)\n",
          sid, Nsv_local.size(), Ndv_local.size(), E(e,0), E(e,1));
        return false;
      }
      continue;
    }

    // ---- pre-joint_lscm invariant check ----
    // joint_lscm reads Nsv/Ndv at lines 27-34 (e0/e1 init), 40-53 (onBd),
    // 126-175 (bdLoop), 924 (vk assert in case2).
    {
      const int loc_vi = b_si(0);
      const int loc_vj = b_si(1);
      const int nV_loc  = (int)V_pre_si.rows();

      // Local indices of the two global edge endpoints inside subsetVIdx_si.
      // fan_walk_local(center=E(e,1), end=E(e,0)) → result must end at loc_e0.
      // fan_walk_local(center=E(e,0), end=E(e,1)) → result must end at loc_e1.
      int loc_e0 = -99, loc_e1 = -99;
      for (int ii = 0; ii < subsetVIdx_si.size(); ii++) {
        if (subsetVIdx_si(ii) == E(e,0)) loc_e0 = ii;
        if (subsetVIdx_si(ii) == E(e,1)) loc_e1 = ii;
      }

      // INV-A: walks must be non-empty
      bool inv_A = !Nsv_local.empty() && !Ndv_local.empty();

      int nsv_last = inv_A ? Nsv_local.back() : -999;
      int ndv_last = inv_A ? Ndv_local.back() : -999;

      // INV-B: last element of Nsv OR Ndv must equal loc_vi.
      //   joint_lscm lines 27-34: e0/e1 only assigned if Nsv[end]==vi or Ndv[end]==vi;
      //   otherwise e0/e1 are UNINITIALIZED → UB in bdLoop construction at line 131.
      bool nsv_ends_vi = (nsv_last == loc_vi);
      bool ndv_ends_vi = (ndv_last == loc_vi);
      bool inv_B = nsv_ends_vi || ndv_ends_vi;

      // INV-C: all local indices must be in [-1, nV_loc-1]; -1 is infVtx sentinel.
      auto all_in_range = [&](const vector<int> & v) -> bool {
        for (int x : v) if (x < -1 || x >= nV_loc) return false;
        return true;
      };
      bool inv_C = all_in_range(Nsv_local) && all_in_range(Ndv_local);

      // INV-D: loc_vi and loc_vj must each appear somewhere in Nsv or Ndv.
      auto contains_val = [&](const vector<int> & v, int x) -> bool {
        for (int u : v) if (u == x) return true;
        return false;
      };
      bool vi_in_nsv = contains_val(Nsv_local, loc_vi);
      bool vi_in_ndv = contains_val(Ndv_local, loc_vi);
      bool vj_in_nsv = contains_val(Nsv_local, loc_vj);
      bool vj_in_ndv = contains_val(Ndv_local, loc_vj);
      bool inv_D = (vi_in_nsv || vi_in_ndv) && (vj_in_nsv || vj_in_ndv);

      // INV-F: each walk must reach its declared end_vtx.
      //   If the fan walk died at a dead-end, the last element won't be loc_e0/loc_e1.
      //   A mis-terminated walk produces a bdLoop where vi and vj are not adjacent,
      //   causing vk==-1 assertion at joint_lscm.cpp:924.
      bool inv_F = inv_A && (nsv_last == loc_e0) && (ndv_last == loc_e1);

      // INV-G: neither walk may end on the infVtx sentinel (-1).
      //   A trailing -1 means the walk started from infVtx (INF-AS-START) and never
      //   reached the real end_vtx; joint_lscm line 27 would then leave e0/e1 uninit.
      bool inv_G = inv_A && (nsv_last != -1) && (ndv_last != -1);

      // INV-E (informational only): position of -1 in each walk.
      int nsv_inf_pos = -1, ndv_inf_pos = -1;
      for (int k = 0; k < (int)Nsv_local.size(); k++)
        if (Nsv_local[k] == -1) { nsv_inf_pos = k; break; }
      for (int k = 0; k < (int)Ndv_local.size(); k++)
        if (Ndv_local[k] == -1) { ndv_inf_pos = k; break; }

      // INV-H: -1 must not be at position 0 (walk must not start from infVtx).
      //   INF-AS-START: fan_walk picked infVtx as start_vtx because it was the only
      //   count-1 boundary vertex other than end_vtx.  Result starts with [-1,...].
      //   Even if the walk then reaches end_vtx (passes INV-F/G), the bdLoop built
      //   inside joint_lscm has e0/e1 at the wrong position, so vi and vj are not
      //   adjacent → vk==-1 assertion at joint_lscm.cpp:924.
      bool inv_H = (nsv_inf_pos != 0) && (ndv_inf_pos != 0);

      bool all_ok = inv_A && inv_B && inv_C && inv_D && inv_F && inv_G && inv_H;

#ifdef SSP_LSCM_LOG
      static int pre_log = 0;
      if (!all_ok || pre_log < 5) {
        pre_log++;
        fprintf(stderr,
          "[pre-jlscm] sid=%d  e=(%d,%d)  loc_vi=%d loc_vj=%d  loc_e0=%d loc_e1=%d  nV_loc=%d\n"
          "  INV-A=%d  INV-B(nsv_ends_vi=%d ndv_ends_vi=%d)=%d  INV-C=%d  INV-D=%d\n"
          "  INV-F(nsv_last=%d==loc_e0=%d  ndv_last=%d==loc_e1=%d)=%d"
          "  INV-G(no trailing -1)=%d  INV-H(no leading -1: nsv_pos=%d ndv_pos=%d)=%d\n"
          "  Nsv[%zu] inf_at=%d  vi_in=%d vj_in=%d : [",
          sid, E(e,0), E(e,1), loc_vi, loc_vj, loc_e0, loc_e1, nV_loc,
          (int)inv_A, (int)nsv_ends_vi, (int)ndv_ends_vi, (int)inv_B, (int)inv_C, (int)inv_D,
          nsv_last, loc_e0, ndv_last, loc_e1, (int)inv_F,
          (int)inv_G, nsv_inf_pos, ndv_inf_pos, (int)inv_H,
          Nsv_local.size(), nsv_inf_pos, (int)vi_in_nsv, (int)vj_in_nsv);
        for (int x : Nsv_local) fprintf(stderr, "%d,", x);
        fprintf(stderr, "]\n  Ndv[%zu] inf_at=%d  vi_in=%d vj_in=%d : [",
          Ndv_local.size(), ndv_inf_pos, (int)vi_in_ndv, (int)vj_in_ndv);
        for (int x : Ndv_local) fprintf(stderr, "%d,", x);
        fprintf(stderr, "]\n  %s\n",
          all_ok ? "ALL OK" :
          !inv_A ? "FAIL INV-A: empty walk" :
          !inv_G ? "FAIL INV-G: walk ended at infVtx sentinel (-1)" :
          !inv_H ? "FAIL INV-H: walk started at infVtx (-1 at pos 0) — INF-AS-START" :
          !inv_F ? "FAIL INV-F: walk did not reach declared end_vtx — dead-end in fan" :
          !inv_B ? "FAIL INV-B: neither Nsv nor Ndv ends with loc_vi — e0/e1 uninit" :
          !inv_C ? "FAIL INV-C: local index out of range" :
                   "FAIL INV-D: loc_vi or loc_vj absent from Nsv+Ndv");
      }
#endif

      if (!all_ok) {
        if (is_seam_collapse) {
          SEAM_LOG("[SEAM-FAIL-INV]  sid=%d  e=(%d,%d)  fail=%s\n",
            sid, E(e,0), E(e,1),
            !inv_A ? "INV-A(empty-walk)" :
            !inv_G ? "INV-G(walk-ends-at-inf)" :
            !inv_H ? "INV-H(inf-as-start)" :
            !inv_F ? "INV-F(walk-dead-end)" :
            !inv_B ? "INV-B(e0/e1-uninit)" :
            !inv_C ? "INV-C(idx-out-of-range)" :
                     "INV-D(vi/vj-absent)");
          return false;
        }
        continue;
      }
    }
    // ---- end pre-joint_lscm invariant check ----

    // Inject -1 (infVtx sentinel) into walks so joint_lscm treats endpoints as
    // boundary vertices (Case 2 → DC) for two situations:
    //
    // (A) Seam collapse (active_sheets > 1): both endpoints are on the seam, so
    //     inject -1 into both walks.
    //
    // (B) Mesh-boundary (active_sheets == 1): the global mesh is closed by infinity
    //     faces for all open boundaries, so a boundary vertex has infinity faces in
    //     its walk list.  The fan walk bypasses them (real faces come first and the
    //     loop breaks on first match), so -1 never appears naturally.  Inject -1
    //     SELECTIVELY: only into the walk whose face list actually contains an
    //     infinity face, so only truly boundary endpoints raise onBd.
    //
    // Injection is after the invariant check so INV-H does not fire on the
    // pre-injection walk.
    {
      // Detect open fan by checking whether vi or vj is on the boundary of the
      // local one-ring mesh (FUV_pre_si).
      //
      // For a true Case 0 (both interior in this sheet), vi and vj are interior
      // vertices of the local disc — every edge they touch has valence 2 in
      // FUV_pre_si.  For any open fan — actual mesh boundary, seam-adjacent split,
      // or cross-sheet face exclusion — the fan is incomplete and vi/vj land on a
      // boundary edge (valence 1 in FUV_pre_si).  No infinity faces required.
      auto is_local_bd_vtx = [&](int local_v) -> bool {
        map<pair<int,int>, int> ecnt;
        for (int f = 0; f < FUV_pre_si.rows(); f++)
          for (int k = 0; k < 3; k++) {
            int a = FUV_pre_si(f,k), b = FUV_pre_si(f,(k+1)%3);
            if (a > b) swap(a,b);
            ecnt[{a,b}]++;
          }
        for (auto & kv : ecnt)
          if (kv.second == 1 && (kv.first.first == local_v || kv.first.second == local_v))
            return true;
        return false;
      };

      bool vi_on_bd = is_local_bd_vtx(b_si(0));
      bool vj_on_bd = is_local_bd_vtx(b_si(1));
      bool did_inject_ndv = false, did_inject_nsv = false;

      if (active_sheets.size() > 1) {
        // Seam collapse: both endpoints are on the seam, inject into both.
        if (std::find(Nsv_local.begin(), Nsv_local.end(), -1) == Nsv_local.end())
          { Nsv_local.insert(Nsv_local.begin(), -1); did_inject_nsv = true; }
        if (std::find(Ndv_local.begin(), Ndv_local.end(), -1) == Ndv_local.end())
          { Ndv_local.insert(Ndv_local.begin(), -1); did_inject_ndv = true; }
      } else {
        // Nsv_local walks around vj; Ndv_local walks around vi.
        // Nsv is centred at E(e,1), Ndv at E(e,0); vi/vj are min/max index, so eflip swaps them.
        int lc_nsv = -1, lc_ndv = -1;
        for (int ii = 0; ii < subsetVIdx_si.size(); ii++) {
          if (subsetVIdx_si(ii) == E(e,1)) lc_nsv = ii;
          if (subsetVIdx_si(ii) == E(e,0)) lc_ndv = ii;
        }
        if (is_local_bd_vtx(lc_nsv) &&
            std::find(Nsv_local.begin(), Nsv_local.end(), -1) == Nsv_local.end())
          { Nsv_local.insert(Nsv_local.begin(), -1); did_inject_nsv = true; }
        if (is_local_bd_vtx(lc_ndv) &&
            std::find(Ndv_local.begin(), Ndv_local.end(), -1) == Ndv_local.end())
          { Ndv_local.insert(Ndv_local.begin(), -1); did_inject_ndv = true; }
      }

      // Snapshot boundary detection state for visualizer diagnostic button.
      {
        BDSnap snap;
        snap.valid          = true;
        snap.collapse_idx   = (int)decInfo.size();
        snap.sid            = sid;
        snap.vi_global      = E(e,0);
        snap.vj_global      = E(e,1);
        snap.active_sheets  = (int)active_sheets.size();
        snap.vi_on_boundary = vi_on_bd;
        snap.vj_on_boundary = vj_on_bd;
        snap.injected_ndv   = did_inject_ndv;
        snap.injected_nsv   = did_inject_nsv;
        snap.Nsv_local      = Nsv_local;
        snap.Ndv_local      = Ndv_local;
        snap.subsetVIdx     = std::vector<int>(
            subsetVIdx_si.data(), subsetVIdx_si.data() + subsetVIdx_si.size());
        for (int f : VF[E(e,0)])
          snap.vi_vf.push_back({f, !null_face(f) && f >= numOrigFaces});
        for (int f : VF[E(e,1)])
          snap.vj_vf.push_back({f, !null_face(f) && f >= numOrigFaces});
        s_bd_snap = std::move(snap);
      }
    }

    // Log per-sheet header to dc_log so sheet boundaries are visible in the log.
    dc_log_sheet_header((int)decInfo.size(), sid,
                        E(e,0), E(e,1),
                        (int)FUV_pre_si.rows(), (int)V_pre_si.rows(),
                        is_seam_collapse);

    // joint_lscm — boundary cases (1/2) use double cover + 2-point pinning.
    // Seam collapses (is_seam_collapse) are always Case 2 (SSP_collapse_edge
    // forces onBd.sum()==2 via -1 injection above), so they're forwarded to
    // the seam UV-pinning fix instead: vi/vj/vk are additionally hard-pinned
    // to fixed shared targets so every active sheet agrees, rather than
    // solved as free LSCM variables (see md_files/seam_uv_pinning_fix.md).
    // Non-seam collapses are unaffected — still the original joint_lscm().
    MatrixXd UV_pre_si, UV_post_si;
    DCVizData dc_viz_si;
    std::optional<int> lscm_case_out;
    bool isValid;
#ifdef SSP_SEAM_UV_PINNING
    if (is_seam_collapse) {
      isValid = joint_lscm_seam_pinned(
          V_pre_si, FUV_pre_si, V_post_si, FUV_post_si,
          b_si(0), b_si(1), Nsv_local, Ndv_local,
          UV_pre_si, UV_post_si,
          &lscm_case_out,
          &dc_viz_si,
          (int)decInfo.size());
    } else
#endif
    {
      isValid = joint_lscm(
          V_pre_si, FUV_pre_si, V_post_si, FUV_post_si,
          b_si(0), b_si(1), Nsv_local, Ndv_local,
          UV_pre_si, UV_post_si,
          &lscm_case_out,
          &dc_viz_si,
          (int)decInfo.size());
    }
    if (!any_sheet_ok && lscm_case_out.has_value())
        data.lscm_case = lscm_case_out;
    if (s_bd_snap.valid && s_bd_snap.collapse_idx == (int)decInfo.size()
        && s_bd_snap.sid == sid && lscm_case_out.has_value())
        s_bd_snap.lscm_case = lscm_case_out.value();
    if (!isValid) {
      if (is_seam_collapse)
        SEAM_LOG("[SEAM-FAIL-LSCM]  sid=%d  e=(%d,%d) vi=%d vj=%d\n",
          sid, E(e,0), E(e,1), vi, vj);
#ifdef SSP_LSCM_LOG
      fprintf(stderr,
        "[LSCM-FAIL] after_collapse=%zu  e=(%d,%d)  sid=%d  vi=%d vj=%d\n",
        decInfo.size(), E(e,0), E(e,1), sid, vi, vj);
#endif

      // 1. Log with LSCM case number (-1 if joint_lscm failed before case selection)
      const int lscm_case_num = lscm_case_out.has_value() ? lscm_case_out.value() : -1;
      if (FILE* lf = SSP_rej_log_file())
        fprintf(lf, "[LSCM-FAIL] collapse=#%d  sid=%d  e=(%d,%d)  vi=%d  vj=%d  case=%d\n",
                SSP_rej_get_collapse_num(), sid, E(e,0), E(e,1), vi, vj, lscm_case_num);

      // 2. Save pre-collapse one-ring as ASCII PLY (capped at kMaxLscmPly)
      if (!s_lscm_fail_dir.empty() && s_lscm_ply_count < kMaxLscmPly) {
        std::error_code fs_ec;
        std::filesystem::create_directories(s_lscm_fail_dir, fs_ec);
        if (!fs_ec) {
          const std::string ply_path =
              s_lscm_fail_dir + "/collapse_" + std::to_string(SSP_rej_get_collapse_num()) +
              "_sid_" + std::to_string(sid) +
              "_vi_" + std::to_string(vi) + "_vj_" + std::to_string(vj) +
              "_case_" + std::to_string(lscm_case_num) + ".ply";
          if (FILE* pf = fopen(ply_path.c_str(), "w")) {
            // ── Cylinder between vi and vj (red) ──────────────────────
            const int N_cyl = 10;
            const Eigen::RowVector3d vi_pos = V.row(vi);
            const Eigen::RowVector3d vj_pos = V.row(vj);
            const Eigen::RowVector3d ax_vec = vj_pos - vi_pos;
            const double edge_len = ax_vec.norm();
            const double cyl_r = std::max(edge_len * 0.07, 1e-8);
            const Eigen::RowVector3d ax =
                (edge_len > 1e-10) ? (ax_vec / edge_len)
                                   : Eigen::RowVector3d(0, 0, 1);
            const Eigen::RowVector3d tmp =
                (std::abs(ax(1)) < 0.9) ? Eigen::RowVector3d(0, 1, 0)
                                        : Eigen::RowVector3d(1, 0, 0);
            const Eigen::RowVector3d cu = ax.cross(tmp).normalized();
            const Eigen::RowVector3d cv = ax.cross(cu).normalized();

            // ring0 at vi, ring1 at vj
            std::vector<Eigen::RowVector3d> cyl_v;
            cyl_v.reserve(2 * N_cyl);
            for (int ci = 0; ci < N_cyl; ++ci) {
              const double a = 2.0 * M_PI * ci / N_cyl;
              const Eigen::RowVector3d off = cyl_r*(std::cos(a)*cu + std::sin(a)*cv);
              cyl_v.push_back(vi_pos + off);
            }
            for (int ci = 0; ci < N_cyl; ++ci) {
              const double a = 2.0 * M_PI * ci / N_cyl;
              const Eigen::RowVector3d off = cyl_r*(std::cos(a)*cu + std::sin(a)*cv);
              cyl_v.push_back(vj_pos + off);
            }
            // 2 triangles per segment (side quads)
            std::vector<std::array<int,3>> cyl_f;
            cyl_f.reserve(2 * N_cyl);
            const int base = (int)V_pre_si.rows();
            for (int ci = 0; ci < N_cyl; ++ci) {
              const int a0 = base + ci,            a1 = base + (ci+1)%N_cyl;
              const int b0 = base + N_cyl + ci,    b1 = base + N_cyl + (ci+1)%N_cyl;
              cyl_f.push_back({a0, b0, a1});
              cyl_f.push_back({a1, b0, b1});
            }

            // ── Write PLY with per-vertex RGB ─────────────────────────
            const int tot_v = (int)V_pre_si.rows() + (int)cyl_v.size();
            const int tot_f = (int)FUV_pre_si.rows() + (int)cyl_f.size();
            fprintf(pf, "ply\nformat ascii 1.0\n");
            fprintf(pf, "element vertex %d\n", tot_v);
            fprintf(pf, "property float x\nproperty float y\nproperty float z\n");
            fprintf(pf, "property uchar red\nproperty uchar green\nproperty uchar blue\n");
            fprintf(pf, "element face %d\n", tot_f);
            fprintf(pf, "property list uchar int vertex_indices\n");
            fprintf(pf, "end_header\n");
            // patch vertices — light gray
            for (int pvi = 0; pvi < (int)V_pre_si.rows(); ++pvi)
              fprintf(pf, "%.8f %.8f %.8f 180 180 180\n",
                      V_pre_si(pvi,0), V_pre_si(pvi,1), V_pre_si(pvi,2));
            // cylinder vertices — red (ring0 = bright red, ring1 = dark red)
            for (int ci = 0; ci < N_cyl; ++ci)
              fprintf(pf, "%.8f %.8f %.8f 255 60 60\n",
                      cyl_v[ci](0), cyl_v[ci](1), cyl_v[ci](2));
            for (int ci = 0; ci < N_cyl; ++ci)
              fprintf(pf, "%.8f %.8f %.8f 180 20 20\n",
                      cyl_v[N_cyl+ci](0), cyl_v[N_cyl+ci](1), cyl_v[N_cyl+ci](2));
            // patch faces
            for (int pfi = 0; pfi < (int)FUV_pre_si.rows(); ++pfi)
              fprintf(pf, "3 %d %d %d\n",
                      FUV_pre_si(pfi,0), FUV_pre_si(pfi,1), FUV_pre_si(pfi,2));
            // cylinder faces
            for (const auto& cf : cyl_f)
              fprintf(pf, "3 %d %d %d\n", cf[0], cf[1], cf[2]);
            fclose(pf);
            ++s_lscm_ply_count;
          }
        }
      }

      // 3. Diagnostic: classify why joint_lscm returned false (read-only — no lscm logic touched)
      if (FILE* lf = SSP_rej_log_file()) {
        const bool uv_empty = (UV_pre_si.rows() == 0);
        if (uv_empty) {
          // joint_lscm failed before the UV solve (bad post-collapse 3D quality or other early fail)
          bool bad_3d = false;
          for (int pfi = 0; pfi < (int)FUV_post_si.rows() && !bad_3d; ++pfi) {
            const auto a = V_post_si.row(FUV_post_si(pfi,0));
            const auto b = V_post_si.row(FUV_post_si(pfi,1));
            const auto c = V_post_si.row(FUV_post_si(pfi,2));
            const Eigen::RowVector3d e1d = b - a, e2d = c - a, e3d = c - b;
            const double area2 = e1d.cross(e2d).norm();
            const double denom = e1d.squaredNorm() + e2d.squaredNorm() + e3d.squaredNorm();
            const double q = (denom > 0.0) ? (2.0 * std::sqrt(3.0) * area2 / denom) : 0.0;
            if (q < g_tri_quality_3d || std::isnan(q)) bad_3d = true;
          }
          char r3d[64];
          snprintf(r3d, sizeof r3d, "BAD_3D_QUAL(post_tri_q<%g)", g_tri_quality_3d);
          fprintf(lf, "[LSCM-DIAG] collapse=#%d  case=%d  uv_empty=1  reason=%s\n",
                  SSP_rej_get_collapse_num(), lscm_case_num,
                  bad_3d ? r3d : "EARLY_FAIL");
        } else {
          // UV was computed — diagnose post-solve failure
          const bool nan_uv = UV_pre_si.array().isNaN().any() || UV_post_si.array().isNaN().any();

          // UV face flip: signed area < 1e-10 (matching joint_lscm threshold in check_valid_UV_lscm)
          bool pre_flip = false, post_flip = false;
          if (!nan_uv) {
            for (int pfi = 0; pfi < (int)FUV_pre_si.rows() && !pre_flip; ++pfi) {
              const int ua = FUV_pre_si(pfi,0), ub = FUV_pre_si(pfi,1), uc = FUV_pre_si(pfi,2);
              const double sa = (UV_pre_si(ub,0)-UV_pre_si(ua,0))*(UV_pre_si(uc,1)-UV_pre_si(ua,1))
                              - (UV_pre_si(ub,1)-UV_pre_si(ua,1))*(UV_pre_si(uc,0)-UV_pre_si(ua,0));
              if (sa < 1e-10) pre_flip = true;
            }
            for (int pfi = 0; pfi < (int)FUV_post_si.rows() && !post_flip; ++pfi) {
              const int ua = FUV_post_si(pfi,0), ub = FUV_post_si(pfi,1), uc = FUV_post_si(pfi,2);
              const double sa = (UV_post_si(ub,0)-UV_post_si(ua,0))*(UV_post_si(uc,1)-UV_post_si(ua,1))
                              - (UV_post_si(ub,1)-UV_post_si(ua,1))*(UV_post_si(uc,0)-UV_post_si(ua,0));
              if (sa < 1e-10) post_flip = true;
            }
          }

          // UV fold-over: per-vertex angle sum > 2π+1e-10 (matching joint_lscm threshold)
          auto check_uv_fold = [](const Eigen::MatrixXd& UV, const Eigen::MatrixXi& FUV) -> bool {
            std::unordered_map<int,double> asum;
            for (int pfi = 0; pfi < (int)FUV.rows(); ++pfi) {
              for (int c = 0; c < 3; ++c) {
                const int v0 = FUV(pfi, c), v1 = FUV(pfi,(c+1)%3), v2 = FUV(pfi,(c+2)%3);
                const Eigen::RowVector2d ed1 = (UV.row(v1)-UV.row(v0)).normalized();
                const Eigen::RowVector2d ed2 = (UV.row(v2)-UV.row(v0)).normalized();
                asum[v0] += std::acos(std::max(-1.0, std::min(1.0, (double)ed1.dot(ed2))));
              }
            }
            for (const auto& kv : asum)
              if (kv.second > 2.0*M_PI + 1e-10) return true;
            return false;
          };

          // UV triangle quality < 0.01 (matching joint_lscm threshold)
          auto check_uv_qual = [](const Eigen::MatrixXd& UV, const Eigen::MatrixXi& FUV) -> bool {
            for (int pfi = 0; pfi < (int)FUV.rows(); ++pfi) {
              const Eigen::RowVector2d a = UV.row(FUV(pfi,0));
              const Eigen::RowVector2d b = UV.row(FUV(pfi,1));
              const Eigen::RowVector2d c = UV.row(FUV(pfi,2));
              const Eigen::RowVector2d ed1=b-a, ed2=c-a, ed3=c-b;
              const double area2 = std::abs(ed1(0)*ed2(1) - ed1(1)*ed2(0));
              const double denom = ed1.squaredNorm()+ed2.squaredNorm()+ed3.squaredNorm();
              const double q = (denom > 0.0) ? (2.0*std::sqrt(3.0)*area2/denom) : 0.0;
              if (q < g_tri_quality_uv || std::isnan(q)) return true;
            }
            return false;
          };

          bool pre_fold = false, post_fold = false, pre_qual = false, post_qual = false;
          if (!nan_uv && !pre_flip && !post_flip) {
            pre_fold  = check_uv_fold(UV_pre_si,  FUV_pre_si);
            post_fold = check_uv_fold(UV_post_si, FUV_post_si);
          }
          if (!nan_uv && !pre_flip && !post_flip && !pre_fold && !post_fold) {
            pre_qual  = check_uv_qual(UV_pre_si,  FUV_pre_si);
            post_qual = check_uv_qual(UV_post_si, FUV_post_si);
          }

          char rpre[48], rpost[48];
          snprintf(rpre,  sizeof rpre,  "PRE_UV_QUAL(<%g)",  g_tri_quality_uv);
          snprintf(rpost, sizeof rpost, "POST_UV_QUAL(<%g)", g_tri_quality_uv);
          const char* reason = nan_uv    ? "NAN_UV"
                             : pre_flip  ? "PRE_UV_FLIP"
                             : post_flip ? "POST_UV_FLIP"
                             : pre_fold  ? "PRE_UV_FOLD(angle_sum>2pi)"
                             : post_fold ? "POST_UV_FOLD(angle_sum>2pi)"
                             : pre_qual  ? rpre
                             : post_qual ? rpost
                             :             "UNKNOWN";
          fprintf(lf, "[LSCM-DIAG] collapse=#%d  case=%d  uv_empty=0  reason=%s\n",
                  SSP_rej_get_collapse_num(), lscm_case_num, reason);
        }
      }

      if (dc_viz_si.has_data) {
        // DC was attempted but failed — snapshot this sheet's 3D geometry
        // so the visualizer can render it as a red mesh.
        s_dc_fail_snap.valid          = true;
        s_dc_fail_snap.V              = V_pre_si;
        s_dc_fail_snap.F              = FUV_pre_si;
        s_dc_fail_snap.global_sheet_id = local_to_global_sid.count(sid)
                                          ? local_to_global_sid.at(sid) : sid;
        s_dc_fail_snap.vi             = vi;
        s_dc_fail_snap.vj             = vj;
      }
      return false;
    }

    if (!s_validity_checks) goto store_sheet_data;

    // ── Paper §4: UV Face Flips (Neural Subdivision, Hsueh-Ti et al. 2020) ──
    // Reject if any post-collapse UV face has non-positive signed area.
    {
      bool uv_flip = false;
      int  flip_fi = -1;
      int  flip_ua = -1, flip_ub = -1, flip_uc = -1;
      double flip_area_post = 0.0;
      for (int fi = 0; fi < FUV_post_si.rows() && !uv_flip; ++fi) {
        const int ua = FUV_post_si(fi,0), ub = FUV_post_si(fi,1), uc = FUV_post_si(fi,2);
        const double ax = UV_post_si(ua,0), ay = UV_post_si(ua,1);
        const double bx = UV_post_si(ub,0), by = UV_post_si(ub,1);
        const double cx = UV_post_si(uc,0), cy = UV_post_si(uc,1);
        double area = (bx-ax)*(cy-ay) - (cx-ax)*(by-ay);
        if (area <= 0.0) {
          uv_flip = true;
          flip_fi = fi; flip_ua = ua; flip_ub = ub; flip_uc = uc;
          flip_area_post = area;
        }
      }
      if (uv_flip) {
        int & s_uv_flip_rej = s_uv_flip_rej_count;
        ++s_uv_flip_rej;
        // Short summary
        fprintf(stderr, "[UV-REJECT] uv_face_flip  sid=%d  e=(%d,%d)  (reject#%d)\n",
                sid, E(e,0), E(e,1), s_uv_flip_rej);
        if (FILE* lf = SSP_rej_log_file())
          fprintf(lf, "[UV-REJECT] uv_face_flip  sid=%d  e=(%d,%d)  (reject#%d)\n",
                  sid, E(e,0), E(e,1), s_uv_flip_rej);

        // Detailed struct (capped at 200 to file, first 5 also to stderr)
        if (s_uv_flip_rej <= 200) {
          UvFlipRejDetail d;
          d.collapse_num   = SSP_rej_get_collapse_num();
          d.sid = sid; d.eu = E(e,0); d.ev = E(e,1);
          d.reject_fi      = flip_fi;
          d.uv_a = flip_ua; d.uv_b = flip_ub; d.uv_c = flip_uc;

          // Pre-collapse UV for the same face indices (FUV_pre_si may differ in size)
          // We use the same UV vertex indices — valid because FUV_pre and FUV_post share
          // the same UV parameterisation topology for the kept faces.
          if (flip_ua < UV_pre_si.rows()) d.uv_a_pre = UV_pre_si.row(flip_ua);
          if (flip_ub < UV_pre_si.rows()) d.uv_b_pre = UV_pre_si.row(flip_ub);
          if (flip_uc < UV_pre_si.rows()) d.uv_c_pre = UV_pre_si.row(flip_uc);
          {
            const double ax=d.uv_a_pre(0), ay=d.uv_a_pre(1);
            const double bx=d.uv_b_pre(0), by=d.uv_b_pre(1);
            const double cx=d.uv_c_pre(0), cy=d.uv_c_pre(1);
            d.signed_area_pre = (bx-ax)*(cy-ay)-(cx-ax)*(by-ay);
          }
          d.uv_a_post       = UV_post_si.row(flip_ua);
          d.uv_b_post       = UV_post_si.row(flip_ub);
          d.uv_c_post       = UV_post_si.row(flip_uc);
          d.signed_area_post = flip_area_post;

          // Full post-collapse UV one-ring
          for (int fi = 0; fi < FUV_post_si.rows(); ++fi) {
            const int ua=FUV_post_si(fi,0), ub=FUV_post_si(fi,1), uc=FUV_post_si(fi,2);
            d.ring_faces.push_back({ua, ub, uc});
            d.ring_uvs_post.push_back({UV_post_si.row(ua),
                                       UV_post_si.row(ub),
                                       UV_post_si.row(uc)});
          }

          if (FILE* lf = SSP_rej_log_file()) d.write(lf);
          if (s_uv_flip_rej <= 5) d.write(stderr);
        }
        return false;
      }
    }

    // ── Paper §4: Overlapped UV Faces (Neural Subdivision, Hsueh-Ti et al. 2020) ──
    // For each interior vertex of the post-collapse UV patch, the total angle
    // sum around it must equal 2π (discrete flatness — no UV overlaps).
    {
      const int nUV  = (int)UV_post_si.rows();
      const int nFuv = (int)FUV_post_si.rows();

      // Boundary vertices: on edges that appear exactly once
      map<pair<int,int>, int> uv_edge_cnt;
      for (int fi = 0; fi < nFuv; ++fi)
        for (int c = 0; c < 3; ++c) {
          int a = FUV_post_si(fi,c), b = FUV_post_si(fi,(c+1)%3);
          if (a > b) std::swap(a,b);
          uv_edge_cnt[{a,b}]++;
        }
      set<int> uv_bd;
      for (auto & kv : uv_edge_cnt)
        if (kv.second == 1) { uv_bd.insert(kv.first.first); uv_bd.insert(kv.first.second); }

      bool bad_angle = false;
      int  bad_angle_v = -1;
      double bad_angle_sum = 0.0;
      int  bad_angle_nfaces = 0;  // faces actually containing bad_v
      static constexpr double kTwoPi = 6.283185307179586;
      int n_interior = 0;
      for (int v = 0; v < nUV && !bad_angle; ++v) {
        if (uv_bd.count(v)) continue;  // skip boundary vertices
        ++n_interior;
        double angle_sum = 0.0;
        bool degenerate = false;
        int nfaces_v = 0;  // how many faces in FUV_post_si reference this v
        for (int fi = 0; fi < nFuv; ++fi) {
          int vb_idx = -1, vc_idx = -1;
          for (int c = 0; c < 3; ++c) {
            if (FUV_post_si(fi,c) == v) {
              vb_idx = FUV_post_si(fi,(c+1)%3);
              vc_idx = FUV_post_si(fi,(c+2)%3);
              break;
            }
          }
          if (vb_idx < 0) continue;
          ++nfaces_v;
          Eigen::Vector2d pa(UV_post_si(v,0),      UV_post_si(v,1));
          Eigen::Vector2d pb(UV_post_si(vb_idx,0), UV_post_si(vb_idx,1));
          Eigen::Vector2d pc(UV_post_si(vc_idx,0), UV_post_si(vc_idx,1));
          Eigen::Vector2d e1 = pb - pa, e2 = pc - pa;
          double l1 = e1.norm(), l2 = e2.norm();
          if (l1 < 1e-15 || l2 < 1e-15) { degenerate = true; bad_angle = true; bad_angle_v = v; bad_angle_nfaces = nfaces_v; break; }
          double cos_a = std::max(-1.0, std::min(1.0, e1.dot(e2) / (l1*l2)));
          angle_sum += std::acos(cos_a);
        }
        if (nfaces_v == 0) continue;  // orphaned UV vertex: not referenced by any face, skip
        if (!degenerate && std::abs(angle_sum - kTwoPi) > 1e-3)
        { bad_angle = true; bad_angle_v = v; bad_angle_sum = angle_sum; bad_angle_nfaces = nfaces_v; }
      }
      if (bad_angle) {
        int & s_angle_rej = s_angle_rej_count;
        ++s_angle_rej;
        // Short summary
        if (s_angle_rej <= 50) {
          fprintf(stderr,
            "[UV-REJECT] uv_angle_sum  sid=%d  e=(%d,%d)"
            "  bad_v=%d  angle_sum=%.6f  diff_from_2pi=%.6f"
            "  n_interior=%d  nUV=%d  nFuv=%d  nfaces_for_bad_v=%d  (reject#%d)\n",
            sid, E(e,0), E(e,1),
            bad_angle_v, bad_angle_sum, bad_angle_sum - kTwoPi,
            n_interior, nUV, nFuv, bad_angle_nfaces, s_angle_rej);
          if (FILE* lf = SSP_rej_log_file())
            fprintf(lf,
              "[UV-REJECT] uv_angle_sum  sid=%d  e=(%d,%d)"
              "  bad_v=%d  angle_sum=%.6f  diff_from_2pi=%.6f"
              "  n_interior=%d  nUV=%d  nFuv=%d  nfaces_for_bad_v=%d\n",
              sid, E(e,0), E(e,1),
              bad_angle_v, bad_angle_sum, bad_angle_sum - kTwoPi,
              n_interior, nUV, nFuv, bad_angle_nfaces);
        }

        // Detailed struct (capped at 200 to file, first 5 also to stderr)
        if (s_angle_rej <= 200) {
          UvAngleRejDetail d;
          d.collapse_num       = SSP_rej_get_collapse_num();
          d.sid = sid; d.eu = E(e,0); d.ev = E(e,1);
          d.bad_uv_v           = bad_angle_v;
          d.angle_sum          = bad_angle_sum;
          d.diff_from_2pi      = bad_angle_sum - kTwoPi;
          d.n_interior         = n_interior;
          d.n_uv               = nUV;
          d.n_fuv              = nFuv;
          d.n_faces_for_bad_v  = bad_angle_nfaces;
          d.degenerate         = (bad_angle_nfaces > 0 && bad_angle_sum == 0.0);
          if (bad_angle_v >= 0 && bad_angle_v < (int)UV_post_si.rows())
            d.bad_v_uv_post = UV_post_si.row(bad_angle_v);

          // Collect all post-collapse UV faces that contain bad_angle_v
          for (int fi = 0; fi < nFuv; ++fi) {
            const int a=FUV_post_si(fi,0), b=FUV_post_si(fi,1), c=FUV_post_si(fi,2);
            if (a != bad_angle_v && b != bad_angle_v && c != bad_angle_v) continue;
            d.bad_v_faces.push_back({a, b, c});
            d.bad_v_face_uvs.push_back({UV_post_si.row(a),
                                        UV_post_si.row(b),
                                        UV_post_si.row(c)});
          }

          if (FILE* lf = SSP_rej_log_file()) d.write(lf);
          if (s_angle_rej <= 5) d.write(stderr);
        }
        return false;
      }
    }

    store_sheet_data:
    // Store SheetData
    SheetData sd;
    sd.global_sheet_id = local_to_global_sid.count(sid) ? local_to_global_sid.at(sid) : sid;
    sd.b          = b_si;
    sd.subsetVIdx = subsetVIdx_si;
    sd.UV_pre     = UV_pre_si;
    sd.UV_post    = UV_post_si;
    sd.FUV_pre    = FUV_pre_si;
    sd.FUV_post   = FUV_post_si;
    sd.FIdx_pre   = FIdx_pre_si;
    sd.FIdx_post  = FIdx_post_si;
    sd.V_pre      = V_pre_si;   // exact 3D ring geometry before collapse
    sd.V_post     = V_post_si;  // exact 3D ring geometry after collapse (survivor at p)
    sd.has_double_cover = dc_viz_si.has_data;
    sd.FUV_dc_pre    = dc_viz_si.FUV_dc_pre;
    sd.FUV_dc_post   = dc_viz_si.FUV_dc_post;
    sd.UV_dc_pre     = dc_viz_si.UV_dc_pre;
    sd.UV_dc_post    = dc_viz_si.UV_dc_post;
    sd.dc_B_glued         = dc_viz_si.B_glued;
    sd.dc_B_reflected     = dc_viz_si.B_reflected;
    sd.dc_uv_symmetric    = dc_viz_si.dc_uv_symmetric;
    sd.dc_uv_asym_max_err = dc_viz_si.dc_uv_asym_max_err;
    data.sheets.push_back(sd);

    // First successful sheet → set top-level 3D data (for display and Nsv/Ndv compat)
    if (!any_sheet_ok) {
      data.V_pre  = V_pre_si;
      data.V_post = V_post_si;
      data.Nsv    = Nsv_local;
      data.Ndv    = Ndv_local;
    }

    for (int ii = 0; ii < FIdx_pre_si.size(); ii++)
      FIdx_combined.insert(FIdx_pre_si(ii));

    any_sheet_ok = true;
  }

  if (!any_sheet_ok) {
    if (is_seam_collapse)
      SEAM_LOG("[SEAM-FAIL-ALL-SHEETS]  e=(%d,%d) vi=%d vj=%d  active_sheets=%zu\n",
        E(e,0), E(e,1), vi, vj, active_sheets.size());
#ifdef SSP_LSCM_LOG
    static int saf_count = 0;
    static int saf_total = 0;
    saf_total++;
    if (saf_count < 40) {
      saf_count++;
      const vector<int> & dfaces = (!dIsE0 ? Nsf : Ndf);
      fprintf(stderr,
        "[SHEET-ALL-FAILED] reject#%d(total=%d)  seq=%zu  e=(%d,%d) s=%d d=%d  "
        "active_sheets=%zu  real_faces_of_d=[",
        saf_count, saf_total, decInfo.size(),
        E(e,0), E(e,1), s, d, active_sheets.size());
      for (int f : dfaces)
        if (!null_face(f) && f < numOrigFaces) fprintf(stderr, "%d ", f);
      fprintf(stderr, "]\n");
    }
#endif
    return false;
  }

  // ---- Seam UV-consistency check ----
  // Every active sheet of a seam collapse solves its own independent
  // joint_lscm, so vi/vj/vk (the merged post-collapse point) are NOT
  // expected to land on the same UV coordinates across sheets. Log every
  // case where they differ by more than 1e-9, so the extent of this
  // misalignment can be audited across a whole run rather than only
  // inspected interactively (see 10_collapse_viz's "UV View").
  if (is_seam_collapse && data.sheets.size() > 1) {
    constexpr double kSeamUvTol = 1e-9;

    // extract(sheet) -> (found, uv). "vk" = the merged post-collapse point:
    // UV_post.row(local vi) — vi is always the survivor (get_post_faces
    // remaps vj onto vi), so that row holds the solved merged position.
    auto check_point = [&](const char * label, auto extract) {
      struct Sample { int sheet_idx; int global_sid; Eigen::RowVector2d uv; };
      vector<Sample> samples;
      for (int si = 0; si < (int)data.sheets.size(); si++) {
        Eigen::RowVector2d uv;
        if (extract(data.sheets[si], uv))
          samples.push_back({si, data.sheets[si].global_sheet_id, uv});
      }
      if (samples.size() < 2) return;
      const Sample & ref = samples[0];
      for (size_t k = 1; k < samples.size(); k++) {
        double diff = (samples[k].uv - ref.uv).norm();
        if (diff > kSeamUvTol) {
          SEAM_UV_LOG(
            "[SEAM-UV-MISMATCH] collapse=#%zu e=(%d,%d) point=%s "
            "sheet=%d(sid=%d) UV=(%.9f,%.9f)  ref_sheet=%d(sid=%d) ref_UV=(%.9f,%.9f)  diff=%.9e\n",
            decInfo.size(), E(e,0), E(e,1), label,
            samples[k].sheet_idx, samples[k].global_sid, samples[k].uv(0), samples[k].uv(1),
            ref.sheet_idx, ref.global_sid, ref.uv(0), ref.uv(1), diff);
        }
      }
    };

    check_point("vi", [](const SheetData & sd, Eigen::RowVector2d & out) -> bool {
      if (sd.b.size() < 1) return false;
      int lvi = sd.b(0);
      if (lvi < 0 || lvi >= sd.UV_pre.rows()) return false;
      out = sd.UV_pre.row(lvi);
      return true;
    });
    check_point("vj", [](const SheetData & sd, Eigen::RowVector2d & out) -> bool {
      if (sd.b.size() < 2) return false;
      int lvj = sd.b(1);
      if (lvj < 0 || lvj >= sd.UV_pre.rows()) return false;
      out = sd.UV_pre.row(lvj);
      return true;
    });
    check_point("vk", [](const SheetData & sd, Eigen::RowVector2d & out) -> bool {
      if (sd.b.size() < 1) return false;
      int lvi = sd.b(0);
      if (lvi < 0 || lvi >= sd.UV_post.rows()) return false;
      out = sd.UV_post.row(lvi);
      return true;
    });

    fflush(s_seam_uv_log ? s_seam_uv_log : stderr);
  }

  // [NON-ACTIVE-SHEET] Faces of d that Pass 2 will remap (d→s in gF) but that
  // are NOT in any active sheet's one-ring. Only infinity faces get here: a
  // real such face rejects the collapse (after the active-sheet detection), so
  // no per-face UV is ever needed. Recorded for diagnostics only.
  {
    const vector<int> & nV2Fd_check = (!dIsE0 ? Nsf : Ndf);
    int nas_count = 0;
#ifdef SSP_LSCM_LOG
    static int nas_log = 0;
#endif

    for (int f : nV2Fd_check) {
      if (null_face(f) || f >= numOrigFaces) continue;
      if (FIdx_combined.find(f) != FIdx_combined.end()) continue;
      nas_count++;

      NonActiveSheetFace naf;
      naf.face_idx  = f;
      naf.sheet_id  = (int)faceSheetID(f);
      for (int c = 0; c < 3; c++)
        if (std::isinf(V(F(f,c), 0))) { naf.is_infinity_face = true; break; }
      naf.p0 = V.row(F(f,0)).head<3>().transpose();
      naf.p1 = V.row(F(f,1)).head<3>().transpose();
      naf.p2 = V.row(F(f,2)).head<3>().transpose();
      data.non_active_faces.push_back(naf);

#ifdef SSP_LSCM_LOG
      if (nas_log < 30) {
        nas_log++;
        if (naf.is_infinity_face) {
          fprintf(stderr,
            "[NON-ACTIVE-SHEET-FACE] collapse=%zu  face=%d  sheet=%d"
            "  → infinity face, skipped\n",
            decInfo.size(), f, naf.sheet_id);
        } else {
          fprintf(stderr,
            "[NON-ACTIVE-SHEET-FACE] collapse=%zu  face=%d  sheet=%d  "
            "d=%d s=%d  active_sheets=[",
            decInfo.size(), f, naf.sheet_id, d, s);
          for (int sid : active_sheets) fprintf(stderr, "%d ", sid);
          fprintf(stderr, "]  (unexpected: real faces reject the collapse)\n");
        }
      }
#endif
    }
#ifdef SSP_LSCM_LOG
    if (nas_count > 0) {
      static int nas_summary = 0;
      if (nas_summary < 10) {
        nas_summary++;
        fprintf(stderr,
          "[NON-ACTIVE-SHEET-SUMMARY] collapse=%zu  %d face(s) got SheetData+decIM\n",
          decInfo.size(), nas_count);
      }
    }
#endif
  }

  // Build combined FIdx_onering_pre AFTER non-active faces are folded in.
  FIdx_onering_pre.resize((int)FIdx_combined.size());
  { int fi = 0; for (int f : FIdx_combined) FIdx_onering_pre(fi++) = f; }

  // ================================================================
  // VF-based two-pass topology update
  // (replaces EF/EI loop — EF/EI are left stale after this point)
  // nV2Fd = all faces of the absorbed vertex d (real + infinity)
  // ================================================================
  const vector<int> & nV2Fd = (!dIsE0 ? Nsf : Ndf);

  V.row(s) = p;
  V.row(d) = p;

  const auto kill_edge = [&](const int ek) {
    E(ek,0) = IGL_COLLAPSE_EDGE_NULL; E(ek,1) = IGL_COLLAPSE_EDGE_NULL;
    EF(ek,0)= IGL_COLLAPSE_EDGE_NULL; EF(ek,1)= IGL_COLLAPSE_EDGE_NULL;
    EI(ek,0)= IGL_COLLAPSE_EDGE_NULL; EI(ek,1)= IGL_COLLAPSE_EDGE_NULL;
  };

  a_e1 = -1; a_e2 = -1; a_f1 = -1; a_f2 = -1;
  int flap_count = 0;

  // Pass 1: find flap faces (contain both s and d), kill them and their edges
  for (int f : nV2Fd) {
    if (null_face(f)) continue;
    int cs = -1, cd = -1;
    for (int c = 0; c < 3; c++) {
      if      (F(f,c) == s) cs = c;
      else if (F(f,c) == d) cd = c;
    }
    if (cs < 0 || cd < 0) continue;  // not a flap

    // edge opposite s-corner = edge(d, ca) → kill it
    // edge opposite d-corner = edge(s, ca) → keep it
    const int e_kill = EMAP(f + m*cs);
    const int e_keep = EMAP(f + m*cd);

    // Redirect EMAP in other faces of nV2Fd: e_kill → e_keep
    for (int fa : nV2Fd) {
      if (fa == f || null_face(fa)) continue;
      for (int c = 0; c < 3; c++)
        if (EMAP(fa + m*c) == e_kill) EMAP(fa + m*c) = e_keep;
    }

    kill_edge(e_kill);
    EQ(e_kill) = -1;  // mark dead in priority queue

    F(f,0) = IGL_COLLAPSE_EDGE_NULL;
    F(f,1) = IGL_COLLAPSE_EDGE_NULL;
    F(f,2) = IGL_COLLAPSE_EDGE_NULL;

    if (flap_count == 0) { a_e1 = e_kill; a_f1 = f; }
    else if (flap_count == 1) { a_e2 = e_kill; a_f2 = f; }
    flap_count++;
  }

  data.numFlapFaces = flap_count;  // 2 = manifold interior, >2 = seam edge

  // Pass 2: remap d → s in all surviving faces of nV2Fd
  for (int f : nV2Fd) {
    if (null_face(f)) continue;
    for (int c = 0; c < 3; c++) {
      if (F(f,c) == d) {
        const int e1 = EMAP(f + m*((c+1)%3));
        const int e2 = EMAP(f + m*((c+2)%3));
        if (E(e1,0) == d) E(e1,0) = s; else if (E(e1,1) == d) E(e1,1) = s;
        if (E(e2,0) == d) E(e2,0) = s; else if (E(e2,1) == d) E(e2,1) = s;
        F(f,c) = s;
        break;
      }
    }
  }

  kill_edge(e);  // kill the collapsed edge itself

  return true;
}


// ============================================================
// Outer overload
// Pops from queue, collects VF-based one-ring, calls inner overload,
// merges VF[d] → VF[s], re-enqueues surviving neighbor edges.
// ============================================================
bool SSP_collapse_edge(
  const decimate_cost_and_placement_func & cost_and_placement,
  const decimate_pre_collapse_func       & pre_collapse,
  const decimate_post_collapse_func      & post_collapse,
  Eigen::MatrixXd & V,
  Eigen::MatrixXi & F,
  Eigen::MatrixXi & E,
  Eigen::VectorXi & EMAP,
  Eigen::MatrixXi & EF,
  Eigen::MatrixXi & EI,
  min_heap< std::tuple<double,int,int> > & Q,
  Eigen::VectorXi & EQ,
  Eigen::MatrixXd & C,
  int & e,
  int & e1,
  int & e2,
  int & f1,
  int & f2,
  std::vector<single_collapse_data> & decInfo,
  std::vector<std::vector<int>> & decIM,
  std::vector<std::vector<int>> * VF,
  const Eigen::VectorXi & faceSheetID)
{
  using namespace Eigen;
  using namespace igl;
  using namespace std;

  const int numOrigFaces = (int)faceSheetID.size();
  const int m = F.rows();

  // VF-based one-ring collector (replaces igl::circulation)
  // Returns all non-null faces incident on v (real + infinity).
  // verts = sorted set of all neighbor vertices (includes infVtx if boundary).
  auto collect_onering = [&](const int v,
                              vector<int> & faces,
                              vector<int> & verts)
  {
    faces.clear(); verts.clear();
    set<int> vset;
    int inf_count = 0;
    for (const int f : (*VF)[v]) {
      if (F(f,0) == IGL_COLLAPSE_EDGE_NULL &&
          F(f,1) == IGL_COLLAPSE_EDGE_NULL &&
          F(f,2) == IGL_COLLAPSE_EDGE_NULL) continue;
      if (f >= numOrigFaces) inf_count++;
      faces.push_back(f);
      for (int c = 0; c < 3; c++)
        if (F(f,c) != v) vset.insert(F(f,c));
    }
    verts.assign(vset.begin(), vset.end());

#ifdef SSP_LSCM_LOG
    static int co_log = 0;
    if (inf_count > 0 && co_log < 5) {
      co_log++;
      fprintf(stderr, "[collect_onering] v=%d  faces=%zu  inf=%d\n",
              v, faces.size(), inf_count);
    }
#endif
  };

  // Pop lowest-cost valid edge
  tuple<double,int,int> p;
  while (true) {
    if (Q.empty()) return false;
    p = Q.top();
    if (get<0>(p) == numeric_limits<double>::infinity()) return false;
    Q.pop();
    e = get<1>(p);
    if (get<2>(p) == EQ(e)) {
      // Safety: skip edges killed by VF topology update but not yet dequeued
      if (E(e,0) == IGL_COLLAPSE_EDGE_NULL) { EQ(e) = -1; continue; }
      break;
    }
    assert(get<2>(p) < EQ(e) || EQ(e) == -1);
  }

  // Capture s/d before inner overload calls kill_edge(e)
  const int sv0 = (E(e,0) < E(e,1)) ? E(e,0) : E(e,1);
  const int dv0 = (E(e,0) < E(e,1)) ? E(e,1) : E(e,0);
  s_last_sv = sv0;
  s_last_dv = dv0;

  // Collect one-rings via VF (real + infinity faces; order is unimportant here)
  vector<int> Nsf, Nsv_verts;   // faces and neighbour vertices of E(e,1)
  vector<int> Ndf, Ndv_verts;   // faces and neighbour vertices of E(e,0)
  collect_onering(E(e,1), Nsf, Nsv_verts);
  collect_onering(E(e,0), Ndf, Ndv_verts);

  if ((int)Nsv_verts.size() < 2 || (int)Ndv_verts.size() < 2) {
#ifdef SSP_LSCM_LOG
    static int bogus = 0;
    if (bogus < 5) {
      bogus++;
      fprintf(stderr, "[BOGUS ONE-RING] e=%d E=(%d,%d)  Nsv=%zu  Ndv=%zu\n",
              e, E(e,0), E(e,1), Nsv_verts.size(), Ndv_verts.size());
    }
#endif
    EQ(e)++;
    Q.emplace(numeric_limits<double>::infinity(), e, EQ(e));
    return false;
  }

  bool collapsed = true;
  single_collapse_data data;
  VectorXi FIdx_onering_pre;

  if (pre_collapse(V, F, E, EMAP, EF, EI, Q, EQ, C, e)) {
    collapsed = SSP_collapse_edge(
        e, C.row(e),
        Nsv_verts, Nsf, Ndv_verts, Ndf,
        V, F, E, EMAP, EF, EI,
        e1, e2, f1, f2,
        decInfo, decIM, data, FIdx_onering_pre,
        faceSheetID, *VF, EQ);
  } else {
    collapsed = false;
  }
  int sv = sv0, dv = dv0;
  if (g_swap_done) { sv = dv0; dv = sv0; s_last_sv = sv; s_last_dv = dv; g_swap_done = false; }

  if (collapsed && SSP_merge_hook) SSP_merge_hook(sv, dv);
  post_collapse(V, F, E, EMAP, EF, EI, Q, EQ, C, e, e1, e2, f1, f2, collapsed);

  if (collapsed) {
    decInfo.push_back(data);

    // Update decIM for all pre-collapse real faces
    for (int ii = 0; ii < FIdx_onering_pre.size(); ii++)
      decIM[FIdx_onering_pre(ii)].push_back((int)decInfo.size() - 1);

    // Mark killed flap edges dead in queue (inner already set EQ(e_kill)=-1 directly;
    // guard for the first two for backward-compat with post_collapse callbacks)
    if (e1 >= 0) EQ(e1) = -1;
    if (e2 >= 0) EQ(e2) = -1;

    // Merge VF[dv] → VF[sv] (lazy: null faces filtered in collect_onering next call)
    (*VF)[sv].insert((*VF)[sv].end(), (*VF)[dv].begin(), (*VF)[dv].end());
    (*VF)[dv].clear();

    // Re-enqueue edges of surviving neighbor faces
    vector<int> Nf;
    Nf.reserve(Nsf.size() + Ndf.size());
    Nf.insert(Nf.end(), Nsf.begin(), Nsf.end());
    Nf.insert(Nf.end(), Ndf.begin(), Ndf.end());
    sort(Nf.begin(), Nf.end());
    Nf.erase(unique(Nf.begin(), Nf.end()), Nf.end());

    vector<int> Ne;
    Ne.reserve(3*Nf.size());
    for (auto & n : Nf) {
      if (F(n,0) == IGL_COLLAPSE_EDGE_NULL &&
          F(n,1) == IGL_COLLAPSE_EDGE_NULL &&
          F(n,2) == IGL_COLLAPSE_EDGE_NULL) continue;
      for (int v = 0; v < 3; v++)
        Ne.push_back(EMAP(v*m + n));
    }
    sort(Ne.begin(), Ne.end());
    Ne.erase(unique(Ne.begin(), Ne.end()), Ne.end());

    for (auto & ei : Ne) {
      if (E(ei,0) == IGL_COLLAPSE_EDGE_NULL) continue;  // skip killed edges
      double cost;
      RowVectorXd place;
      cost_and_placement(ei, V, F, E, EMAP, EF, EI, cost, place);
      EQ(ei)++;
      Q.emplace(cost, ei, EQ(ei));
      C.row(ei) = place;
    }
  } else {
    EQ(e)++;
    Q.emplace(numeric_limits<double>::infinity(), e, EQ(e));
  }

  return collapsed;
}
