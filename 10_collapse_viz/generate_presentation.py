import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

def build_presentation(output_path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    COLOR_TITLE = RGBColor(20, 35, 60)         # Deep navy
    COLOR_SUBTITLE = RGBColor(90, 100, 110)    # Slate
    COLOR_BODY = RGBColor(30, 30, 30)          # Charcoal black
    COLOR_HEADER_BG = RGBColor(235, 240, 245)  # Light header
    COLOR_BORDER = RGBColor(205, 212, 220)     # Light grey border
    COLOR_CARD_BG = RGBColor(250, 251, 252)    # Subtle card
    COLOR_ACCENT = RGBColor(0, 102, 204)       # Blue accent
    COLOR_BAD = RGBColor(180, 30, 30)          # Dark red for degraded numbers

    def add_slide_header(slide, title, subtitle=None):
        tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.733), Inches(1.1))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(26)
        p.font.bold = True
        p.font.color.rgb = COLOR_TITLE
        
        if subtitle:
            p2 = tf.add_paragraph()
            p2.text = subtitle
            p2.font.size = Pt(16)
            p2.font.color.rgb = COLOR_SUBTITLE
            p2.space_before = Pt(4)

    def style_table(table, headers, data, col_widths, highlight_rows=None, bold_cols=None, font_size=15):
        for idx, w in enumerate(col_widths):
            table.columns[idx].width = Inches(w)
            
        # Header
        for c_idx, h in enumerate(headers):
            cell = table.cell(0, c_idx)
            cell.text = h
            cell.fill.solid()
            cell.fill.fore_color.rgb = COLOR_HEADER_BG
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(font_size + 1)
            p.font.bold = True
            p.font.color.rgb = COLOR_TITLE
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            
        # Data
        for r_idx, row in enumerate(data):
            for c_idx, val in enumerate(row):
                cell = table.cell(r_idx + 1, c_idx)
                cell.text = str(val)
                p = cell.text_frame.paragraphs[0]
                p.font.size = Pt(font_size)
                p.font.color.rgb = COLOR_BODY
                cell.margin_top = Inches(0.05)
                cell.margin_bottom = Inches(0.05)
                cell.margin_left = Inches(0.08)
                cell.margin_right = Inches(0.08)
                
                if c_idx == 0:
                    p.font.bold = True
                    p.font.color.rgb = COLOR_TITLE
                if bold_cols and c_idx in bold_cols:
                    p.font.bold = True
                if highlight_rows and r_idx in highlight_rows:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor(255, 238, 238)
                    if c_idx > 0:
                        p.font.color.rgb = COLOR_BAD
                        p.font.bold = True

    # -------------------------------------------------------------
    # SLIDE 1: Title
    # -------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Subdivided MAT Relaxation"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p2 = tf.add_paragraph()
    p2.text = "Newton Solver vs. Solve + Project Pipeline"
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_ACCENT
    p2.space_before = Pt(8)
    
    p3 = tf.add_paragraph()
    p3.text = "Process Breakdown & Experimental Evaluation on Mesh ABC 00040057"
    p3.font.size = Pt(18)
    p3.font.color.rgb = COLOR_SUBTITLE
    p3.space_before = Pt(12)
    
    bullets_s1 = [
        "Part 1: How the Solve + Project relaxation pipeline works step-by-step",
        "Part 2: Experimental validation across Level 3 & Level 4 subdivisions",
        "Part 3: Performance, parameter sweeps, and stability limits"
    ]
    for b in bullets_s1:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(8)

    # -------------------------------------------------------------
    # SLIDE 2: Methods Compared
    # -------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    add_slide_header(s2, "Methods Compared", "Non-linear tangent plane solve vs. sparse linear solve with projection")
    
    card1 = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb = s2.shapes.add_textbox(Inches(1.1), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Newton Solver (subdiv_relax.cpp)"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    bullets1 = [
        "Iterative tangent-plane solves with line search.",
        "Vertices move strictly along sheets/seams.",
        "Reaches exact resting state (0 flipped faces).",
        "Runtime: 2.1 s at level 3.",
        "Rim-crowding: Concave rims pull interior vertices onto seams, degrading worst angle (1st % = 9.6°)."
    ]
    for b in bullets1:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(8)

    card2 = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb = s2.shapes.add_textbox(Inches(7.2), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Solve + Project (subdiv_relax_solve_project.cpp)"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    bullets2 = [
        "One linear 3D sparse solve (L x = 0) per pass, then project onto the MAT geometry.",
        "Pass 1: Seam curves (anchors as boundary values).\nPass 2: Sheets (curves held fixed).",
        "Runtime: 0.1 s at level 3 (21x faster).",
        "Failure mode: Unanchored closed loops collapse to single points.",
        "Anchors: Fixed count vs. Douglas-Peucker tolerance."
    ]
    for b in bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(8)

    # -------------------------------------------------------------
    # SLIDE 3: Quality Metrics Explained
    # -------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    add_slide_header(s3, "Quality Measurements & Metrics Explained", "Definitions of numerical and geometric evaluation metrics")
    
    card1 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb = s3.shapes.add_textbox(Inches(1.1), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Convergence & Distance Metrics"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    m_bullets1 = [
        "One-step move (0 = at rest):\nMax vertex displacement if one more plain relaxation step is taken (in bbox diagonal units). Measures distance to true resting state.",
        "3D solution off MAT before projection:\nMax distance free curve/sheet vertices drift off the MAT geometry during the 3D Laplacian solve prior to projection.",
        "Tracker counters:\nInvariance check ensuring all 1,168 collapses maintain valid vertex-to-face mappings with 0 errors."
    ]
    for b in m_bullets1:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    card2 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb = s3.shapes.add_textbox(Inches(7.2), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Mesh & Triangle Quality"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    m_bullets2 = [
        "Edge-length CV (std / mean):\nCoefficient of variation of edge lengths. Lower values mean more uniform sampling (seed baseline = 0.368).",
        "Smallest angle percentiles (1st, median):\nSmallest interior angle per triangle. 1st % captures needle triangles; median captures typical triangle shape (equilateral = 60°).",
        "Degenerate / Flipped triangles:\nNumber of zero-area/sliver triangles and triangles whose normals flipped relative to the seed mesh."
    ]
    for b in m_bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 4: Process Step 1 - Role Classification & Boundary Setup
    # -------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    add_slide_header(s4, "Process Step 1: Role Classification & Boundary Pinning", "How vertices and topological structures are categorized before solving")
    
    card1 = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb = s4.shapes.add_textbox(Inches(1.1), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Structural Hierarchy"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p1_bullets1 = [
        "Junctions (0D Fixed):\nVertices shared across 3+ sheets/seams. Strictly fixed at their seed positions to anchor the MAT topology.",
        "Curves & Seams (1D Free):\nVertices along seam lines and boundary rims. Constrained to move only along their assigned 1D polylines.",
        "Sheets (2D Free):\nInterior surface vertices. Constrained to lie on their assigned 2D MAT sheets."
    ]
    for b in p1_bullets1:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    card2 = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb = s4.shapes.add_textbox(Inches(7.2), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Loop Pinning & Initial Validation"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p1_bullets2 = [
        "Unanchored Loop Pinning:\nClosed curve loops with no junctions can slide freely as a rigid ring. One vertex per loop is pinned to eliminate translational degrees of freedom.",
        "Seed Self-Projection:\nEvery vertex is projected once onto its structure at the seed position to verify valid initial barycentric coordinates.",
        "Fixed / Free Partitioning:\nFree vertices are indexed into contiguous arrays for sparse matrix assembly."
    ]
    for b in p1_bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 5: Process Step 2 - Adaptive Curve Anchoring (Douglas-Peucker)
    # -------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    add_slide_header(s5, "Process Step 2: Adaptive Curve Anchoring (Douglas-Peucker)", "Preventing seam collapse by fixing vertices where curves deviate from straight chords")
    
    card1 = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb = s5.shapes.add_textbox(Inches(1.1), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Why Anchors Are Necessary"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p2_bullets1 = [
        "The Laplacian Pull:\nA 3D Laplacian solve (L x = 0) pulls each free vertex to the average position of its neighbors.",
        "Chord Collapse Phenomenon:\nBetween two fixed terminals, the solve places vertices along the straight chord in 3D Euclidean space.",
        "Curvature Distortion:\nIf a seam curves away from the chord, projecting the straight chord back onto the MAT bunches vertices and creates degenerate triangles."
    ]
    for b in p2_bullets1:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    card2 = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb = s5.shapes.add_textbox(Inches(7.2), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Douglas-Peucker Selection"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p2_bullets2 = [
        "Chain Extraction:\nSeams are decomposed into 1D chains between junctions, branch vertices, and free endpoints.",
        "Recursive Tolerance Test:\nFor each chain segment, finds the vertex farthest from the chord. If distance > t * diag, it is anchored and recursed.",
        "Geometry-Aware Efficiency:\nStraight seams receive 0 extra anchors; highly curved loops receive anchors exactly where needed."
    ]
    for b in p2_bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 6: Process Step 3 - Stage 1: Seam Curve Solve & Projection
    # -------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    add_slide_header(s6, "Process Step 3: Stage 1 — Seam Curve Solve & Projection", "Relaxing the 1D wireframe boundary network before solving sheets")
    
    card1 = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb = s6.shapes.add_textbox(Inches(1.1), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "1. Linear 3D Curve Solve"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p3_bullets1 = [
        "System Assembly:\nBuilds a sparse 1D graph Laplacian L_curve x = rhs for free curve vertices.",
        "Boundary Conditions:\nJunctions, pinned loop vertices, and DP anchors act as fixed Dirichlet boundaries on the RHS.",
        "Fast Cholesky Factorization:\nSolved in 3D using Sparse Cholesky (SimplicialLDLT) in under 10 ms.",
        "Output: Evenly spaced 3D vertex positions along chords between anchors."
    ]
    for b in p3_bullets1:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    card2 = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb = s6.shapes.add_textbox(Inches(7.2), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "2. 1D Polyline Projection"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p3_bullets2 = [
        "Parallel Local Search:\nEach solved 3D point is projected onto its assigned MAT polyline segment via closest-point query.",
        "Barycentric Parameterization:\nUpdates 1D arc-length parameter t in [0, 1] on the carrier MAT edge.",
        "Locked Boundaries:\nRelaxed curve vertices are now locked in place to serve as fixed Dirichlet boundary values for sheets."
    ]
    for b in p3_bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 7: Process Step 4 - Stage 2: Sheet Solve & Projection
    # -------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    add_slide_header(s7, "Process Step 4: Stage 2 — Sheet Solve & Projection", "Relaxing interior sheet vertices against locked boundary curves")
    
    card1 = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb = s7.shapes.add_textbox(Inches(1.1), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "1. Linear 3D Sheet Solve"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p4_bullets1 = [
        "System Assembly:\nAssembles sparse 2D triangulation Laplacian L_sheet x = rhs for all free sheet vertices.",
        "Dirichlet Boundary Rims:\nLocked curve vertices from Stage 1 form the boundary constraints on the RHS.",
        "Symmetric Positive Definite:\nSolved via Sparse Cholesky factorization in ~0.08 s for ~80,000 vertices.",
        "No Iteration Needed:\nDirectly computes smooth interior distribution in one shot."
    ]
    for b in p4_bullets1:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    card2 = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb = s7.shapes.add_textbox(Inches(7.2), Inches(1.8), Inches(5.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "2. 2D Surface BVH Projection"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    p4_bullets2 = [
        "AABB BVH Tree Queries:\nEach 3D point is projected onto its designated MAT sheet triangles using per-sheet BVH trees.",
        "Barycentric Calculation:\nComputes exact triangle barycentric coordinates (u, v, w) with edge-clamp fallback for robust handling.",
        "Final Mesh Update:\nUpdates 3D vertex positions and carrier barycentric coordinates in M.V and M.fineBary."
    ]
    for b in p4_bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 8: Process Summary Flowchart
    # -------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    add_slide_header(s8, "Process Summary: End-to-End Pipeline Flow", "The complete two-pass solve + project sequence")

    card1 = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(3.6), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb1 = s8.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(3.2), Inches(4.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "Phase 1: Setup"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    f1_bullets = [
        "1. Classify vertices into Junctions, Curves, and Sheets.",
        "2. Pin 1 vertex on unanchored closed loops.",
        "3. Run Douglas-Peucker on seams with tolerance t * diag to place anchors.",
        "4. Self-project seed vertices."
    ]
    for b in f1_bullets:
        p = tf1.add_paragraph()
        p.text = b
        p.font.size = Pt(15)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    card2 = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.8), Inches(1.6), Inches(3.7), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb2 = s8.shapes.add_textbox(Inches(5.0), Inches(1.8), Inches(3.3), Inches(4.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "Phase 2: Solve + Project"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    f2_bullets = [
        "5. Solve L_curve x = 0 with fixed anchors & junctions.",
        "6. Project curve vertices onto MAT polyline edges.",
        "7. Solve L_sheet x = 0 with projected curves as fixed boundaries.",
        "8. Project sheet vertices onto MAT triangles via BVH."
    ]
    for b in f2_bullets:
        p = tf2.add_paragraph()
        p.text = b
        p.font.size = Pt(15)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    card3 = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.8), Inches(1.6), Inches(3.7), Inches(5.3))
    card3.fill.solid()
    card3.fill.fore_color.rgb = COLOR_CARD_BG
    card3.line.color.rgb = COLOR_BORDER
    
    tb3 = s8.shapes.add_textbox(Inches(9.0), Inches(1.8), Inches(3.3), Inches(4.8))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "Phase 3: Validation"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    f3_bullets = [
        "9. Check one-step Jacobi relaxation move (evaluates rest state).",
        "10. Verify valid barycentric coords & non-negativity.",
        "11. Check zero degenerate / flipped triangles.",
        "12. Run decimation tracker (1,168 collapses)."
    ]
    for b in f3_bullets:
        p = tf3.add_paragraph()
        p.text = b
        p.font.size = Pt(15)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 9: Level 3 Fixed Anchors
    # -------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    add_slide_header(s9, "Level 3: Newton vs. Fixed Curve Anchors", "Mesh ABC 00040057 (173,760 faces)")
    
    headers = ["Metric", "Newton", "Plain S+P", "+10 Anchors", "+50 Anchors"]
    data = [
        ["Runtime", "2.1 s", "0.1 s", "0.1 s", "0.1 s"],
        ["Extra anchors", "0", "0", "354", "1,686 (17%)"],
        ["One-step move", "3e-16", "0.044", "0.0084", "0.0057"],
        ["Curve off MAT", "—", "0.117", "0.057", "0.022"],
        ["Edge CV (seed 0.368)", "0.373", "2.58", "1.23", "0.360"],
        ["Angle 1st % (16.1°)", "9.6°", "0°", "0°", "19.5°"],
        ["Angle median (40.7°)", "41.7°", "0°", "38.9°", "43.2°"],
        ["Degenerate faces", "1", "79,998", "3,452", "14"],
        ["Flipped faces", "0", "71,342", "7,102", "12"]
    ]
    
    table_s9 = s9.shapes.add_table(len(data)+1, len(headers), Inches(0.8), Inches(1.6), Inches(7.5), Inches(5.3)).table
    style_table(table_s9, headers, data, [2.3, 1.2, 1.3, 1.3, 1.4], bold_cols=[4], font_size=15)
    
    tb = s9.shapes.add_textbox(Inches(8.6), Inches(1.6), Inches(4.0), Inches(5.3))
    tf = tb.text_frame
    tf.word_wrap = True
    
    points_s9 = [
        "Plain solve collapses: 26 closed loops with 1 pin collapse into single points (80k degenerate).",
        "10 anchors: Seam spans (~200 vertices) form chords up to 0.057 diag off MAT -> 3,452 degenerate.",
        "50 anchors: Beats Newton on angle percentiles (19.5° vs 9.6°) by avoiding rim-crowding.",
        "Cost: Freezes 17% of seam vertices; leaves 14 degenerate and 12 flipped triangles."
    ]
    for idx, pt in enumerate(points_s9):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = "• " + pt
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 10: Adaptive Anchors (Douglas-Peucker)
    # -------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    add_slide_header(s10, "Adaptive Anchors via Douglas-Peucker (Level 3)", "Placing anchors only where seam curvature departs from chord by > tolerance t")
    
    headers = ["Metric", "Newton", "Fixed 50", "Adapt 1e-2", "Adapt 3e-3", "Adapt 1e-3"]
    data = [
        ["Anchors", "0", "1,712", "202", "375", "558"],
        ["One-step move", "3e-16", "0.0057", "0.0020", "0.00044", "0.00028"],
        ["Edge-length CV", "0.373", "0.360", "0.360", "0.354", "0.354"],
        ["Angle 1st %", "9.6°", "19.5°", "16.8°", "17.9°", "17.9°"],
        ["Angle median", "41.7°", "43.2°", "41.8°", "42.4°", "42.5°"],
        ["Degenerate", "1", "14", "15", "2", "2"],
        ["Flipped", "0", "12", "17", "5", "5"]
    ]
    
    table_s10 = s10.shapes.add_table(len(data)+1, len(headers), Inches(0.8), Inches(1.6), Inches(7.8), Inches(5.3)).table
    style_table(table_s10, headers, data, [2.0, 1.1, 1.1, 1.2, 1.2, 1.2], bold_cols=[4], font_size=15)
    
    tb = s10.shapes.add_textbox(Inches(8.9), Inches(1.6), Inches(3.8), Inches(5.3))
    tf = tb.text_frame
    tf.word_wrap = True
    
    points_s10 = [
        "Motivation: Fixed counts over-anchor straight seams and under-anchor curves. DP places anchors only where needed.",
        "Adaptive 3e-3 is the best balance: Uses 375 anchors (4.6x fewer than fixed 50), with 2 degenerate and 5 flipped faces.",
        "Near resting state: One-step move drops to 0.00044 diag (13x closer to resting state).",
        "Convergence: Tightening to 1e-3 gives identical results."
    ]
    for idx, pt in enumerate(points_s10):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = "• " + pt
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 11: Tolerance Sweep (Level 3)
    # -------------------------------------------------------------
    s11 = prs.slides.add_slide(blank_layout)
    add_slide_header(s11, "Tolerance Sweep & Failure Threshold (Level 3)", "Sweep of anchor tolerance t (diag units) on ABC 00040057")
    
    headers = ["tol (diag)", "Anchors", "Chord Err", "Angle 1st% / Med", "Edge CV", "Degen", "Flipped"]
    data = [
        ["1e-3", "558", "0.00099", "17.9° / 42.5°", "0.354", "2", "5"],
        ["3e-3", "375", "0.0030", "17.9° / 42.4°", "0.354", "2", "5"],
        ["1e-2", "202", "0.0097", "16.8° / 41.8°", "0.360", "15", "17"],
        ["1.25e-2", "170", "0.0124", "12.5° / 41.4°", "0.380", "139", "278"],
        ["2e-2", "136", "0.0194", "7.8° / 40.6°", "0.413", "326", "554"],
        ["5e-2", "64", "0.0495", "0.0° / 31.8°", "0.748", "5,684", "9,472"],
        ["1.0", "26", "0.117", "0.0° / 0.0°", "2.58", "79,998", "71,342"]
    ]
    
    table_s11 = s11.shapes.add_table(len(data)+1, len(headers), Inches(0.8), Inches(1.6), Inches(7.8), Inches(5.3)).table
    style_table(table_s11, headers, data, [1.2, 1.0, 1.3, 1.6, 1.0, 0.9, 0.8], highlight_rows=[3], font_size=15)
    
    tb = s11.shapes.add_textbox(Inches(8.9), Inches(1.6), Inches(3.8), Inches(5.3))
    tf = tb.text_frame
    tf.word_wrap = True
    
    points_s11 = [
        "Break at 1.25e-2 diag: Degenerate faces jump 9x (15 -> 139) and flipped faces jump 16x (17 -> 278).",
        "Worst angle drops: 1st percentile angle falls to 12.5° (below seed 16.1°).",
        "Seed edge spacing: Break corresponds to ~4.4 to 5.6 seed edge lengths.",
        "Safe choice: tol <= 3e-3 diag (~1.3 edge lengths)."
    ]
    for idx, pt in enumerate(points_s11):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = "• " + pt
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 12: Level 4 Scaling Test
    # -------------------------------------------------------------
    s12 = prs.slides.add_slide(blank_layout)
    add_slide_header(s12, "Level 4 Scaling Test", "Testing whether tolerance breakpoint scales with edge length or geometry")
    
    headers = ["tol (diag)", "Anchors", "Angle 1st% / Med", "Edge CV", "Degen / 100k", "Flipped / 100k"]
    data = [
        ["2.5e-3", "401", "18.0° / 42.5°", "0.354", "2.2", "3.2"],
        ["4.0e-3", "342", "17.9° / 42.5°", "0.354", "2.7", "3.9"],
        ["5.0e-3", "310", "17.8° / 42.4°", "0.355", "2.3", "2.4"],
        ["6.25e-3", "282", "17.8° / 42.3°", "0.356", "2.3", "2.7"],
        ["7.5e-3", "251", "17.3° / 42.2°", "0.357", "2.7", "2.7"],
        ["8.75e-3", "217", "17.1° / 41.9°", "0.359", "4.5", "3.9"],
        ["1.0e-2", "202", "16.8° / 41.8°", "0.362", "15.7", "10.2"]
    ]
    
    table_s12 = s12.shapes.add_table(len(data)+1, len(headers), Inches(0.8), Inches(1.6), Inches(7.6), Inches(5.3)).table
    style_table(table_s12, headers, data, [1.3, 1.0, 1.7, 1.0, 1.3, 1.3], highlight_rows=[6], font_size=15)
    
    tb = s12.shapes.add_textbox(Inches(8.7), Inches(1.6), Inches(4.0), Inches(5.3))
    tf = tb.text_frame
    tf.word_wrap = True
    
    points_s12 = [
        "Hypothesis: Halving edge length at Level 4 should drop the break 50% (from 1.25e-2 to ~6.25e-3).",
        "Result: Break only shifted ~20% (to ~1e-2). Tolerances 5e-3 to 6.25e-3 remain fully stable.",
        "Explanation: Anchors are placed on the underlying seam geometry (which is unchanged by subdivision).",
        "Rule: Set tolerance in bbox diagonal units (3e-3 to 5e-3), not in sample spacings."
    ]
    for idx, pt in enumerate(points_s12):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = "• " + pt
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 13: Two-Pass vs Joint Solve
    # -------------------------------------------------------------
    s13 = prs.slides.add_slide(blank_layout)
    add_slide_header(s13, "Two-Pass Solve vs. Joint Solve", "Evaluating simultaneous seam + sheet solve against decoupled two-pass solve")
    
    headers = ["Run Configuration", "Sheets Off MAT", "Angle 1st%", "Degen", "Flipped"]
    data = [
        ["L3 tol 3e-3, 2-Pass", "0.00011", "17.9°", "2", "5"],
        ["L3 tol 3e-3, Joint", "0.00032", "16.5°", "260", "169"],
        ["L3 tol 1e-2, 2-Pass", "0.00013", "16.8°", "15", "17"],
        ["L3 tol 1e-2, Joint", "0.00110", "0.0°", "8,270", "4,488"],
        ["L4 tol 5e-3, 2-Pass", "0.00011", "17.8°", "16", "17"],
        ["L4 tol 5e-3, Joint", "0.00046", "0.0°", "11,513", "5,985"]
    ]
    
    table_s13 = s13.shapes.add_table(len(data)+1, len(headers), Inches(0.8), Inches(1.6), Inches(7.8), Inches(5.3)).table
    style_table(table_s13, headers, data, [2.5, 1.4, 1.3, 1.2, 1.2], highlight_rows=[1, 3, 5], font_size=15)
    
    tb = s13.shapes.add_textbox(Inches(8.9), Inches(1.6), Inches(3.8), Inches(5.3))
    tf = tb.text_frame
    tf.word_wrap = True
    
    points_s13 = [
        "Seams identical: Seam solve is block-triangular and matches across both methods.",
        "Unprojected rims: In a Joint solve, sheets see unprojected seam chords between anchors, landing sheet interiors 3x to 9x farther off MAT.",
        "100x - 700x more bad faces: Joint solve destroys triangle quality.",
        "Pipeline requirement: Two-pass solve (seams -> project -> sheets -> project) is strictly required."
    ]
    for idx, pt in enumerate(points_s13):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = "• " + pt
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(10)

    # -------------------------------------------------------------
    # SLIDE 14: Summary
    # -------------------------------------------------------------
    s14 = prs.slides.add_slide(blank_layout)
    add_slide_header(s14, "Summary & Parameter Settings", "Conclusions from ABC 00040057 relaxation experiments")
    
    card1 = s14.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_CARD_BG
    card1.line.color.rgb = COLOR_BORDER
    
    tb1 = s14.shapes.add_textbox(Inches(1.1), Inches(1.8), Inches(5.1), Inches(4.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    
    p = tf1.paragraphs[0]
    p.text = "Conclusions"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    points_concl = [
        "Performance: Solve + Project is 21x faster than Newton (0.1 s vs. 2.1 s at level 3).",
        "Angle quality: Avoids Newton rim-crowding on concave sheets, improving 1st-percentile smallest angle (17.9° vs. 9.6°).",
        "Adaptive anchoring: Douglas-Peucker reduces anchors 4.6x over fixed sampling and minimizes degeneracies (2 vs 14).",
        "Order of operations: Two-pass solve is mandatory to prevent rim chord distortion.",
        "Tracking validity: 0 tracker errors across all 1,168 collapses."
    ]
    for pt in points_concl:
        p = tf1.add_paragraph()
        p.text = "• " + pt
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_BODY
        p.space_before = Pt(8)

    card2 = s14.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_CARD_BG
    card2.line.color.rgb = COLOR_BORDER
    
    tb2 = s14.shapes.add_textbox(Inches(7.1), Inches(1.8), Inches(5.1), Inches(4.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    
    p = tf2.paragraphs[0]
    p.text = "Production Parameters"
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_TITLE
    
    params = [
        ("Solver Method", "--subdiv_relax_method solve_project"),
        ("Anchor Tolerance", "--subdiv_relax_anchor_tol 1e-3 (or 3e-3)"),
        ("Tolerance Units", "Bounding box diagonal (scales across levels)"),
        ("Architecture", "Two-Pass decoupled (Curves -> Sheets)"),
        ("Linear Solver", "Sparse Cholesky on L (symmetric, fast)")
    ]
    for name, val in params:
        p = tf2.add_paragraph()
        p.text = f"• {name}:"
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = COLOR_TITLE
        p.space_before = Pt(8)
        
        p_val = tf2.add_paragraph()
        p_val.text = f"   {val}"
        p_val.font.size = Pt(15)
        p_val.font.color.rgb = COLOR_ACCENT
        p_val.space_before = Pt(2)

    prs.save(output_path)
    print(f"Presentation saved to: {output_path}")

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "subdiv_relax_solve_project_experiments.pptx"
    build_presentation(out)
