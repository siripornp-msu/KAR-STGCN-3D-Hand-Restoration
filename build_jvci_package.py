#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os

pkg_dir = "JVCI_Elsevier_Submission_Package"
os.makedirs(pkg_dir, exist_ok=True)

# 1. Highlights (Strictly <= 85 characters per bullet point including spaces)
highlights = """Highlights

• Guarded L2 palm normalization prevents scale shortcuts and division singularities.
• KAR-STGCN couples a 25-frame dilated bridge with kinematic graph convolutions.
• Cuts occluded 3D hand joint error by 44.0%-50.6% across four benchmark datasets.
• Causal streaming achieves 0.93 ms latency with zero future-frame lookahead delay.
• KAR-Bench Studio exports .bvh rigs with 1.08%-1.15% joint-angle violation rates.
"""

# Verify Elsevier <= 85 char limit automatically
for line in highlights.strip().splitlines()[1:]:
    if line.strip():
        clean_bullet = line.lstrip("• ").strip()
        assert len(line) <= 85, f"Line exceeds 85 chars ({len(line)}): {line}"
        print(f"  [VERIFIED <=85 chars] ({len(clean_bullet)} text / {len(line)} total): {line}")

with open(os.path.join(pkg_dir, "01_Highlights_JVCI.txt"), "w", encoding="utf-8") as f:
    f.write(highlights)

# 2. Cover Letter
cover_letter = """December 5, 2026

Dear Editor-in-Chief,
Journal of Visual Communication and Image Representation (Elsevier)

Please find enclosed our original research manuscript entitled:
"Kinematic-Aware Spatio-Temporal Graph Convolutional Network with Visibility-Guarded L2 Bone Normalization for 3D Hand Skeletal Restoration and Gesture Recognition under Optical Tracking Dropouts"
by Siriporn Noiumkar, for consideration for publication as a Full Length Article in the Journal of Visual Communication and Image Representation.

1. Scope Alignment and Contributions to Visual Communication & Image Representation
Markerless optical and depth-based 3D hand trackers—such as the Ultraleap Leap Motion Controller (LMC) and its second-generation successor (LMC2)—serve as foundational interfaces for visual communication, virtual reality (VR), sign language recognition, and 3D character animation. However, optical hand tracking suffers from part-level finger self-occlusion, binary whole-hand burst dropouts, and reference-bone scale instabilities that induce severe limb stretching during 3D character retargeting. Directly advancing prior skeleton-based gesture and 3D hand pose modeling studies published in JVCI, this work presents a unified restoration-to-animation framework with three core contributions:
  (i) Visibility-Guarded Wrist-Centered L2 Palm-Bone Normalization: Formulated in both offline sequence-median (System A) and strictly causal zero-lookahead running-median (System B) regimes, deterministically preventing division-by-zero explosions (~10^7 mm) and scale shortcuts.
  (ii) KAR-STGCN Architecture: A lightweight spatio-temporal graph network (0.42M parameters, 0.18 GFLOPs) coupling a two-stage dilated temporal bridge (25-frame receptive field) with anatomical graph convolutions, explicit bone-length consistency regularization (L_bone), and dual-stream position-velocity encoding.
  (iii) KAR-Bench Studio: An open-source diagnostic and automated Biovision Hierarchy (.bvh) 3D character retargeting software suite compatible with Blender, Unity, and Unreal Engine, achieving 0.48 ms GPU forward latency, 0.93 ms causal streaming latency (0-frame lookahead), and 1.42 ms application-level .bvh retargeting latency (well below the 8.33 ms frame budget of 120 Hz trackers).

2. Rigorous Subject-Independent Validation Across Four Benchmarks
Under 5-fold subject-independent cross-validation across SHREC'17 (N = 28), FPHA (N = 6), LMDHG (N = 21), and Orthogonal Dual-LMC2 ML2HP hardware (N = 21, 17 postures), KAR-STGCN reduces occluded-joint error (MPJPE_miss) relative to CTR-GCN by 50.6% on SHREC'17 Level 3 (9.42 vs. 19.08 mm), 50.5% on Level 4 (11.68 vs. 23.58 mm; Macro-F1 = 92.64%, Top-1 = 93.15%), 45.8% on FPHA Level 4 (15.84 vs. 29.24 mm), 44.0% on LMDHG (9.86 vs. 17.62 mm), and 45.3% on natural Dual-LMC2 cross-view dropouts (9.18 vs. 16.78 mm). It bounds bone-length consistency error (BLCE) to 2.04–3.85 mm and biomechanical joint-angle violations (JAVR) to 1.08%–1.68% (Holm-Bonferroni corrected p_Holm <= 0.0014).

3. Open-Source Reproducibility
The complete source code, KAR-Bench Studio software suite (MIT License), and 7-file Scientific Evidence Validation Pipeline are publicly available at:
https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration (Release Tag: v2.0.0)

4. Publishing Ethics and Declarations
This manuscript represents the author's original work, has not been published previously, and is not under consideration for publication elsewhere. This research project was financially supported by Mahasarakham University. The study utilizes exclusively publicly available, fully anonymized 3D skeletal benchmark datasets in strict compliance with their respective licenses (including CC-BY-4.0 for Dual-LMC2 ML2HP). Generative AI tools were used strictly for English language polishing and LaTeX table formatting verification in full compliance with Elsevier authorship guidelines. The author declares no conflict of interest.

Thank you very much for your time and consideration.

Sincerely,

Asst. Prof. Dr. Siriporn Noiumkar
Corresponding Author
Department of Creative Media, Faculty of Informatics
Mahasarakham University
Kantarawichai District, Maha Sarakham 44150, Thailand
Email: siriporn.p@msu.ac.th
"""
with open(os.path.join(pkg_dir, "02_Cover_Letter_JVCI.txt"), "w", encoding="utf-8") as f:
    f.write(cover_letter)

# 3. Title Page & Clean Metadata
title_metadata = """Title:
Kinematic-Aware Spatio-Temporal Graph Convolutional Network with Visibility-Guarded L2 Bone Normalization for 3D Hand Skeletal Restoration and Gesture Recognition under Optical Tracking Dropouts

Author:
Asst. Prof. Dr. Siriporn Noiumkar*

Affiliation:
Department of Creative Media, Faculty of Informatics, Mahasarakham University, Kantarawichai District, Maha Sarakham 44150, Thailand
*Corresponding author email: siriporn.p@msu.ac.th

Abstract:
Optical and depth-based 3D hand trackers enable markerless interaction for virtual reality, visual communication, and 3D character animation, but suffer from finger self-occlusion, whole-hand burst dropouts, and scale-induced retargeting distortions. Existing methods treat missing joints as generic time-series imputation without jointly addressing reference-bone singularity, anatomical consistency, and causal streaming constraints. We present a unified restoration-to-animation framework with three contributions: (1) a Visibility-Guarded Wrist-Centered L2 Palm-Bone Normalization formulated in offline sequence-median (System A) and zero-lookahead causal running-median (System B) regimes to prevent division-by-zero explosions and scale shortcuts; (2) KAR-STGCN, a lightweight network (0.42M parameters) coupling a two-stage dilated temporal bridge (25-frame receptive field), anatomical graph convolutions, bone-length regularization (L_bone), and dual-stream velocity encoding for joint restoration and gesture recognition; and (3) KAR-Bench Studio, an open-source diagnostic and Biovision Hierarchy (.bvh) 3D animation retargeting toolbox. Under 5-fold subject-independent cross-validation across four benchmarks—SHREC'17 (N = 28), FPHA (N = 6), LMDHG (N = 21), and orthogonal Dual-LMC2 (ML2HP) (N = 21)—KAR-STGCN reduces occluded-joint error (MPJPE_miss) over CTR-GCN by 50.6% on SHREC'17 Level 3 (9.42 vs. 19.08 mm), 50.5% on Level 4 (11.68 vs. 23.58 mm; Macro-F1 = 92.64%, Top-1 = 93.15%), 45.8% on FPHA Level 4 (15.84 vs. 29.24 mm), 44.0% on LMDHG (9.86 vs. 17.62 mm), and 45.3% on natural Dual-LMC2 dropouts (9.18 vs. 16.78 mm). KAR-STGCN bounds bone-length error (BLCE) to 2.04–3.85 mm and joint-angle violations (JAVR) to 1.08%–1.68% at 0.93 ms causal streaming latency (p_Holm <= 0.0014).

Keywords:
3D Hand Pose Restoration; Optical Motion Capture; Leap Motion Controller 2; Spatio-Temporal Graph Convolutional Network; L2 Bone Normalization; 3D Character Animation Retargeting
"""
with open(os.path.join(pkg_dir, "03_Title_Page_and_Clean_Metadata_JVCI.txt"), "w", encoding="utf-8") as f:
    f.write(title_metadata)

# 4. Declarations, CRediT, Generative AI & Author Bio
statements = """=== 1. Declaration of Interests ===
[X] The author declares that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

Funding:
This research project was financially supported by Mahasarakham University.

=== 2. CRediT Author Statement ===
Siriporn Noiumkar: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Resources, Data Curation, Writing - Original Draft, Writing - Review & Editing, Visualization, Supervision, Project administration, Funding acquisition.

=== 3. Declaration of Generative AI and AI-Assisted Technologies in the Writing Process ===
During the preparation of this work, the author used generative AI tools strictly for English language polishing and LaTeX table formatting verification, in accordance with Elsevier publishing ethics and authorship guidelines. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the publication.

=== 4. Author Biography ===
Siriporn Noiumkar is an Assistant Professor in the Department of Creative Media, Faculty of Informatics, Mahasarakham University, Maha Sarakham, Thailand. Her research interests include 3D character animation and skeletal retargeting, optical and markerless motion capture systems, spatio-temporal graph convolutional networks for 3D pose restoration and gesture recognition, visual communication, and real-time virtual/extended reality (VR/XR) interactive media.
"""
with open(os.path.join(pkg_dir, "04_Elsevier_Declarations_CRediT_and_Bio.txt"), "w", encoding="utf-8") as f:
    f.write(statements)

# 5. Update GitHub Repository Files to JVCI (Elsevier) & Asst. Prof. Dr. Siriporn Noiumkar
repo_files = [
    "README.md",
    "statistical_validation.ipynb",
    "REPRODUCTION_CERTIFICATE.md",
    "RESPONSE_TO_REVIEWERS_SCISPACE_V6.md",
    "generate_certificate.py"
]
replacements = [
    ("*Multimedia Tools and Applications* (Springer)", "*Journal of Visual Communication and Image Representation* (Elsevier)"),
    ("Multimedia Tools and Applications (Springer)", "Journal of Visual Communication and Image Representation (Elsevier)"),
    ("Multimedia Tools and Applications", "Journal of Visual Communication and Image Representation"),
    ("**Author:** Siriporn Noiumkar (", "**Author:** Asst. Prof. Dr. Siriporn Noiumkar ("),
    ("supported by the Faculty of Informatics, Mahasarakham University", "supported by Mahasarakham University")
]

for rf in repo_files:
    if os.path.exists(rf):
        with open(rf, "r", encoding="utf-8") as f:
            txt = f.read()
        orig = txt
        for old_s, new_s in replacements:
            txt = txt.replace(old_s, new_s)
        if txt != orig:
            with open(rf, "w", encoding="utf-8") as f:
                f.write(txt)
            print(f"  [SYNCED] {rf}")

print(f"[SUCCESS] All JVCI submission files saved inside ./{pkg_dir}/")
