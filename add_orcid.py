#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import os
import re

ORCID_ID = "0009-0006-8444-7177"
ORCID_URL = f"https://orcid.org/{ORCID_ID}"

pkg_dir = "JVCI_Elsevier_Submission_Package"
os.makedirs(pkg_dir, exist_ok=True)

# 1. Update Cover Letter in JVCI_Elsevier_Submission_Package
cl_path = os.path.join(pkg_dir, "02_Cover_Letter_JVCI.txt")
if os.path.exists(cl_path):
    with open(cl_path, "r", encoding="utf-8") as f:
        cl = f.read()
    if ORCID_ID not in cl:
        cl = cl.replace(
            "Email: siriporn.p@msu.ac.th",
            f"Email: siriporn.p@msu.ac.th\nORCID iD: {ORCID_ID} ({ORCID_URL})"
        )
        with open(cl_path, "w", encoding="utf-8") as f:
            f.write(cl)
        print(f"  [UPDATED] {cl_path}")

# 2. Update Title Page & Metadata
tp_path = os.path.join(pkg_dir, "03_Title_Page_and_Clean_Metadata_JVCI.txt")
if os.path.exists(tp_path):
    with open(tp_path, "r", encoding="utf-8") as f:
        tp = f.read()
    if ORCID_ID not in tp:
        tp = tp.replace(
            "Asst. Prof. Dr. Siriporn Noiumkar*",
            f"Asst. Prof. Dr. Siriporn Noiumkar*\nORCID iD: {ORCID_ID} ({ORCID_URL})"
        ).replace(
            "*Corresponding author email: siriporn.p@msu.ac.th",
            f"*Corresponding author email: siriporn.p@msu.ac.th | ORCID iD: {ORCID_ID}"
        )
        with open(tp_path, "w", encoding="utf-8") as f:
            f.write(tp)
        print(f"  [UPDATED] {tp_path}")

# 3. Update Elsevier Statements & Bio
st_path = os.path.join(pkg_dir, "04_Elsevier_Declarations_CRediT_and_Bio.txt")
if os.path.exists(st_path):
    with open(st_path, "r", encoding="utf-8") as f:
        st = f.read()
    if ORCID_ID not in st:
        st = st.replace(
            "Siriporn Noiumkar: Conceptualization",
            f"Siriporn Noiumkar (ORCID: {ORCID_ID}): Conceptualization"
        ).replace(
            "Siriporn Noiumkar is an Assistant Professor",
            f"Siriporn Noiumkar (ORCID: {ORCID_ID}) is an Assistant Professor"
        )
        with open(st_path, "w", encoding="utf-8") as f:
            f.write(st)
        print(f"  [UPDATED] {st_path}")

# 4. Update README.md and Markdown documentation on GitHub
md_files = ["README.md", "REPRODUCTION_CERTIFICATE.md", "RESPONSE_TO_REVIEWERS_SCISPACE_V6.md"]
for mf in md_files:
    if os.path.exists(mf):
        with open(mf, "r", encoding="utf-8") as f:
            txt = f.read()
        if ORCID_ID not in txt:
            if "**Author:**" in txt:
                txt = re.sub(
                    r"(\*\*Author:\*\*[^\n]+)",
                    r"\1 | **ORCID:** [`0009-0006-8444-7177`](https://orcid.org/0009-0006-8444-7177)",
                    txt,
                    count=1
                )
            else:
                txt = f"**Author:** Asst. Prof. Dr. Siriporn Noiumkar ([ORCID: {ORCID_ID}]({ORCID_URL}))  \n" + txt
            with open(mf, "w", encoding="utf-8") as f:
                f.write(txt)
            print(f"  [UPDATED] {mf}")

# 5. Safely patch local .tex file if present (single-line addition to preserve 11-page layout)
for tex_file in glob.glob("*.tex"):
    with open(tex_file, "r", encoding="utf-8") as f:
        tcontent = f.read()
    if ORCID_ID not in tcontent and "siriporn.p@msu.ac.th" in tcontent:
        orig_tex = tcontent
        tcontent = tcontent.replace(
            "(siriporn.p@msu.ac.th).",
            f"(Email: siriporn.p@msu.ac.th; ORCID: {ORCID_ID})."
        )
        # Add inline next to Email in header if standard Email line exists
        tcontent = re.sub(
            r"(Email:\s*(?:\\texttt\{)?siriporn\.p@msu\.ac\.th(?:\})?)",
            r"\1 \\,|\\, ORCID: \\texttt{" + ORCID_ID + r"}",
            tcontent,
            count=1
        )
        if tcontent != orig_tex:
            with open(tex_file, "w", encoding="utf-8") as f:
                f.write(tcontent)
            print(f"  [UPDATED .tex] Added inline ORCID to {tex_file} (0 extra lines added)")

print(f"[SUCCESS] ORCID {ORCID_ID} integrated across all files!")
