#!/usr/bin/env python
"""
Build the MERFISH JSON data for the dashboard's MERFISH section, from your
local zip files (FB080_F1.zip, FB123_O1.zip, UMB1367_P1.zip, UMB5900_BA17.zip,
UMB5958_BA17.zip).

Run this LOCALLY (not in the sandbox — it can't see your files), next to
dashboard.html:

    python build_merfish_data.py

It writes a `merfish_dashboard_data/` folder next to this script, mirroring
the `dashboard_data/` folder the GBM build script makes. dashboard.html's
MERFISH section (below the GBM section — scroll down) reads from there.

WHAT THIS EXPECTS
-----------------
Per the paper's Methods ("MERFISH imaging data processing"), raw per-sample
MERFISH output from the Vizgen Merscope pipeline is a folder containing
(at least) `cell_metadata.csv` (cell IDs + centroid x/y) and `cell_by_gene.csv`
(cell x gene count matrix) — that's what this script looks for inside each
zip. If instead a zip contains a processed `.h5ad` (e.g. if these are from
the paper's Zenodo release rather than raw Vizgen output), it loads that
directly and carries through any existing cell-type annotation it finds
(columns like 'H1'/'H2'/'H3'/'cell_type' in .obs).

I haven't been able to see what's actually inside your zips (the sandbox
can't reach your files) — I'm going on the paper's description of its own
raw-data format. If a zip doesn't match either shape, this script prints
what it DID find inside and skips that sample rather than guessing; paste
that printout back and I'll adjust the parser.

PIPELINE (mirrors the GBM dashboard, adapted for single-cell data):
  Raw -> QC (bottom-10th-percentile transcript-count filter, per the paper)
  -> normalize_total + log1p -> HVGs (within the gene panel) -> PCA
  -> Leiden clustering at 3 resolutions (0.5 / 1.0 / 1.5)
If the source data already carries the paper's own H1/H2/H3 cell-type
labels, those are also included so you can toggle between "our own clusters"
and "the paper's annotation" in the dashboard.

No tissue image is used here (MERFISH mosaics are raw multi-GB TIFFs, not
practical to ship to a browser) -- cells are plotted as a plain spatial
scatter, colored by whatever the pipeline stage calls for.
"""
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

HERE = Path(__file__).parent
OUT_DIR = HERE / "merfish_dashboard_data"

# Point this at the folder holding your zips if it's not next to this script.
MERFISH_DIR = Path("/mnt/c/Users/akube/Desktop/Workshop")

ZIP_FILES = [
    "FB080_F1.zip",
    "FB123_O1.zip",
    "UMB1367_P1.zip",
    "UMB5900_BA17.zip",
    "UMB5958_BA17.zip",
]

# Max cells kept per sample for the dashboard (random subsample beyond this,
# for browser JSON size / responsiveness -- not an analysis decision).
MAX_CELLS = 20_000

# Max genes carried into the per-cell gene-query file (curated markers +
# top-dispersion HVGs, not the whole panel) -- with the MERFISH panel at
# 300-960 genes and tens of thousands of cells, shipping every gene's
# per-cell values blows past GitHub's 100MB file limit fast (300 genes x
# 60,000 cells was 115-150MB per sample). This caps it well under that.
N_QUERYABLE_GENES = 120

# Curated layer/cell-class marker genes from the paper's Methods and figures
# (FOXP2/TLE4 -> L6/SP, ETV1/FOXP1/TOX -> L5, CBLN2/CUX2/CUX1/RORB -> L2-4,
# plus canonical class markers) -- used for the marker dotplot if present in
# the sample's gene panel.
CURATED_MARKERS = [
    "SATB2", "BCL11B", "TBR1", "FOXP2", "TLE4", "ETV1", "FOXP1", "TOX",
    "CBLN2", "CUX1", "CUX2", "RORB", "TMOD1", "PTK2B", "MET", "NPY",
    "SOX2", "PAX6", "EOMES", "DLX2", "DLX6", "GAD1", "GAD2", "CLDN5",
]

# Per-experiment metadata from the paper's own sample table (supplementary
# experiment list) -- keyed by the same label sample_label() derives from
# each zip's filename, so it lines up automatically with whichever of these
# samples you actually have zips for. Included in full (not just your 5
# samples) so this keeps working if you add more zips later.
# area codes: PFC = prefrontal cortex, PMC/M1 = premotor/primary motor,
# Par = parietal, Temp = temporal, Occi = occipital.
AREA_NAMES = {
    "PFC": "Prefrontal cortex", "PMC/M1": "Premotor / M1", "Par": "Parietal",
    "Temp": "Temporal", "Occi": "Occipital",
}
_INITIAL_INTEGRATED = [
    ("UMB1367-P1", "15", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P1_UMB1367/0.5.2/P1_UMB1367-scRNAseq-config.json"),
    ("UMB1367-O1", "15", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O1_UMB1367/0.5.2/O1_UMB1367-scRNAseq-config.json"),
    ("UMB1117-F1a", "15", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F1a_UMB1117/0.5.2/F1a_UMB1117-scRNAseq-config.json"),
    ("UMB1117-F1b", "15", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F1b_UMB1117/0.5.2/F1b_UMB1117-scRNAseq-config.json"),
    ("UMB1117-F2a", "15", "PMC/M1", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F2a_UMB1117/0.5.2/F2a_UMB1117-scRNAseq-config.json"),
    ("UMB1117-F2b", "15", "PMC/M1", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F2b_UMB1117/0.5.2/F2b_UMB1117-scRNAseq-config.json"),
    ("UMB1117-P1", "15", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P1_UMB1117/0.5.2/P1_UMB1117-scRNAseq-config.json"),
    ("UMB1117-T1", "15", "Temp", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_T1_UMB1117/0.5.2/T1_UMB1117-scRNAseq-config.json"),
    ("UMB1117-O1", "15", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O1_UMB1117/0.5.2/O1_UMB1117-scRNAseq-config.json"),
    ("FB080-F1", "20", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F1_FB080/0.5.2/F1_FB080-scRNAseq-config.json"),
    ("FB080-F2a", "20", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F2a_FB080/0.5.2/F2a_FB080-scRNAseq-config.json"),
    ("FB080-F2b", "20", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F2b_FB080/0.5.2/F2b_FB080-scRNAseq-config.json"),
    ("FB080-P1b", "20", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P1b_FB080/0.5.2/P1b_FB080-scRNAseq-config.json"),
    ("FB080-P1a", "20", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P1a_FB080/0.5.2/P1a_FB080-scRNAseq-config.json"),
    ("FB080-P2", "20", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P2_FB080/0.5.2/P2_FB080-scRNAseq-config.json"),
    ("FB080-T1", "20", "Temp", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_T1_FB080/0.5.2/T1_FB080-scRNAseq-config.json"),
    ("FB080-O1a", "20", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA18_FB080/0.5.2/BA18_FB080-scRNAseq-config.json"),
    ("FB080-O1b", "20", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O1b_FB080/0.5.2/O1b_FB080-scRNAseq-config.json"),
    ("FB080-O1c", "20", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O1c_FB080/0.5.2/O1c_FB080-scRNAseq-config.json"),
    ("FB080-O1d", "20", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O1d_FB080/0.5.2/O1d_FB080-scRNAseq-config.json"),
    ("FB121-F1", "20", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F1_FB121/0.5.2/F1_FB121-scRNAseq-config.json"),
    ("FB121-F2", "20", "PMC/M1", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F2_FB121/0.5.2/F2_FB121-scRNAseq-config.json"),
    ("FB121-P1", "20", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P1_FB121/0.5.2/P1_FB121-scRNAseq-config.json"),
    ("FB121-T1", "20", "Temp", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_T1_FB121/0.5.2/T1_FB121-scRNAseq-config.json"),
    ("FB121-P2", "20", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P2_FB121/0.5.2/P2_FB121-scRNAseq-config.json"),
    ("FB121-O1", "20", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O1_FB121/0.5.2/O1_FB121-scRNAseq-config.json"),
    ("FB123-F1", "22", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F1_FB123/0.5.2/F1_FB123-scRNAseq-config.json"),
    ("FB123-F2", "22", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F2_FB123/0.5.2/F2_FB123-scRNAseq-config.json"),
    ("FB123-F3", "22", "PMC/M1", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_F3_FB123/0.5.2/F3_FB123-scRNAseq-config.json"),
    ("FB123-P1", "22", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_P1_FB123/0.5.2/P1_FB123-scRNAseq-config.json"),
    ("FB123-O1", "22", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O1_FB123/0.5.2/O1_FB123-scRNAseq-config.json"),
    ("FB123-O2", "22", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_O2_FB123/0.5.2/O2_FB123-scRNAseq-config.json"),
    ("UMB5900-BA9", "34", "PFC", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA9_UMB5900/0.5.2/BA9_UMB5900-scRNAseq-config.json"),
    ("UMB5900-BA4", "34", "PMC/M1", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA4_UMB5900/0.5.2/BA4_UMB5900-scRNAseq-config.json"),
    ("UMB5900-BA123", "34", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA123_UMB5900/0.5.2/BA123_UMB5900-scRNAseq-config.json"),
    ("UMB5900-BA40a", "34", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA40a_UMB5900/0.5.2/BA40a_UMB5900-scRNAseq-config.json"),
    ("UMB5900-BA40b", "34", "Par", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA40b_UMB5900/0.5.2/BA40b_UMB5900-scRNAseq-config.json"),
    ("UMB5900-BA22", "34", "Temp", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA22_UMB5900/0.5.2/BA22_UMB5900-scRNAseq-config.json"),
    ("UMB5900-BA18", "34", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_BA18_UMB5900/0.5.2/BA18_UMB5900-scRNAseq-config.json"),
]
_ADDITIONAL_SEPARATE = [
    ("UMB5900-BA17", "34", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_gw34_umb5900_ba17/0.5.2/gw34_umb5900_ba17-scRNAseq-config.json"),
    ("UMB1759-O1", "18", "Occi", 960, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_umb1759_clusters/0.5.2/umb1759_clusters-scRNAseq-config.json"),
    ("UMB1031-O1", "20", "Occi", 960, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_umb1031_clusters/0.5.2/umb1031_clusters-scRNAseq-config.json"),
    ("UMB1932-O1", "21", "Occi", 960, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_umb1932_clusters/0.5.2/umb1932_clusters-scRNAseq-config.json"),
    ("UMB5958-BA17", "adult, 22y", "Occi", 300, "https://webatlas.cog.sanger.ac.uk/dev/index.html?theme=dark&config=https://d2ld5074gc8rfz.cloudfront.net/Merfish_umb5958_clusters/0.5.2/umb5958_clusters-scRNAseq-config.json"),
]
MERFISH_METADATA = {
    label: {
        "gestational_week": gw,
        "area": area,
        "area_full": AREA_NAMES.get(area, area),
        "gene_panel_paper": n_genes,
        "analysis_group": group,
        "source_url": url,
    }
    for group, rows in (("initial integrated analysis", _INITIAL_INTEGRATED),
                        ("additional, clustered separately", _ADDITIONAL_SEPARATE))
    for label, gw, area, n_genes, url in rows
}

RES_LIST = [("0.5", 0.5), ("1.0", 1.0), ("1.5", 1.5)]

CELLTYPE_COL_CANDIDATES = [
    "H1", "H2", "H3", "h1", "h2", "h3",
    "H1_annotation", "H2_annotation", "H3_annotation",
    "cell_type", "celltype", "cluster_annotation", "class",
]


def sample_label(zip_name: str) -> str:
    stem = zip_name.replace(".zip", "")
    return stem.replace("_", "-")


def find_file(root: Path, pattern: str):
    matches = list(root.rglob(pattern))
    return matches[0] if matches else None


def load_vizgen_raw(root: Path):
    meta_path = find_file(root, "cell_metadata*.csv")
    mat_path = find_file(root, "cell_by_gene*.csv")
    if meta_path is None or mat_path is None:
        return None

    meta = pd.read_csv(meta_path, index_col=0)
    mat = pd.read_csv(mat_path, index_col=0)

    # Drop Vizgen blank/control barcodes -- they're false-positive controls,
    # not genes (see paper: "Fifteen extra barcodes ... were included as
    # blank barcodes").
    blank_cols = [c for c in mat.columns if re.match(r"(?i)^blank", c)]
    gene_cols = [c for c in mat.columns if c not in blank_cols]
    mat = mat[gene_cols]

    common = mat.index.intersection(meta.index)
    mat = mat.loc[common]
    meta = meta.loc[common]

    xcol = next((c for c in ["center_x", "centroid_x", "x"] if c in meta.columns), None)
    ycol = next((c for c in ["center_y", "centroid_y", "y"] if c in meta.columns), None)
    if xcol is None or ycol is None:
        print(f"  ! found cell_metadata/cell_by_gene but no x/y centroid columns "
              f"(have: {list(meta.columns)}) -- skipping")
        return None

    import anndata as ad
    a = ad.AnnData(X=mat.values.astype(np.float32), obs=meta, var=pd.DataFrame(index=gene_cols))
    a.obsm["spatial"] = meta[[xcol, ycol]].values.astype(np.float32)
    return a


def load_processed_h5ad(root: Path):
    h5ad_path = find_file(root, "*.h5ad")
    if h5ad_path is None:
        return None
    a = sc.read_h5ad(h5ad_path)
    if "spatial" not in a.obsm:
        for xcol, ycol in [("center_x", "center_y"), ("x", "y"), ("X", "Y")]:
            if xcol in a.obs.columns and ycol in a.obs.columns:
                a.obsm["spatial"] = a.obs[[xcol, ycol]].values.astype(np.float32)
                break
    if "spatial" not in a.obsm:
        print("  ! found .h5ad but no spatial coordinates in .obsm or .obs -- skipping")
        return None
    return a


def describe_zip_contents(root: Path):
    print("  Contents found after unzipping:")
    count = 0
    for p in sorted(root.rglob("*")):
        if p.is_file():
            print(f"    {p.relative_to(root)}  ({p.stat().st_size / 1e6:.1f} MB)")
            count += 1
            if count > 40:
                print("    ... (truncated)")
                break


NEEDED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in [
    r"cell_metadata.*\.csv$", r"cell_by_gene.*\.csv$", r"\.h5ad$",
]]


def process_sample(zip_path: Path):
    name = sample_label(zip_path.name)
    print(f"\n=== {name} ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                members = zf.namelist()
                to_extract = [m for m in members if any(p.search(m) for p in NEEDED_PATTERNS)]
                if not to_extract:
                    # Nothing we recognize by name -- extract everything so
                    # describe_zip_contents() can show what's actually in here.
                    zf.extractall(tmp)
                else:
                    skipped = set(members) - set(to_extract)
                    if skipped:
                        sizes = {zi.filename: zi.file_size for zi in zf.infolist()}
                        skip_mb = sum(sizes.get(m, 0) for m in skipped) / 1e6
                        print(f"  skipping {len(skipped)} unneeded file(s) in the zip (~{skip_mb:.0f} MB, "
                              f"e.g. detected_transcripts.csv) -- only extracting {to_extract}")
                    for m in to_extract:
                        zf.extract(m, tmp)
        except zipfile.BadZipFile:
            print(f"  ! {zip_path.name} is not a valid zip file -- skipping")
            return None

        a = load_vizgen_raw(tmp)
        source = "vizgen_raw"
        if a is None:
            a = load_processed_h5ad(tmp)
            source = "h5ad"
        if a is None:
            print("  ! Didn't recognize this as Vizgen raw output or a processed .h5ad.")
            describe_zip_contents(tmp)
            return None

        print(f"  loaded as {source}: {a.n_obs} cells x {a.n_vars} genes")

        # carry through any existing cell-type annotation
        ct_col = next((c for c in CELLTYPE_COL_CANDIDATES if c in a.obs.columns), None)
        cell_type_raw = a.obs[ct_col].astype(str).values if ct_col else None

        n_cells_raw = a.n_obs
        a.obs["total_counts"] = np.asarray(a.X.sum(axis=1)).flatten()
        a.obs["n_genes"] = np.asarray((a.X > 0).sum(axis=1)).flatten()

        # QC: bottom-10th-percentile transcript count per experiment, per the
        # paper ("we filtered out all cells with a total transcript count
        # below the tenth percentile specific to that experiment").
        thresh = float(np.percentile(a.obs["total_counts"], 10))
        passed = a.obs["total_counts"].values >= thresh

        # The QC view plots every raw cell (pass + fail), unlike the other
        # stages which already work from the post-QC subsample below -- at
        # true single-cell resolution that's hundreds of thousands of
        # tightly-packed points, which just saturate into a solid mass at
        # any reasonable zoom (not a bug, just too dense to read). Subsample
        # for the QC plot specifically; the reported counts/threshold above
        # still reflect the FULL raw population, not this display sample.
        qc_idx = np.arange(a.n_obs)
        if a.n_obs > MAX_CELLS:
            rng_qc = np.random.default_rng(1)
            qc_idx = np.sort(rng_qc.choice(a.n_obs, size=MAX_CELLS, replace=False))

        spatial_raw = a.obsm["spatial"]
        qc_payload = {
            "cell_id": a.obs_names[qc_idx].tolist(),
            "x": spatial_raw[qc_idx, 0].tolist(), "y": spatial_raw[qc_idx, 1].tolist(),
            "total_counts": a.obs["total_counts"].values[qc_idx].tolist(),
            "n_genes": a.obs["n_genes"].values[qc_idx].tolist(),
            "passed_qc": passed[qc_idx].tolist(),
            "min_counts_threshold": round(thresh, 1),
        }

        a = a[passed].copy()
        if cell_type_raw is not None:
            cell_type_raw = cell_type_raw[passed]
        n_cells_after_qc = a.n_obs

        if a.n_obs > MAX_CELLS:
            rng = np.random.default_rng(0)
            keep = np.sort(rng.choice(a.n_obs, size=MAX_CELLS, replace=False))
            a = a[keep].copy()
            if cell_type_raw is not None:
                cell_type_raw = cell_type_raw[keep]
            print(f"  subsampled {n_cells_after_qc} -> {MAX_CELLS} cells for the dashboard")

        a.layers["counts"] = a.X.copy()
        total_counts_raw = np.asarray(a.layers["counts"].sum(axis=1)).flatten()

        sc.pp.normalize_total(a)
        sc.pp.log1p(a)
        normalized_counts = np.asarray(a.X.sum(axis=1)).flatten()

        n_top = min(200, max(20, a.n_vars // 2))
        sc.pp.highly_variable_genes(a, n_top_genes=n_top)
        hvg_mask = a.var["highly_variable"].values
        hvg_score = np.asarray(a[:, hvg_mask].X.sum(axis=1)).flatten()

        # scanpy's pca() defaults to using just the HVG-flagged genes once
        # `highly_variable` exists in .var (matching the GBM dashboard's own
        # build script, which also computes PCA on the HVG subset) -- so the
        # usable feature count here is len(HVGs), not the full gene panel.
        n_pca_comps = max(1, min(30, int(hvg_mask.sum()) - 1, a.n_obs - 1))
        sc.pp.pca(a, n_comps=n_pca_comps)
        sc.pp.neighbors(a)

        clusters = {}
        for key, res in RES_LIST:
            sc.tl.leiden(a, resolution=res, key_added=f"leiden_{key}", flavor="igraph", n_iterations=2)
            clusters[key] = a.obs[f"leiden_{key}"].astype(str).tolist()

        spatial = a.obsm["spatial"]
        x, y = spatial[:, 0].tolist(), spatial[:, 1].tolist()

        hvg_payload = {
            "gene_name": a.var_names.tolist(),
            "mean": a.var["means"].tolist(),
            "dispersion_norm": a.var["dispersions_norm"].tolist(),
            "is_hvg": hvg_mask.tolist(),
        }

        pca_coords = a.obsm["X_pca"]
        pca_payload = {
            "cell_id": a.obs_names.tolist(),
            "pc1": pca_coords[:, 0].tolist(),
            "pc2": pca_coords[:, 1].tolist(),
            "total_counts": normalized_counts.round(1).tolist(),
        }

        # marker dotplot (per Leiden res=1.0) over curated genes present in panel
        present_markers = [g for g in CURATED_MARKERS if g in a.var_names]
        marker_dotplot = None
        if present_markers:
            res_key = "1.0"
            labels = np.array(clusters[res_key])
            uniq = sorted(set(labels), key=lambda s: int(s))
            sub = a[:, present_markers]
            mean_expr, frac_expr = [], []
            for cl in uniq:
                m = labels == cl
                vals = np.asarray(sub.X[m].todense()) if hasattr(sub.X, "todense") else sub.X[m]
                mean_expr.append(vals.mean(axis=0).tolist())
                frac_expr.append((vals > 0).mean(axis=0).tolist())
            marker_dotplot = {
                "genes": present_markers,
                "by_res": {res_key: {"clusters": uniq, "mean_expr": mean_expr, "frac_expr": frac_expr}},
            }

        # Queryable gene set: curated markers (always in, if present in the
        # panel) + top-dispersion HVGs, capped at N_QUERYABLE_GENES -- not
        # the full panel. See N_QUERYABLE_GENES for why.
        dispersion_order = np.argsort(-a.var["dispersions_norm"].fillna(-np.inf).values)
        ranked_genes = [a.var_names[i] for i in dispersion_order]
        queryable = list(dict.fromkeys(present_markers + ranked_genes))[:N_QUERYABLE_GENES]

        genes_payload = {"genes": {}}
        sub_q = a[:, queryable]
        dense_X = np.asarray(sub_q.X.todense()) if hasattr(sub_q.X, "todense") else sub_q.X
        for gi, g in enumerate(queryable):
            genes_payload["genes"][g] = dense_X[:, gi].round(2).tolist()

        result = {
            "metadata": {
                "sample": name,
                "n_genes_panel": int(a.n_vars),  # genes actually present in this zip's data
                **MERFISH_METADATA.get(name, {}),  # gestational_week/area/analysis_group etc. from the paper's sample table, if known
            },
            "n_cells_raw": int(n_cells_raw),
            "n_cells_after_qc": int(n_cells_after_qc),
            "n_hvgs": int(hvg_mask.sum()),
            "qc": qc_payload,
            "spatial": {
                "cell_id": a.obs_names.tolist(), "x": x, "y": y,
                "raw_counts": total_counts_raw[:len(x)].round(1).tolist() if False else
                              np.asarray(a.layers["counts"].sum(axis=1)).flatten().round(1).tolist(),
                "normalized_counts": normalized_counts.round(1).tolist(),
                "hvg_score": hvg_score.round(1).tolist(),
            },
            "hvg": hvg_payload,
            "pca": pca_payload,
            "clusters": clusters,
            "cell_type": {"labels": cell_type_raw.tolist(), "source_column": ct_col} if cell_type_raw is not None else None,
            "marker_dotplot": marker_dotplot,
            "queryable_genes": queryable,
            "genes_file": f"{name}_genes.json",
        }
        return result, genes_payload


def main():
    OUT_DIR.mkdir(exist_ok=True)
    manifest = []

    failed = []
    for zip_name in ZIP_FILES:
        zip_path = MERFISH_DIR / zip_name
        if not zip_path.exists():
            print(f"\n=== {sample_label(zip_name)} ===\n  ! {zip_path} not found -- skipping")
            failed.append(sample_label(zip_name))
            continue
        try:
            out = process_sample(zip_path)
        except Exception as e:
            # One bad/corrupt sample shouldn't take the whole run down --
            # print it, skip it, and keep going so the samples that DO work
            # still end up in the manifest.
            print(f"  ! {sample_label(zip_name)} failed: {type(e).__name__}: {e} -- skipping")
            failed.append(sample_label(zip_name))
            out = None
        if out is None:
            if sample_label(zip_name) not in failed:
                failed.append(sample_label(zip_name))
            continue
        result, genes_payload = out
        name = result["metadata"]["sample"]
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        with open(OUT_DIR / f"{safe}.json", "w") as f:
            json.dump(result, f)
        with open(OUT_DIR / f"{safe}_genes.json", "w") as f:
            json.dump(genes_payload, f)
        result["genes_file"] = f"{safe}_genes.json"
        manifest.append({"file": f"{safe}.json", "label": name})
        print(f"  wrote {safe}.json ({result['n_cells_after_qc']} cells, {result['n_hvgs']} HVGs)")

        # Write the manifest after EVERY sample, not just at the end -- so a
        # later crash never loses the samples that already succeeded.
        with open(OUT_DIR / "manifest.json", "w") as f:
            json.dump(manifest, f)

    if not manifest:
        print("\nNo samples were successfully processed -- see the printouts above for what "
              "was actually inside each zip, and send that back so the parser can be fixed.")
    else:
        print(f"\nDone -- {len(manifest)}/{len(ZIP_FILES)} samples written to {OUT_DIR}/")
        if failed:
            print(f"Skipped: {', '.join(failed)} -- see the printouts above for why.")
        print("Open dashboard.html and scroll down to the MERFISH section.")


if __name__ == "__main__":
    main()
