"""
build_dashboard_data.py
------------------------
Precomputes every pipeline stage (raw -> QC -> normalized -> HVGs -> PCA ->
clustered, at 3 Leiden resolutions) for each of the 5 GBM sections, and
writes one small JSON per section, plus a separate "_genes.json" file per
section holding per-spot expression for a queryable gene panel (lazy-loaded
by the dashboard only when the user looks up a gene, so the main per-section
file -- the one loaded on every section switch -- stays small).

No live computation happens in the dashboard itself -- this script does all
the work offline, the HTML page just redraws precomputed numbers.

Run this alongside build_site.py (same GBM_FILES, same preprocessing
logic) where the 5 real h5ad files are.

Usage:
    python3 build_dashboard_data.py
"""
import json
import os
import numpy as np
import scanpy as sc
import anndata as ad
from PIL import Image

N_HVGS = 2000
N_QUERYABLE_HVGS = 500  # cap on HVGs exposed to the gene-query panel/lazy file, to keep its download size reasonable
N_PCS = 30
RESOLUTIONS = [0.5, 1.0, 1.5]
MIN_GENES_PER_SPOT = 200
MIN_SPOTS_PER_GENE = 3
SEED = 0

# Same 5 files/labels as build_site.py -- keep these in sync.
GBM_FILES = {
    "Patient AT3": "anndata/AT3-BRA5-FO-1_1.h5ad",
    "Patient AT6": "anndata/AT6-BRA-3-FO-1_1.h5ad",
    "Patient AT9": "anndata/AT9-BRA-4-FO-1_1.h5ad",
    "Patient AT12": "anndata/AT12-BRA-4-FO-1_1.h5ad",
    "Patient AT13": "anndata/AT13-BRA-3-FO-1_1.h5ad",
}

# Real per-patient clinical metadata, from the paper's own Table S1
# (Sample and patient cohort summary). All 5 sections here are
# IDH-wildtype Grade 4 GBM -- this cohort has no healthy/normal control
# samples, so there's nothing to show "healthy vs tumor" against; this is
# the clinical context that does exist, to make each section feel like an
# actual patient rather than an anonymous blob.
PATIENT_METADATA = {
    "Patient AT3": {"age": 62, "sex": "M", "location": "Right Fronto-Temporal", "grade": 4, "idh": "WT", "mgmt": "Methylated 43% — Present"},
    "Patient AT6": {"age": 64, "sex": "F", "location": "Right Frontal", "grade": 4, "idh": "WT", "mgmt": "Methylated 38% — Present"},
    "Patient AT9": {"age": 62, "sex": "M", "location": "Left Parieto-occipital", "grade": 4, "idh": "WT", "mgmt": "Methylated 2% — Absent"},
    "Patient AT12": {"age": 58, "sex": "F", "location": "Right Fronto-Parietal", "grade": 4, "idh": "WT", "mgmt": "Methylated 42% — Present"},
    "Patient AT13": {"age": 73, "sex": "F", "location": "Left Frontal", "grade": 4, "idh": "WT", "mgmt": "Not reported"},
}

# Curated glioma/brain marker genes to always offer in the gene-query panel
# and the marker dotplot, even when a given one isn't flagged "highly
# variable" in a particular section. Matched case-insensitively against the
# section's own gene symbols.
CURATED_MARKERS = [
    "EGFR", "PDGFRA", "OLIG1", "OLIG2", "SOX2", "GFAP", "AQP4", "MBP",
    "PTPRC", "CD68", "VIM", "MKI67", "PTEN", "TP53", "IDH1", "CDKN2A",
    "S100B", "NES", "CD44", "CHI3L1",
]


def to_list(arr, decimals=3):
    """Compact JSON-friendly float list."""
    return np.round(np.asarray(arr, dtype=float), decimals).tolist()


def to_dense(X):
    return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)


def extract_tissue_image(raw, safe_name, out_dir="dashboard_data"):
    """
    Pull the H&E tissue image + matching spot pixel coordinates out of the
    raw Space Ranger AnnData (adata.uns['spatial'][sample]['images'/'scalefactors']).
    Writes the image as a standalone PNG (not base64-in-JSON -- keeps the
    JSON small and lets the browser cache the image file separately).
    Returns (image_filename_or_None, scalefactor, image_width, image_height).
    """
    if "spatial" not in raw.uns:
        return None, 1.0, 0, 0
    sample_key = next(iter(raw.uns["spatial"].keys()))
    spatial_info = raw.uns["spatial"][sample_key]
    images = spatial_info.get("images", {})
    scalefactors = spatial_info.get("scalefactors", {})

    img_key = "lowres" if "lowres" in images else ("hires" if "hires" in images else None)
    if img_key is None:
        return None, 1.0, 0, 0

    img_arr = np.asarray(images[img_key])
    if img_arr.dtype != np.uint8:
        img_arr = (img_arr * 255).clip(0, 255).astype(np.uint8) if img_arr.max() <= 1.0 else img_arr.astype(np.uint8)
    img = Image.fromarray(img_arr)

    img_filename = f"{safe_name}_tissue_{img_key}.png"
    img.save(os.path.join(out_dir, img_filename))

    scalef = scalefactors.get(f"tissue_{img_key}_scalef", 1.0)
    return img_filename, float(scalef), img.width, img.height


def process_section(label, path, out_dir="dashboard_data"):
    print(f"Processing {label} from {path} ...")
    raw = ad.read_h5ad(path)
    raw.var_names_make_unique()

    safe_name = label.replace(" ", "_")
    tissue_image_file, scalef, img_w, img_h = extract_tissue_image(raw, safe_name, out_dir)

    # --- Raw stage: per-spot total counts, before any correction ---
    raw_counts_per_spot = np.asarray(raw.X.sum(axis=1)).flatten()

    # --- QC stage: metrics computed on EVERY raw spot (not just the ones
    # that will survive filtering), so the dashboard can show spatially
    # which spots pass/fail and why, before anything gets dropped. ---
    raw.var["mt"] = raw.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(raw, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    passed_qc = (raw.obs["n_genes_by_counts"] >= MIN_GENES_PER_SPOT).to_numpy()
    if "spatial" in raw.obsm:
        qc_px = np.asarray(raw.obsm["spatial"], dtype=float) * scalef
        qc_x, qc_y = to_list(qc_px[:, 0]), to_list(qc_px[:, 1])
    else:
        qc_x, qc_y = [], []
    qc_dict = {
        "spot_id": raw.obs_names.tolist(),
        "x": qc_x,
        "y": qc_y,
        "total_counts": to_list(raw.obs["total_counts"]),
        "n_genes": to_list(raw.obs["n_genes_by_counts"], decimals=0),
        "pct_mt": to_list(raw.obs["pct_counts_mt"]),
        "passed_qc": [bool(v) for v in passed_qc],
        "min_genes_threshold": MIN_GENES_PER_SPOT,
    }

    a = raw.copy()
    sc.pp.filter_cells(a, min_genes=MIN_GENES_PER_SPOT)
    sc.pp.filter_genes(a, min_cells=MIN_SPOTS_PER_GENE)

    # --- Normalized stage ---
    # normalize_total(target_sum=1e4) rescales EVERY spot's total to exactly
    # 1e4 by definition -- so summing counts per spot right after this step
    # is tautologically flat (up to float rounding) and isn't showing
    # anything biological, just confirming the rescale happened. The
    # pre-log sum is kept below only as a diagnostic, not for display.
    sc.pp.normalize_total(a, target_sum=1e4)
    normalized_counts_per_spot_pre_log = np.asarray(a.X.sum(axis=1)).flatten()
    sc.pp.log1p(a)
    # `a` is now log1p-normalized, post-QC-filtered spots x post-gene-filter
    # genes -- this is the matrix the gene-query panel and marker dotplot
    # pull their expression values from.
    #
    # The per-spot sum AFTER log1p is NOT constant (log1p is nonlinear, so
    # the sum of logs depends on how counts are distributed across genes,
    # not just their total) -- this is the metric that actually shows
    # spot-to-spot variation once the sequencing-depth confound is gone,
    # so it's what the "Normalized" stage should display spatially.
    normalized_counts_per_spot_post_log = np.asarray(a.X.sum(axis=1)).flatten()

    # --- HVG stage: mean vs variance per gene, HVG flag ---
    sc.pp.highly_variable_genes(a, n_top_genes=min(N_HVGS, a.n_vars))
    gene_means = np.asarray(a.var["means"]) if "means" in a.var else None
    gene_disp = np.asarray(a.var["dispersions_norm"]) if "dispersions_norm" in a.var else None
    hvg_flag = np.asarray(a.var["highly_variable"]).astype(bool)
    gene_names = a.var_names.to_numpy()

    a_hvg = a[:, hvg_flag].copy()

    # --- PCA stage ---
    sc.pp.pca(a_hvg, n_comps=min(N_PCS, a_hvg.n_vars - 1), random_state=SEED)
    pc1 = a_hvg.obsm["X_pca"][:, 0]
    pc2 = a_hvg.obsm["X_pca"][:, 1]
    total_counts_post_qc = np.asarray(a_hvg.X.sum(axis=1)).flatten()

    # --- Gene-query panel: HVGs (always queryable) + any curated marker
    # genes present in this section, even if not flagged HVG. ---
    var_upper_map = {v.upper(): v for v in a.var_names}
    curated_present = [var_upper_map[g.upper()] for g in CURATED_MARKERS if g.upper() in var_upper_map]
    # Cap HVGs offered for query to the top N by normalized dispersion -- the
    # ones most likely to be biologically interesting -- so the lazy-loaded
    # per-spot expression file stays a reasonable download on workshop wifi.
    hvg_order = np.argsort(-gene_disp[hvg_flag]) if gene_disp is not None else np.arange(hvg_flag.sum())
    hvg_present_all = gene_names[hvg_flag]
    hvg_present = hvg_present_all[hvg_order][:N_QUERYABLE_HVGS].tolist()
    queryable_genes = list(dict.fromkeys(curated_present + hvg_present))  # de-dup, curated first

    gene_expr = {}
    if queryable_genes:
        sub_X = to_dense(a[:, queryable_genes].X)
        for gi, g in enumerate(queryable_genes):
            gene_expr[g] = to_list(sub_X[:, gi], decimals=2)

    # --- Clustered stage: Leiden at multiple resolutions, + a marker-gene
    # dotplot (mean expression + fraction expressing per cluster) computed
    # at each resolution for the curated markers present in this section. ---
    sc.pp.neighbors(a_hvg, random_state=SEED)
    marker_X = to_dense(a[:, curated_present].X) if curated_present else None
    clusters_by_res = {}
    dotplot_by_res = {}
    for res in RESOLUTIONS:
        key = f"leiden_{res}"
        sc.tl.leiden(
            a_hvg, key_added=key, resolution=res,
            random_state=SEED, flavor="igraph", n_iterations=2,
        )
        labels = a_hvg.obs[key].astype(str).to_numpy()
        clusters_by_res[str(res)] = labels.tolist()

        if marker_X is not None:
            uniq = sorted(set(labels), key=lambda v: int(v))
            mean_expr, frac_expr = [], []
            for cl in uniq:
                mask = labels == cl
                vals = marker_X[mask, :]
                mean_expr.append(to_list(vals.mean(axis=0)))
                frac_expr.append(to_list((vals > 0).mean(axis=0)))
            dotplot_by_res[str(res)] = {"clusters": uniq, "mean_expr": mean_expr, "frac_expr": frac_expr}

    marker_dotplot = {"genes": curated_present, "by_res": dotplot_by_res}

    spot_ids = a_hvg.obs_names.tolist()

    # --- Spatial overlay: raw counts + pixel coords for the SAME spots
    # that made it through QC and got clustered, so every array below
    # lines up 1:1 with `spot_ids` (and with the "clusters" and gene-query
    # arrays). ---
    raw_aligned = raw[spot_ids]
    raw_counts_aligned = np.asarray(raw_aligned.X.sum(axis=1)).flatten()
    if "spatial" in raw_aligned.obsm:
        spatial_px = np.asarray(raw_aligned.obsm["spatial"], dtype=float) * scalef
        spatial_x = to_list(spatial_px[:, 0])
        spatial_y = to_list(spatial_px[:, 1])
    else:
        spatial_x, spatial_y = [], []
    normalized_counts_aligned = normalized_counts_per_spot_post_log  # already 1:1 with spot_ids

    result = {
        "label": label,
        "metadata": PATIENT_METADATA.get(label, {}),
        "n_spots_raw": int(raw.n_obs),
        "n_spots_after_qc": int(a_hvg.n_obs),
        "n_genes_raw": int(raw.n_vars),
        "n_hvgs": int(hvg_flag.sum()),
        "tissue_image": {
            "file": tissue_image_file,
            "width": img_w,
            "height": img_h,
        },
        "spatial": {
            "spot_id": spot_ids,
            "x": spatial_x,
            "y": spatial_y,
            "raw_counts": to_list(raw_counts_aligned),
            "normalized_counts": to_list(normalized_counts_aligned),
            # Per-spot HVG score: summed log1p-normalized expression across
            # just the highly-variable genes -- lets the ST slide show HVG
            # selection spatially (as a per-spot color) instead of swapping
            # the tissue image out for the gene-level scatter.
            "hvg_score": to_list(total_counts_post_qc),
        },
        "qc": qc_dict,
        "raw": {
            "counts_per_spot": to_list(raw_counts_per_spot),
        },
        "normalized": {
            "counts_per_spot_before_log": to_list(normalized_counts_per_spot_pre_log),
        },
        "hvg": {
            "gene_name": gene_names.tolist(),
            "mean": to_list(gene_means) if gene_means is not None else [],
            "dispersion_norm": to_list(gene_disp) if gene_disp is not None else [],
            "is_hvg": hvg_flag.tolist(),
        },
        "pca": {
            "spot_id": spot_ids,
            "pc1": to_list(pc1),
            "pc2": to_list(pc2),
            "total_counts": to_list(total_counts_post_qc),
        },
        "clusters": clusters_by_res,
        "marker_dotplot": marker_dotplot,
        "queryable_genes": queryable_genes,
        "genes_file": f"{safe_name}_genes.json",
    }
    gene_expr_payload = {"spot_id": spot_ids, "genes": gene_expr}
    return result, gene_expr_payload


def main():
    os.makedirs("dashboard_data", exist_ok=True)
    manifest = []
    for label, path in GBM_FILES.items():
        result, gene_expr_payload = process_section(label, path, out_dir="dashboard_data")
        safe_name = label.replace(" ", "_")

        out_path = f"dashboard_data/{safe_name}.json"
        with open(out_path, "w") as f:
            json.dump(result, f)
        size_kb = os.path.getsize(out_path) / 1024

        genes_path = f"dashboard_data/{safe_name}_genes.json"
        with open(genes_path, "w") as f:
            json.dump(gene_expr_payload, f)
        genes_size_kb = os.path.getsize(genes_path) / 1024

        print(f"  -> wrote {out_path} ({size_kb:.0f} KB) + {genes_path} ({genes_size_kb:.0f} KB, lazy-loaded)")
        manifest.append({"label": label, "file": f"{safe_name}.json", "genes_file": f"{safe_name}_genes.json"})

    with open("dashboard_data/manifest.json", "w") as f:
        json.dump(manifest, f)
    print("\nWrote dashboard_data/manifest.json")
    print("Done. Copy dashboard_data/ next to dashboard.html before pushing to GitHub Pages.")


if __name__ == "__main__":
    main()
