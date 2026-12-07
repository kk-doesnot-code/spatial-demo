"""
build_dashboard_data.py
------------------------
Precomputes every pipeline stage (raw -> normalized -> HVGs -> PCA ->
clustered, at 3 Leiden resolutions) for each of the 5 GBM sections, and
writes one small JSON per section. No live computation happens in the
dashboard itself -- this script does all the work offline, the HTML page
just redraws precomputed numbers.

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


def to_list(arr, decimals=3):
    """Compact JSON-friendly float list."""
    return np.round(np.asarray(arr, dtype=float), decimals).tolist()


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

    a = raw.copy()
    sc.pp.filter_cells(a, min_genes=MIN_GENES_PER_SPOT)
    sc.pp.filter_genes(a, min_cells=MIN_SPOTS_PER_GENE)

    # --- Normalized stage: same metric after normalize_total + log1p ---
    sc.pp.normalize_total(a, target_sum=1e4)
    normalized_counts_per_spot_pre_log = np.asarray(a.X.sum(axis=1)).flatten()
    sc.pp.log1p(a)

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

    # --- Clustered stage: Leiden at multiple resolutions ---
    sc.pp.neighbors(a_hvg, random_state=SEED)
    clusters_by_res = {}
    for res in RESOLUTIONS:
        key = f"leiden_{res}"
        sc.tl.leiden(
            a_hvg, key_added=key, resolution=res,
            random_state=SEED, flavor="igraph", n_iterations=2,
        )
        clusters_by_res[str(res)] = a_hvg.obs[key].astype(str).tolist()

    spot_ids = a_hvg.obs_names.tolist()

    # --- Spatial overlay: raw counts + pixel coords for the SAME spots
    # that made it through QC and got clustered, so every array below
    # lines up 1:1 with `spot_ids` (and with the "clusters" arrays). ---
    raw_aligned = raw[spot_ids]
    raw_counts_aligned = np.asarray(raw_aligned.X.sum(axis=1)).flatten()
    if "spatial" in raw_aligned.obsm:
        spatial_px = np.asarray(raw_aligned.obsm["spatial"], dtype=float) * scalef
        spatial_x = to_list(spatial_px[:, 0])
        spatial_y = to_list(spatial_px[:, 1])
    else:
        spatial_x, spatial_y = [], []
    normalized_counts_aligned = normalized_counts_per_spot_pre_log  # already 1:1 with spot_ids

    return {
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
        },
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
    }


def main():
    os.makedirs("dashboard_data", exist_ok=True)
    manifest = []
    for label, path in GBM_FILES.items():
        result = process_section(label, path, out_dir="dashboard_data")
        safe_name = label.replace(" ", "_")
        out_path = f"dashboard_data/{safe_name}.json"
        with open(out_path, "w") as f:
            json.dump(result, f)
        size_kb = os.path.getsize(out_path) / 1024
        print(f"  -> wrote {out_path} ({size_kb:.0f} KB)")
        manifest.append({"label": label, "file": f"{safe_name}.json"})

    with open("dashboard_data/manifest.json", "w") as f:
        json.dump(manifest, f)
    print("\nWrote dashboard_data/manifest.json")
    print("Done. Copy dashboard_data/ next to dashboard.html before pushing to GitHub Pages.")


if __name__ == "__main__":
    main()
