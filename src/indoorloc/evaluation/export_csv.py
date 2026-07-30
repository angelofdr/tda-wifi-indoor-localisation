"""
evaluation/export_csv.py — Export all results to CSV files.

Files produced:
  results/results_metrics.csv   — one row per model × dataset × mode
  results/results_timing.csv    — one row per model × dataset with timings
  results/results_per_floor.csv — one row per model × floor with 2D errors
"""

import os, sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR, MODEL_NAMES, MODEL_LABELS


def export_metrics_csv(all_metrics: dict, all_timing: dict, datasets: list):
    """
    all_metrics: {dataset: {"2D": {model: metrics}, "3D": {model: metrics}}}
    all_timing:  {dataset: {model: timing_dict}}
    """
    rows = []
    for ds in datasets:
        for mode in ["2D", "3D"]:
            for name in MODEL_NAMES:
                m = all_metrics.get(ds, {}).get(mode, {}).get(name, {})
                if not m:
                    continue
                t = all_timing.get(ds, {}).get(name, {})
                row = {
                    "dataset":       ds,
                    "mode":          mode,
                    "model":         name,
                    "model_label":   MODEL_LABELS.get(name, name),
                    # 2D metrics (m)
                    "mae_e_m":       round(m.get("mae_e",   0), 4),
                    "mae_n_m":       round(m.get("mae_n",   0), 4),
                    "mae_2d_m":      round(m.get("mae_2d",  0), 4),
                    "rmse_2d_m":     round(m.get("rmse_2d", 0), 4),
                    "r2_2d_pct":     round(m.get("r2_2d",   0), 4),   # %
                    "mle_2d_m":      round(m.get("mle_2d",  0), 4),
                    "p75_2d_m":      round(m.get("p75_2d",  0), 4),
                    "p90_2d_m":      round(m.get("p90_2d",  0), 4),
                    "p95_2d_m":      round(m.get("p95_2d",  0), 4),
                    # 3D metrics
                    "mae_3d_m":      round(m.get("mae_3d",  float("nan")), 4),
                    "rmse_3d_m":     round(m.get("rmse_3d", float("nan")), 4),
                    "r2_3d_pct":     round(m.get("r2_3d",   float("nan")), 4),  # %
                    "mle_3d_m":      round(m.get("mle_3d",  float("nan")), 4),
                    "floor_acc_pct": round(m.get("floor_acc", float("nan")), 4), # %
                }
                rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "results_metrics.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: results_metrics.csv ({len(df)} rows)")
    return df


def export_timing_csv(all_timing: dict, datasets: list):
    """
    all_timing: {dataset: {model: timing_dict}}
    """
    rows = []
    for ds in datasets:
        for name in MODEL_NAMES:
            t = all_timing.get(ds, {}).get(name, {})
            if not t:
                continue
            row = {
                "dataset":              ds,
                "model":                name,
                "model_label":          MODEL_LABELS.get(name, name),
                # DL timing
                "mean_sec_per_epoch":   t.get("mean_sec_per_epoch",    float("nan")),
                "total_train_sec_s42":  t.get("total_train_sec_seed42", float("nan")),
                "total_train_sec_s59":  t.get("total_train_sec_seed59", float("nan")),
                "inference_sec_s42":    t.get("inference_sec_seed42",   float("nan")),
                "inference_sec_s59":    t.get("inference_sec_seed59",   float("nan")),
                # RELoc timing
                "rfecv_sec":            t.get("rfecv_sec",              float("nan")),
                "optuna_sec":           t.get("optuna_sec",             float("nan")),
                "ert_fit_sec":          t.get("ert_fit_sec",            float("nan")),
                "reloc_inference_sec":  t.get("inference_sec",          float("nan")),
                "reloc_total_sec":      t.get("total_sec",              float("nan")),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "results_timing.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: results_timing.csv ({len(df)} rows)")
    return df


def export_per_floor_csv(all_preds: dict, coords_raw_test: np.ndarray,
                          floor_ids: np.ndarray, dataset_name: str):
    """
    Export per-floor 2D errors for all models.
    all_preds: {model: preds_array}
    """
    if floor_ids is None:
        return

    rows = []
    floors = sorted(np.unique(floor_ids))
    for name in MODEL_NAMES:
        if name not in all_preds:
            continue
        preds = all_preds[name]
        n = min(len(preds), len(coords_raw_test), len(floor_ids))
        for f in floors:
            mask = (floor_ids[:n] == f)
            if mask.sum() == 0:
                continue
            e2d = np.sqrt((preds[:n][mask, 0] - coords_raw_test[:n][mask, 0])**2 +
                          (preds[:n][mask, 1] - coords_raw_test[:n][mask, 1])**2)
            rows.append({
                "dataset":    dataset_name,
                "model":      name,
                "model_label": MODEL_LABELS.get(name, name),
                "floor":      int(f),
                "n_samples":  int(mask.sum()),
                "mae_2d":     round(float(np.mean(e2d)), 4),
                "rmse_2d":    round(float(np.sqrt(np.mean(e2d**2))), 4),
                "mle_2d":     round(float(np.median(e2d)), 4),
                "p75_2d":     round(float(np.percentile(e2d, 75)), 4),
                "p90_2d":     round(float(np.percentile(e2d, 90)), 4),
                "p95_2d":     round(float(np.percentile(e2d, 95)), 4),
            })

    if not rows:
        return
    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, f"results_per_floor_{dataset_name}.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: results_per_floor_{dataset_name}.csv ({len(df)} rows)")
    return df


def export_all(all_metrics, all_timing, all_preds_3d,
               coords_raw_test_per_ds, floor_ids_per_ds, datasets):
    """
    Master export function — call once at the end of main().

    all_metrics: {"2D": {dataset: {model: metrics}}, "3D": {...}}
    all_timing:  {dataset: {model: timing_dict}}
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("\n[CSV Export]")

    # Restructure metrics for export_metrics_csv
    # It expects {dataset: {"2D": {model: m}, "3D": {model: m}}}
    metrics_by_ds = {}
    for mode in ["2D", "3D"]:
        for ds, models in all_metrics.get(mode, {}).items():
            if ds not in metrics_by_ds:
                metrics_by_ds[ds] = {}
            metrics_by_ds[ds][mode] = models

    export_metrics_csv(metrics_by_ds, all_timing, datasets)
    export_timing_csv(all_timing, datasets)
    for ds in datasets:
        if ds in all_preds_3d and ds in coords_raw_test_per_ds:
            export_per_floor_csv(
                all_preds_3d[ds],
                coords_raw_test_per_ds[ds],
                floor_ids_per_ds.get(ds),
                ds,
            )
        # Aggregate wilcoxon CSVs per dataset into one global file
        w_csv = os.path.join(RESULTS_DIR, ds, "wilcoxon_tests.csv")
        if os.path.exists(w_csv):
            import pandas as pd
            df_w = pd.read_csv(w_csv)
            out  = os.path.join(RESULTS_DIR, "wilcoxon_all_datasets.csv")
            mode = "a" if os.path.exists(out) else "w"
            df_w.to_csv(out, index=False, mode=mode,
                        header=(mode == "w"))
    print("  All CSVs exported.")
