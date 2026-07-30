"""
ablation_main.py — TDA Ablation Study on CETC331

Study 1 — Resolution ablation:
  Fix all 6 channels, vary resolution: 0.25, 0.5, 1.0, 1.5, 2.0 m/px
  → Accuracy vs RAM trade-off

Study 2 — Channel ablation:
  Fix resolution at 0.5 m/px, ablate one channel at a time
  → Which channels contribute most to TS-3B improvement over TS-2B?

Both studies use TS-3B with 10 seeds on CETC331.
Results saved to Drive after each run — crash recovery built in.
"""

import os, sys, json, time, gc
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SEEDS, DEVICE, CHECKPOINT_DIR, RESULTS_DIR, N_EPOCHS
from data.loader import load_building, get_floor_extents
from data.preprocessing import Preprocessor, make_dataloaders
from tda.pipeline import compute_tda_scalars, get_persistence_diagrams
from tda.images import compute_tda_images
from tda.graph import build_graph
from models.all_models import TripleStream3B
from models.contrastive import pretrain_transformer
from training.dl_trainer import train_dl_model
from evaluation.metrics import compute_metrics

BUILDING = "CETC331"
TDA_N_CHANNELS = 6

# ── Ablation configs ──────────────────────────────────────────────────────────

RESOLUTION_CONFIGS = [0.25, 1.0, 1.5, 2.0]  # m/px — 0.5 reused from benchmark

CHANNEL_CONFIGS = {
    "all_channels":  list(range(6)),   # baseline
    "no_ch0_H0":     [1,2,3,4,5],
    "no_ch1_H1":     [0,2,3,4,5],
    "no_ch2_density":[0,1,3,4,5],
    "no_ch3_gradient":[0,1,2,4,5],
    "no_ch4_strong": [0,1,2,3,5],
    "no_ch5_weak":   [0,1,2,3,4],
}

CHANNEL_LABELS = {
    "all_channels":   "All channels (baseline)",
    "no_ch0_H0":      "− Ch0 (H0 persistence)",
    "no_ch1_H1":      "− Ch1 (H1 persistence)",
    "no_ch2_density": "− Ch2 (AP density)",
    "no_ch3_gradient":"− Ch3 (gradient/walls)",
    "no_ch4_strong":  "− Ch4 (strong APs)",
    "no_ch5_weak":    "− Ch5 (weak APs)",
}

ABLATION_DIR  = None  # set at runtime from Drive
PROGRESS_FILE = None  # set at runtime


def _load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {}


def _save_progress(prog):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(prog, f, indent=2)


def _is_done(prog, key):
    return prog.get(key, False)


def _mark_done(prog, key):
    prog[key] = True
    _save_progress(prog)


def _results_path(key):
    return os.path.join(ABLATION_DIR, f"{key}_results.json")


def _save_result(key, result):
    with open(_results_path(key), "w") as f:
        json.dump(result, f, indent=2)


def _load_result(key):
    p = _results_path(key)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def _ram_mb(arr):
    """RAM usage of a numpy array in MB."""
    return arr.nbytes / 1e6


def _seed_all(s):
    import random; random.seed(s); np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


# ── Core: train TS-3B with custom TDA images ─────────────────────────────────

def run_ts3b_ablation(key, tda_imgs_tr, tda_imgs_te,
                      X_train, X_test, y_train_norm, y_test_norm,
                      y_train_raw, y_test_raw,
                      f_train, f_test, graph, prep_3d,
                      tda_sc_tr, tda_sc_te, n_aps):
    """Train TS-3B with given TDA images, return metrics + timing."""

    prog = _load_progress()
    if _is_done(prog, key):
        print(f"  ⏭  {key} — already done, loading from cache")
        return _load_result(key)

    print(f"\n  ── {key} ──────────────────────────────────────────")
    n_ch = tda_imgs_tr.shape[1]
    ram_tr = _ram_mb(tda_imgs_tr)
    ram_te = _ram_mb(tda_imgs_te)
    print(f"     Images: train={tda_imgs_tr.shape}  test={tda_imgs_te.shape}")
    print(f"     RAM: train={ram_tr:.1f}MB  test={ram_te:.1f}MB  total={ram_tr+ram_te:.1f}MB")

    # Make dataloaders with these specific TDA images
    # y_train / y_test must be the NORMALISED coords (prep_3d output)
    tr_ld, te_ld = make_dataloaders(
        X_train, y_train_norm, X_test, y_test_norm,
        tda_sc_tr, tda_sc_te,
        tda_imgs_tr, tda_imgs_te)

    t0 = time.time()
    res = train_dl_model(
        TripleStream3B,
        {"n_aps": n_aps, "n_out": prep_3d.n_out, "img_channels": n_ch},
        name="TripleStream_3B",
        mode="3D",
        tr_ld=tr_ld, te_ld=te_ld,
        gd=graph,
        coords_raw_test=y_test_raw,
        prep=prep_3d,
        use_tta=True,
        dataset_name=f"ablation_{key}",
    )
    elapsed = time.time() - t0

    result = {
        "key":         key,
        "mae_2d":      res["metrics"]["mae_2d"],
        "mae_3d":      res["metrics"]["mae_3d"],
        "floor_acc":   res["metrics"].get("floor_acc", 0),
        "r2":          res["metrics"].get("r2_2d", 0),
        "rmse":        res["metrics"].get("rmse_2d", 0),
        "ram_train_mb": round(ram_tr, 2),
        "ram_test_mb":  round(ram_te, 2),
        "ram_total_mb": round(ram_tr + ram_te, 2),
        "img_shape":   list(tda_imgs_tr.shape),
        "n_channels":  n_ch,
        "elapsed_sec": round(elapsed, 1),
        "per_seed_maes": [
            res["per_seed"][str(s)]["metrics"]["mae_2d"]
            for s in SEEDS if str(s) in res["per_seed"]
        ],
    }
    _save_result(key, result)
    _mark_done(prog, key)
    print(f"  ✓ MAE_2D={result['mae_2d']:.3f}m  MAE_3D={result['mae_3d']:.3f}m  "
          f"Floor={result['floor_acc']:.1f}%  [{elapsed/3600:.1f}h]")

    del tr_ld, te_ld; gc.collect(); torch.cuda.empty_cache()
    return result


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_resolution_ablation(results):
    resolutions = [r["resolution"] for r in results]
    mae2d  = [r["mae_2d"]      for r in results]
    mae3d  = [r["mae_3d"]      for r in results]
    ram    = [r["ram_total_mb"] for r in results]
    t_hrs  = [r["elapsed_sec"] / 3600 for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("TDA Resolution Ablation — TS-3B on CETC331", fontsize=13, fontweight="bold")

    # MAE vs resolution
    ax = axes[0]
    ax.plot(resolutions, mae2d, "o-", color="#d62728", label="MAE 2D", linewidth=2, markersize=8)
    ax.plot(resolutions, mae3d, "s--", color="#1f77b4", label="MAE 3D", linewidth=2, markersize=8)
    ax.axvline(0.5, color="gray", linestyle=":", alpha=0.7, label="Paper baseline (0.5)")
    ax.set_xlabel("Resolution (m/px)")
    ax.set_ylabel("MAE (m)")
    ax.set_title("Localisation Accuracy vs Resolution")
    ax.legend(); ax.grid(alpha=0.3)

    # RAM vs resolution
    ax = axes[1]
    ax.bar([str(r) for r in resolutions], ram, color="#2ca02c", alpha=0.8)
    ax.set_xlabel("Resolution (m/px)")
    ax.set_ylabel("RAM (MB)")
    ax.set_title("Memory Usage vs Resolution")
    ax.grid(alpha=0.3, axis="y")

    # MAE vs RAM (trade-off curve)
    ax = axes[2]
    sc = ax.scatter(ram, mae2d, c=resolutions, cmap="RdYlGn_r", s=120, zorder=5)
    for r, m, res in zip(ram, mae2d, resolutions):
        ax.annotate(f"{res}m/px", (r, m), textcoords="offset points",
                    xytext=(5, 5), fontsize=9)
    plt.colorbar(sc, ax=ax, label="Resolution (m/px)")
    ax.set_xlabel("RAM (MB)")
    ax.set_ylabel("MAE 2D (m)")
    ax.set_title("Accuracy vs Memory Trade-off")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(ABLATION_DIR, "resolution_ablation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_channel_ablation(results):
    labels = [CHANNEL_LABELS.get(r["channel_config"], r["channel_config"]) for r in results]
    mae2d  = [r["mae_2d"] for r in results]
    mae3d  = [r["mae_3d"] for r in results]
    baseline = next((r["mae_2d"] for r in results if r["channel_config"] == "all_channels"), None)

    colors = []
    for r in results:
        if r["channel_config"] == "all_channels":
            colors.append("#2ca02c")
        elif r["mae_2d"] > baseline + 0.1:
            colors.append("#d62728")  # worse → red = important channel
        else:
            colors.append("#1f77b4")  # similar → blue = less important

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("TDA Channel Ablation — TS-3B on CETC331 (0.5 m/px)", fontsize=13, fontweight="bold")

    # MAE 2D bar chart
    ax = axes[0]
    bars = ax.barh(labels, mae2d, color=colors, alpha=0.85)
    if baseline:
        ax.axvline(baseline, color="green", linestyle="--", alpha=0.7, label=f"Baseline: {baseline:.3f}m")
    ax.set_xlabel("MAE 2D (m)")
    ax.set_title("MAE 2D — Channel Ablation")
    ax.legend(); ax.grid(alpha=0.3, axis="x")
    for bar, val in zip(bars, mae2d):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}m", va="center", fontsize=9)

    # Delta vs baseline
    ax = axes[1]
    deltas = [m - baseline for m in mae2d] if baseline else mae2d
    delta_colors = ["#2ca02c" if d <= 0 else "#d62728" for d in deltas]
    ax.barh(labels, deltas, color=delta_colors, alpha=0.85)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("ΔMAE 2D vs baseline (m)")
    ax.set_title("Impact of Removing Each Channel")
    ax.grid(alpha=0.3, axis="x")
    for i, (d, lab) in enumerate(zip(deltas, labels)):
        ax.text(d + 0.005 if d >= 0 else d - 0.005, i,
                f"{d:+.3f}m", va="center",
                ha="left" if d >= 0 else "right", fontsize=9)

    plt.tight_layout()
    path = os.path.join(ABLATION_DIR, "channel_ablation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_seed_variance(all_results, study_name):
    """Boxplot of per-seed MAEs for each config."""
    labels = [r.get("resolution", r.get("channel_config", "?")) for r in all_results]
    data   = [r["per_seed_maes"] for r in all_results if r.get("per_seed_maes")]
    labels = [l for l, d in zip(labels, all_results) if all_results[all_results.index(d)].get("per_seed_maes")]

    if not data: return
    fig, ax = plt.subplots(figsize=(max(8, len(data)*2), 5))
    ax.boxplot(data, labels=labels, patch_artist=True,
               medianprops={"color": "black", "linewidth": 2})
    ax.set_xlabel("Configuration")
    ax.set_ylabel("Per-seed MAE 2D (m)")
    ax.set_title(f"{study_name} — Seed Variance")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    path = os.path.join(ABLATION_DIR, f"{study_name.lower().replace(' ','_')}_seed_variance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def export_csv(res_list, filename):
    df = pd.DataFrame(res_list)
    path = os.path.join(ABLATION_DIR, filename)
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main(drive_base):
    global ABLATION_DIR, PROGRESS_FILE

    ABLATION_DIR  = os.path.join(drive_base, "ablation")
    PROGRESS_FILE = os.path.join(ABLATION_DIR, "progress.json")
    os.makedirs(ABLATION_DIR, exist_ok=True)

    print("=" * 60)
    print("  TDA ABLATION STUDY — CETC331")
    print(f"  Device: {DEVICE}  |  Seeds: {SEEDS}")
    print(f"  Study 1: {len(RESOLUTION_CONFIGS)} resolutions × 10 seeds = {len(RESOLUTION_CONFIGS)*10} runs")
    print(f"  Study 2: {len(CHANNEL_CONFIGS)} channel configs × 10 seeds = {len(CHANNEL_CONFIGS)*10} runs")
    print(f"  Total  : {(len(RESOLUTION_CONFIGS)+len(CHANNEL_CONFIGS))*10} TS-3B training runs")
    print("=" * 60)

    # ── Load dataset ─────────────────────────────────────────────
    print("\n[Step 1] Loading CETC331...")
    df_tr, df_te, ap_cols, coord_cols = load_building(BUILDING)
    n_aps    = len(ap_cols)
    has_floor = coord_cols["floor"] is not None
    floor_tr = df_tr[coord_cols["floor"]].values.astype(int) if has_floor else np.zeros(len(df_tr), int)
    floor_te = df_te[coord_cols["floor"]].values.astype(int) if has_floor else np.zeros(len(df_te), int)
    extents  = get_floor_extents(df_tr, coord_cols)

    prep_3d = Preprocessor(mode="3D")
    X_tr, y_tr, y_tr_raw = prep_3d.fit_transform(df_tr, ap_cols, coord_cols, has_floor)
    X_te, y_te, y_te_raw = prep_3d.transform(df_te, ap_cols)

    # ── TDA scalars (shared) ──────────────────────────────────────
    print("\n[Step 2] TDA scalars...")
    diag_tr = get_persistence_diagrams(X_tr, f"{BUILDING}_train")
    diag_te = get_persistence_diagrams(X_te, f"{BUILDING}_test")
    tda_sc_tr, pca = compute_tda_scalars(X_tr, f"{BUILDING}_train", fit_pca=True)
    tda_sc_te, _   = compute_tda_scalars(X_te, f"{BUILDING}_test",  pca_model=pca)

    # ── Graph (shared) ────────────────────────────────────────────
    print("\n[Step 3] AP graph...")
    graph = build_graph(X_tr, y_tr_raw[:,0], y_tr_raw[:,1], dataset_name=BUILDING)

    # ── Contrastive pre-training (shared) ────────────────────────
    print("\n[Step 4] Transformer pre-training...")
    from models.all_models import TripleStream2B
    ap_pt  = torch.FloatTensor(graph["ap_positions"])
    ap_pn  = (ap_pt - ap_pt.min(0)[0]) / (ap_pt.max(0)[0] - ap_pt.min(0)[0] + 1e-6)
    tmp_tf = TripleStream2B(n_aps=n_aps, n_out=prep_3d.n_out)
    pretrain_transformer(tmp_tf.tf, X_tr, y_tr_raw, ap_pn, BUILDING)

    # ════════════════════════════════════════════════════════════
    #  STUDY 1 — Resolution ablation
    # ════════════════════════════════════════════════════════════
    print("\n" + "═"*60)
    print("  STUDY 1 — Resolution Ablation")
    print("═"*60)

    res_results = []
    for px in RESOLUTION_CONFIGS:
        key = f"resolution_{str(px).replace('.','p')}mpp"
        cached = _load_result(key)
        prog   = _load_progress()
        if _is_done(prog, key) and cached:
            print(f"  ⏭  {key} from cache — MAE_2D={cached['mae_2d']:.3f}m")
            cached["resolution"] = px
            res_results.append(cached)
            continue

        print(f"\n  → Computing TDA images at {px} m/px...")
        import config as _cfg, importlib, tda.images as _tim
        _cfg.TDA_METERS_PER_PIXEL = px
        importlib.reload(_tim)
        imgs_tr, _ = _tim.compute_tda_images(
            X_tr, f"{BUILDING}_train_res{str(px).replace('.','p')}",
            floor_tr, extents, diag_tr)
        imgs_te, _ = _tim.compute_tda_images(
            X_te, f"{BUILDING}_test_res{str(px).replace('.','p')}",
            floor_te, extents, diag_te)

        result = run_ts3b_ablation(
            key, imgs_tr, imgs_te,
            X_tr, X_te, y_tr, y_te,
            y_tr_raw, y_te_raw,
            floor_tr, floor_te, graph, prep_3d,
            tda_sc_tr, tda_sc_te, n_aps)

        result["resolution"] = px
        res_results.append(result)
        del imgs_tr, imgs_te; gc.collect(); torch.cuda.empty_cache()

    # Plots + CSV for study 1
    if res_results:
        plot_resolution_ablation(res_results)
        plot_seed_variance(res_results, "Resolution Ablation")
        export_csv(res_results, "resolution_ablation.csv")

    # ════════════════════════════════════════════════════════════
    #  STUDY 2 — Channel ablation (fixed 0.5 m/px)
    # ════════════════════════════════════════════════════════════
    print("\n" + "═"*60)
    print("  STUDY 2 — Channel Ablation (0.5 m/px)")
    print("═"*60)

    # Load/compute full 6-channel images at 0.5 m/px
    print("\n  → Loading 0.5 m/px TDA images...")
    import config as _cfg, importlib, tda.images as _tim
    _cfg.TDA_METERS_PER_PIXEL = 0.5
    importlib.reload(_tim)
    imgs_tr_full, _ = _tim.compute_tda_images(
        X_tr, f"{BUILDING}_train", floor_tr, extents, diag_tr)
    imgs_te_full, _ = _tim.compute_tda_images(
        X_te, f"{BUILDING}_test",  floor_te, extents, diag_te)

    ch_results = []
    for cfg_name, ch_list in CHANNEL_CONFIGS.items():
        key = f"channel_{cfg_name}"
        cached = _load_result(key)
        prog   = _load_progress()
        if _is_done(prog, key) and cached:
            print(f"  ⏭  {key} from cache — MAE_2D={cached['mae_2d']:.3f}m")
            cached["channel_config"] = cfg_name
            ch_results.append(cached)
            continue

        # Zero out missing channels
        imgs_tr_masked = imgs_tr_full.copy()
        imgs_te_masked = imgs_te_full.copy()
        all_ch = list(range(6))
        masked = [c for c in all_ch if c not in ch_list]
        if masked:
            imgs_tr_masked[:, masked, :, :] = 0.0
            imgs_te_masked[:, masked, :, :] = 0.0
            print(f"\n  → {CHANNEL_LABELS[cfg_name]} (zeroing channels {masked})")
        else:
            print(f"\n  → {CHANNEL_LABELS[cfg_name]} (all channels active)")

        result = run_ts3b_ablation(
            key, imgs_tr_masked, imgs_te_masked,
            X_tr, X_te, y_tr, y_te,
            y_tr_raw, y_te_raw,
            floor_tr, floor_te, graph, prep_3d,
            tda_sc_tr, tda_sc_te, n_aps)

        result["channel_config"] = cfg_name
        result["channels_used"]  = ch_list
        result["channels_zeroed"] = masked
        ch_results.append(result)

    # Plots + CSV for study 2
    if ch_results:
        plot_channel_ablation(ch_results)
        plot_seed_variance(ch_results, "Channel Ablation")
        export_csv(ch_results, "channel_ablation.csv")

    # ── Final summary ─────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  ABLATION SUMMARY")
    print("═"*60)

    print("\nStudy 1 — Resolution:")
    print(f"  {'Resolution':>12} {'MAE_2D':>8} {'MAE_3D':>8} {'RAM(MB)':>9}")
    print(f"  {'─'*42}")
    for r in res_results:
        marker = " ← paper" if r["resolution"] == 0.5 else ""
        print(f"  {str(r['resolution'])+' m/px':>12} {r['mae_2d']:>8.3f} {r['mae_3d']:>8.3f} "
              f"{r['ram_total_mb']:>9.1f}{marker}")

    print("\nStudy 2 — Channels (0.5 m/px):")
    baseline_mae = next((r["mae_2d"] for r in ch_results if r["channel_config"]=="all_channels"), None)
    print(f"  {'Config':<25} {'MAE_2D':>8} {'ΔMAE':>8}")
    print(f"  {'─'*44}")
    for r in ch_results:
        delta = f"{r['mae_2d']-baseline_mae:+.3f}" if baseline_mae else "N/A"
        print(f"  {CHANNEL_LABELS.get(r['channel_config'],r['channel_config']):<25} "
              f"{r['mae_2d']:>8.3f} {delta:>8}")

    print(f"\n✅ All results saved to {ABLATION_DIR}")
