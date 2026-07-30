"""
main.py — IndoorLoc-v3: 13 modèles × 3 bâtiments.

Buildings : CETC331, HCXY, SYL
Models    : MLP, RELoc, RELoc+TDA, TDA-MLP, TS-2B, TS-3B, HybridLoc,
            ET, XGBoost, SVM, ANN, DNN, GNN
Seeds     : 42, 59, 7, 13, 21, 3, 17, 99, 123, 256

Crash recovery: every model × building is checkpointed on Drive.
Re-running skips completed work automatically.

Usage:
    python main.py [--skip-reloc] [--skip-dl] [--skip-classical] [--force]
    python main.py --buildings CETC331 HCXY   # subset of buildings
    python main.py --models ET XGBoost SVM    # subset of models
"""

import os, sys, json, argparse, time
import numpy as np
import torch
from tqdm import tqdm

from config import (DEVICE, MODEL_NAMES, MODEL_LABELS, MODEL_COLORS,
                    RESULTS_DIR, CHECKPOINT_DIR, SEEDS,
                    TDA_N_SCALAR_FEATURES, TDA_N_CHANNELS,
                    ALL_BUILDINGS)
from run_logger import log_section, log_reloc

from data.loader        import load_building, get_floor_extents
from data.preprocessing import Preprocessor, make_dataloaders

from tda.pipeline import compute_tda_scalars, get_persistence_diagrams
from tda.images   import compute_tda_images
from tda.graph    import build_graph

from models.all_models  import MLPBaseline, TDAMLP, TripleStream2B, TripleStream3B
from models.contrastive import pretrain_transformer

from training.dl_trainer        import train_dl_model
from training.reloc_trainer     import train_reloc
from training.hybridloc_trainer import train_hybridloc
from training.classical_trainer import train_classical, CLASSICAL_RUNNERS

from evaluation.metrics      import compute_metrics
from evaluation.wilcoxon     import run_and_save as run_wilcoxon
from evaluation.export_csv   import export_all
from evaluation.visualizations import (
    plot_3d_scatter, plot_tda_samples, plot_tda_mean_per_floor,
    plot_tda_good_vs_bad, plot_rfecv_analysis,
    plot_cdf, plot_metric_bars, plot_scatter, plot_spatial_heatmap,
    plot_boxplot_per_floor, plot_training_curves, plot_radar,
    plot_summary_table, plot_timing_comparison,
    plot_appendix_rssi_distribution, plot_appendix_ap_correlation,
    plot_appendix_seed_variance, plot_appendix_mae_e_vs_n,
    plot_appendix_pinn_exponents,
)

CLASSICAL_MODEL_NAMES = list(CLASSICAL_RUNNERS.keys())  # ET XGBoost SVM ANN DNN GNN


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-reloc",     action="store_true")
    p.add_argument("--skip-dl",        action="store_true")
    p.add_argument("--skip-classical", action="store_true")
    p.add_argument("--force",          action="store_true")
    p.add_argument("--buildings",      nargs="+", default=ALL_BUILDINGS)
    p.add_argument("--models",         nargs="+", default=None)
    return p.parse_args()


def _errors(preds, targets):
    n = min(len(preds), len(targets))
    return np.sqrt((preds[:n,0]-targets[:n,0])**2+(preds[:n,1]-targets[:n,1])**2)


# ─────────────────────────────────────────────────────────────────────────────
#  Per-building pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_building(building_name, args):
    log_section(f"BUILDING: {building_name}  |  {DEVICE}  |  {len(SEEDS)} seeds")
    out_dir = os.path.join(RESULTS_DIR, building_name)
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Data ──────────────────────────────────────────────────
    log_section(f"[{building_name}] Step 1/7 — Loading dataset")
    df_train, df_test, ap_cols, coord_cols = load_building(building_name,
                                                            force=args.force)
    n_aps     = len(ap_cols)
    has_floor = coord_cols["floor"] is not None

    # ── 2. Preprocessing ─────────────────────────────────────────
    log_section(f"[{building_name}] Step 2/7 — Preprocessing")
    preps, rssi_data = {}, {}
    for mode in ["2D", "3D"]:
        prep = Preprocessor(mode=mode)
        r_tr, c_tr, cr_tr = prep.fit_transform(df_train, ap_cols, coord_cols, has_floor)
        r_te, c_te, cr_te = prep.transform(df_test, ap_cols)
        preps[mode]     = prep
        rssi_data[mode] = (r_tr, c_tr, cr_tr, r_te, c_te, cr_te)

    rssi_train       = rssi_data["3D"][0]
    rssi_test        = rssi_data["3D"][3]
    coords_raw_train = rssi_data["3D"][2]

    fc          = coord_cols["floor"]
    floor_train = df_train[fc].values.astype(int) if fc else np.zeros(len(df_train), int)
    floor_test  = df_test[fc].values.astype(int)  if fc else np.zeros(len(df_test),  int)
    extents     = get_floor_extents(df_train, coord_cols)

    plot_3d_scatter(building_name, df_train, df_test, coord_cols, ap_cols)

    # ── 3. TDA ───────────────────────────────────────────────────
    log_section(f"[{building_name}] Step 3/7 — TDA pipeline")
    diag_tr = get_persistence_diagrams(rssi_train, f"{building_name}_train")
    diag_te = get_persistence_diagrams(rssi_test,  f"{building_name}_test")
    tda_sc_tr, pca = compute_tda_scalars(rssi_train, f"{building_name}_train", fit_pca=True)
    tda_sc_te, _   = compute_tda_scalars(rssi_test,  f"{building_name}_test",  pca_model=pca)
    tda_im_tr, _   = compute_tda_images(rssi_train, f"{building_name}_train",
                                         floor_train, extents, diag_tr)
    tda_im_te, _   = compute_tda_images(rssi_test,  f"{building_name}_test",
                                         floor_test,  extents, diag_te)

    plot_tda_samples(building_name, tda_im_tr)
    if has_floor:
        plot_tda_mean_per_floor(building_name, tda_im_tr, floor_train)
    plot_appendix_rssi_distribution(building_name, df_train, ap_cols, coord_cols)

    # ── 4. Graph ─────────────────────────────────────────────────
    log_section(f"[{building_name}] Step 4/7 — AP graph")
    graph = build_graph(rssi_train, coords_raw_train[:,0], coords_raw_train[:,1],
                        dataset_name=building_name)
    plot_appendix_ap_correlation(building_name, graph["ap_corr"])

    # DataLoaders for DL models
    loaders = {}
    for mode in ["2D", "3D"]:
        r_tr, c_tr, _, r_te, c_te, _ = rssi_data[mode]
        loaders[mode] = make_dataloaders(
            r_tr, c_tr, r_te, c_te,
            tda_sc_tr, tda_sc_te, tda_im_tr, tda_im_te)

    # Containers
    all_metrics   = {"2D": {}, "3D": {}}
    all_preds     = {"2D": {}, "3D": {}}
    all_errors    = {"2D": {}, "3D": {}}
    all_histories = {}
    all_timing    = {}
    all_per_seed  = {}

    feat_names     = list(ap_cols)
    tda_feat_names = (["B0","B1","PersH0","PersH1"] +
                      [f"PCA_{i}" for i in range(TDA_N_SCALAR_FEATURES-4)])

    # Helper: should we run this model?
    def _want(name):
        if args.models is not None:
            return name in args.models
        return True

    # ── 5. RELoc models ──────────────────────────────────────────
    if not args.skip_reloc:
        log_section(f"[{building_name}] Step 5/7 — RELoc models")
        for mode in ["2D", "3D"]:
            cr_te = rssi_data[mode][5]

            if _want("RELoc"):
                r = train_reloc(building_name, rssi_train, coords_raw_train,
                                rssi_test, cr_te, mode=mode, model_name="RELoc",
                                feature_names=feat_names)
                all_metrics[mode]["RELoc"] = r["metrics"]
                all_preds[mode]["RELoc"]   = r["preds"]
                all_errors[mode]["RELoc"]  = _errors(r["preds"], cr_te)
                if mode == "3D":
                    all_timing["RELoc"] = r.get("timing", {})

            if _want("RELoc_TDA"):
                Xtr = np.concatenate([rssi_train, tda_sc_tr], 1)
                Xte = np.concatenate([rssi_test,  tda_sc_te], 1)
                rt  = train_reloc(building_name, Xtr, coords_raw_train, Xte, cr_te,
                                  mode=mode, model_name="RELoc_TDA",
                                  feature_names=feat_names + tda_feat_names,
                                  tda_feature_names=tda_feat_names)
                all_metrics[mode]["RELoc_TDA"] = rt["metrics"]
                all_preds[mode]["RELoc_TDA"]   = rt["preds"]
                all_errors[mode]["RELoc_TDA"]  = _errors(rt["preds"], cr_te)
                if mode == "3D":
                    all_timing["RELoc_TDA"] = rt.get("timing", {})

        if _want("RELoc_TDA") and rt.get("rfecv") is not None:
            plot_rfecv_analysis(building_name, rt["rfecv"],
                                feat_names + tda_feat_names,
                                tda_feat_names, rt["model"])

    # ── 6. Classical new models ───────────────────────────────────
    if not args.skip_classical:
        log_section(f"[{building_name}] Step 6/7a — Classical new models")
        for mode in ["2D", "3D"]:
            cr_te = rssi_data[mode][5]
            y_train_raw = coords_raw_train  # already 3-col for 3D
            for name in CLASSICAL_MODEL_NAMES:
                if not _want(name): continue
                res = train_classical(name, building_name,
                                      rssi_train, y_train_raw,
                                      rssi_test, cr_te, mode=mode)
                if res is None: continue
                all_metrics[mode][name] = res["metrics"]
                all_preds[mode][name]   = res["preds"]
                all_errors[mode][name]  = _errors(res["preds"], cr_te)
                if mode == "3D":
                    all_timing[name]   = res.get("timing", {})
                    if res.get("per_seed"):
                        all_per_seed[name] = res["per_seed"]

    # ── 7. DL models ─────────────────────────────────────────────
    ts3b_ref = None

    if not args.skip_dl:
        log_section(f"[{building_name}] Step 6/7b — Deep learning models")
        ap_pt = torch.FloatTensor(graph["ap_positions"])
        ap_pn = (ap_pt - ap_pt.min(0)[0]) / (ap_pt.max(0)[0] - ap_pt.min(0)[0] + 1e-6)

        dl_models = [
            ("MLP",             MLPBaseline,    lambda n_out: {"n_aps": n_aps, "n_out": n_out},            False),
            ("TDA_MLP",         TDAMLP,         lambda n_out: {"n_tda": TDA_N_SCALAR_FEATURES, "n_out": n_out}, False),
            ("TripleStream_2B", TripleStream2B, lambda n_out: {"n_aps": n_aps, "n_out": n_out},            False),
            ("TripleStream_3B", TripleStream3B, lambda n_out: {"n_aps": n_aps, "n_out": n_out, "img_channels": TDA_N_CHANNELS}, True),
        ]
        dl_models = [(n,c,k,t) for n,c,k,t in dl_models if _want(n)]
        n_dl = len(dl_models)

        for mode in ["2D", "3D"]:
            tr_ld, te_ld = loaders[mode]
            prep   = preps[mode]
            cr_te  = rssi_data[mode][5]
            n_out  = prep.n_out

            if mode == "2D" and any(n == "TripleStream_2B" for n,*_ in dl_models):
                tmp = TripleStream2B(n_aps=n_aps, n_out=2)
                tmp.tf = pretrain_transformer(
                    tmp.tf, rssi_train, coords_raw_train, ap_pn, building_name)

            for mi, (name, cls, kw_fn, tta) in enumerate(dl_models):
                gd  = graph if "Stream" in name else None
                res = train_dl_model(
                    cls, kw_fn(n_out), name, mode,
                    tr_ld, te_ld, gd, cr_te, prep,
                    use_tta=tta, model_idx=mi+1, n_models=n_dl,
                    dataset_name=building_name)

                all_metrics[mode][name] = res["metrics"]
                all_preds[mode][name]   = res["preds"]
                all_errors[mode][name]  = _errors(res["preds"], cr_te)

                if mode == "3D":
                    all_histories[name] = res["histories"]
                    all_timing[name]    = res.get("timing", {})
                    if res.get("per_seed"):
                        all_per_seed[name] = res["per_seed"]

            if "TripleStream_3B" in all_errors.get(mode, {}):
                plot_tda_good_vs_bad(building_name, tda_im_te,
                                     all_errors[mode]["TripleStream_3B"])

        ckpt_3b = os.path.join(CHECKPOINT_DIR, f"TripleStream_3B_3D_s42.pth")
        if os.path.exists(ckpt_3b):
            ts3b_ref = TripleStream3B(n_aps=n_aps, n_out=preps["3D"].n_out,
                                      img_channels=TDA_N_CHANNELS)
            ts3b_ref.load_state_dict(torch.load(ckpt_3b, map_location="cpu"))

    # ── 8. HybridLoc ─────────────────────────────────────────────
    if not args.skip_dl and not args.skip_reloc and _want("HybridLoc"):
        log_section(f"[{building_name}] Step 6/7c — HybridLoc")
        cr_te_3d = rssi_data["3D"][5]
        try:
            res_hy = train_hybridloc(
                dataset_name=building_name,
                rssi_train=rssi_train, coords_raw_train=coords_raw_train,
                rssi_test=rssi_test,   coords_raw_test=cr_te_3d,
                tda_images_train=tda_im_tr, tda_images_test=tda_im_te,
                n_aps=n_aps, graph_data=graph, prep_3d=preps["3D"],
                feature_names=feat_names,
            )
            all_metrics["3D"]["HybridLoc"] = res_hy["metrics"]
            all_preds["3D"]["HybridLoc"]   = res_hy["preds"]
            all_errors["3D"]["HybridLoc"]  = _errors(res_hy["preds"], cr_te_3d)
            all_timing["HybridLoc"]        = res_hy.get("timing", {})
        except RuntimeError as e:
            print(f"  ⚠ HybridLoc skipped: {e}")
            print(f"    → TS-3B must complete training first. HybridLoc will run on next launch.")

    # ── 9. Visualisations & stats ─────────────────────────────────
    log_section(f"[{building_name}] Step 7/7 — Visualisations & statistics")

    for mode in ["2D", "3D"]:
        plot_cdf(building_name, all_errors.get(mode, {}), mode=mode)

    plot_metric_bars(building_name,
                     all_metrics.get("2D", {}), all_metrics.get("3D", {}))
    plot_scatter(building_name, all_preds.get("3D", {}), rssi_data["3D"][5])
    plot_spatial_heatmap(building_name, all_preds.get("3D", {}), rssi_data["3D"][5])
    if has_floor:
        plot_boxplot_per_floor(building_name, all_preds.get("3D", {}),
                               rssi_data["3D"][5], floor_test)

    for mode in ["2D", "3D"]:
        if all_metrics.get(mode):
            plot_radar(building_name, all_metrics[mode], mode=mode)

    plot_summary_table(building_name,
                       all_metrics.get("2D", {}), all_metrics.get("3D", {}))

    if all_histories:
        plot_training_curves(building_name, all_histories)
        plot_appendix_seed_variance(building_name, all_histories)
        plot_appendix_mae_e_vs_n(building_name, all_histories)

    if all_timing:
        plot_timing_comparison(building_name, all_timing)

    if ts3b_ref is not None:
        plot_appendix_pinn_exponents(building_name, ts3b_ref, n_aps)

    if all_per_seed:
        run_wilcoxon(all_per_seed, building_name)

    export_all(
        all_metrics={"2D": {building_name: all_metrics["2D"]},
                     "3D": {building_name: all_metrics["3D"]}},
        all_timing={building_name: all_timing},
        all_preds_3d={building_name: all_preds.get("3D", {})},
        coords_raw_test_per_ds={building_name: rssi_data["3D"][5]},
        floor_ids_per_ds={building_name: floor_test},
        datasets=[building_name],
    )

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"2D": all_metrics["2D"], "3D": all_metrics["3D"]}, f, indent=2)

    # Print final table for this building
    log_section(f"RESULTS — {building_name}")
    print(f"  {'Model':<22} {'MAE_2D':>8} {'MAE_3D':>8} {'R²':>7} {'Floor':>7}")
    print(f"  {'─'*55}")
    for name in MODEL_NAMES:
        m2 = all_metrics["2D"].get(name, {})
        m3 = all_metrics["3D"].get(name, {})
        if not m2 and not m3: continue
        fa = f"{m3.get('floor_acc',0):.1f}%" if "floor_acc" in m3 else "N/A"
        print(f"  {MODEL_LABELS.get(name,name):<22} "
              f"{m2.get('mae_2d',0):>8.3f} "
              f"{m3.get('mae_3d',0):>8.3f} "
              f"{m2.get('r2_2d',0):>7.2f}% "
              f"{fa:>7}")

    return all_metrics


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    log_section(f"IndoorLoc-v3 — {len(args.buildings)} buildings × 13 models  |  {DEVICE}")
    print(f"  Buildings : {args.buildings}")
    print(f"  Models    : {args.models if args.models else 'ALL'}")
    print(f"  Seeds     : {SEEDS}")
    print()

    all_building_metrics = {}
    t_global = time.time()

    for building in args.buildings:
        try:
            metrics = run_building(building, args)
            all_building_metrics[building] = metrics
        except Exception as e:
            print(f"\n✗ ERROR on {building}: {e}")
            import traceback; traceback.print_exc()
            continue

    # Cross-building summary
    if len(all_building_metrics) > 1:
        log_section("CROSS-BUILDING SUMMARY")
        print(f"  {'Model':<22} " +
              "  ".join(f"{b:>10}" for b in args.buildings))
        print(f"  {'─'*60}")
        for name in MODEL_NAMES:
            row = f"  {MODEL_LABELS.get(name,name):<22} "
            for b in args.buildings:
                mae = all_building_metrics.get(b,{}).get("2D",{}).get(name,{}).get("mae_2d",float("nan"))
                row += f"{mae:>10.3f}  "
            print(row)

    elapsed = time.time() - t_global
    log_section(f"Done! Total time: {elapsed/3600:.1f}h — Results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
