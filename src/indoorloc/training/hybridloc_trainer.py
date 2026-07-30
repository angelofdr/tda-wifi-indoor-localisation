"""
training/hybridloc_trainer.py — HybridLoc: two-stage hybrid model (3D only).

Pipeline:
  Stage 1 — TripleStream-3B predicts FloorID
             (best checkpoint from 3D training, rounded to nearest int)
  Stage 2 — RELoc (RFECV + ERT + Optuna) trained on [RSSI || floor_pred]
             predicts (ECoord, NCoord) using floor as an extra feature
  Final   — (ECoord_RELoc, NCoord_RELoc, FloorID_TS3B) combined as 3D output

Why this makes sense:
  - TS-3B is very good at floor classification (100% on CETC331)
  - RELoc with floor info can focus on within-floor spatial discrimination
  - RFECV may select floor as an important feature, validating the hybrid approach
  - Combines the best of deep learning (topology/graph features for floor)
    and classical ML (efficient, interpretable xy regression)
"""

import os, sys, json, time
import numpy as np
import joblib
import torch
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (OPTUNA_N_TRIALS, OPTUNA_CV_FOLDS, RELOC_OPTUNA_SPACE,
                    OPTUNA_DIR, CHECKPOINT_DIR, RFECV_MIN_FEATURES,
                    RFECV_STEP, RFECV_CV_FOLDS, TDA_N_CHANNELS, DEVICE)
from models.all_models import TripleStream3B
from evaluation.metrics import compute_metrics


def _ert(params, n_jobs=-1):
    return ExtraTreesRegressor(
        n_estimators     = params["n_estimators"],
        criterion        = params.get("criterion", "squared_error"),
        max_depth        = params["max_depth"],
        min_samples_split= params["min_samples_split"],
        min_samples_leaf = params["min_samples_leaf"],
        max_features     = params["max_features"],
        random_state=42, n_jobs=n_jobs)


def _objective_2d(trial, X, y_2d):
    """Optuna objective: CV MAE on 2D (ECoord+NCoord only)."""
    sp = RELOC_OPTUNA_SPACE
    p  = {
        "n_estimators":      trial.suggest_int("n_estimators",      *sp["n_estimators"]),
        "criterion":         trial.suggest_categorical("criterion",  sp["criterion"]),
        "max_depth":         trial.suggest_int("max_depth",          *sp["max_depth"]),
        "min_samples_split": trial.suggest_int("min_samples_split",  *sp["min_samples_split"]),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf",   *sp["min_samples_leaf"]),
        "max_features":      trial.suggest_categorical("max_features", sp["max_features"]),
    }
    kf, maes = KFold(n_splits=OPTUNA_CV_FOLDS, shuffle=True, random_state=42), []
    for tr, val in kf.split(X):
        m = _ert(p); m.fit(X[tr], y_2d[tr])
        pr = m.predict(X[val])
        maes.append(float(np.mean(
            np.sqrt((pr[:,0]-y_2d[val,0])**2 + (pr[:,1]-y_2d[val,1])**2))))
    return float(np.mean(maes))


def _predict_floor_ts3b(dataset_name, rssi_norm, tda_images, n_aps, n_out,
                         graph_data, prep_3d, split="train"):
    """
    Use best TripleStream-3B checkpoint (3D mode) to predict floor IDs.
    Returns (floor_preds_float, floor_preds_int) arrays of shape (N,).
    """
    tag  = f"TripleStream_3B_{dataset_name}_3D"
    # Average predictions from both seeds
    all_floors = []

    for seed in [42, 59]:
        ckpt = os.path.join(CHECKPOINT_DIR, f"best_{tag}_seed{seed}.pth")
        if not os.path.exists(ckpt):
            print(f"    [HybridLoc] Warning: {ckpt} not found, skipping seed {seed}.")
            continue

        model = TripleStream3B(n_aps=n_aps, n_out=n_out,
                               img_channels=TDA_N_CHANNELS).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        model.eval()

        # Build tensors
        ei = torch.LongTensor(graph_data["edge_index"]).to(DEVICE)
        ea = torch.FloatTensor(graph_data["edge_attr"]).to(DEVICE)
        ap = torch.FloatTensor(graph_data["ap_positions"]).to(DEVICE)
        ap = (ap - ap.min(0)[0]) / (ap.max(0)[0] - ap.min(0)[0] + 1e-6)

        N        = rssi_norm.shape[0]
        bs       = 64
        floors_s = []

        with torch.no_grad():
            for i in range(0, N, bs):
                r  = torch.FloatTensor(rssi_norm[i:i+bs]).to(DEVICE)
                im = torch.FloatTensor(tda_images[i:i+bs]).to(DEVICE)
                out = model(r, ei, ea, ap, im)
                # Floor is the 3rd output (index 2)
                floors_s.append(out[:, 2].cpu().numpy())

        all_floors.append(np.concatenate(floors_s, 0))

    if not all_floors:
        raise RuntimeError(
            "[HybridLoc] No TripleStream-3B checkpoint found. "
            "Run TripleStream-3B training first (3D mode).")

    # Model outputs are in normalised space — inverse transform to real floor IDs
    floor_norm = np.mean(all_floors, axis=0)   # (N,) normalised

    # Build a dummy 3-column array to pass through inverse_coords
    # (prep_3d.inverse_coords expects shape (N, n_out) where n_out=3 for 3D mode)
    dummy = np.zeros((len(floor_norm), prep_3d.n_out), dtype=np.float32)
    dummy[:, -1] = floor_norm   # floor is the last column
    real_coords  = prep_3d.inverse_coords(dummy)
    floor_float  = real_coords[:, -1]             # real floor values
    floor_int    = np.round(floor_float).astype(int)

    print(f"    [HybridLoc] Floor predictions ({split}): "
          f"min={floor_int.min()}  max={floor_int.max()}  "
          f"unique={np.unique(floor_int).tolist()}")
    return floor_float, floor_int


def train_hybridloc(dataset_name,
                    rssi_train, coords_raw_train,
                    rssi_test,  coords_raw_test,
                    tda_images_train, tda_images_test,
                    n_aps, graph_data,
                    prep_3d,
                    feature_names=None):
    """
    Train and evaluate HybridLoc (3D only).

    Returns dict with metrics, preds (N,3), timing.
    """
    tag       = f"HybridLoc_{dataset_name}_3D"
    ckpt_dir  = os.path.join(CHECKPOINT_DIR, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    results_p = os.path.join(ckpt_dir, "results.json")
    rfecv_p   = os.path.join(ckpt_dir, "rfecv.pkl")
    model_p   = os.path.join(ckpt_dir, "model.pkl")
    params_p  = os.path.join(OPTUNA_DIR, f"params_{tag}.json")
    db_p      = os.path.join(OPTUNA_DIR, f"study_{tag}.db")

    # ── Load from cache ───────────────────────────────────────────
    if os.path.exists(results_p) and os.path.exists(model_p):
        print(f"  [{tag}] Loaded from cache.")
        with open(results_p) as f: res = json.load(f)
        return {
            "metrics":    res["metrics"],
            "preds":      np.array(res["predictions"]),
            "rfecv":      joblib.load(rfecv_p) if os.path.exists(rfecv_p) else None,
            "model":      joblib.load(model_p),
            "timing":     res.get("timing", {}),
        }

    print(f"\n  ══ {tag} ══")
    print(f"  Stage 1: TripleStream-3B → FloorID prediction")
    timing = {}
    n_out  = coords_raw_train.shape[1]   # should be 3 (E, N, Floor)

    # ── Stage 1: Predict floor with TS-3B ────────────────────────
    t0 = time.time()
    floor_tr_f, floor_tr_i = _predict_floor_ts3b(
        dataset_name, rssi_train, tda_images_train,
        n_aps, n_out, graph_data, prep_3d, split="train")
    floor_te_f, floor_te_i = _predict_floor_ts3b(
        dataset_name, rssi_test, tda_images_test,
        n_aps, n_out, graph_data, prep_3d, split="test")
    timing["stage1_floor_pred_sec"] = round(time.time() - t0, 2)

    # Evaluate floor accuracy on test set
    floor_true = coords_raw_test[:, 2].astype(int)
    floor_acc  = float(np.mean(floor_te_i[:len(floor_true)] == floor_true[:len(floor_te_i)]) * 100)
    print(f"    Stage 1 Floor Accuracy: {floor_acc:.1f}%  "
          f"({timing['stage1_floor_pred_sec']:.1f}s)")

    # ── Build input for Stage 2: [RSSI || floor_pred_normalised] ─────
    # floor_tr_f and floor_te_f are now real floor IDs (e.g. 1.0, 2.0, 3.0)
    # Normalise to [0,1] for ERT input
    floor_min = min(floor_tr_f.min(), floor_te_f.min())
    floor_max = max(floor_tr_f.max(), floor_te_f.max())
    floor_range = max(floor_max - floor_min, 1.0)

    floor_tr_norm = ((floor_tr_f - floor_min) / floor_range).reshape(-1, 1)
    floor_te_norm = ((floor_te_f - floor_min) / floor_range).reshape(-1, 1)

    X_train = np.concatenate([rssi_train, floor_tr_norm], axis=1)
    X_test  = np.concatenate([rssi_test,  floor_te_norm], axis=1)

    # Target for Stage 2: only ECoord, NCoord (2D regression)
    y_train_2d = coords_raw_train[:, :2]
    y_test_2d  = coords_raw_test[:,  :2]

    print(f"\n  Stage 2: RELoc (RFECV+ERT+Optuna) → ECoord, NCoord")
    print(f"  Input shape: {X_train.shape}  "
          f"(RSSI={rssi_train.shape[1]} + 1 floor feature)")

    # ── RFECV ────────────────────────────────────────────────────
    print(f"    RFECV (Kmin={RFECV_MIN_FEATURES}, step={RFECV_STEP}, CV={RFECV_CV_FOLDS})...")
    t0 = time.time()
    rfecv = RFECV(
        estimator=ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        step=RFECV_STEP,
        cv=KFold(n_splits=RFECV_CV_FOLDS, shuffle=True, random_state=42),
        scoring="neg_mean_absolute_error",
        min_features_to_select=min(RFECV_MIN_FEATURES, X_train.shape[1]-1),
        n_jobs=-1,
    )
    rfecv.fit(X_train, y_train_2d[:, 0])   # fit on ECoord
    timing["rfecv_sec"] = round(time.time() - t0, 2)
    n_sel = int(rfecv.support_.sum())
    # Check if floor feature was selected
    floor_selected = bool(rfecv.support_[-1])
    print(f"    Selected {n_sel}/{X_train.shape[1]} features  "
          f"[Floor feature: {'✅ KEPT' if floor_selected else '❌ DROPPED'}]  "
          f"({timing['rfecv_sec']:.0f}s)")
    joblib.dump(rfecv, rfecv_p)

    X_tr_sel = rfecv.transform(X_train)
    X_te_sel = rfecv.transform(X_test)

    # ── Optuna ───────────────────────────────────────────────────
    if os.path.exists(params_p):
        with open(params_p) as f: best = json.load(f)
        timing["optuna_sec"] = 0
        print(f"    Optuna params from cache: {best}")
    else:
        print(f"    Optuna ({OPTUNA_N_TRIALS} trials, TPE)...")
        t0 = time.time()
        study = optuna.create_study(
            direction="minimize",
            storage=f"sqlite:///{db_p}",
            study_name=tag, load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(),
        )
        with tqdm(total=OPTUNA_N_TRIALS, desc=f"    Optuna HybridLoc", leave=False) as pb:
            def cb(st, tr):
                pb.update(1)
                pb.set_postfix({"best_CV_MAE": f"{st.best_value:.3f}m"})
            study.optimize(lambda t: _objective_2d(t, X_tr_sel, y_train_2d),
                           n_trials=OPTUNA_N_TRIALS, callbacks=[cb])
        timing["optuna_sec"] = round(time.time() - t0, 2)
        best = study.best_params
        with open(params_p, "w") as f: json.dump(best, f, indent=2)
        print(f"    Best: {best}  |  CV MAE={study.best_value:.3f}m  "
              f"({timing['optuna_sec']:.0f}s)")

    # ── Final ERT (2D) ────────────────────────────────────────────
    print("    Training final ERT (ECoord + NCoord)...")
    t0    = time.time()
    model = _ert(best); model.fit(X_tr_sel, y_train_2d)
    timing["ert_fit_sec"] = round(time.time() - t0, 2)
    joblib.dump(model, model_p)

    t0          = time.time()
    preds_2d    = model.predict(X_te_sel)       # (N, 2) — ECoord, NCoord
    timing["inference_sec"] = round(time.time() - t0, 3)

    # ── Combine: (ECoord_RELoc, NCoord_RELoc, FloorID_TS3B) ──────
    n_te    = min(len(preds_2d), len(floor_te_f))
    preds   = np.column_stack([
        preds_2d[:n_te, 0],          # ECoord from RELoc
        preds_2d[:n_te, 1],          # NCoord from RELoc
        floor_te_f[:n_te],           # Floor from TS-3B (float for metrics)
    ])

    timing["total_sec"] = round(
        timing["stage1_floor_pred_sec"] +
        timing["rfecv_sec"] +
        timing["optuna_sec"] +
        timing["ert_fit_sec"], 2)

    metrics = compute_metrics(preds, coords_raw_test[:n_te], mode="3D")
    # Override floor_acc with the actual TS-3B floor accuracy
    metrics["floor_acc"] = floor_acc
    metrics["floor_selected_by_rfecv"] = floor_selected

    print(f"\n  ── HybridLoc [{dataset_name}] FINAL ──")
    print(f"     MAE_E   = {metrics['mae_e']:.3f} m")
    print(f"     MAE_N   = {metrics['mae_n']:.3f} m")
    print(f"     MAE_2D  = {metrics['mae_2d']:.3f} m")
    print(f"     MAE_3D  = {metrics.get('mae_3d', 0):.3f} m")
    print(f"     R²_2D   = {metrics['r2_2d']:.2f}%")
    print(f"     Floor   = {floor_acc:.1f}%  (from TripleStream-3B)")
    print(f"     Floor feature kept by RFECV: {floor_selected}")
    print(f"     Total time: {timing['total_sec']:.0f}s")

    res = {
        "metrics":              metrics,
        "predictions":          preds.tolist(),
        "floor_acc_ts3b":       floor_acc,
        "floor_selected_rfecv": floor_selected,
        "n_features_total":     int(X_train.shape[1]),
        "n_features_selected":  n_sel,
        "timing":               timing,
    }
    with open(results_p, "w") as f: json.dump(res, f, indent=2)

    return {
        "metrics": metrics,
        "preds":   preds,
        "rfecv":   rfecv,
        "model":   model,
        "timing":  timing,
        "floor_selected": floor_selected,
    }
