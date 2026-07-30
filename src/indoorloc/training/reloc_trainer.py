"""
training/reloc_trainer.py — RELoc and RELoc+TDA, faithful to paper.

Key differences from previous version (now corrected):
  1. RFECV uses ExtraTreesRegressor (not Classifier) — Algorithm 1
  2. RFECV scoring = neg_mean_absolute_error (MAE) — same loss as ERT
  3. min_features_to_select = 30 (Kmin in paper) — not 5
  4. Optuna includes 'criterion' hyperparameter — Algorithm 3
  5. Separate cache per model_name — fixes RELoc = RELoc_TDA bug
"""
import numpy as np, os, json, sys, joblib, warnings, time
warnings.filterwarnings("ignore")
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (OPTUNA_N_TRIALS, OPTUNA_CV_FOLDS, RELOC_OPTUNA_SPACE,
                    OPTUNA_DIR, CHECKPOINT_DIR, RFECV_MIN_FEATURES,
                    RFECV_STEP, RFECV_CV_FOLDS)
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


def _objective(trial, X, y):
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
        m = _ert(p); m.fit(X[tr], y[tr])
        pr = m.predict(X[val])
        # MAE on 2D coordinates (same as paper Eq.1)
        maes.append(float(np.mean(np.sqrt((pr[:,0]-y[val,0])**2+(pr[:,1]-y[val,1])**2))))
    return float(np.mean(maes))


def train_reloc(dataset_name, X_train, y_train_raw, X_test, y_test_raw,
                mode="3D", model_name="RELoc",
                feature_names=None, tda_feature_names=None):
    """
    Full RELoc pipeline: RFECV → Optuna-TPE → ERT → predictions.
    model_name must be unique per model (RELoc vs RELoc_TDA) to avoid cache collision.
    mode: "2D" or "3D" — determines number of targets.
    """
    # Unique cache dir per dataset + model_name + mode
    tag      = f"{model_name}_{dataset_name}_{mode}"
    ckpt_dir = os.path.join(CHECKPOINT_DIR, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    results_path = os.path.join(ckpt_dir, "results.json")
    rfecv_path   = os.path.join(ckpt_dir, "rfecv.pkl")
    model_path   = os.path.join(ckpt_dir, "model.pkl")
    params_path  = os.path.join(OPTUNA_DIR, f"params_{tag}.json")
    db_path      = os.path.join(OPTUNA_DIR, f"study_{tag}.db")

    if os.path.exists(results_path) and os.path.exists(model_path):
        print(f"  [{tag}] Loaded from cache — metrics, timing, RFECV, model.")
        with open(results_path) as f: res = json.load(f)
        timing = res.get("timing", {})
        # Print summary from cache
        m = res["metrics"]
        print(f"    MAE_2D={m.get('mae_2d',0):.3f}m  "
              f"RMSE={m.get('rmse_2d',0):.3f}m  "
              f"R²={m.get('r2_2d',0):.2f}%"
              + (f"  Floor={m.get('floor_acc',0):.1f}%" if 'floor_acc' in m else ""))
        if timing:
            print(f"    RFECV={timing.get('rfecv_sec',0):.0f}s  "
                  f"Optuna={timing.get('optuna_sec',0):.0f}s  "
                  f"ERT={timing.get('ert_fit_sec',0):.0f}s  "
                  f"Total={timing.get('total_sec',0):.0f}s")
        return {
            "metrics":      m,
            "preds":        np.array(res["predictions"]),
            "rfecv":        joblib.load(rfecv_path) if os.path.exists(rfecv_path) else None,
            "model":        joblib.load(model_path),
            "tda_features": tda_feature_names,
            "n_total":      res["n_features_total"],
            "n_selected":   res["n_features_selected"],
            "timing":       timing,
        }

    print(f"\n  ── {tag} ──────────────────────────────────────────")
    timing = {}

    # ── RFECV (faithful to Algorithm 1) ──────────────────────────
    print(f"    RFECV (ERT regressor, Kmin={RFECV_MIN_FEATURES}, "
          f"step={RFECV_STEP}, CV={RFECV_CV_FOLDS})...")
    t0 = time.time()
    rfecv = RFECV(
        estimator=ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        step=RFECV_STEP,
        cv=KFold(n_splits=RFECV_CV_FOLDS, shuffle=True, random_state=42),
        scoring="neg_mean_absolute_error",
        min_features_to_select=RFECV_MIN_FEATURES,
        n_jobs=-1,
    )
    rfecv.fit(X_train, y_train_raw[:,0])
    timing["rfecv_sec"] = round(time.time() - t0, 2)
    n_sel = int(rfecv.support_.sum())
    print(f"    Selected {n_sel}/{X_train.shape[1]} features "
          f"in {timing['rfecv_sec']:.0f}s.")
    X_tr_sel = rfecv.transform(X_train)
    X_te_sel = rfecv.transform(X_test)
    joblib.dump(rfecv, rfecv_path)

    # ── Optuna (faithful to Algorithm 3) ─────────────────────────
    n_targets = 3 if mode == "3D" else 2
    y_reg = y_train_raw[:, :n_targets]

    if os.path.exists(params_path):
        with open(params_path) as f: best = json.load(f)
        timing["optuna_sec"] = 0
        print(f"    Optuna params from cache: {best}")
    else:
        print(f"    Optuna ({OPTUNA_N_TRIALS} trials, TPE)...")
        t0 = time.time()
        study = optuna.create_study(
            direction="minimize",
            storage=f"sqlite:///{db_path}",
            study_name=tag, load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(),
        )
        with tqdm(total=OPTUNA_N_TRIALS, desc=f"    Optuna", leave=False) as pb:
            def cb(st, tr):
                pb.update(1)
                pb.set_postfix({"best_CV_MAE": f"{st.best_value:.3f}m"})
            study.optimize(lambda t: _objective(t, X_tr_sel, y_reg),
                           n_trials=OPTUNA_N_TRIALS, callbacks=[cb])
        timing["optuna_sec"] = round(time.time() - t0, 2)
        best = study.best_params
        with open(params_path,"w") as f: json.dump(best, f, indent=2)
        print(f"    Best: {best}  |  CV MAE2D={study.best_value:.3f}m  "
              f"({timing['optuna_sec']:.0f}s)")

    # ── Final ERT ─────────────────────────────────────────────────
    print("    Training final ERT...")
    t0 = time.time()
    model = _ert(best); model.fit(X_tr_sel, y_reg)
    timing["ert_fit_sec"] = round(time.time() - t0, 2)
    joblib.dump(model, model_path)

    t0 = time.time()
    preds = model.predict(X_te_sel)
    timing["inference_sec"] = round(time.time() - t0, 3)
    if preds.ndim == 1: preds = preds.reshape(-1,1)
    if preds.shape[1] < 3:
        preds = np.concatenate([preds, np.zeros((len(preds),3-preds.shape[1]))], axis=1)

    timing["total_sec"] = round(timing["rfecv_sec"] +
                                timing["optuna_sec"] +
                                timing["ert_fit_sec"], 2)

    metrics = compute_metrics(preds, y_test_raw, mode=mode)
    print(f"    MAE_2D={metrics['mae_2d']:.3f}m  "
          f"RMSE_2D={metrics['rmse_2d']:.3f}m  "
          f"R²={metrics['r2_2d']:.2f}%  "
          + (f"Floor={metrics.get('floor_acc',0):.1f}%" if mode=="3D" else "")
          + f"  [{timing['total_sec']:.0f}s total]")

    res = {"metrics": metrics, "predictions": preds.tolist(),
           "n_features_total": int(X_train.shape[1]),
           "n_features_selected": n_sel,
           "timing": timing}
    with open(results_path,"w") as f: json.dump(res, f, indent=2)

    return {"metrics": metrics, "preds": preds, "rfecv": rfecv, "model": model,
            "tda_features": tda_feature_names, "timing": timing,
            "n_total": X_train.shape[1], "n_selected": n_sel}
