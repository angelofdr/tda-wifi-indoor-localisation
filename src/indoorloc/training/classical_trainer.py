"""
training/classical_trainer.py — Trainer for the 6 new models:
ET, XGBoost, SVM, ANN, DNN, GNN.

Same pattern as reloc_trainer.py:
  - Cache on Drive (checkpoint per dataset + model + mode)
  - 10 seeds, ensemble mean
  - Returns same dict structure as reloc_trainer / dl_trainer
"""
import os, sys, json, time, warnings
import numpy as np
import joblib
warnings.filterwarnings("ignore")

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (SEEDS, DEVICE, CHECKPOINT_DIR,
                    ET_PARAMS, XGB_PARAMS, SVM_PARAMS, ANN_PARAMS,
                    DNN_PARAMS, GNN_PARAMS)
from evaluation.metrics import compute_metrics

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("⚠ xgboost not installed — XGBoost model will be skipped")


def _seed(s):
    import random; random.seed(s); np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def _cache_paths(dataset_name, model_name, mode):
    tag      = f"{model_name}_{dataset_name}_{mode}"
    ckpt_dir = os.path.join(CHECKPOINT_DIR, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    return ckpt_dir, os.path.join(ckpt_dir, "results.json")


def _load_cache(results_path, model_name, mode):
    if not os.path.exists(results_path):
        return None
    with open(results_path) as f:
        res = json.load(f)
    m = res["metrics"]
    print(f"  [{model_name} {mode}] Loaded from cache — "
          f"MAE_2D={m.get('mae_2d',0):.3f}m")
    return {"metrics": m, "preds": np.array(res["predictions"]),
            "timing": res.get("timing", {}),
            "per_seed": res.get("per_seed", {})}


def _save_cache(results_path, metrics, preds, timing, per_seed):
    res = {"metrics": metrics, "predictions": preds.tolist(),
           "timing": timing, "per_seed": per_seed}
    with open(results_path, "w") as f:
        json.dump(res, f, indent=2)


def _n_targets(mode):
    return 3 if mode == "3D" else 2


# ── ET (Extra Trees, fixed hyperparams) ─────────────────────────────────────

def train_et(dataset_name, X_train, y_train, X_test, y_test, mode="3D"):
    ckpt_dir, res_path = _cache_paths(dataset_name, "ET", mode)
    cached = _load_cache(res_path, "ET", mode)
    if cached: return cached

    print(f"\n  ── ET_{dataset_name}_{mode} ──────────────────────────────")
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    n_out = _n_targets(mode)

    t0 = time.time()
    preds_all, per_seed = [], {}
    for seed in SEEDS:
        _seed(seed)
        params = {**ET_PARAMS, "random_state": seed}
        m = ExtraTreesRegressor(**params)
        m.fit(Xtr, y_train[:, :n_out])
        p = m.predict(Xte)
        if p.ndim == 1: p = p.reshape(-1, 1)
        preds_all.append(p)
        metrics_s = compute_metrics(
            np.pad(p, ((0,0),(0,max(0,3-p.shape[1]))), constant_values=0),
            y_test, mode=mode)
        per_seed[str(seed)] = {"metrics": {"mae_2d": metrics_s["mae_2d"]}}

    preds = np.mean(preds_all, axis=0)
    preds = np.pad(preds, ((0,0),(0,max(0,3-preds.shape[1]))), constant_values=0)
    timing = {"total_sec": round(time.time() - t0, 2),
              "inference_sec": 0}
    metrics = compute_metrics(preds, y_test, mode=mode)
    print(f"    MAE_2D={metrics['mae_2d']:.3f}m  "
          + (f"Floor={metrics.get('floor_acc',0):.1f}%" if mode=="3D" else "")
          + f"  [{timing['total_sec']:.0f}s]")
    _save_cache(res_path, metrics, preds, timing, per_seed)
    return {"metrics": metrics, "preds": preds, "timing": timing, "per_seed": per_seed}


# ── XGBoost ──────────────────────────────────────────────────────────────────

def train_xgboost(dataset_name, X_train, y_train, X_test, y_test, mode="3D"):
    if not XGB_AVAILABLE:
        print("  ⚠ XGBoost not available — skipping")
        return None
    ckpt_dir, res_path = _cache_paths(dataset_name, "XGBoost", mode)
    cached = _load_cache(res_path, "XGBoost", mode)
    if cached: return cached

    print(f"\n  ── XGBoost_{dataset_name}_{mode} ────────────────────────")
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    n_out = _n_targets(mode)

    # Use GPU if available — XGBoost >=2.0 uses device="cuda" + tree_method="hist"
    params = dict(XGB_PARAMS)
    if torch.cuda.is_available():
        params["tree_method"] = "hist"
        params["device"] = "cuda"

    t0 = time.time()
    preds_all, per_seed = [], {}
    for seed in SEEDS:
        _seed(seed)
        preds_seed = []
        for col in range(n_out):
            m = xgb.XGBRegressor(**params, random_state=seed)
            m.fit(Xtr, y_train[:, col])
            preds_seed.append(m.predict(Xte))
        p = np.stack(preds_seed, axis=1)
        preds_all.append(p)
        metrics_s = compute_metrics(
            np.pad(p, ((0,0),(0,max(0,3-p.shape[1]))), constant_values=0),
            y_test, mode=mode)
        per_seed[str(seed)] = {"metrics": {"mae_2d": metrics_s["mae_2d"]}}

    preds = np.mean(preds_all, axis=0)
    preds = np.pad(preds, ((0,0),(0,max(0,3-preds.shape[1]))), constant_values=0)
    timing = {"total_sec": round(time.time() - t0, 2), "inference_sec": 0}
    metrics = compute_metrics(preds, y_test, mode=mode)
    print(f"    MAE_2D={metrics['mae_2d']:.3f}m  "
          + (f"Floor={metrics.get('floor_acc',0):.1f}%" if mode=="3D" else "")
          + f"  [{timing['total_sec']:.0f}s]")
    _save_cache(res_path, metrics, preds, timing, per_seed)
    return {"metrics": metrics, "preds": preds, "timing": timing, "per_seed": per_seed}


# ── SVM ──────────────────────────────────────────────────────────────────────

def train_svm(dataset_name, X_train, y_train, X_test, y_test, mode="3D"):
    ckpt_dir, res_path = _cache_paths(dataset_name, "SVM", mode)
    cached = _load_cache(res_path, "SVM", mode)
    if cached: return cached

    print(f"\n  ── SVM_{dataset_name}_{mode} ─────────────────────────────")
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    n_out = _n_targets(mode)

    t0 = time.time()
    # SVM is deterministic — single run, no seed loop
    preds_cols = []
    for col in range(n_out):
        m = SVR(**SVM_PARAMS)
        m.fit(Xtr, y_train[:, col])
        preds_cols.append(m.predict(Xte))
    preds = np.stack(preds_cols, axis=1)
    preds = np.pad(preds, ((0,0),(0,max(0,3-preds.shape[1]))), constant_values=0)

    timing = {"total_sec": round(time.time() - t0, 2), "inference_sec": 0}
    metrics = compute_metrics(preds, y_test, mode=mode)
    per_seed = {str(SEEDS[0]): {"metrics": {"mae_2d": metrics["mae_2d"]}}}  # deterministic
    print(f"    MAE_2D={metrics['mae_2d']:.3f}m  "
          + (f"Floor={metrics.get('floor_acc',0):.1f}%" if mode=="3D" else "")
          + f"  [{timing['total_sec']:.0f}s]")
    _save_cache(res_path, metrics, preds, timing, per_seed)
    return {"metrics": metrics, "preds": preds, "timing": timing, "per_seed": per_seed}


# ── ANN (sklearn MLPRegressor) ────────────────────────────────────────────────

def train_ann(dataset_name, X_train, y_train, X_test, y_test, mode="3D"):
    ckpt_dir, res_path = _cache_paths(dataset_name, "ANN", mode)
    cached = _load_cache(res_path, "ANN", mode)
    if cached: return cached

    print(f"\n  ── ANN_{dataset_name}_{mode} ─────────────────────────────")
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    n_out = _n_targets(mode)

    t0 = time.time()
    preds_all, per_seed = [], {}
    for seed in SEEDS:
        _seed(seed)
        m = MLPRegressor(**ANN_PARAMS, random_state=seed)
        m.fit(Xtr, y_train[:, :n_out])
        p = m.predict(Xte)
        if p.ndim == 1: p = p.reshape(-1, 1)
        preds_all.append(p)
        metrics_s = compute_metrics(
            np.pad(p, ((0,0),(0,max(0,3-p.shape[1]))), constant_values=0),
            y_test, mode=mode)
        per_seed[str(seed)] = {"metrics": {"mae_2d": metrics_s["mae_2d"]}}

    preds = np.mean(preds_all, axis=0)
    preds = np.pad(preds, ((0,0),(0,max(0,3-preds.shape[1]))), constant_values=0)
    timing = {"total_sec": round(time.time() - t0, 2), "inference_sec": 0}
    metrics = compute_metrics(preds, y_test, mode=mode)
    print(f"    MAE_2D={metrics['mae_2d']:.3f}m  "
          + (f"Floor={metrics.get('floor_acc',0):.1f}%" if mode=="3D" else "")
          + f"  [{timing['total_sec']:.0f}s]")
    _save_cache(res_path, metrics, preds, timing, per_seed)
    return {"metrics": metrics, "preds": preds, "timing": timing, "per_seed": per_seed}


# ── DNN (PyTorch, hyperparams imposés) ───────────────────────────────────────

class _DNNNet(nn.Module):
    def __init__(self, n_in, hidden, dropout, n_out):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, n_out), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


def train_dnn(dataset_name, X_train, y_train, X_test, y_test, mode="3D"):
    ckpt_dir, res_path = _cache_paths(dataset_name, "DNN", mode)
    cached = _load_cache(res_path, "DNN", mode)
    if cached: return cached

    print(f"\n  ── DNN_{dataset_name}_{mode} ─────────────────────────────")
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    n_out = _n_targets(mode)

    # Normalise targets → [0,1] pour Sigmoid
    y_sub  = y_train[:, :n_out]
    y_min  = y_sub.min(axis=0)
    y_range = y_sub.max(axis=0) - y_min + 1e-8

    t0 = time.time()
    preds_all, per_seed = [], {}

    for seed in SEEDS:
        _seed(seed)
        model = _DNNNet(Xtr.shape[1], DNN_PARAMS["hidden_layers"],
                        DNN_PARAMS["dropout"], n_out).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=DNN_PARAMS["learning_rate"])

        Xt = torch.tensor(Xtr, dtype=torch.float32)
        yt_norm = torch.tensor((y_sub - y_min) / y_range, dtype=torch.float32)
        dl = DataLoader(TensorDataset(Xt, yt_norm), batch_size=32, shuffle=True)

        model.train()
        for ep in range(DNN_PARAMS["epochs"]):
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                loss = F.huber_loss(model(xb), yb, delta=1.0)
                opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            Xte_t = torch.tensor(Xte, dtype=torch.float32, device=DEVICE)
            pred_norm = model(Xte_t).cpu().numpy()
            p = pred_norm * y_range + y_min

        preds_all.append(p)
        metrics_s = compute_metrics(
            np.pad(p, ((0,0),(0,max(0,3-p.shape[1]))), constant_values=0),
            y_test, mode=mode)
        per_seed[str(seed)] = {"metrics": {"mae_2d": metrics_s["mae_2d"]}}
        del model; torch.cuda.empty_cache()

    preds = np.mean(preds_all, axis=0)
    preds = np.pad(preds, ((0,0),(0,max(0,3-preds.shape[1]))), constant_values=0)
    timing = {"total_sec": round(time.time() - t0, 2), "inference_sec": 0}
    metrics = compute_metrics(preds, y_test, mode=mode)
    print(f"    MAE_2D={metrics['mae_2d']:.3f}m  "
          + (f"Floor={metrics.get('floor_acc',0):.1f}%" if mode=="3D" else "")
          + f"  [{timing['total_sec']:.0f}s]")
    _save_cache(res_path, metrics, preds, timing, per_seed)
    return {"metrics": metrics, "preds": preds, "timing": timing, "per_seed": per_seed}


# ── GNN (Graph on AP correlations) ───────────────────────────────────────────

class _GNNNet(nn.Module):
    def __init__(self, n_aps, hidden=128, dropout=0.3, n_out=3):
        super().__init__()
        self.embed = nn.Linear(1, hidden)
        self.conv1 = nn.Linear(hidden, hidden)
        self.conv2 = nn.Linear(hidden, 64)
        self.head  = nn.Linear(64 * n_aps, n_out)
        self.drop  = nn.Dropout(dropout)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(64)
        self.n_aps = n_aps

    def forward(self, x, adj):
        # x: (B, n_aps)   adj: (n_aps, n_aps)
        B = x.shape[0]
        h = F.relu(self.embed(x.unsqueeze(-1)))                    # (B, N, hidden)
        h = torch.bmm(adj.unsqueeze(0).expand(B,-1,-1), h)         # message passing
        h = self.drop(F.relu(
            self.bn1(self.conv1(h).view(-1, h.shape[-1])).view(B, self.n_aps, -1)))
        h = torch.bmm(adj.unsqueeze(0).expand(B,-1,-1), h)
        h = F.relu(
            self.bn2(self.conv2(h).view(-1, 64)).view(B, self.n_aps, 64))
        return self.head(h.reshape(B, -1))


def _build_adj(X_train, k=5):
    corr = np.corrcoef(X_train.T)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 0)
    adj = np.zeros_like(corr)
    for i in range(corr.shape[0]):
        top_k = np.argsort(np.abs(corr[i]))[-k:]
        adj[i, top_k] = np.abs(corr[i, top_k])
    row_sum = adj.sum(axis=1, keepdims=True) + 1e-8
    return (adj / row_sum).astype(np.float32)


def train_gnn(dataset_name, X_train, y_train, X_test, y_test, mode="3D"):
    ckpt_dir, res_path = _cache_paths(dataset_name, "GNN", mode)
    cached = _load_cache(res_path, "GNN", mode)
    if cached: return cached

    print(f"\n  ── GNN_{dataset_name}_{mode} ─────────────────────────────")
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    n_out = _n_targets(mode)
    n_aps = Xtr.shape[1]

    adj    = _build_adj(Xtr)
    adj_t  = torch.tensor(adj, dtype=torch.float32, device=DEVICE)

    y_sub   = y_train[:, :n_out]
    y_min   = y_sub.min(axis=0)
    y_range = y_sub.max(axis=0) - y_min + 1e-8

    t0 = time.time()
    preds_all, per_seed = [], {}

    for seed in SEEDS:
        _seed(seed)
        model = _GNNNet(n_aps, hidden=128, dropout=GNN_PARAMS["dropout"],
                        n_out=n_out).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=GNN_PARAMS["learning_rate"])

        Xt   = torch.tensor(Xtr, dtype=torch.float32)
        yt   = torch.tensor((y_sub - y_min) / y_range, dtype=torch.float32)
        dl   = DataLoader(TensorDataset(Xt, yt),
                          batch_size=GNN_PARAMS["batch_size"], shuffle=True)

        model.train()
        for ep in range(GNN_PARAMS["epochs"]):
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                loss = F.huber_loss(model(xb, adj_t), yb, delta=1.0)
                opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            Xte_t = torch.tensor(Xte, dtype=torch.float32, device=DEVICE)
            pred_norm = model(Xte_t, adj_t).cpu().numpy()
            p = pred_norm * y_range + y_min

        preds_all.append(p)
        metrics_s = compute_metrics(
            np.pad(p, ((0,0),(0,max(0,3-p.shape[1]))), constant_values=0),
            y_test, mode=mode)
        per_seed[str(seed)] = {"metrics": {"mae_2d": metrics_s["mae_2d"]}}
        del model; torch.cuda.empty_cache()

    preds = np.mean(preds_all, axis=0)
    preds = np.pad(preds, ((0,0),(0,max(0,3-preds.shape[1]))), constant_values=0)
    timing = {"total_sec": round(time.time() - t0, 2), "inference_sec": 0}
    metrics = compute_metrics(preds, y_test, mode=mode)
    print(f"    MAE_2D={metrics['mae_2d']:.3f}m  "
          + (f"Floor={metrics.get('floor_acc',0):.1f}%" if mode=="3D" else "")
          + f"  [{timing['total_sec']:.0f}s]")
    _save_cache(res_path, metrics, preds, timing, per_seed)
    return {"metrics": metrics, "preds": preds, "timing": timing, "per_seed": per_seed}


# ── Dispatcher ────────────────────────────────────────────────────────────────

CLASSICAL_RUNNERS = {
    "ET":      train_et,
    "XGBoost": train_xgboost,
    "SVM":     train_svm,
    "ANN":     train_ann,
    "DNN":     train_dnn,
    "GNN":     train_gnn,
}


def train_classical(model_name, dataset_name, X_train, y_train,
                    X_test, y_test, mode="3D"):
    """Unified entry point — same interface as reloc_trainer / dl_trainer."""
    if model_name not in CLASSICAL_RUNNERS:
        raise ValueError(f"Unknown classical model: {model_name}")
    return CLASSICAL_RUNNERS[model_name](
        dataset_name, X_train, y_train, X_test, y_test, mode)
