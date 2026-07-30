"""tda/pipeline.py — TDA scalar features (36 per fingerprint)."""
import numpy as np
from tqdm import tqdm
from sklearn.decomposition import PCA
import warnings; warnings.filterwarnings("ignore")
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TDA_PCA_COMPONENTS
from tda.cache import (save_tda_scalars, load_tda_scalars,
                        save_pca, load_pca,
                        save_persistence, load_persistence)

try:
    from ripser import ripser; HAS_RIPSER = True
except ImportError: HAS_RIPSER = False
try:
    import gudhi; HAS_GUDHI = True
except ImportError: HAS_GUDHI = False


def _persistence(rssi):
    det = rssi[rssi > 1e-6]
    if len(det) < 3: return np.array([[0.,1.]]), np.zeros((0,2))
    pts = np.sort(det).reshape(-1,1)
    if HAS_RIPSER:
        res = ripser(pts, maxdim=1)
        d0 = res["dgms"][0]; d0 = d0[np.isfinite(d0[:,1])]
        d1 = res["dgms"][1]; d1 = d1[np.isfinite(d1[:,1])]
    elif HAS_GUDHI:
        rips = gudhi.RipsComplex(points=pts, max_edge_length=2.0)
        st = rips.create_simplex_tree(max_dimension=2); st.compute_persistence()
        r0 = st.persistence_intervals_in_dimension(0)
        r1 = st.persistence_intervals_in_dimension(1)
        d0 = np.array([b for b in r0 if np.isfinite(b[1])]) if r0 else np.zeros((0,2))
        d1 = np.array([b for b in r1 if np.isfinite(b[1])]) if r1 else np.zeros((0,2))
    else:
        diffs = np.abs(np.diff(pts.ravel()))
        d0 = np.column_stack([np.zeros_like(diffs), diffs]); d1 = np.zeros((0,2))
    return d0, d1


def _to_features(d0, d1, n_bins=20):
    b0 = float(len(d0)); b1 = float(len(d1))
    p0 = float(np.sum(d0[:,1]-d0[:,0])) if len(d0)>0 else 0.
    p1 = float(np.sum(d1[:,1]-d1[:,0])) if len(d1)>0 else 0.
    bins = np.linspace(0,1,n_bins+1)
    h0 = np.histogram(d0[:,1]-d0[:,0],bins=bins)[0].astype(np.float32) if len(d0)>0 else np.zeros(n_bins,np.float32)
    h1 = np.histogram(d1[:,1]-d1[:,0],bins=bins)[0].astype(np.float32) if len(d1)>0 else np.zeros(n_bins,np.float32)
    return np.concatenate([[b0,b1,p0,p1],h0,h1]).astype(np.float32)


def get_persistence_diagrams(rssi_norm, split):
    cached = load_persistence(split)
    if cached is not None: return cached
    N = rssi_norm.shape[0]
    print(f"    Persistence diagrams ({split}, N={N})...")
    diagrams = []
    for i in tqdm(range(N), desc=f"      {split}", leave=False):
        d0, d1 = _persistence(rssi_norm[i])
        diagrams.append({"h0": d0, "h1": d1})
    save_persistence(split, diagrams)
    return diagrams


def compute_tda_scalars(rssi_norm, split, pca_model=None, fit_pca=False):
    cached = load_tda_scalars(split)
    if cached is not None:
        pca = load_pca() if pca_model is None else pca_model
        if pca is None and split == "test":
            raise RuntimeError("TDA test cache found but PCA missing. Delete cache and rerun.")
        print(f"    TDA scalars ({split}) from cache — shape {cached.shape}")
        return cached, pca

    N, n_bins = rssi_norm.shape[0], 20
    raw = np.zeros((N, 4+2*n_bins), dtype=np.float32)
    print(f"    TDA scalars ({split}, N={N})...")
    for i in tqdm(range(N), desc=f"      {split}", leave=False):
        d0, d1 = _persistence(rssi_norm[i])
        raw[i] = _to_features(d0, d1, n_bins)

    if fit_pca:
        n_comp = min(TDA_PCA_COMPONENTS, raw.shape[1], N-1)
        pca_model = PCA(n_components=n_comp, random_state=42)
        pca_model.fit(raw); save_pca(pca_model)

    comp    = pca_model.transform(raw)
    scalars = np.concatenate([raw[:,:4], comp], axis=1).astype(np.float32)
    save_tda_scalars(split, scalars)
    print(f"    TDA scalars ({split}) saved — shape {scalars.shape}")
    return scalars, pca_model
