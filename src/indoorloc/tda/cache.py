"""tda/cache.py — Save/load TDA artefacts."""
import os, pickle, numpy as np
import sys; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CACHE_DIR

def _p(name): return os.path.join(CACHE_DIR, name)

def save_tda_scalars(split, arr):    np.save(_p(f"tda_sc_{split}.npy"), arr)
def load_tda_scalars(split):
    p = _p(f"tda_sc_{split}.npy"); return np.load(p) if os.path.exists(p) else None

def save_tda_images(split, arr):     np.save(_p(f"tda_im_{split}.npy"), arr)
def load_tda_images(split):
    p = _p(f"tda_im_{split}.npy"); return np.load(p) if os.path.exists(p) else None

def save_tda_meta(meta):
    with open(_p("tda_meta.pkl"), "wb") as f: pickle.dump(meta, f)
def load_tda_meta():
    p = _p("tda_meta.pkl")
    return pickle.load(open(p,"rb")) if os.path.exists(p) else None

def save_graph(data, dataset_name="CETC331"):
    with open(_p(f"graph_{dataset_name}.pkl"), "wb") as f: pickle.dump(data, f)
def load_graph(dataset_name="CETC331"):
    p = _p(f"graph_{dataset_name}.pkl")
    return pickle.load(open(p,"rb")) if os.path.exists(p) else None

def save_persistence(split, diagrams):
    with open(_p(f"pers_{split}.pkl"), "wb") as f: pickle.dump(diagrams, f)
def load_persistence(split):
    p = _p(f"pers_{split}.pkl")
    return pickle.load(open(p,"rb")) if os.path.exists(p) else None

def save_pca(model):
    import joblib; joblib.dump(model, _p("tda_pca.pkl"))
def load_pca():
    import joblib; p = _p("tda_pca.pkl")
    return joblib.load(p) if os.path.exists(p) else None
