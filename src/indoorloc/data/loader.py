"""data/loader.py — Load SODIndoorLoc buildings (CETC331, HCXY, SYL)."""
import os, sys
import pandas as pd
import numpy as np
import requests
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATASET_URLS, CACHE_DIR, MISSING_RSSI, REPLACED_RSSI


def _download(url, dest):
    r = requests.get(url, stream=True, timeout=120); r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=f"  Downloading {os.path.basename(dest)}",
        total=total, unit="B", unit_scale=True, leave=False
    ) as bar:
        for chunk in r.iter_content(8192):
            f.write(chunk); bar.update(len(chunk))


def _find_ap_cols(df):
    for prefix in ["MAC", "WAP"]:
        cols = sorted([c for c in df.columns if c.upper().startswith(prefix)])
        if len(cols) >= 5: return cols
    return df.select_dtypes(include=[np.number]).columns[:105].tolist()


def _find_col(df, name):
    m = {c.upper(): c for c in df.columns}
    return m.get(name.upper())


def load_building(building_name, force=False):
    """Generic loader for any SODIndoorLoc building."""
    assert building_name in DATASET_URLS, \
        f"Unknown building '{building_name}'. Available: {list(DATASET_URLS)}"

    cache_tr = os.path.join(CACHE_DIR, f"{building_name}_train.pkl")
    cache_te = os.path.join(CACHE_DIR, f"{building_name}_test.pkl")

    if not force and os.path.exists(cache_tr) and os.path.exists(cache_te):
        print(f"  [{building_name}] Loading from cache...")
        df_tr = pd.read_pickle(cache_tr)
        df_te = pd.read_pickle(cache_te)
    else:
        urls = DATASET_URLS[building_name]
        print(f"  [{building_name}] Downloading...")
        tmp_tr = os.path.join(CACHE_DIR, f"Training_{building_name}.csv")
        tmp_te = os.path.join(CACHE_DIR, f"Testing_{building_name}.csv")
        _download(urls["train"], tmp_tr)
        _download(urls["test"],  tmp_te)
        df_tr = pd.read_csv(tmp_tr)
        df_te = pd.read_csv(tmp_te)
        ap = _find_ap_cols(df_tr)
        df_tr[ap] = df_tr[ap].replace(MISSING_RSSI, REPLACED_RSSI)
        df_te[ap] = df_te[ap].replace(MISSING_RSSI, REPLACED_RSSI)
        df_tr.to_pickle(cache_tr)
        df_te.to_pickle(cache_te)

    ap_cols = _find_ap_cols(df_tr)

    # Detect coordinate columns — handles CETC331 (ECoord/NCoord) and others
    ec = (_find_col(df_tr, "ECOORD") or _find_col(df_tr, "LONGITUDE") or
          _find_col(df_tr, "X"))
    nc = (_find_col(df_tr, "NCOORD") or _find_col(df_tr, "LATITUDE") or
          _find_col(df_tr, "Y"))
    fc = (_find_col(df_tr, "FLOORID") or _find_col(df_tr, "FLOOR") or
          _find_col(df_tr, "BUILDINGFLOOR"))

    if ec is None or nc is None:
        raise ValueError(
            f"[{building_name}] Cannot find coordinate columns. "
            f"Available: {list(df_tr.columns)}"
        )

    # No averaging on test set — follow CETC331 protocol:
    # evaluate on raw samples (10 per TP) as in real deployment conditions

    coord_cols = {"ecoord": ec, "ncoord": nc, "floor": fc}
    n_floors   = df_tr[fc].nunique() if fc else 1

    print(f"  [{building_name}] Train={len(df_tr):,}  Test={len(df_te):,}  "
          f"APs={len(ap_cols)}  Floors={n_floors}")
    return df_tr, df_te, ap_cols, coord_cols


# Legacy alias — keeps old code working
def load_cetc331(force=False):
    return load_building("CETC331", force=force)


def get_floor_extents(df_train, coord_cols):
    ec, nc, fc = coord_cols["ecoord"], coord_cols["ncoord"], coord_cols["floor"]
    if fc is None:
        e_range = max(float(df_train[ec].max() - df_train[ec].min()), 1.0)
        n_range = max(float(df_train[nc].max() - df_train[nc].min()), 1.0)
        return {0: {"e_min": float(df_train[ec].min()), "e_max": float(df_train[ec].max()),
                    "n_min": float(df_train[nc].min()), "n_max": float(df_train[nc].max()),
                    "e_range": e_range, "n_range": n_range}}
    extents = {}
    for f in sorted(df_train[fc].unique()):
        sub = df_train[df_train[fc] == f]
        extents[int(f)] = {
            "e_min": float(sub[ec].min()), "e_max": float(sub[ec].max()),
            "n_min": float(sub[nc].min()), "n_max": float(sub[nc].max()),
            "e_range": max(float(sub[ec].max()-sub[ec].min()), 1.0),
            "n_range": max(float(sub[nc].max()-sub[nc].min()), 1.0),
        }
    return extents
