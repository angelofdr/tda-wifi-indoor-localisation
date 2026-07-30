"""data/preprocessing.py — Normalisation and DataLoaders. 2D and 3D modes."""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BATCH_SIZE


class IndoorLocDataset(Dataset):
    def __init__(self, rssi, coords, tda_scalars=None, tda_images=None):
        self.rssi        = torch.FloatTensor(rssi)
        self.coords      = torch.FloatTensor(coords)
        self.tda_scalars = torch.FloatTensor(tda_scalars) if tda_scalars is not None else None
        self.tda_images  = torch.FloatTensor(tda_images)  if tda_images  is not None else None

    def __len__(self): return len(self.rssi)

    def __getitem__(self, idx):
        item = {"rssi": self.rssi[idx], "coords": self.coords[idx]}
        if self.tda_scalars is not None: item["tda_scalars"] = self.tda_scalars[idx]
        if self.tda_images  is not None: item["tda_images"]  = self.tda_images[idx]
        return item


class Preprocessor:
    """Per-AP RSSI normalisation + coordinate normalisation. mode: '2D' or '3D'."""

    def __init__(self, mode="3D"):
        assert mode in ("2D", "3D")
        self.mode         = mode
        self.ap_scaler    = MinMaxScaler()
        self.coord_scaler = MinMaxScaler()
        self._targets     = None

    def fit_transform(self, df_train, ap_cols, coord_cols, has_floor):
        ec, nc, fc = coord_cols["ecoord"], coord_cols["ncoord"], coord_cols["floor"]
        rssi_norm  = self.ap_scaler.fit_transform(
            df_train[ap_cols].values.astype(np.float32))
        self._targets = [ec, nc, fc] if (self.mode=="3D" and has_floor and fc) else [ec, nc]
        coords_raw  = df_train[self._targets].values.astype(np.float32)
        coords_norm = self.coord_scaler.fit_transform(coords_raw)
        self._ap_cols = ap_cols
        return rssi_norm, coords_norm, coords_raw

    def transform(self, df_test, ap_cols):
        rssi_norm   = self.ap_scaler.transform(df_test[ap_cols].values.astype(np.float32))
        coords_raw  = df_test[self._targets].values.astype(np.float32)
        coords_norm = self.coord_scaler.transform(coords_raw)
        return rssi_norm, coords_norm, coords_raw

    def inverse_coords(self, coords_norm):
        return self.coord_scaler.inverse_transform(coords_norm)

    @property
    def n_out(self): return len(self._targets)

    @property
    def has_floor(self): return self.n_out == 3


def make_dataloaders(rssi_tr, coords_tr, rssi_te, coords_te,
                     tda_sc_tr=None, tda_sc_te=None,
                     tda_im_tr=None, tda_im_te=None,
                     batch_size=BATCH_SIZE, num_workers=0):
    tr = IndoorLocDataset(rssi_tr, coords_tr, tda_sc_tr, tda_im_tr)
    te = IndoorLocDataset(rssi_te, coords_te, tda_sc_te, tda_im_te)
    return (DataLoader(tr, batch_size=batch_size, shuffle=True,
                       num_workers=num_workers, pin_memory=True, drop_last=True),
            DataLoader(te, batch_size=batch_size, shuffle=False,
                       num_workers=num_workers, pin_memory=True))
