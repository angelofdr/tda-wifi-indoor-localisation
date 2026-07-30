"""evaluation/metrics.py — R² in %, Floor Acc in % (faithful to RELoc paper)."""
import numpy as np
from sklearn.metrics import r2_score


def compute_metrics(preds, targets, mode="3D"):
    n = min(len(preds), len(targets))
    preds, targets = preds[:n], targets[:n]
    err_e  = preds[:,0]-targets[:,0]
    err_n  = preds[:,1]-targets[:,1]
    err_2d = np.sqrt(err_e**2+err_n**2)
    m = {
        "mae_e":   float(np.mean(np.abs(err_e))),
        "mae_n":   float(np.mean(np.abs(err_n))),
        "mae_2d":  float(np.mean(err_2d)),
        "rmse_2d": float(np.sqrt(np.mean(err_2d**2))),
        "r2_2d":   float(r2_score(targets[:,:2], preds[:,:2])*100),  # %
        "mle_2d":  float(np.median(err_2d)),
        "p75_2d":  float(np.percentile(err_2d,75)),
        "p90_2d":  float(np.percentile(err_2d,90)),
        "p95_2d":  float(np.percentile(err_2d,95)),
    }
    if mode=="3D" and preds.shape[1]>=3 and targets.shape[1]>=3:
        fp  = np.round(preds[:,2]).astype(int)
        ft  = targets[:,2].astype(int)
        e3d = np.sqrt(err_2d**2+(preds[:,2]-targets[:,2])**2)
        m["floor_acc"] = float(np.mean(fp==ft)*100)  # %
        m["mae_3d"]    = float(np.mean(e3d))
        m["rmse_3d"]   = float(np.sqrt(np.mean(e3d**2)))
        m["r2_3d"]     = float(r2_score(targets[:,:3], preds[:,:3])*100)
        m["mle_3d"]    = float(np.median(e3d))
    return m
