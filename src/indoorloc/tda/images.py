"""tda/images.py — 6-channel TDA persistence images at 0.5 m/px."""
import numpy as np
from tqdm import tqdm
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TDA_METERS_PER_PIXEL, TDA_MIN_DIM, TDA_MAX_DIM, TDA_N_CHANNELS
from tda.cache import save_tda_images, load_tda_images, save_tda_meta, load_tda_meta


def _floor_size(e_range, n_range):
    W = max(TDA_MIN_DIM, min(TDA_MAX_DIM, int(round(e_range/TDA_METERS_PER_PIXEL))))
    H = max(TDA_MIN_DIM, min(TDA_MAX_DIM, int(round(n_range/TDA_METERS_PER_PIXEL))))
    return H, W


def _pers_img(dgm, H, W, sigma=0.05):
    img = np.zeros((H, W), dtype=np.float32)
    if len(dgm) == 0: return img
    for b, d in zip(np.clip(dgm[:,0],0,1), np.clip(dgm[:,1]-dgm[:,0],0,1)):
        cx, cy = int(b*(W-1)), int(d*(H-1))
        for dy in range(-3,4):
            for dx in range(-3,4):
                ry, rx = cy+dy, cx+dx
                if 0<=ry<H and 0<=rx<W:
                    img[ry,rx] += np.exp(-0.5*((dy/(sigma*H))**2+(dx/(sigma*W))**2))
    mx = img.max()
    if mx > 0: img /= mx
    return img


def _channels(rssi, d0, d1, H, W):
    img = np.zeros((TDA_N_CHANNELS, H, W), dtype=np.float32)
    img[0] = _pers_img(d0, H, W)
    img[1] = _pers_img(d1, H, W)
    det = rssi[rssi > 1e-6]
    if len(det) == 0: return img
    n_aps = len(rssi); ap_idx = np.where(rssi > 1e-6)[0]
    cols = np.clip((ap_idx/max(n_aps-1,1)*(W-1)).astype(int), 0, W-1)
    rows = np.clip((rssi[ap_idx]*(H-1)).astype(int), 0, H-1)
    median = np.median(det)
    for c,r in zip(cols,rows):
        for dy in range(-2,3):
            for dx in range(-2,3):
                ry,rx = r+dy,c+dx
                if 0<=ry<H and 0<=rx<W:
                    img[2,ry,rx] += np.exp(-0.5*((dy/(0.1*H+1e-6))**2+(dx/(0.1*W+1e-6))**2))
    mx = img[2].max()
    if mx>0: img[2] /= mx
    gy,gx = np.gradient(img[2],axis=0), np.gradient(img[2],axis=1)
    grad = np.sqrt(gx**2+gy**2); mx=grad.max()
    if mx>0: grad/=mx
    img[3] = grad
    for i,ap in enumerate(ap_idx):
        c,r = cols[i], rows[i]
        if rssi[ap]>median: img[4,r,c]=rssi[ap]
        else:               img[5,r,c]=rssi[ap]
    return img


def compute_tda_images(rssi_norm, split, floor_ids, extents, diagrams):
    cached = load_tda_images(split); meta = load_tda_meta()
    if cached is not None and meta is not None:
        print(f"    TDA images ({split}) from cache — shape {cached.shape}")
        return cached, meta

    floor_dims = {}
    for fid, ext in extents.items():
        H,W = _floor_size(ext["e_range"], ext["n_range"])
        floor_dims[fid] = (H, W)
        print(f"    Floor {fid}: {ext['e_range']:.1f}m×{ext['n_range']:.1f}m → {W}×{H}px")

    H_max = max(h for h,w in floor_dims.values())
    W_max = max(w for h,w in floor_dims.values())
    meta  = {"H_max":H_max,"W_max":W_max,"floor_dims":floor_dims,"mpp":TDA_METERS_PER_PIXEL}

    N = rssi_norm.shape[0]
    images = np.zeros((N, TDA_N_CHANNELS, H_max, W_max), dtype=np.float32)
    print(f"    TDA images ({split}, N={N}, canvas {W_max}×{H_max}px)...")
    for i in tqdm(range(N), desc=f"      {split}", leave=False):
        fid = int(floor_ids[i]) if floor_ids is not None else list(floor_dims.keys())[0]
        H_f,W_f = floor_dims.get(fid,(H_max,W_max))
        images[i,:,:H_f,:W_f] = _channels(rssi_norm[i],diagrams[i]["h0"],diagrams[i]["h1"],H_f,W_f)

    save_tda_images(split, images); save_tda_meta(meta)
    print(f"    TDA images ({split}) saved — shape {images.shape}")
    return images, meta
