"""
training/dl_trainer.py — DL training with:
  - Crash recovery: training_complete flag, resumes from last periodic checkpoint
  - Global progress bar: [Model X/N | Seed Y/10 | Epoch Z/50 | MAE=X.Xm]
  - Per-seed predictions saved as .npy for later analysis
  - Per-seed metrics saved for Wilcoxon Option B
  - Rolling checkpoints (3 kept, older deleted)
  - run_log.txt updated at each milestone
"""
import os, sys, json, time, glob
import numpy as np
import torch, torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (SEEDS, N_EPOCHS, LR, WEIGHT_DECAY, WARMUP_EPOCHS,
                    PATIENCE, LOG_EVERY, DEVICE, CHECKPOINT_DIR,
                    TTA_N_PASSES, TTA_NOISE_STD, ROLLING_KEEP)
from evaluation.metrics import compute_metrics
from run_logger import (log_start, log_epoch, log_seed_done,
                         log_model_done, log_resume, log_skip, log_error)


# ── Helpers ──────────────────────────────────────────────────────────

def _seed(s):
    import random; random.seed(s); np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def _gt(gd, dev):
    if gd is None: return None, None
    return (torch.LongTensor(gd["edge_index"]).to(dev),
            torch.FloatTensor(gd["edge_attr"]).to(dev))


def _ap(gd, dev):
    if gd is None: return None
    p = torch.FloatTensor(gd["ap_positions"]).to(dev)
    return (p-p.min(0)[0])/(p.max(0)[0]-p.min(0)[0]+1e-6)


def _mv(batch, dev):
    return {k: v.to(dev) if isinstance(v,torch.Tensor) else v
            for k,v in batch.items()}


def _fwd(model, batch, ei, ea, ap, name):
    r = batch["rssi"]; mask = (r>1e-6).float()
    if name == "MLP":             return model(r)
    if name == "TDA_MLP":         return model(batch["tda_scalars"])
    if name == "TripleStream_2B": return model(r,ei,ea,ap,mask=mask)
    if name == "TripleStream_3B": return model(r,ei,ea,ap,batch["tda_images"],mask=mask)
    raise ValueError(name)


def _loss(preds, targets, model):
    return model.task_loss([nn.HuberLoss(delta=1.0)(preds[:,i],targets[:,i])
                            for i in range(targets.shape[1])])


def _save_periodic(model, tag, seed, epoch):
    path = os.path.join(CHECKPOINT_DIR,
                        f"periodic_{tag}_s{seed}_ep{epoch:03d}.pth")
    torch.save(model.state_dict(), path)
    existing = sorted(glob.glob(os.path.join(CHECKPOINT_DIR,
                                f"periodic_{tag}_s{seed}_ep*.pth")),
                      key=lambda p: int(p.split("_ep")[-1].replace(".pth","")))
    for old in existing[:-ROLLING_KEEP]:
        try: os.remove(old)
        except: pass


def _find_latest_periodic(tag, seed):
    existing = sorted(glob.glob(os.path.join(CHECKPOINT_DIR,
                                f"periodic_{tag}_s{seed}_ep*.pth")),
                      key=lambda p: int(p.split("_ep")[-1].replace(".pth","")))
    if not existing: return 0, None
    path  = existing[-1]
    epoch = int(path.split("_ep")[-1].replace(".pth",""))
    return epoch, path


def _infer(model, name, loader, gd, dev, tta=False):
    ei,ea = _gt(gd,dev); ap = _ap(gd,dev)
    model.eval(); model.to(dev)
    n_pass = TTA_N_PASSES if tta else 1
    all_p  = []
    t0     = time.time()
    with torch.no_grad():
        for pi in range(n_pass):
            pp = []
            for batch in loader:
                batch = _mv(batch,dev)
                if tta and pi>0:
                    noise = torch.randn_like(batch["rssi"])*TTA_NOISE_STD/100.
                    batch["rssi"] = (batch["rssi"]+noise*(batch["rssi"]>1e-6).float()).clamp(0,1)
                pp.append(_fwd(model,batch,ei,ea,ap,name).cpu().numpy())
            all_p.append(np.concatenate(pp,0))
    return np.median(np.stack(all_p,0),axis=0), round(time.time()-t0,3)


# ── Single-seed training ─────────────────────────────────────────────

def _train_seed(cls, kw, name, mode, seed, seed_idx,
                tr_ld, te_ld, gd, coords_raw_test, prep,
                model_idx, n_models, dataset_name="CETC331"):
    tag       = f"{name}_{dataset_name}_{mode}"
    ckpt_best = os.path.join(CHECKPOINT_DIR, f"best_{tag}_seed{seed}.pth")
    hist_path = os.path.join(CHECKPOINT_DIR, f"{tag}_s{seed}_history.json")
    time_path = os.path.join(CHECKPOINT_DIR, f"{tag}_s{seed}_timing.json")
    pred_path = os.path.join(CHECKPOINT_DIR, f"{tag}_s{seed}_preds.npy")

    _seed(seed)
    model = cls(**kw).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = CosineAnnealingLR(opt, T_max=N_EPOCHS-WARMUP_EPOCHS, eta_min=LR*0.01)
    ei,ea = _gt(gd,DEVICE); ap = _ap(gd,DEVICE)

    # ── Check training_complete ───────────────────────────────────
    training_complete = False
    if os.path.exists(ckpt_best) and os.path.exists(hist_path):
        with open(hist_path) as f: hc = json.load(f)
        training_complete = hc.get("training_complete", False)

    if training_complete:
        log_skip(name, seed, mode)
        model.load_state_dict(torch.load(ckpt_best, map_location=DEVICE))
        with open(hist_path) as f: history = json.load(f)
        timing = json.load(open(time_path)) if os.path.exists(time_path) else {}
        # Load or recompute predictions
        if os.path.exists(pred_path):
            preds = np.load(pred_path)
        else:
            preds, infer_t = _infer(model, name, te_ld, gd, DEVICE)
            np.save(pred_path, preds)
            timing["inference_sec"] = infer_t
        return preds, history, timing

    # ── Resume from periodic or best checkpoint ───────────────────
    start_epoch, periodic_path = _find_latest_periodic(tag, seed)

    if periodic_path:
        model.load_state_dict(torch.load(periodic_path, map_location=DEVICE))
        log_resume(name, seed, mode, start_epoch)
    elif os.path.exists(ckpt_best):
        model.load_state_dict(torch.load(ckpt_best, map_location=DEVICE))
        # Estimate start epoch from history
        if os.path.exists(hist_path):
            with open(hist_path) as f: hc = json.load(f)
            start_epoch = len(hc.get("train_loss", []))
        log_resume(name, seed, mode, start_epoch)

    # ── Load history ──────────────────────────────────────────────
    if os.path.exists(hist_path) and start_epoch > 0:
        with open(hist_path) as f: history = json.load(f)
        history["training_complete"] = False
        best_mae = min(history["val_mae2d"]) if history["val_mae2d"] else float("inf")
    else:
        history = {"train_loss":[],"val_mae2d":[],"val_mae_e":[],
                   "val_mae_n":[],"val_floor_acc":[],"val_r2":[],
                   "epochs_logged":[],"training_complete":False}
        best_mae = float("inf")

    timing      = {"train_sec_per_epoch":[],"val_sec":[]}
    patience_c  = 0
    train_start = time.time()

    log_start(name, seed, mode, N_EPOCHS)

    # ── Global progress bar ───────────────────────────────────────
    desc = (f"[M{model_idx}/{n_models}|S{seed_idx+1}/{len(SEEDS)}] "
            f"{name} s={seed} {mode}")
    ebar = tqdm(range(start_epoch, N_EPOCHS),
                desc=desc, unit="ep",
                initial=start_epoch, total=N_EPOCHS, leave=True)

    for epoch in ebar:
        if epoch < WARMUP_EPOCHS:
            for pg in opt.param_groups:
                pg["lr"] = LR*(epoch+1)/WARMUP_EPOCHS

        # Train
        model.train()
        ep_loss, nb = 0., 0
        t_ep = time.time()
        for batch in tqdm(tr_ld, desc="  batch", leave=False, unit="b"):
            batch = _mv(batch, DEVICE)
            pred  = _fwd(model, batch, ei, ea, ap, name)
            loss  = _loss(pred, batch["coords"], model)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss+=loss.item(); nb+=1

        avg = ep_loss/max(nb,1)
        history["train_loss"].append(avg)
        timing["train_sec_per_epoch"].append(round(time.time()-t_ep,2))
        if epoch >= WARMUP_EPOCHS: sched.step()

        # Periodic checkpoint + validation
        if (epoch+1)%LOG_EVERY==0 or epoch==N_EPOCHS-1:
            _save_periodic(model, tag, seed, epoch+1)

            model.eval()
            t_val = time.time()
            all_p = []
            with torch.no_grad():
                for batch in te_ld:
                    batch = _mv(batch,DEVICE)
                    all_p.append(_fwd(model,batch,ei,ea,ap,name).cpu().numpy())
            pn = np.concatenate(all_p,0)
            pr = prep.inverse_coords(pn)
            m  = compute_metrics(pr, coords_raw_test[:len(pr)], mode=mode)
            timing["val_sec"].append(round(time.time()-t_val,2))

            history["val_mae2d"].append(m["mae_2d"])
            history["val_mae_e"].append(m["mae_e"])
            history["val_mae_n"].append(m["mae_n"])
            history["val_r2"].append(m["r2_2d"])
            history["val_floor_acc"].append(m.get("floor_acc",float("nan")))
            history["epochs_logged"].append(epoch+1)

            fa_str = f"Fl={m.get('floor_acc',0):.1f}%" if "floor_acc" in m else ""
            ebar.set_postfix({
                "loss": f"{avg:.4f}",
                "MAE":  f"{m['mae_2d']:.3f}m",
                "R²":   f"{m['r2_2d']:.2f}%",
            })

            # Log every validation to run_log
            if (epoch+1) % (LOG_EVERY*2) == 0 or epoch == N_EPOCHS-1:
                log_epoch(name, seed, mode, epoch+1, N_EPOCHS,
                          m["mae_2d"], avg)

            # Best checkpoint
            if m["mae_2d"] < best_mae-1e-4:
                best_mae=m["mae_2d"]; patience_c=0
                torch.save(model.state_dict(), ckpt_best)
            else:
                patience_c+=LOG_EVERY
                if patience_c>=PATIENCE*LOG_EVERY:
                    tqdm.write(f"  Early stopping at epoch {epoch+1}.")
                    break

            # Flush history
            with open(hist_path,"w") as f: json.dump(history,f,indent=2)

    timing["total_train_sec"] = round(time.time()-train_start,2)

    # Load best and run final inference
    if os.path.exists(ckpt_best):
        model.load_state_dict(torch.load(ckpt_best, map_location=DEVICE))

    preds, infer_t = _infer(model, name, te_ld, gd, DEVICE)
    timing["inference_sec"] = infer_t

    # Save predictions as .npy
    np.save(pred_path, preds)

    # Mark complete
    history["training_complete"] = True
    with open(hist_path,"w") as f: json.dump(history,f,indent=2)
    with open(time_path,"w") as f: json.dump(timing,f,indent=2)

    # Final per-seed metrics
    pr_raw = prep.inverse_coords(preds)
    m_s    = compute_metrics(pr_raw, coords_raw_test[:len(pr_raw)], mode=mode)
    log_seed_done(name, seed, mode, m_s["mae_2d"], timing["total_train_sec"])

    return preds, history, timing


# ── Ensemble (10 seeds) ──────────────────────────────────────────────

def train_dl_model(cls, kw, name, mode,
                   tr_ld, te_ld, gd, coords_raw_test, prep,
                   use_tta=False, model_idx=1, n_models=6,
                   dataset_name="CETC331"):
    """
    Train N seeds, ensemble mean.
    Returns metrics + per_seed_metrics (for Wilcoxon B).
    """
    tag   = f"{name}_{dataset_name}_{mode}"
    fpath = os.path.join(CHECKPOINT_DIR, f"{tag}_final.json")
    sfile = os.path.join(CHECKPOINT_DIR, f"{tag}_per_seed.json")

    if os.path.exists(fpath) and os.path.exists(sfile):
        tqdm.write(f"  [{name}_{mode}] Final results from cache.")
        with open(fpath) as f: res = json.load(f)
        with open(sfile) as f: per_seed = json.load(f)
        return {"metrics":    res["metrics"],
                "preds":      np.array(res["predictions"]),
                "histories":  res["histories"],
                "timing":     res.get("timing",{}),
                "per_seed":   per_seed}

    tqdm.write(f"\n  ══ {tag} ({DEVICE}) — {len(SEEDS)} seeds ══")
    all_p, all_h, all_t = [], [], []
    per_seed = {}

    for si, seed in enumerate(SEEDS):
        try:
            pn, hist, timing = _train_seed(
                cls, kw, name, mode, seed, si,
                tr_ld, te_ld, gd, coords_raw_test, prep,
                model_idx, n_models, dataset_name=dataset_name)
        except Exception as e:
            log_error(name, seed, str(e))
            raise

        pr = prep.inverse_coords(pn)

        if use_tta and name == "TripleStream_3B":
            ckpt = os.path.join(CHECKPOINT_DIR, f"best_{name}_{dataset_name}_{mode}_seed{seed}.pth")
            if os.path.exists(ckpt):
                m2 = cls(**kw).to(DEVICE)
                m2.load_state_dict(torch.load(ckpt, map_location=DEVICE))
                pr_tta, infer_tta = _infer(m2, name, te_ld, gd, DEVICE, tta=True)
                pr = prep.inverse_coords(pr_tta)
                timing["inference_tta_sec"] = infer_tta
                np.save(os.path.join(CHECKPOINT_DIR, f"{tag}_s{seed}_preds_tta.npy"), pr_tta)
            else:
                tqdm.write(f"    [TTA] checkpoint not found for seed {seed} — using standard inference")

        all_p.append(pr); all_h.append(hist); all_t.append(timing)

        # Per-seed metrics
        m_s = compute_metrics(pr, coords_raw_test[:len(pr)], mode=mode)
        per_seed[str(seed)] = {
            "metrics": m_s,
            "total_train_sec": timing.get("total_train_sec", 0),
            "inference_sec":   timing.get("inference_sec", 0),
        }

    # Ensemble
    ensemble = np.mean(all_p, 0)
    metrics  = compute_metrics(ensemble, coords_raw_test[:len(ensemble)], mode=mode)

    # Timing aggregate
    all_ep_t = [t for tm in all_t for t in tm.get("train_sec_per_epoch",[])]
    agg_timing = {
        "mean_sec_per_epoch":     round(float(np.mean(all_ep_t)),2) if all_ep_t else 0,
        "total_train_sec_all":    sum(t.get("total_train_sec",0) for t in all_t),
        "per_seed_train_sec":     {str(s):all_t[i].get("total_train_sec",0)
                                   for i,s in enumerate(SEEDS)},
    }

    # Print summary
    seed_maes = [per_seed[str(s)]["metrics"]["mae_2d"] for s in SEEDS]
    tqdm.write(f"\n  ── {tag} FINAL ──")
    tqdm.write(f"  Per-seed MAE_2D: " +
               "  ".join([f"s{s}={m:.3f}" for s,m in zip(SEEDS,seed_maes)]))
    tqdm.write(f"  Ensemble MAE_2D = {metrics['mae_2d']:.3f}m  "
               f"std={np.std(seed_maes):.3f}m  "
               f"R²={metrics['r2_2d']:.2f}%"
               + (f"  Floor={metrics.get('floor_acc',0):.1f}%"
                  if "floor_acc" in metrics else ""))

    log_model_done(name, mode, metrics["mae_2d"],
                   float(np.std(seed_maes)), len(SEEDS))

    res = {"metrics":    metrics,
           "predictions": ensemble.tolist(),
           "histories":  all_h,
           "timing":     agg_timing}
    with open(fpath,"w") as f: json.dump(res,f,indent=2)
    with open(sfile,"w") as f: json.dump(per_seed,f,indent=2)

    return {"metrics":   metrics,
            "preds":     ensemble,
            "histories": all_h,
            "timing":    agg_timing,
            "per_seed":  per_seed}
