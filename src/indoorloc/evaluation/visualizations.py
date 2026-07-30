"""
evaluation/visualizations.py — All figures for thesis.

Main figures:
  3D scatter (RELoc Fig.1 style), TDA samples, TDA mean/floor,
  TDA good vs bad, RFECV analysis, CDF, metric bars, scatter,
  spatial heatmap, boxplot/floor, training curves, radar, summary table

Appendix figures:
  RSSI distribution per floor, AP correlation heatmap,
  Seed variance (robustness), MAE_E vs MAE_N per epoch,
  PINN path-loss exponents n_i per AP
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D  # noqa

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR, MODEL_NAMES, MODEL_COLORS, MODEL_LABELS, LOG_EVERY, TDA_N_CHANNELS

CH = ["H0 Persistence\n(Connectivity)","H1 Persistence\n(Loops)",
      "AP Density","Gradient\n(Walls)","Strong APs\n(>median)","Weak APs\n(≤median)"]

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                     "axes.titlesize":12,"figure.dpi":120,
                     "savefig.dpi":150,"savefig.bbox":"tight"})


def _save(fig, dataset_name, fname):
    p = os.path.join(RESULTS_DIR, dataset_name, fname)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p); plt.close(fig)
    print(f"    Saved: {dataset_name}/{fname}")


# ════════════════════════════════════════════════════════════════════
#  0. 3D Scatter (RELoc Fig.1 style)
# ════════════════════════════════════════════════════════════════════
def plot_3d_scatter(dataset_name, df_train, df_test, coord_cols, ap_cols):
    ec=coord_cols["ecoord"]; nc=coord_cols["ncoord"]; fc=coord_cols["floor"]

    def mean_rssi(df):
        v = df[ap_cols].values.astype(float)
        v = np.where(v>-90, v, np.nan)
        return np.nanmean(v, axis=1)

    mrt = mean_rssi(df_train); mre = mean_rssi(df_test)
    vmin = min(np.nanmin(mrt),np.nanmin(mre)); vmax = max(np.nanmax(mrt),np.nanmax(mre))

    fig = plt.figure(figsize=(12,8))
    ax  = fig.add_subplot(111, projection='3d')
    sc  = ax.scatter(df_train[ec],df_train[nc],df_train[fc] if fc else np.zeros(len(df_train)),
                     c=mrt,cmap="RdYlGn",vmin=vmin,vmax=vmax,s=10,alpha=0.5,marker='o',
                     label=f"Reference Points (n={len(df_train):,})")
    ax.scatter(df_test[ec],df_test[nc],df_test[fc] if fc else np.zeros(len(df_test)),
               c=mre,cmap="RdYlGn",vmin=vmin,vmax=vmax,s=40,alpha=0.9,marker='^',
               edgecolors='black',linewidths=0.3,label=f"Test Points (n={len(df_test):,})")
    plt.colorbar(sc,ax=ax,shrink=0.5,aspect=10,pad=0.1).set_label("Mean RSSI (dBm)")
    ax.set_xlabel("East (m)"); ax.set_ylabel("North (m)"); ax.set_zlabel("Floor")
    ax.set_title(f"{dataset_name} — 3D RSSI Distribution at RPs and TPs\n"
                 "(replicating RELoc paper Figure 1)", fontweight="bold")
    ax.legend(fontsize=9); ax.view_init(elev=25,azim=-60)
    _save(fig, dataset_name, "3d_scatter_rssi.png")


# ════════════════════════════════════════════════════════════════════
#  1. TDA Samples
# ════════════════════════════════════════════════════════════════════
def plot_tda_samples(dataset_name, tda_images, n=3):
    rng = np.random.RandomState(0)
    idx = rng.choice(len(tda_images), min(n,len(tda_images)), replace=False)
    fig,axes = plt.subplots(len(idx),TDA_N_CHANNELS,figsize=(TDA_N_CHANNELS*2.5,len(idx)*2.2))
    if len(idx)==1: axes=axes[np.newaxis,:]
    fig.suptitle(f"{dataset_name} — TDA Images (sample fingerprints)",fontsize=13,fontweight="bold")
    for row,i in enumerate(idx):
        for col in range(TDA_N_CHANNELS):
            ax=axes[row,col]
            ax.imshow(tda_images[i,col],cmap="viridis",aspect="auto",origin="lower",vmin=0,vmax=1)
            if row==0: ax.set_title(CH[col],fontsize=9)
            if col==0: ax.set_ylabel(f"FP #{i}",fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    _save(fig, dataset_name, "tda_sample_images.png")


# ════════════════════════════════════════════════════════════════════
#  2. TDA Mean per Floor
# ════════════════════════════════════════════════════════════════════
def plot_tda_mean_per_floor(dataset_name, tda_images, floor_ids):
    floors = sorted(np.unique(floor_ids))
    fig,axes = plt.subplots(len(floors),TDA_N_CHANNELS,figsize=(TDA_N_CHANNELS*2.5,len(floors)*2.2))
    if len(floors)==1: axes=axes[np.newaxis,:]
    fig.suptitle(f"{dataset_name} — Mean TDA Image per Floor",fontsize=12,fontweight="bold")
    for row,f in enumerate(floors):
        mi = tda_images[floor_ids==f].mean(0)
        for col in range(TDA_N_CHANNELS):
            ax=axes[row,col]
            ax.imshow(mi[col],cmap="plasma",aspect="auto",origin="lower")
            if row==0: ax.set_title(CH[col],fontsize=9)
            if col==0: ax.set_ylabel(f"Floor {f}",fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    _save(fig, dataset_name, "tda_mean_per_floor.png")


# ════════════════════════════════════════════════════════════════════
#  3. TDA Good vs Bad
# ════════════════════════════════════════════════════════════════════
def plot_tda_good_vs_bad(dataset_name, tda_test, errors, thr_g=1.0, thr_b=5.0):
    gm, bm = errors<thr_g, errors>thr_b
    if gm.sum()<5 or bm.sum()<5:
        print(f"    [{dataset_name}] Skipping good/bad TDA (good={gm.sum()}, bad={bm.sum()}).")
        return
    mg, mb = tda_test[gm].mean(0), tda_test[bm].mean(0)
    diff   = mb - mg
    fig,axes = plt.subplots(3,TDA_N_CHANNELS,figsize=(TDA_N_CHANNELS*2.5,7))
    fig.suptitle(f"{dataset_name} — TDA: Good (<{thr_g}m, n={gm.sum()}) "
                 f"vs Bad (>{thr_b}m, n={bm.sum()})",fontsize=11,fontweight="bold")
    for col in range(TDA_N_CHANNELS):
        axes[0,col].imshow(mg[col],cmap="viridis",aspect="auto",origin="lower",vmin=0,vmax=1)
        axes[1,col].imshow(mb[col],cmap="viridis",aspect="auto",origin="lower",vmin=0,vmax=1)
        vv=max(abs(diff[col]).max(),1e-6)
        axes[2,col].imshow(diff[col],cmap="RdBu_r",aspect="auto",origin="lower",vmin=-vv,vmax=vv)
        axes[0,col].set_title(CH[col],fontsize=8)
        if col==0:
            axes[0,col].set_ylabel(f"Good\n(<{thr_g}m)",fontsize=9)
            axes[1,col].set_ylabel(f"Bad\n(>{thr_b}m)",fontsize=9)
            axes[2,col].set_ylabel("Diff\n(Bad−Good)",fontsize=9)
        for r in range(3):
            axes[r,col].set_xticks([])
            axes[r,col].set_yticks([])
    _save(fig, dataset_name, "tda_good_vs_bad.png")


# ════════════════════════════════════════════════════════════════════
#  4&5. RFECV Analysis
# ════════════════════════════════════════════════════════════════════
def plot_rfecv_analysis(dataset_name, rfecv, feature_names, tda_feature_names, model):
    support = rfecv.support_; imp = model.feature_importances_
    n_feat = len(support); n_tda = len(tda_feature_names) if tda_feature_names else 0
    n_rssi = n_feat - n_tda
    colors = ["#1f77b4"]*n_rssi + ["#ff7f0e"]*n_tda

    # Selection bar
    fig,ax = plt.subplots(figsize=(14,3))
    ax.bar(range(n_feat),support.astype(float),
           color=[c if s else "#dddddd" for c,s in zip(colors,support)],width=1.,edgecolor="none")
    ax.axvline(n_rssi-.5,color="black",ls="--",lw=1)
    ax.text(n_rssi/2,1.1,f"RSSI ({support[:n_rssi].sum()}/{n_rssi} kept)",ha="center",fontsize=10)
    if n_tda>0:
        ax.text(n_rssi+n_tda/2,1.1,f"TDA ({support[n_rssi:].sum()}/{n_tda} kept)",
                ha="center",fontsize=10,color="#ff7f0e")
    ax.set_title(f"{dataset_name} — RFECV Selection (RELoc+TDA)",fontweight="bold")
    ax.set_xlabel("Feature index"); ax.set_yticks([0,1]); ax.set_yticklabels(["Rejected","Kept"])
    ax.set_ylim(0,1.3)
    ax.legend(handles=[mpatches.Patch(color="#1f77b4",label="RSSI"),
                        mpatches.Patch(color="#ff7f0e",label="TDA"),
                        mpatches.Patch(color="#dddddd",label="Rejected")],loc="upper right",fontsize=9)
    _save(fig, dataset_name, "rfecv_selection.png")

    # Importance
    sel_idx = np.where(support)[0]; is_tda = sel_idx>=n_rssi
    imp_r = imp[~is_tda].sum(); imp_t = imp[is_tda].sum(); tot = imp_r+imp_t+1e-9
    fig,axes = plt.subplots(1,2,figsize=(12,4))
    axes[0].pie([imp_r/tot,imp_t/tot],labels=["RSSI","TDA"],
                colors=["#1f77b4","#ff7f0e"],autopct="%1.1f%%",startangle=90)
    axes[0].set_title("Total importance: TDA vs RSSI")
    top = np.argsort(imp)[-10:][::-1]; ts = sel_idx[top]
    axes[1].barh(range(len(top)),imp[top],
                 color=["#ff7f0e" if i>=n_rssi else "#1f77b4" for i in ts])
    axes[1].set_yticks(range(len(top)))
    axes[1].set_yticklabels([tda_feature_names[i-n_rssi] if i>=n_rssi else f"AP_{i}" for i in ts],fontsize=9)
    axes[1].invert_yaxis(); axes[1].set_xlabel("Importance"); axes[1].set_title("Top-10 features")
    fig.suptitle(f"{dataset_name} — ERT Feature Importance (RELoc+TDA)",fontweight="bold")
    _save(fig, dataset_name, "feature_importance.png")


# ════════════════════════════════════════════════════════════════════
#  6. CDF — 2D and 3D
# ════════════════════════════════════════════════════════════════════
def plot_cdf(dataset_name, errors_per_model, mode="2D"):
    fig,ax = plt.subplots(figsize=(8,5))
    for name,errors in errors_per_model.items():
        if errors is None or len(errors)==0: continue
        se = np.sort(errors)
        ax.plot(se,np.arange(1,len(se)+1)/len(se),
                color=MODEL_COLORS.get(name,"gray"),label=MODEL_LABELS.get(name,name),lw=2)
    for p in [0.5,0.75,0.9]:
        ax.axhline(p,color="gray",ls=":",lw=0.8,alpha=0.5)
    ax.axvline(3.,color="red",ls="--",lw=0.8,alpha=0.4,label="3m ref.")
    ax.set_xlabel(f"{mode} Error (m)"); ax.set_ylabel("CDF")
    ax.set_title(f"{dataset_name} — CDF of {mode} Error",fontweight="bold")
    ax.legend(fontsize=9,loc="lower right"); ax.set_xlim(left=0); ax.set_ylim(0,1)
    ax.grid(True,alpha=0.3)
    _save(fig, dataset_name, f"cdf_{mode.lower()}_error.png")


# ════════════════════════════════════════════════════════════════════
#  7. Metric bars — 2D and 3D side by side
# ════════════════════════════════════════════════════════════════════
def plot_metric_bars(dataset_name, metrics_2d, metrics_3d):
    names  = [n for n in MODEL_NAMES if n in metrics_2d]
    labels = [MODEL_LABELS.get(n,n) for n in names]
    colors = [MODEL_COLORS.get(n,"gray") for n in names]

    fig,axes = plt.subplots(2,4,figsize=(16,8))
    keys = ["mae_2d","rmse_2d","r2_2d","floor_acc"]
    lbls = ["MAE 2D (m)","RMSE 2D (m)","R² 2D (%)","Floor Acc (%)"]

    for row,(metrics,mode) in enumerate([(metrics_2d,"2D"),(metrics_3d,"3D")]):
        for col,(key,lbl) in enumerate(zip(keys,lbls)):
            ax = axes[row,col]
            vals = [metrics.get(n,{}).get(key,0) for n in names]
            bars = ax.bar(range(len(names)),vals,color=colors,edgecolor="white")
            for bar,v in zip(bars,vals):
                # R2 and floor_acc already in %, show with 2 decimals
                fmt = f"{v:.2f}%" if key in ("r2_2d","floor_acc") else f"{v:.3f}m"
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+max(vals+[1e-6])*0.02,
                        fmt,ha="center",va="bottom",fontsize=7)
            ax.set_xticks(range(len(names))); ax.set_xticklabels(labels,rotation=30,ha="right",fontsize=7)
            ax.set_title(f"{mode} — {lbl}",fontweight="bold",fontsize=9)
            ax.grid(True,axis="y",alpha=0.3)

    fig.suptitle(f"{dataset_name} — 2D vs 3D Metric Comparison",fontsize=13,fontweight="bold")
    plt.tight_layout()
    _save(fig, dataset_name, "metric_bars_2d_3d.png")


# ════════════════════════════════════════════════════════════════════
#  8. Scatter
# ════════════════════════════════════════════════════════════════════
def plot_scatter(dataset_name, preds_per_model, targets):
    names = [n for n in MODEL_NAMES if n in preds_per_model]
    fig,axes = plt.subplots(2,len(names),figsize=(3.5*len(names),7))
    if len(names)==1: axes=axes[:,np.newaxis]
    for col,name in enumerate(names):
        p=preds_per_model[name]
        for row,(lbl,idx) in enumerate([("E",0),("N",1)]):
            ax=axes[row,col]
            ax.scatter(targets[:,idx],p[:,idx],s=4,alpha=0.4,color=MODEL_COLORS.get(name,"gray"))
            lo=min(targets[:,idx].min(),p[:,idx].min()); hi=max(targets[:,idx].max(),p[:,idx].max())
            ax.plot([lo,hi],[lo,hi],"k--",lw=1,alpha=0.5)
            ax.set_title(f"{MODEL_LABELS.get(name,name)}\n{lbl}: MAE={np.mean(np.abs(p[:,idx]-targets[:,idx])):.2f}m",fontsize=8)
            if col==0: ax.set_ylabel(f"Pred {lbl} (m)",fontsize=8)
            ax.set_xlabel(f"True {lbl} (m)",fontsize=8); ax.tick_params(labelsize=7)
    fig.suptitle(f"{dataset_name} — Predicted vs True",fontsize=12,fontweight="bold")
    plt.tight_layout()
    _save(fig, dataset_name, "scatter_coords.png")


# ════════════════════════════════════════════════════════════════════
#  9. Spatial heatmap
# ════════════════════════════════════════════════════════════════════
def plot_spatial_heatmap(dataset_name, preds_per_model, targets):
    names=[n for n in MODEL_NAMES if n in preds_per_model]
    fig,axes=plt.subplots(1,len(names),figsize=(4*len(names),4))
    if len(names)==1: axes=[axes]
    for ax,name in zip(axes,names):
        p=preds_per_model[name]
        e=np.sqrt((p[:,0]-targets[:,0])**2+(p[:,1]-targets[:,1])**2)
        sc=ax.scatter(targets[:,0],targets[:,1],c=e,cmap="RdYlGn_r",s=8,alpha=0.7,
                      vmin=0,vmax=np.percentile(e,95))
        plt.colorbar(sc,ax=ax,label="Error (m)",fraction=0.04)
        ax.set_title(f"{MODEL_LABELS.get(name,name)}\nMean={e.mean():.2f}m",fontsize=9)
        ax.set_xlabel("E (m)"); ax.set_aspect("equal"); ax.grid(True,alpha=0.2)
        if ax==axes[0]: ax.set_ylabel("N (m)")
    fig.suptitle(f"{dataset_name} — Spatial Error Heatmap",fontsize=12,fontweight="bold")
    plt.tight_layout()
    _save(fig, dataset_name, "spatial_heatmap.png")


# ════════════════════════════════════════════════════════════════════
#  10. Boxplot per floor
# ════════════════════════════════════════════════════════════════════
def plot_boxplot_per_floor(dataset_name, preds_per_model, targets, floor_ids):
    if floor_ids is None: return
    names=[n for n in MODEL_NAMES if n in preds_per_model]
    floors=sorted(np.unique(floor_ids))
    fig,ax=plt.subplots(figsize=(max(8,len(floors)*len(names)*.8),5))
    gap=0.15; positions,all_data,all_colors=[],[],[]
    tick_pos,tick_lbl=[],[]
    for fi,f in enumerate(floors):
        mask=(floor_ids==f); grp=fi*(len(names)*gap+0.3)
        tick_pos.append(grp+len(names)*gap/2); tick_lbl.append(f"Floor {f}\n(n={mask.sum()})")
        for ni,name in enumerate(names):
            p=preds_per_model[name]
            e=np.sqrt((p[mask,0]-targets[mask,0])**2+(p[mask,1]-targets[mask,1])**2)
            positions.append(grp+ni*gap); all_data.append(e)
            all_colors.append(MODEL_COLORS.get(name,"gray"))
    bp=ax.boxplot(all_data,positions=positions,widths=gap*.7,patch_artist=True,
                   showfliers=False,medianprops={"color":"black"})
    for patch,c in zip(bp["boxes"],all_colors): patch.set_facecolor(c); patch.set_alpha(.7)
    ax.set_xticks(tick_pos); ax.set_xticklabels(tick_lbl,fontsize=9)
    ax.set_ylabel("2D Error (m)")
    ax.set_title(f"{dataset_name} — 2D Error per Floor",fontweight="bold")
    ax.legend(handles=[mpatches.Patch(color=MODEL_COLORS.get(n,"gray"),label=MODEL_LABELS.get(n,n))
                        for n in names],fontsize=8,loc="upper right")
    ax.grid(True,axis="y",alpha=0.3)
    _save(fig, dataset_name, "boxplot_per_floor.png")


# ════════════════════════════════════════════════════════════════════
#  11. Training curves
# ════════════════════════════════════════════════════════════════════
def plot_training_curves(dataset_name, histories_per_model):
    dl=[n for n in MODEL_NAMES if n in histories_per_model and histories_per_model[n]]
    if not dl: return
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    fig.suptitle(f"{dataset_name} — Training Curves",fontsize=12,fontweight="bold")
    for name in dl:
        hists=histories_per_model[name]; color=MODEL_COLORS.get(name,"gray"); label=MODEL_LABELS.get(name,name)
        loss_m=np.array([h["train_loss"] for h in hists]).mean(0)
        mae_m =np.array([h["val_mae2d"]  for h in hists]).mean(0)
        axes[0].plot(range(1,len(loss_m)+1),loss_m,color=color,label=label,lw=1.5)
        ep_mae=range(LOG_EVERY,len(mae_m)*LOG_EVERY+1,LOG_EVERY)
        axes[1].plot(list(ep_mae)[:len(mae_m)],mae_m,color=color,label=label,lw=1.5,marker="o",ms=3)
    for ax,ttl,yl in zip(axes,["Training Loss","Val MAE 2D (every 5 ep)"],["Loss","MAE 2D (m)"]):
        ax.set_xlabel("Epoch"); ax.set_ylabel(yl); ax.set_title(ttl)
        ax.grid(True,alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    _save(fig, dataset_name, "training_curves.png")


# ════════════════════════════════════════════════════════════════════
#  12. Radar chart
# ════════════════════════════════════════════════════════════════════
def plot_radar(dataset_name, metrics_per_model, mode="3D"):
    cats=["MAE 2D↓","RMSE 2D↓","R² 2D↑","MLE↓","Floor Acc↑"]
    N=len(cats); names=[n for n in MODEL_NAMES if n in metrics_per_model]
    data=np.array([[metrics_per_model[n].get(k,0) for k in
                     ["mae_2d","rmse_2d","r2_2d","mle_2d","floor_acc"]] for n in names])
    norm=np.zeros_like(data)
    for j,cat in enumerate(cats):
        col=data[:,j]; mn,mx=col.min(),col.max()
        norm[:,j]=(1-(col-mn)/(mx-mn+1e-9)) if "↓" in cat else (col-mn)/(mx-mn+1e-9)
    angles=np.linspace(0,2*np.pi,N,endpoint=False).tolist(); angles+=angles[:1]
    fig,ax=plt.subplots(figsize=(6,6),subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    for ni,name in enumerate(names):
        v=norm[ni].tolist()+[norm[ni,0]]
        ax.plot(angles,v,lw=2,color=MODEL_COLORS.get(name,"gray"),label=MODEL_LABELS.get(name,name))
        ax.fill(angles,v,alpha=0.08,color=MODEL_COLORS.get(name,"gray"))
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats,fontsize=9)
    ax.set_ylim(0,1)
    ax.set_title(f"{dataset_name} — Radar ({mode})",fontweight="bold",pad=20)
    ax.legend(loc="upper right",bbox_to_anchor=(1.35,1.1),fontsize=8)
    _save(fig, dataset_name, f"radar_{mode.lower()}.png")


# ════════════════════════════════════════════════════════════════════
#  13. Summary table — 2D AND 3D columns
# ════════════════════════════════════════════════════════════════════
def plot_summary_table(dataset_name, metrics_2d, metrics_3d):
    cols=["Model","MAE_E","MAE_N","MAE_2D","RMSE_2D","R²_2D","MAE_3D","Floor Acc","P90"]
    rows=[]
    for name in MODEL_NAMES:
        if name not in metrics_2d: continue
        m2=metrics_2d[name]; m3=metrics_3d.get(name,{})
        rows.append([MODEL_LABELS.get(name,name),
                     f"{m2.get('mae_e',0):.3f}",f"{m2.get('mae_n',0):.3f}",
                     f"{m2.get('mae_2d',0):.3f}",f"{m2.get('rmse_2d',0):.3f}",
                     f"{m2.get('r2_2d',0):.2f}%",
                     f"{m3.get('mae_3d',float('nan')):.3f}" if 'mae_3d' in m3 else "N/A",
                     f"{m3.get('floor_acc',float('nan')):.1f}%" if 'floor_acc' in m3 else "N/A",
                     f"{m2.get('p90_2d',0):.3f}"])
    fig,ax=plt.subplots(figsize=(18,3.5))
    ax.axis("off")
    tbl=ax.table(cellText=rows,colLabels=cols,loc="center",cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1,1.6)
    for j in range(len(cols)):
        tbl[0,j].set_facecolor("#2c3e50"); tbl[0,j].set_text_props(color="white",fontweight="bold")
    for i,name in enumerate([n for n in MODEL_NAMES if n in metrics_2d]):
        c=MODEL_COLORS.get(name,"#ffffff")+"33"
        for j in range(len(cols)): tbl[i+1,j].set_facecolor(c)
    fig.suptitle(f"{dataset_name} — Full Results (2D & 3D)",fontsize=13,fontweight="bold",y=0.95)
    _save(fig, dataset_name, "summary_table.png")


# ════════════════════════════════════════════════════════════════════
#  APPENDIX — Distribution RSSI per floor
# ════════════════════════════════════════════════════════════════════
def plot_appendix_rssi_distribution(dataset_name, df_train, ap_cols, coord_cols):
    fc=coord_cols["floor"]
    if fc is None: return
    floors=sorted(df_train[fc].unique())
    fig,axes=plt.subplots(1,len(floors),figsize=(5*len(floors),4),sharey=True)
    if len(floors)==1: axes=[axes]
    for ax,f in zip(axes,floors):
        sub=df_train[df_train[fc]==f][ap_cols].values.ravel()
        det=sub[sub>-90]
        # Use modulo to get valid matplotlib color index (C0-C9)
        color_idx = int(f) % 10
        ax.hist(det,bins=40,color=f"C{color_idx}",alpha=0.7,edgecolor="white",linewidth=0.3)
        ax.set_title(f"Floor {f}\n(n={len(det):,} det. APs)",fontsize=10)
        ax.set_xlabel("RSSI (dBm)"); ax.grid(True,alpha=0.3)
    axes[0].set_ylabel("Count")
    fig.suptitle(f"{dataset_name} — RSSI Distribution per Floor",fontsize=12,fontweight="bold")
    plt.tight_layout()
    _save(fig, dataset_name, "appendix_rssi_distribution.png")


# ════════════════════════════════════════════════════════════════════
#  APPENDIX — AP Correlation heatmap
# ════════════════════════════════════════════════════════════════════
def plot_appendix_ap_correlation(dataset_name, ap_corr, n_aps_show=40):
    """Heatmap of inter-AP correlations (subset for readability)."""
    n = min(n_aps_show, ap_corr.shape[0])
    corr_sub = ap_corr[:n,:n]
    fig,ax=plt.subplots(figsize=(8,7))
    im=ax.imshow(corr_sub,cmap="RdBu_r",vmin=-1,vmax=1,aspect="auto")
    plt.colorbar(im,ax=ax,label="Pearson correlation")
    ax.set_title(f"{dataset_name} — AP Correlation Matrix\n(first {n} APs)",fontweight="bold")
    ax.set_xlabel("AP index"); ax.set_ylabel("AP index")
    ax.set_xticks(range(0,n,5)); ax.set_yticks(range(0,n,5))
    _save(fig, dataset_name, "appendix_ap_correlation.png")


# ════════════════════════════════════════════════════════════════════
#  APPENDIX — Seed variance (robustness)
# ════════════════════════════════════════════════════════════════════
def plot_appendix_seed_variance(dataset_name, histories_per_model):
    dl=[n for n in MODEL_NAMES if n in histories_per_model and histories_per_model[n]]
    if not dl: return
    fig,axes=plt.subplots(1,len(dl),figsize=(5*len(dl),4))
    if len(dl)==1: axes=[axes]
    fig.suptitle(f"{dataset_name} — Seed Variance (Robustness: seed 42 vs 59)",
                 fontsize=12,fontweight="bold")
    for ax,name in zip(axes,dl):
        hists=histories_per_model[name]; color=MODEL_COLORS.get(name,"gray")
        for si,(h,label) in enumerate(zip(hists,["seed 42","seed 59"])):
            mae=h["val_mae2d"]
            ep=range(LOG_EVERY,len(mae)*LOG_EVERY+1,LOG_EVERY)
            ax.plot(list(ep)[:len(mae)],mae,label=label,
                    color=color,ls=["-","--"][si],lw=1.5,marker="o",ms=3)
        if len(hists)==2:
            m1=np.array(hists[0]["val_mae2d"]); m2=np.array(hists[1]["val_mae2d"])
            n=min(len(m1),len(m2)); ep2=list(range(LOG_EVERY,(n)*LOG_EVERY+1,LOG_EVERY))
            ax.fill_between(ep2[:n],m1[:n],m2[:n],alpha=0.15,color=color,label="variance")
        ax.set_title(MODEL_LABELS.get(name,name),fontsize=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel("MAE 2D (m)")
        ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
    plt.tight_layout()
    _save(fig, dataset_name, "appendix_seed_variance.png")


# ════════════════════════════════════════════════════════════════════
#  APPENDIX — MAE_E vs MAE_N per epoch
# ════════════════════════════════════════════════════════════════════
def plot_appendix_mae_e_vs_n(dataset_name, histories_per_model):
    dl=[n for n in MODEL_NAMES if n in histories_per_model and histories_per_model[n]]
    if not dl: return
    fig,axes=plt.subplots(1,len(dl),figsize=(5*len(dl),4))
    if len(dl)==1: axes=[axes]
    fig.suptitle(f"{dataset_name} — MAE_E vs MAE_N per Epoch",fontsize=12,fontweight="bold")
    for ax,name in zip(axes,dl):
        hists=histories_per_model[name]; color=MODEL_COLORS.get(name,"gray")
        mae_e=np.array([h["val_mae_e"] for h in hists]).mean(0)
        mae_n=np.array([h["val_mae_n"] for h in hists]).mean(0)
        ep=list(range(LOG_EVERY,len(mae_e)*LOG_EVERY+1,LOG_EVERY))
        ax.plot(ep[:len(mae_e)],mae_e,color="#1f77b4",label="MAE_E",lw=2)
        ax.plot(ep[:len(mae_n)],mae_n,color="#d62728",label="MAE_N",lw=2)
        ax.set_title(MODEL_LABELS.get(name,name),fontsize=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel("MAE (m)")
        ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
    plt.tight_layout()
    _save(fig, dataset_name, "appendix_mae_e_vs_n.png")


# ════════════════════════════════════════════════════════════════════
#  APPENDIX — PINN path-loss exponents n_i per AP
# ════════════════════════════════════════════════════════════════════
def plot_appendix_pinn_exponents(dataset_name, model_3b, n_aps):
    """
    Show learned path-loss exponents n_i ∈ [1.5, 6.0] per AP.
    n_i ≈ 2 → open corridor; n_i ≈ 4-5 → concrete walls.
    """
    try:
        n_i = model_3b.pinn.get_path_loss_exponents()
    except Exception:
        print(f"    [{dataset_name}] Cannot extract PINN exponents.")
        return

    fig,axes=plt.subplots(1,2,figsize=(14,4))
    # Bar chart
    axes[0].bar(range(len(n_i)),n_i,color=plt.cm.RdYlGn_r((n_i-1.5)/4.5),edgecolor="none")
    axes[0].axhline(2.0,color="blue",ls="--",lw=1,label="Free space (n=2)")
    axes[0].axhline(4.0,color="red",ls="--",lw=1,label="Concrete wall (n=4)")
    axes[0].set_xlabel("AP index"); axes[0].set_ylabel("n_i (path-loss exponent)")
    axes[0].set_title("Learned path-loss exponents per AP"); axes[0].legend(fontsize=9)
    axes[0].set_ylim(1.5,6.0); axes[0].grid(True,axis="y",alpha=0.3)
    # Histogram
    axes[1].hist(n_i,bins=20,color="#d62728",alpha=0.7,edgecolor="white")
    axes[1].axvline(n_i.mean(),color="black",ls="--",lw=1.5,label=f"Mean={n_i.mean():.2f}")
    axes[1].set_xlabel("n_i value"); axes[1].set_ylabel("Count")
    axes[1].set_title("Distribution of n_i"); axes[1].legend(fontsize=9)
    axes[1].grid(True,alpha=0.3)
    fig.suptitle(f"{dataset_name} — PINN Learned Path-Loss Exponents (TripleStream-3B)\n"
                 "n_i ≈ 2: open corridor | n_i ≈ 4-5: concrete walls",
                 fontsize=11,fontweight="bold")
    plt.tight_layout()
    _save(fig, dataset_name, "appendix_pinn_exponents.png")


# ════════════════════════════════════════════════════════════════════
#  Global cross-dataset comparison
# ════════════════════════════════════════════════════════════════════
def plot_cross_dataset_comparison(all_metrics_2d, all_metrics_3d, datasets):
    """Bar chart comparing MAE_2D across datasets for each model."""
    names=[n for n in MODEL_NAMES if any(n in all_metrics_2d.get(d,{}) for d in datasets)]
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    x=np.arange(len(names)); w=0.35/len(datasets)
    for mode,ax,metrics_all in [("2D",axes[0],all_metrics_2d),("3D",axes[1],all_metrics_3d)]:
        key="mae_2d" if mode=="2D" else "mae_3d"
        for di,ds in enumerate(datasets):
            vals=[metrics_all.get(ds,{}).get(n,{}).get(key,0) for n in names]
            bars=ax.bar(x+di*w,vals,w,label=ds,alpha=0.8)
        ax.set_xticks(x+w*(len(datasets)-1)/2)
        ax.set_xticklabels([MODEL_LABELS.get(n,n) for n in names],rotation=30,ha="right",fontsize=8)
        ax.set_ylabel(f"MAE {mode} (m)"); ax.set_title(f"{mode} MAE by Dataset",fontweight="bold")
        ax.legend(fontsize=9); ax.grid(True,axis="y",alpha=0.3)
    fig.suptitle("Cross-Dataset Comparison",fontsize=13,fontweight="bold")
    plt.tight_layout()
    p=os.path.join(RESULTS_DIR,"cross_dataset_comparison.png")
    os.makedirs(RESULTS_DIR,exist_ok=True)
    fig.savefig(p); plt.close(fig)
    print(f"    Saved: cross_dataset_comparison.png")


# ════════════════════════════════════════════════════════════════════
#  Timing comparison bar chart
# ════════════════════════════════════════════════════════════════════
def plot_timing_comparison(dataset_name, timing_per_model):
    """Bar chart: total training time and inference time per model."""
    names  = [n for n in MODEL_NAMES if n in timing_per_model and timing_per_model[n]]
    labels = [MODEL_LABELS.get(n,n) for n in names]
    colors = [MODEL_COLORS.get(n,"gray") for n in names]

    def _train(t):
        if "total_train_sec_seed42" in t:
            return t["total_train_sec_seed42"] + t.get("total_train_sec_seed59",0)
        return t.get("total_sec", 0)

    def _infer(t):
        if "inference_sec_seed42" in t:
            return (t["inference_sec_seed42"]+t.get("inference_sec_seed59",0))/2*1000
        return t.get("inference_sec", t.get("reloc_inference_sec", 0))*1000

    tr = [_train(timing_per_model[n]) for n in names]
    inf= [_infer(timing_per_model[n]) for n in names]

    fig,axes = plt.subplots(1,2,figsize=(13,5))
    fig.suptitle(f"{dataset_name} — Training & Inference Time",fontsize=12,fontweight="bold")

    for ax,vals,yl,ttl in [(axes[0],tr,"Total Time (s)","Training Time (both seeds)"),
                             (axes[1],inf,"Inference (ms)","Inference Time on Test Set")]:
        bars=ax.bar(range(len(names)),vals,color=colors,edgecolor="white")
        for bar,v in zip(bars,vals):
            if v>0:
                ax.text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+max(vals+[1e-6])*0.02,
                        f"{v:.0f}",ha="center",va="bottom",fontsize=8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(labels,rotation=30,ha="right",fontsize=8)
        ax.set_ylabel(yl); ax.set_title(ttl)
        ax.grid(True,axis="y",alpha=0.3)

    plt.tight_layout()
    _save(fig, dataset_name, "timing_comparison.png")
