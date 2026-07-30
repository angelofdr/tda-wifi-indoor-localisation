"""
evaluation/wilcoxon.py — Wilcoxon signed-rank test (Option B).

Compares pairs of models using their per-seed MAE_2D distributions.
10 seeds → 10 paired observations per comparison.
Tests whether one model is SYSTEMATICALLY better across all initialisations.

Reference: Demšar (2006) "Statistical Comparisons of Classifiers over
Multiple Data Sets", JMLR 7:1-30.
"""

import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR, MODEL_NAMES, MODEL_LABELS, MODEL_COLORS, SEEDS


# Pairs to compare — (model_a, model_b, research_question)
PAIRS = [
    ("TripleStream_2B", "TripleStream_3B",
     "Does TDA improve deep learning?"),
    ("RELoc",           "RELoc_TDA",
     "Does TDA improve classical ML?"),
    ("RELoc_TDA",       "HybridLoc",
     "Is HybridLoc better than RELoc+TDA?"),
    ("TripleStream_3B", "RELoc_TDA",
     "Best DL vs Best ML"),
    ("RELoc",           "TripleStream_3B",
     "Classical ML vs Deep Learning"),
]


def _effect_size(maes_a, maes_b):
    """Rank-biserial correlation ∈ [-1,1]. |r|<0.1=negligible, <0.3=small, <0.5=medium, ≥0.5=large."""
    diff = np.array(maes_b) - np.array(maes_a)
    nnz  = diff[diff != 0]
    if len(nnz) == 0: return 0.0
    ranks   = stats.rankdata(np.abs(nnz))
    pos_sum = ranks[nnz > 0].sum()
    neg_sum = ranks[nnz < 0].sum()
    return float((pos_sum-neg_sum)/(pos_sum+neg_sum+1e-9))


def _interp(r):
    if abs(r) < 0.1:  return "negligible"
    if abs(r) < 0.3:  return "small"
    if abs(r) < 0.5:  return "medium"
    return "large"


def run_wilcoxon(per_seed_all: dict, mode: str) -> pd.DataFrame:
    """
    per_seed_all: {model_name: {seed_str: {"metrics":{...}, ...}}}
    Returns DataFrame with one row per pair.
    """
    rows = []
    for (a, b, question) in PAIRS:
        if a not in per_seed_all or b not in per_seed_all:
            continue
        ps_a = per_seed_all[a]
        ps_b = per_seed_all[b]

        # Get matching seeds
        seeds = sorted(set(ps_a.keys()) & set(ps_b.keys()), key=int)
        if len(seeds) < 4:
            continue

        maes_a = [ps_a[s]["metrics"]["mae_2d"] for s in seeds]
        maes_b = [ps_b[s]["metrics"]["mae_2d"] for s in seeds]

        try:
            stat, p_val = stats.wilcoxon(maes_a, maes_b, alternative="two-sided")
        except ValueError:
            stat, p_val = 0.0, 1.0

        effect = _effect_size(maes_a, maes_b)
        winner = MODEL_LABELS.get(a,a) if np.mean(maes_a)<np.mean(maes_b) \
                 else MODEL_LABELS.get(b,b)

        rows.append({
            "mode":        mode,
            "model_a":     MODEL_LABELS.get(a,a),
            "model_b":     MODEL_LABELS.get(b,b),
            "question":    question,
            "n_seeds":     len(seeds),
            "mean_mae_a":  round(float(np.mean(maes_a)),4),
            "std_mae_a":   round(float(np.std(maes_a)),4),
            "mean_mae_b":  round(float(np.mean(maes_b)),4),
            "std_mae_b":   round(float(np.std(maes_b)),4),
            "delta_m":     round(abs(float(np.mean(maes_a))-float(np.mean(maes_b))),4),
            "winner":      winner,
            "statistic":   round(float(stat),3),
            "p_value":     round(p_val,6),
            "significant": "YES" if p_val < 0.05 else "NO",
            "effect_size": round(effect,4),
            "effect_str":  _interp(effect),
            "seed_maes_a": maes_a,
            "seed_maes_b": maes_b,
        })

    return pd.DataFrame(rows)


def plot_wilcoxon_table(df: pd.DataFrame, dataset_name: str, mode: str):
    """Clean PNG table of Wilcoxon results."""
    if df.empty: return

    cols = ["model_a","model_b","n_seeds","mean_mae_a","std_mae_a",
            "mean_mae_b","std_mae_b","delta_m","winner","p_value",
            "significant","effect_str"]
    hdrs = ["Model A","Model B","Seeds",
            "μ MAE A (m)","σ A","μ MAE B (m)","σ B",
            "Δ (m)","Better","p-value","Sig?","Effect"]

    fig,ax = plt.subplots(figsize=(22, 1.5*(len(df)+1.5)))
    ax.axis("off")
    tbl = ax.table(
        cellText=[[str(row[c]) for c in cols] for _,row in df.iterrows()],
        colLabels=hdrs, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1,1.8)
    for j in range(len(hdrs)):
        tbl[0,j].set_facecolor("#2c3e50")
        tbl[0,j].set_text_props(color="white",fontweight="bold")
    for i,(_,row) in enumerate(df.iterrows()):
        c = "#d5f5e3" if row["significant"]=="YES" else "#fadbd8"
        for j in range(len(hdrs)): tbl[i+1,j].set_facecolor(c)
    fig.suptitle(
        f"Wilcoxon Signed-Rank Test ({mode}) — Per-Seed MAE Comparison\n"
        f"n={df['n_seeds'].iloc[0]} seeds | "
        "Green=significant (p<0.05) | "
        "Effect: negligible<0.1 · small<0.3 · medium<0.5 · large≥0.5",
        fontsize=10, fontweight="bold")
    plt.tight_layout()
    _save(fig, dataset_name, f"wilcoxon_table_{mode.lower()}.png")


def plot_pvalue_bars(df: pd.DataFrame, dataset_name: str, mode: str):
    """Bar chart of p-values."""
    if df.empty: return
    lbls  = [f"{r['model_a']}\nvs\n{r['model_b']}" for _,r in df.iterrows()]
    pvals = [r["p_value"] for _,r in df.iterrows()]
    colors= ["#2ecc71" if p<0.05 else "#e74c3c" for p in pvals]

    fig,ax = plt.subplots(figsize=(max(8,len(df)*2.5),5))
    bars = ax.bar(range(len(lbls)), pvals, color=colors, edgecolor="white", width=0.6)
    ax.axhline(0.05, color="black", ls="--", lw=1.5, label="p=0.05")
    for bar,p in zip(bars,pvals):
        ax.text(bar.get_x()+bar.get_width()/2,
                min(p+0.01, 0.95*ax.get_ylim()[1]),
                f"p={p:.4f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(lbls))); ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylabel("p-value"); ax.set_ylim(0, max(max(pvals)*1.3, 0.15))
    ax.set_title(f"Wilcoxon p-values ({mode}) — green=significant (p<0.05)",
                 fontweight="bold")
    ax.legend(handles=[Patch(color="#2ecc71",label="Significant (p<0.05)"),
                        Patch(color="#e74c3c",label="Not significant"),
                        plt.Line2D([0],[0],color="black",ls="--",label="p=0.05")],
              fontsize=9)
    ax.grid(True,axis="y",alpha=0.3); plt.tight_layout()
    _save(fig, dataset_name, f"wilcoxon_pvalues_{mode.lower()}.png")


def plot_seed_distributions(per_seed_all: dict, dataset_name: str, mode: str):
    """Boxplot of per-seed MAE distributions — shows model robustness."""
    data,labels,colors_list = [],[],[]
    for name in MODEL_NAMES:
        ps = per_seed_all.get(name,{})
        if not ps: continue
        maes = [ps[str(s)]["metrics"]["mae_2d"] for s in SEEDS if str(s) in ps]
        if not maes: continue
        data.append(maes); labels.append(MODEL_LABELS.get(name,name))
        colors_list.append(MODEL_COLORS.get(name,"gray"))
    if not data: return

    fig,ax = plt.subplots(figsize=(max(8,len(data)*1.8),5))
    bp = ax.boxplot(data, patch_artist=True, showfliers=True,
                    medianprops={"color":"black","linewidth":2})
    for patch,color in zip(bp["boxes"],colors_list):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    for i,(maes,color) in enumerate(zip(data,colors_list)):
        x = np.random.normal(i+1, 0.06, len(maes))
        ax.scatter(x, maes, color=color, s=25, alpha=0.9, zorder=5, edgecolors="white", lw=0.5)
    ax.set_xticks(range(1,len(labels)+1))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("MAE 2D (m)")
    ax.set_title(f"Per-Seed MAE Distribution ({mode}) — {len(SEEDS)} seeds\n"
                 "Box=IQR · line=median · dots=individual seeds",
                 fontweight="bold")
    ax.grid(True,axis="y",alpha=0.3); plt.tight_layout()
    _save(fig, dataset_name, f"seed_distributions_{mode.lower()}.png")


def run_and_save(per_seed_all: dict, dataset_name: str):
    """Master function — run both modes, save all figures and CSVs."""
    os.makedirs(os.path.join(RESULTS_DIR, dataset_name), exist_ok=True)
    all_dfs = []

    for mode in ["2D","3D"]:
        df = run_wilcoxon(per_seed_all, mode)
        if df.empty: continue
        all_dfs.append(df)
        plot_wilcoxon_table(df, dataset_name, mode)
        plot_pvalue_bars(df, dataset_name, mode)
        plot_seed_distributions(per_seed_all, dataset_name, mode)

        print(f"\n  Wilcoxon B [{mode}] — {len(df)} comparisons:")
        for _,r in df.iterrows():
            sig = "✓ SIGNIFICANT" if r["significant"]=="YES" else "✗ not sig."
            print(f"    {r['model_a']:18s} vs {r['model_b']:18s} "
                  f"p={r['p_value']:.4f}  {sig}  "
                  f"μA={r['mean_mae_a']:.3f}±{r['std_mae_a']:.3f}m  "
                  f"μB={r['mean_mae_b']:.3f}±{r['std_mae_b']:.3f}m  "
                  f"effect={r['effect_str']}")

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        # Drop list columns for CSV
        csv_df = df_all.drop(columns=["seed_maes_a","seed_maes_b"], errors="ignore")
        path = os.path.join(RESULTS_DIR, dataset_name, "wilcoxon_results.csv")
        csv_df.to_csv(path, index=False)
        print(f"  Saved: wilcoxon_results.csv")

        # Also save full JSON with seed values
        json_path = os.path.join(RESULTS_DIR, dataset_name, "wilcoxon_results.json")
        with open(json_path,"w") as f:
            json.dump(df_all.to_dict(orient="records"), f, indent=2)


def _save(fig, dataset_name, fname):
    path = os.path.join(RESULTS_DIR, dataset_name, fname)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"    Saved: {dataset_name}/{fname}")
