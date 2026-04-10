#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SCI-ZONE-1 level plotting script for
"FP32 vs PTQ-INT16/8/4 under 0-30 % token pruning"
"""
import argparse, json, itertools, os, re, glob
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy import stats
from tqdm import tqdm

sns.set_theme(style="whitegrid", font_scale=1.2)
rcParams["font.family"] = "Arial"
rcParams["figure.dpi"] = 600
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]  # Nature palette
MARKERS = ["o", "s", "^", "P"]

# ---------- 1. 读入所有 metrics.csv ----------
def load_all_metrics(root, glob_pat):
    csvs = glob.glob(os.path.join(root, glob_pat), recursive=True)
    assert csvs, f"No csv found under {root} with {glob_pat}"
    dfs = []
    for c in csvs:
        df = pd.read_csv(c)
        # 用父目录名自动解析精度
        parts = Path(c).parts
        tag = [p for p in parts if p.startswith(("FP32", "INT"))][0]
        df["precision"] = tag
        dfs.append(df)
    df_all = pd.concat(dfs, ignore_index=True)
    # 统一列名
    rename = {"prune_rate": "prune", "dice": "Dice", "hd95": "HD95",
              "latency": "Latency", "vram_gb": "VRAM"}
    df_all = df_all.rename(columns={k: v for k, v in rename.items() if k in df_all.columns})
    # 只保留 0-30 %
    df_all = df_all[df_all["prune"] <= 30]
    return df_all

# ---------- 2. 折线大图 ----------
def plot_main_curves(df, save_dir, fmt):
    metrics = ["Dice", "HD95", "Latency", "VRAM"]
    for met in metrics:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        sns.lineplot(data=df, x="prune", y=met, hue="precision",
                     palette=COLORS, markers=True, dashes=False,
                     errorbar=("se", 1.96), linewidth=1.5, ax=ax)
        ax.set_xlabel("Pruning ratio (%)", fontsize=9)
        ax.set_ylabel(met, fontsize=9)
        ax.tick_params(labelsize=8)
        if met == "HD95":
            ax.invert_yaxis()
        if met == "Dice":
            df_zoom = df[df["prune"] <= 10]
            axins = inset_axes(ax, width="40%", height="40%", loc="lower left", borderpad=0.8)
            sns.lineplot(data=df_zoom, x="prune", y=met, hue="precision",
                         palette=COLORS, markers=True, dashes=False,
                         errorbar=("se", 1.96), linewidth=1.2, ax=axins, legend=False)
            axins.set_ylim(0.977, 0.987)
            axins.set_xlim(0, 10)
            axins.tick_params(labelsize=7)
            axins.set_xlabel("")
            axins.set_ylabel("")
        if met == "HD95":
            df_zoom = df[df["prune"] <= 10]
            axins = inset_axes(ax, width="40%", height="40%", loc="lower left", borderpad=0.8)
            sns.lineplot(data=df_zoom, x="prune", y=met, hue="precision",
                         palette=COLORS, markers=True, dashes=False,
                         errorbar=("se", 1.96), linewidth=1.2, ax=axins, legend=False)
            axins.set_xlim(0, 10)
            axins.tick_params(labelsize=7)
            axins.set_xlabel("")
            axins.set_ylabel("")
            axins.invert_yaxis()
        leg = ax.legend(title="Precision", frameon=False)
        if leg:
            leg.set_title("Precision")
            for text in leg.get_texts():
                text.set_fontsize(8)
            leg.get_title().set_fontsize(8)
        plt.tight_layout()
        out = Path(save_dir)/f"curve_{met.lower()}.{fmt}"
        fig.savefig(out, bbox_inches="tight")
        print(f"[I] saved {out}")

# ---------- 3. 30 % 点柱状图 ----------
def bar_at_20(df, save_dir, fmt):
    df20 = df[df["prune"] == 20]
    metrics = ["Dice", "HD95", "Latency", "VRAM"]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    axes = axes.ravel()
    for ax, met in zip(axes, metrics):
        sns.barplot(data=df20, x="precision", y=met, hue="precision", palette=COLORS, ax=ax, errorbar=("ci", 95), legend=False)
        ax.set_title(f"{met} @20 % prune", fontsize=10)
        ax.set_xlabel("precision", fontsize=9)
        ax.set_ylabel(met, fontsize=9)
        ax.tick_params(labelsize=8)
        if met in ["HD95", "Latency", "VRAM"]:
            ax.invert_yaxis()
        sns.despine(ax=ax)
    plt.tight_layout()
    out = Path(save_dir)/f"bar_20.{fmt}"
    fig.savefig(out, bbox_inches="tight")
    print(f"[I] saved {out}")

# ---------- 4. Pareto 散点 ----------
def pareto_scatter(df, save_dir, fmt):
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.scatterplot(data=df, x="Latency", y="Dice", hue="precision",
                    palette=COLORS, style="precision", markers=MARKERS,
                    s=80, edgecolor="k", linewidth=1, ax=ax)
    # 标出 FP32 基线
    fp32 = df[df["precision"] == "FP32"]
    ax.scatter(fp32["Latency"], fp32["Dice"], s=120,
               facecolors="none", edgecolors="k", linewidths=2,
               label="FP32 baseline")
    ax.set_xlabel("Latency (s)", fontsize=9)
    ax.set_ylabel("Dice", fontsize=9)
    ax.tick_params(labelsize=8)
    sns.despine()
    leg = plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
    plt.tight_layout()
    out = Path(save_dir)/f"pareto.{fmt}"
    fig.savefig(out, bbox_inches="tight")
    print(f"[I] saved {out}")

# ---------- 5. 显著性 ----------
def bootstrap_p(df, met="Dice", prune=20, n_boot=5000):
    ref = df[(df["precision"] == "FP32") & (df["prune"] == prune)][met].values
    int8 = df[(df["precision"] == "INT8") & (df["prune"] == prune)][met].values
    if len(ref) < 3 or len(int8) < 3:
        return np.nan
    diffs = []
    for _ in tqdm(range(n_boot), desc="bootstrap"):
        r = np.random.choice(ref, size=len(ref), replace=True)
        i = np.random.choice(int8, size=len(int8), replace=True)
        diffs.append(np.mean(i) - np.mean(r))
    p = (np.array(diffs) > 0).mean() if met == "Dice" else (np.array(diffs) < 0).mean()
    return 2 * min(p, 1 - p)  # two-tailed

# ---------- 6. LaTeX 三线表 ----------
def to_latex(df, save_dir):
    tab = df.groupby(["precision", "prune"]).agg({"Dice": "mean", "HD95": "mean",
                                                  "Latency": "mean", "VRAM": "mean"})
    tab = tab.round(3)
    out = Path(save_dir)/"table.tex"
    with open(out, "w") as f:
        f.write(tab.to_latex(bold_rows=True, escape=False))
    print(f"[I] saved {out}")

# ---------- 7. main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=False, default=str(Path("experiments")/"CUT"/"Evaluation"), help="root containing */metrics.csv")
    parser.add_argument("--csv-glob", default="*/metrics.csv")
    parser.add_argument("--save-dir", default=str(Path("experiments")/"CUT"/"Evaluation"/"Ablation"))
    parser.add_argument("--format", choices=["pdf", "png", "eps"], default="pdf")
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    df = load_all_metrics(args.root, args.csv_glob)
    plot_main_curves(df, args.save_dir, args.format)
    bar_at_20(df, args.save_dir, args.format)
    pareto_scatter(df, args.save_dir, args.format)
    to_latex(df, args.save_dir)
    p = bootstrap_p(df)
    print(f"[I] bootstrap FP32 vs INT8 @20 % Dice: p={p:.3f} {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns'}")

if __name__ == "__main__":
    main()
