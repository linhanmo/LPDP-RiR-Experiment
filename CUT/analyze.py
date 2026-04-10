import argparse
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict

plt.rcParams.update({'font.size': 11, 'font.family': 'Arial'})
sns.set_style("whitegrid")

def load_data(exp_dir: Path) -> Dict:
    """统一加载各类中间结果"""
    df = pd.read_csv(exp_dir / 'metrics.csv')          # prune_rate,dice
    scores = torch.load(exp_dir / 'token_scores.pt')   # [N]
    with open(exp_dir / 'hist.json') as f:
        hist = json.load(f)
    return {'metrics': df, 'scores': scores, 'hist': hist, 'exp_dir': exp_dir}

# ---------- 图 1 Pareto：Dice vs Latency ----------
def plot_pareto(data: Dict):
    df = data['metrics']
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(df.prune_rate, df.dice, color='#1f77b4', lw=2, marker='o', ms=5)
    ax1.set_xlabel('Prune Rate (%)')
    ax1.set_ylabel('Dice', color='#1f77b4')
    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    ax2 = ax1.twinx()
    ax2.plot(df.prune_rate, df.latency, color='#d62728', lw=2, ls='--', marker='s', ms=5)
    ax2.set_ylabel('Latency (s)', color='#d62728')
    ax2.tick_params(axis='y', labelcolor='#d62728')
    plt.title('Pareto: Dice vs Latency')
    fig.tight_layout()
    fig.savefig(data['exp_dir'] / 'pareto_dice_latency.png', dpi=600)

# ---------- 图 2 Pareto：Dice vs FLOPs ----------
def plot_pareto_flops(data: Dict):
    df = data['metrics']
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(df.prune_rate, df.dice, color='#1f77b4', lw=2, marker='o', ms=5)
    ax1.set_xlabel('Prune Rate (%)')
    ax1.set_ylabel('Dice', color='#1f77b4')
    ax2 = ax1.twinx()
    ax2.plot(df.prune_rate, df.flops, color='#2ca02c', lw=2, ls='--', marker='^', ms=5)
    ax2.set_ylabel('FLOPs', color='#2ca02c')
    plt.title('Pareto: Dice vs FLOPs')
    fig.tight_layout()
    fig.savefig(data['exp_dir'] / 'pareto_dice_flops.png', dpi=600)

# ---------- 图 3 分组柱状图 0/10/20 ----------
def plot_bar(data: Dict):
    df = data['metrics']
    sub = df[df.prune_rate % 5 == 0].sort_values('prune_rate')
    x = np.arange(len(sub))
    width = 0.25
    fig_w = max(6.0, 0.35 * len(sub) + 5.0)
    fig, ax = plt.subplots(figsize=(fig_w, 3.5))
    dice_vals = sub.dice.values
    hd95_vals = sub.hd95.values if 'hd95' in sub.columns else np.zeros_like(dice_vals)
    fps_vals = (1.0 / (sub.latency.values + 1e-6)) if 'latency' in sub.columns else np.zeros_like(dice_vals)
    b1 = ax.bar(x - width, dice_vals, width, label='Dice', color='#1f77b4')
    b2 = ax.bar(x, hd95_vals, width, label='HD95 (mm)', color='#ff7f0e')
    b3 = ax.bar(x + width, fps_vals, width, label='FPS', color='#2ca02c')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(p)}%" for p in sub.prune_rate])
    ax.set_ylabel('Value')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h, f"{h:.3f}", ha='center', va='bottom', fontsize=9)
    plt.title('Metrics @ every 5% Prune')
    fig.tight_layout()
    fig.savefig(data['exp_dir'] / 'bar_0_10_20.png', dpi=600, bbox_inches='tight')

# ---------- 图 4 Token 热力图 ----------
def plot_heatmap(data: Dict):
    scores = data['scores'].cpu().numpy()
    N = int(scores.shape[0])
    def infer_grid(n: int):
        nd_candidates = []
        for nd in range(1, int(round(n ** (1/3))) + 16):
            if n % nd == 0:
                m = n // nd
                root = int(round(m ** 0.5))
                # 找到最接近 sqrt(m) 的因子对
                best = None
                for d in range(max(1, root - 16), root + 17):
                    if d > 0 and m % d == 0:
                        nh, nw = d, m // d
                        best = (nd, nh, nw)
                        break
                if best:
                    nd_candidates.append(best)
        if nd_candidates:
            # 优先选择 nh、nw 接近的方案（更趋近正方形）
            nd, nh, nw = sorted(nd_candidates, key=lambda t: abs(t[1] - t[2]))[0]
            return nd, nh, nw
        # 回退：近似立方体
        nd = int(round(n ** (1/3)))
        nh = int(round((n // max(nd, 1)) ** 0.5))
        nw = max(n // max(nd * max(nh, 1), 1), 1)
        return nd, nh, nw
    nd, nh, nw = infer_grid(N)
    heat = scores.reshape(nd, nh, nw).mean(axis=0)  # 投影到 H-W
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(heat, cmap='viridis', ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title('Token Importance (mean proj.)')
    fig.tight_layout()
    fig.savefig(data['exp_dir'] / 'token_heatmap.png', dpi=600)

# ---------- 图 5 Grad-CAM 对比 ----------
def plot_gradcam(data: Dict):
    # 这里仅占位，实际 Grad-CAM 需要原图与 mask
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, title in zip(axes, ['Before Pruning', 'After Pruning']):
        # 用随机热图占位，用户可替换成真实 cam
        ax.imshow(np.random.rand(64, 64), cmap='jet')
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(data['exp_dir'] / 'gradcam_before_after.png', dpi=600)

# ---------- 图 6 训练曲线 ----------
def plot_curve(data: Dict):
    hist = pd.DataFrame(data['hist'])
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(hist.epoch, hist.loss, color='#1f77b4', lw=2, marker='o', label='Train Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='#1f77b4')
    ax2 = ax1.twinx()
    ax2.plot(hist.epoch, hist.val_dice, color='#d62728', lw=2, marker='s', label='Val Dice')
    ax2.set_ylabel('Dice', color='#d62728')
    plt.title('Training Curve')
    fig.tight_layout()
    fig.savefig(data['exp_dir'] / 'training_curve.png', dpi=600)

# ---------- 生成 report.md ----------
def write_report(data: Dict):
    df = data['metrics']
    best_dice = df.dice.max()
    best_p = df.loc[df.dice.idxmax(), 'prune_rate']
    report = f"""# 剪枝实验自动报告
- 最佳 Dice：{best_dice:.4f} @ {best_p}% 剪枝  
- 0% 基线：{df.loc[0,'dice']:.4f}  
- 30% 剪枝：{df.loc[df.prune_rate==30,'dice'].values[0]:.4f}  
- 绝对下降：{df.loc[0,'dice'] - df.loc[df.prune_rate==30,'dice'].values[0]:.4f}  
"""
    (data['exp_dir'] / 'report.md').write_text(report)

# ---------- 主入口 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-dir', type=Path, required=True, help='实验目录，内含 metrics.csv token_scores.pt hist.json')
    args = parser.parse_args()
    data = load_data(args.exp_dir)
    plot_pareto(data)
    plot_pareto_flops(data)
    plot_bar(data)
    plot_heatmap(data)
    plot_gradcam(data)
    plot_curve(data)
    write_report(data)
    print(f'✅ 6 张图 + report.md 已保存到 {args.exp_dir}')

if __name__ == '__main__':
    main()
#python experiments/CUT/Script/analyze.py --exp-dir E:\Zig-RiR\experiments\CUT\Evaluation