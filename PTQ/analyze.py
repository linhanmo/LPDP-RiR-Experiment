import json, csv, argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

# ---------- 期刊级样式 ----------
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 8,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'figure.facecolor': 'w',
    'savefig.facecolor': 'w',
})
sns.set_style('ticks', {'axes.grid': False})

# ---------- 数据 IO ----------
def load_json(f):
    return json.loads(Path(f).read_text())

def load_jsonl(f):
    return [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]

def extract(arr, key):
    return np.array([np.nan if v is None else v for v in [r.get(key) for r in arr]])

# ---------- 核心绘图 ----------
def plot_dice_hd95(metrics_dict, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
    colors = {'FP32': '#1f77b4', 'INT16': '#ff7f0e', 'INT8': '#2ca02c', 'INT4': '#d62728'}
    labels = [k for k in ['FP32', 'INT16', 'INT8', 'INT4'] if k in metrics_dict]
    dice_vals = []
    hd_vals = []
    for label in labels:
        met = metrics_dict.get(label, [])
        dice = extract(met, 'val_dice')
        hd = extract(met, 'val_hd95')
        dice_vals.append(np.nanmax(dice) if dice.size > 0 else np.nan)
        hd_vals.append(np.nanmin(hd) if hd.size > 0 else np.nan)
    x = np.arange(len(labels))
    bars1 = axes[0].bar(x, dice_vals, color=[colors[l] for l in labels], width=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel('Validation Dice', fontsize=8)
    axes[0].tick_params(axis='y', labelsize=8)
    for xi, rect, val in zip(x, bars1.patches, dice_vals):
        if not np.isnan(val):
            axes[0].text(xi, val, f'{val:.4f}', ha='center', va='bottom', fontsize=7)
    sns.despine(ax=axes[0])
    bars2 = axes[1].bar(x, hd_vals, color=[colors[l] for l in labels], width=0.6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel('HD95 (mm)', fontsize=8)
    axes[1].set_ylim(0, 5)
    axes[1].tick_params(axis='y', labelsize=8)
    for xi, rect, val in zip(x, bars2.patches, hd_vals):
        if not np.isnan(val):
            axes[1].text(xi, val, f'{val:.2f}', ha='center', va='bottom', fontsize=7)
    legend_handles = [Patch(color=colors[l], label=l) for l in labels]
    axes[1].legend(handles=legend_handles, frameon=False, fontsize=7, ncol=2, loc='upper right')
    sns.despine(ax=axes[1])
    fig.savefig(out_dir / 'compare_dice_hd95.pdf', bbox_inches='tight')
    plt.close()

def plot_layer_mse_bar(layer_errors, out_dir):
    """Fig.1c  层 MSE 对比柱状图"""
    df = pd.DataFrame(layer_errors)
    fig, ax = plt.subplots(figsize=(7, 2.2))
    sns.barplot(data=df, x='layer', y='mse', hue='bit', ax=ax, palette='Set2')
    ax.set_xlabel('Layer index', fontsize=8)
    ax.set_ylabel('MSE', fontsize=8)
    ax.tick_params(axis='x', labelsize=6, rotation=45)
    ax.tick_params(axis='y', labelsize=8)
    ax.legend(title='Bit-width', frameon=False, fontsize=7)
    sns.despine(ax=ax)
    fig.savefig(out_dir / 'layer_mse_bar.pdf', bbox_inches='tight')
    plt.close()

def plot_alpha_sweep(alpha_results, out_dir):
    """Fig.1d  α 敏感曲线"""
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for bit, df in alpha_results.items():
        sns.lineplot(data=df, x='alpha', y='dice_drop', ax=ax, label=bit, marker='o', markersize=3)
        best_row = df.loc[df['dice_drop'].idxmin()]
        ax.scatter(best_row['alpha'], best_row['dice_drop'], s=25, marker='*', color='k', zorder=5)
    ax.set_xlabel('SmoothQuant α', fontsize=8)
    ax.set_ylabel('Dice drop', fontsize=8)
    ax.tick_params(axis='both', labelsize=8)
    ax.legend(frameon=False, fontsize=7)
    sns.despine(ax=ax)
    fig.savefig(out_dir / 'alpha_sweep.pdf', bbox_inches='tight')
    plt.close()

def plot_histogram(hist_data, out_dir):
    for bit, dat in hist_data.items():
        fig, ax = plt.subplots(figsize=(3.3, 2.2))
        ax.plot(dat['bins'][:-1], dat['before'], lw=1, label=f'{bit} before')
        ax.plot(dat['bins'][:-1], dat['after'], lw=1, label=f'{bit} after')
        ax.axvline(dat['cutoff'], ls='--', color='k', lw=0.8)
        ax.set_yscale('log')
        ax.set_xlabel('Activation', fontsize=8)
        ax.set_ylabel('Count (log)', fontsize=8)
        ax.tick_params(axis='both', labelsize=8)
        ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc='upper left')
        sns.despine(ax=ax)
        fig.savefig(out_dir / f"histogram_before_after_{bit.lower()}.pdf", bbox_inches='tight')
        plt.close()

# ---------- LaTeX 表格 ----------
def write_latex_summary(df, out_dir):
    tex = out_dir / 'summary.tex'
    lines = []
    lines.append(r'\begin{table}[ht]')
    lines.append(r'\centering')
    lines.append(r'\caption{Quantization Results on LIDC-IDRI Validation Set}')
    lines.append(r'\begin{tabular}{lcccc}')
    lines.append(r'\toprule')
    lines.append(r'Model & Best Dice & Final Dice & Min HD95 (mm) & Final HD95 (mm) \\')
    lines.append(r'\midrule')
    for _, r in df.iterrows():
        lines.append(f"{r['Model']} & {r['Best Dice']:.4f} & {r['Final Dice']:.4f} & {r['Min HD95']:.4f} & {r['Final HD95']:.4f} \\\\")
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\footnotesize{\textbf{Note:} HD95 computed with voxel spacing from paired \texttt{.pkl}.}')
    lines.append(r'\end{table}')
    tex.write_text('\n'.join(lines), encoding='utf-8')
    print(f'[LaTeX] 表格已写入 {tex}')

# ---------- 汇总表 ----------
def write_summary(metrics_dict, out_dir):
    rows = []
    for label, met in metrics_dict.items():
        dice = extract(met, 'val_dice')
        hd = extract(met, 'val_hd95')
        rows.append({
            'Model': label,
            'Best Dice': np.nanmax(dice) if dice.size > 0 else np.nan,
            'Final Dice': dice[-1] if dice.size > 0 else np.nan,
            'Min HD95': np.nanmin(hd) if hd.size > 0 else np.nan,
            'Final HD95': hd[-1] if hd.size > 0 else np.nan,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'summary.csv', index=False, float_format='%.4f')
    write_latex_summary(df, out_dir)
    return df

# ---------- 主入口 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dirs', required=True, help='逗号分隔的4个实验目录，顺序：FP32,INT16,INT8,INT4')
    parser.add_argument('--out_dir', default='figures_ptq', help='输出文件夹')
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = [Path(d.strip()) for d in args.dirs.split(',')]
    labels = ['FP32', 'INT16', 'INT8', 'INT4']
    assert len(dirs) == len(labels), '目录数必须为4'

    # 1. 加载训练曲线
    metrics_dict = {}
    for lab, d in zip(labels, dirs):
        log = d / 'training_log.jsonl'
        if log.exists():
            metrics_dict[lab] = load_jsonl(log)
        else:
            meta = d / 'ptq_meta.json'
            if meta.exists():
                js = load_json(meta)
                m = js.get('metrics', {})
                val_dice = m.get('quant_dice') if lab != 'FP32' else m.get('fp32_dice')
                val_hd95 = m.get('quant_hd95') if lab != 'FP32' else m.get('fp32_hd95')
                metrics_dict[lab] = [{'epoch': 1, 'val_dice': val_dice, 'val_hd95': val_hd95}]
            else:
                metrics_dict[lab] = []

    # 2. 加载层误差 / alpha / 直方图
    layer_errors = []
    alpha_results = {}
    hist_data = {}
    for lab, d in zip(labels[1:], dirs[1:]):  # 跳过FP32
        eval_dir = d if (d / 'layer_errors.csv').exists() or (d / 'alpha_sweep.csv').exists() or (d / 'ptq_stats.json').exists() else (d / 'Evaluation' / lab.lower())
        # layer_errors.csv
        csv_le = eval_dir / 'layer_errors.csv'
        if csv_le.exists():
            df = pd.read_csv(csv_le)
            df['bit'] = lab
            layer_errors.append(df)
        # alpha_sweep.csv
        csv_alpha = eval_dir / 'alpha_sweep.csv'
        if csv_alpha.exists():
            alpha_results[lab] = pd.read_csv(csv_alpha)
        # histogram
        js = eval_dir / 'ptq_stats.json'
        if js.exists():
            dat = load_json(js)
            hist_data[lab] = {
                'bins': np.array(dat['hist_bins']),
                'before': np.array(dat['hist_counts_before']),
                'after': np.array(dat['hist_counts_after']),
                'cutoff': dat['hist_cutoff'],
            }

    # 3. 绘图
    plot_dice_hd95(metrics_dict, out_dir)
    if layer_errors:
        plot_layer_mse_bar(pd.concat(layer_errors), out_dir)
    if alpha_results:
        plot_alpha_sweep(alpha_results, out_dir)
    if hist_data:
        plot_histogram(hist_data, out_dir)

    # 4. 汇总表
    write_summary(metrics_dict, out_dir)
    print(f'[SCI DONE] 图表与表格已保存至 {out_dir.absolute()}')

if __name__ == '__main__':
    main()
#python experiments/PTQ/Script/analyze.py --dirs zig_rir3d/experiments/fp32_baseline,experiments/PTQ/Evaluation/int16,experiments/PTQ/Evaluation/int8,experiments/PTQ/Evaluation/int4 --out_dir experiments/PTQ/Evaluation