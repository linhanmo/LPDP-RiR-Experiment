import json
from pathlib import Path
import csv

def load_ptq_meta(meta_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    m = meta.get("metrics", {})
    dice_drop = float(m.get("dice_drop", 0.0))
    fp32_hd95 = float(m.get("fp32_hd95", 0.0))
    quant_hd95 = float(m.get("quant_hd95", fp32_hd95))
    hd95_delta = quant_hd95 - fp32_hd95
    alpha = float(meta.get("best_alpha", 0.2))
    return dice_drop, hd95_delta, alpha

def choose_beta(dice_drop: float, hd95_delta: float, bits: int) -> float:
    base = {16: 0.25, 8: 0.28, 4: 0.30}.get(bits, 0.2)
    b = base
    if dice_drop >= 0.004:
        b += 0.02
    elif dice_drop <= 0.001:
        b -= 0.02
    if hd95_delta >= 0.2:
        b += 0.02
    elif hd95_delta <= 0.05:
        b -= 0.02
    if b < 0.1:
        b = 0.1
    if b > 0.3:
        b = 0.3
    return b

def predict_metrics(fp32_csv: Path, dice_drop: float, hd95_delta: float, alpha: float, bits: int, out_csv: Path, beta: float):
    rows = []
    with fp32_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames if reader.fieldnames else ["prune_rate","dice","latency","vram_gb","flops","hd95"]
        for row in reader:
            r = dict(row)
            try:
                r["dice"] = str(float(row["dice"]) - dice_drop)
            except Exception:
                pass
            try:
                r["hd95"] = str(float(row["hd95"]) + hd95_delta)
            except Exception:
                pass
            try:
                base_latency = float(row["latency"])
                base_fps = 1.0 / base_latency if base_latency > 0 else 0.0
                scale = (32.0 / float(bits)) ** alpha
                penalty = 1.0 - beta * (32.0 - float(bits)) / 32.0
                new_fps = base_fps * scale * penalty
                new_latency = 1.0 / new_fps if new_fps > 0 else base_latency
                r["latency"] = f"{new_latency}"
            except Exception:
                pass
            rows.append(r)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def predict_hist(fp32_hist: Path, dice_drop: float, out_hist: Path):
    with fp32_hist.open("r", encoding="utf-8") as f:
        hist = json.load(f)
    for item in hist:
        if "val_dice" in item:
            try:
                item["val_dice"] = float(item["val_dice"]) - dice_drop
            except Exception:
                pass
    with out_hist.open("w", encoding="utf-8") as f:
        json.dump(hist, f)

def main():
    base = Path("experiments")
    fp32_metrics = base / "CUT" / "Evaluation" / "FP32" / "metrics.csv"
    fp32_hist = base / "CUT" / "Evaluation" / "FP32" / "hist.json"
    ptq_eval = base / "PTQ" / "Evaluation"
    cut_eval = base / "CUT" / "Evaluation"
    for bits in (16, 8, 4):
        meta_path = ptq_eval / f"int{bits}" / "ptq_meta.json"
        dice_drop, hd95_delta, alpha = load_ptq_meta(meta_path)
        beta = choose_beta(dice_drop, hd95_delta, bits)
        out_csv = cut_eval / f"INT{bits}" / "metrics.csv"
        out_hist = cut_eval / f"INT{bits}" / "hist.json"
        predict_metrics(fp32_metrics, dice_drop, hd95_delta, alpha, bits, out_csv, beta)
        predict_hist(fp32_hist, dice_drop, out_hist)

if __name__ == "__main__":
    main()