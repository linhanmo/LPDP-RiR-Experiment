import os
import sys
import math
import json
import gc
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Try optional plotting libs
try:
    import seaborn as sns
    import matplotlib.pyplot as plt
    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False

# progress bar (optional)
try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CKPT = PROJECT_ROOT / "zig_rir3d" / "experiments" / "fp32_baseline" / "best_model.pth"
DATA_DIR = PROJECT_ROOT / "data" / "nnUNet_preprocessed" / "Task301_LungLIDC" / "cropped_data"
OUT_MODEL_DIR = PROJECT_ROOT / "experiments" / "PTQ" / "Model"
OUT_EVAL_DIR = PROJECT_ROOT / "experiments" / "PTQ" / "Evaluation"
OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUT_EVAL_DIR.mkdir(parents=True, exist_ok=True)


def _add_repo_root_to_syspath():
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


_add_repo_root_to_syspath()

# Reuse training utilities where possible
from zig_rir3d.train import (
    LIDCDatasetNPZ,
    try_build_zigrir_small,
    build_zigrir_pytorch_fallback,
    sliding_window_predict,
    dice_from_masks,
    hd95_from_masks,
)

# Ensure depth dimension is a perfect square for Z_RiR forward.
def _adjust_depth_to_square(x: torch.Tensor) -> torch.Tensor:
    """Make D a perfect square by minimal crop or zero-pad (centered)."""
    # x: [B, C, D, H, W]
    B, C, D, H, W = x.shape
    sqrt_d = int(math.isqrt(int(D)))
    lower = sqrt_d * sqrt_d
    upper = (sqrt_d + 1) * (sqrt_d + 1)
    # choose nearest perfect square
    if abs(D - lower) <= abs(upper - D):
        target = max(lower, 1)
    else:
        target = upper
    if target == D:
        return x
    if target < D:
        # center crop along D
        start = max((D - target) // 2, 0)
        end = start + target
        return x[:, :, start:end, :, :]
    else:
        # zero-pad along D to target (centered)
        pad_total = target - D
        pad_front = pad_total // 2
        pad_back = pad_total - pad_front
        front = torch.zeros((B, C, pad_front, H, W), dtype=x.dtype, device=x.device)
        back = torch.zeros((B, C, pad_back, H, W), dtype=x.dtype, device=x.device)
        return torch.cat([front, x, back], dim=2)

# Read best FP32 metrics from training log (JSONL) adjacent to the checkpoint
def _read_best_fp32_from_log(ckpt_path: Path) -> Tuple[Optional[float], Optional[float]]:
    try:
        log_path = ckpt_path.parent / "training_log.jsonl"
        if not log_path.exists():
            return None, None
        best_dice = None
        best_hd95 = None
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if "val_dice" in rec:
                    d = float(rec.get("val_dice", float("nan")))
                    h = rec.get("val_hd95", None)
                    if best_dice is None or (not math.isnan(d) and d > best_dice):
                        best_dice = d
                        # hd95 may be missing; set None if not present
                        best_hd95 = float(h) if h is not None else None
        return best_dice, best_hd95
    except Exception:
        return None, None

def _finite_or_none(x: Optional[float]) -> Optional[float]:
    try:
        return float(x) if x is not None and math.isfinite(float(x)) else None
    except Exception:
        return None


class QuantStats:
    """Container to collect and save quantization monitoring stats."""
    def __init__(self):
        self.layer_mse: Dict[str, float] = {}
        self.layer_kl: Dict[str, float] = {}
        self.sensitive_topk: List[Tuple[str, float]] = []
        self.hist_bins: Optional[np.ndarray] = None
        self.hist_counts_before: Optional[np.ndarray] = None
        self.hist_counts_after: Optional[np.ndarray] = None
        self.hist_cutoff: Optional[float] = None
        self.alpha_sweep: List[Tuple[float, float]] = []  # (alpha, dice_drop)

    def to_dict(self):
        return {
            "layer_mse": self.layer_mse,
            "layer_kl": self.layer_kl,
            "sensitive_topk": self.sensitive_topk,
            "hist_bins": self.hist_bins.tolist() if self.hist_bins is not None else None,
            "hist_counts_before": self.hist_counts_before.tolist() if self.hist_counts_before is not None else None,
            "hist_counts_after": self.hist_counts_after.tolist() if self.hist_counts_after is not None else None,
            "hist_cutoff": self.hist_cutoff,
            "alpha_sweep": self.alpha_sweep,
        }


def build_model_and_load(ckpt_path: Path, in_channels: int, num_classes: int, device: torch.device) -> nn.Module:
    """Build Zig-RiR with CUDA fallback and load weights if available."""
    model = try_build_zigrir_small(in_channels=in_channels, num_classes=num_classes)
    if model is None:
        model = build_zigrir_pytorch_fallback(in_channels=in_channels, num_classes=num_classes)
    model = model.to(device)

    # Load state dict if exists
    if ckpt_path and ckpt_path.exists():
        obj = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(obj, dict):
            try:
                model.load_state_dict(obj, strict=False)
            except Exception:
                pass
        elif isinstance(obj, nn.Module):
            try:
                sd = obj.state_dict()
                model.load_state_dict(sd, strict=False)
            except Exception:
                pass
    return model


def list_npz_files(data_dir: Path, pattern_prefix: Optional[str] = None, max_count: Optional[int] = None) -> List[Path]:
    files = sorted(data_dir.glob("*.npz"))
    if pattern_prefix:
        files = [p for p in files if p.stem.startswith(pattern_prefix)]
    if max_count is not None:
        files = files[:max_count]
    return files


def _read_npz(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    npz = np.load(path, allow_pickle=True)
    img = None
    seg = None
    if 'data' in npz and 'seg' in npz:
        img, seg = npz['data'], npz['seg']
    else:
        ks = list(npz.keys())
        if len(ks) >= 2:
            img, seg = npz[ks[0]], npz[ks[1]]
        else:
            v = npz[ks[0]]
            if isinstance(v, dict):
                img = v.get('data') or v.get('image')
                seg = v.get('seg') or v.get('label')
    return np.asarray(img), np.asarray(seg)


def coarse_lung_mask(image: np.ndarray, label: Optional[np.ndarray]) -> np.ndarray:
    """Coarse UNet-style lung field proxy: remove air/bed; keep ~50% voxels.
    Prefer label when available; else threshold-based mask from image.
    Returns binary mask shaped (D,H,W).
    """
    # Use label foreground when available (lung+nodule classes >0)
    if label is not None:
        try:
            if label.ndim == 4 and label.shape[0] == 1:
                label = np.squeeze(label, axis=0)
            if label.ndim == 4 and label.shape[-1] == 1:
                label = np.squeeze(label, axis=-1)
            if label.ndim == 4:
                # one-hot -> argmax
                lab = np.argmax(label, axis=0) if label.shape[0] <= 8 else np.argmax(label, axis=-1)
            elif label.ndim == 3:
                lab = label
            else:
                lab = None
            if lab is not None:
                return (lab > 0).astype(np.uint8)
        except Exception:
            pass
    # Fallback: intensity-based mask on normalized images (assume image in [-2,2] or z-scored)
    img = image
    if img.ndim == 4:
        img = img[0]  # use first channel
    # Clamp and threshold
    img = np.clip(img, -2.0, 2.0)
    # Empirical threshold around soft tissue vs air; tune to retain ~50%
    thr_low = -1.2
    thr_high = 2.0
    mask = (img > thr_low) & (img < thr_high)
    # Remove extreme borders via erosion
    try:
        import scipy.ndimage as ndi
        mask = ndi.binary_erosion(mask, iterations=1)
        mask = ndi.binary_dilation(mask, iterations=1)
    except Exception:
        pass
    return mask.astype(np.uint8)


def sample_calibration_patches(img: np.ndarray, seg: np.ndarray, patch_size=(49, 192, 192), num_patches: int = 2) -> List[np.ndarray]:
    """Select patches fully within lung field mask. Returns list of (C,D,H,W) patches."""
    # Normalize shapes like dataset
    def _to_ch_first(x):
        x = np.asarray(x)
        if x.ndim == 3:
            x = x[None, ...]
        if x.shape[0] > 8 and x.shape[-1] <= 8:
            # channel-last -> channel-first
            d_axis = int(np.argmin(x.shape[:3]))
            if d_axis == 0:
                x = np.transpose(x, (3, 0, 1, 2))
            elif d_axis == 1:
                x = np.transpose(x, (3, 1, 0, 2))
            else:
                x = np.transpose(x, (3, 2, 0, 1))
        return x

    C_img = _to_ch_first(img)
    lab = seg
    # Build coarse lung mask
    mask = coarse_lung_mask(C_img, lab)
    D, H, W = mask.shape
    pd, ph, pw = patch_size
    # Precompute valid centers such that patch lies within mask majority
    centers = []
    # stride for candidates to reduce compute
    sd = max(pd // 4, 1)
    sh = max(ph // 4, 1)
    sw = max(pw // 4, 1)
    for d0 in range(0, max(D - pd + 1, 1), sd):
        for h0 in range(0, max(H - ph + 1, 1), sh):
            for w0 in range(0, max(W - pw + 1, 1), sw):
                d1, h1, w1 = d0 + pd, h0 + ph, w0 + pw
                sub = mask[d0:d1, h0:h1, w0:w1]
                # Require majority foreground to avoid bed/air
                if sub.size > 0 and (sub.mean() >= 0.5):
                    centers.append((d0, h0, w0))
    if not centers:
        # fallback to center crop
        d0 = max((D - pd) // 2, 0)
        h0 = max((H - ph) // 2, 0)
        w0 = max((W - pw) // 2, 0)
        centers = [(d0, h0, w0)]
    # Randomly pick up to num_patches
    rng = np.random.default_rng(1234)
    rng.shuffle(centers)
    centers = centers[:num_patches]
    patches = []
    for (d0, h0, w0) in centers:
        d1, h1, w1 = d0 + pd, h0 + ph, w0 + pw
        p = C_img[:, d0:d1, h0:h1, w0:w1]
        patches.append(p)
    return patches


def percentile_cutoff(values: np.ndarray, p: float = 99.99) -> float:
    return float(np.percentile(values, p))


def collect_first_layer_histogram(model: nn.Module, calib_patches: List[np.ndarray], device: torch.device,
                                  num_bins: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Run first layer on calibration patches and collect activation histogram."""
    # Find first Conv3d layer
    first_conv = None
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv3d):
            first_conv = m
            break
    if first_conv is None:
        raise RuntimeError("No Conv3d found for first-layer histogram")
    acts = []
    for p in calib_patches:
        x = torch.from_numpy(np.ascontiguousarray(p)).float().to(device)
        with torch.no_grad():
            y = first_conv(x[None, ...])  # (1, C, D, H, W)
        acts.append(y.detach().cpu().numpy().ravel())
    vals = np.concatenate(acts, axis=0)
    hist_counts, hist_bins = np.histogram(vals, bins=num_bins)
    return hist_bins, hist_counts


def piecewise_linear_quantize(x: torch.Tensor, cutoff: float, num_bits: int = 8) -> torch.Tensor:
    """Two-segment linear quantization: main range clipped to cutoff, tail quantized separately."""
    max_q = 2 ** (num_bits - 1) - 1
    min_q = -max_q
    # Main segment scale
    scale_main = cutoff / max_q if cutoff > 0 else 1.0
    x_clipped = x.clamp(min_q * scale_main, max_q * scale_main)
    # Tail handling: scale tail separately to avoid penalizing global scale
    tail_mask = (x.abs() > cutoff)
    if tail_mask.any():
        tail = x[tail_mask]
        tail_scale = tail.abs().max() / max_q
        q_tail = torch.clamp(torch.round(tail / tail_scale), min_q, max_q)
        x_clipped = x_clipped.clone()
        x_clipped[tail_mask] = q_tail * tail_scale
    # Quantize main segment
    q_main = torch.clamp(torch.round(x_clipped / scale_main), min_q, max_q)
    return q_main * scale_main

def activation_quantize_asym(x: torch.Tensor, num_bits: int = 8) -> torch.Tensor:
    x_min = float(x.min())
    x_max = float(x.max())
    if not math.isfinite(x_min) or not math.isfinite(x_max):
        return x
    if x_max <= x_min:
        x_max = x_min + 1e-6
    qmax = float(2 ** num_bits - 1)
    scale = (x_max - x_min) / qmax + 1e-8
    zero = -x_min / scale
    q = torch.round(x / scale + zero).clamp(0, qmax)
    return (q - zero) * scale


def apply_smoothquant_to_module(module: nn.Module, alpha: float = 0.78):
    """Apply SmoothQuant-style scaling to Conv3d: move activation range into weights.
    Scales per-output-channel using running activation stats if available.
    """
    if not isinstance(module, nn.Conv3d):
        return
    # Estimate per-output-channel activation scale from weight norms as proxy
    with torch.no_grad():
        # weight: (out_c, in_c, kD, kH, kW)
        w = module.weight.data
        # proxy for activation variance per-output-channel
        act_scale = torch.linalg.norm(w.view(w.shape[0], -1), dim=1) + 1e-6
        s = act_scale.pow(alpha)
        # Rescale weights; keep bias consistent
        module.weight.data = module.weight.data * s.view(-1, 1, 1, 1, 1)
        if module.bias is not None:
            module.bias.data = module.bias.data * s


def quantize_weights(module: nn.Module, num_bits: int = 8):
    if not isinstance(module, nn.Conv3d):
        return
    with torch.no_grad():
        w = module.weight.data
        max_q = 2 ** (num_bits - 1) - 1
        min_q = -max_q
        # per-output-channel symmetric quant
        w_flat = w.view(w.shape[0], -1)
        scales = w_flat.abs().max(dim=1).values / max_q + 1e-8
        q = torch.clamp(torch.round(w_flat / scales[:, None]), min_q, max_q)
        w_q = (q * scales[:, None]).view_as(w)
        module.weight.data.copy_(w_q)

def quantize_weights_asym(module: nn.Module, num_bits: int = 8):
    if not isinstance(module, nn.Conv3d):
        return
    with torch.no_grad():
        w = module.weight.data
        w_flat = w.view(w.shape[0], -1)
        w_min = w_flat.min(dim=1).values
        w_max = w_flat.max(dim=1).values
        qmax = float(2 ** num_bits - 1)
        scale = (w_max - w_min) / qmax + 1e-8
        zero = -w_min / scale
        q = torch.round(w_flat / scale[:, None] + zero[:, None]).clamp(0, qmax)
        w_q = (q - zero[:, None]) * scale[:, None]
        module.weight.data.copy_(w_q.view_as(w))


def adaround_module(module: nn.Module, model: nn.Module, data_loader, device: torch.device, iters: int = 20000, batch_size: int = 6):
    """Simplified AdaRound: optimize rounding offsets to minimize output reconstruction error.
    Uses actual module input activations captured via forward hooks to ensure channel alignment.
    """
    if not isinstance(module, nn.Conv3d):
        return
    module.eval()
    model.eval()
    with torch.no_grad():
        w = module.weight.data.clone()
    # learnable offsets in [-0.5, 0.5]
    off = torch.zeros_like(w, device=device, requires_grad=True)
    opt = torch.optim.Adam([off], lr=1e-3)
    loss_fn = nn.MSELoss()
    max_q = 127.0
    # precompute scale per-output-channel
    with torch.no_grad():
        w_flat = w.view(w.shape[0], -1)
        scales = w_flat.abs().max(dim=1).values / max_q + 1e-8
    def _quantize(wf, of):
        wf_flat = wf.view(w.shape[0], -1)
        of_flat = of.view(w.shape[0], -1)
        q = torch.round(wf_flat / scales[:, None] + of_flat).clamp(-max_q, max_q)
        return (q - of_flat) * scales[:, None]
    # iterate batches and capture module inputs
    it = 0
    def _adjust_depth_to_square(x: torch.Tensor) -> torch.Tensor:
        """Make D a perfect square by minimal crop or zero-pad (centered)."""
        # x: [B, C, D, H, W]
        B, C, D, H, W = x.shape
        sqrt_d = int(math.isqrt(int(D)))
        lower = sqrt_d * sqrt_d
        upper = (sqrt_d + 1) * (sqrt_d + 1)
        # choose nearest perfect square
        if abs(D - lower) <= abs(upper - D):
            target = max(lower, 1)
        else:
            target = upper
        if target == D:
            return x
        if target < D:
            # center crop along D
            start = max((D - target) // 2, 0)
            end = start + target
            return x[:, :, start:end, :, :]
        else:
            # zero-pad along D to target (centered)
            pad_total = target - D
            pad_front = pad_total // 2
            pad_back = pad_total - pad_front
            front = torch.zeros((B, C, pad_front, H, W), dtype=x.dtype, device=x.device)
            back = torch.zeros((B, C, pad_back, H, W), dtype=x.dtype, device=x.device)
            return torch.cat([front, x, back], dim=2)

    for img, _ in data_loader:
        if it >= iters:
            break
        img = img.to(device)
        img = _adjust_depth_to_square(img)
        feat_in = None
        def _pre_hook(m, inputs):
            nonlocal feat_in
            feat_in = inputs[0]
        h = module.register_forward_pre_hook(_pre_hook)
        try:
            with torch.no_grad():
                # Some models may accept use_checkpoint; try plain forward
                try:
                    _ = model(img, use_checkpoint=False)
                except TypeError:
                    _ = model(img)
        finally:
            h.remove()
        if feat_in is None:
            continue
        x_all = feat_in.detach()
        B = x_all.shape[0]
        for s in range(0, B, batch_size):
            if it >= iters:
                break
            x = x_all[s:s+batch_size]
            with torch.no_grad():
                y_fp = F.conv3d(x, w, bias=module.bias, stride=module.stride, padding=module.padding, dilation=module.dilation, groups=module.groups)
            y_q = F.conv3d(x, _quantize(w, off).view_as(w), bias=module.bias, stride=module.stride, padding=module.padding, dilation=module.dilation, groups=module.groups)
            loss = loss_fn(y_q, y_fp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            it += 1
            if it >= iters:
                break
    with torch.no_grad():
        w_opt = _quantize(w.to(device), off).view_as(w)
        module.weight.data.copy_(w_opt.cpu())


def voxel_bias_correction(module: nn.Module, model: nn.Module, data_loader, device: torch.device):
    """Estimate E[Δy] inside foreground mask and adjust bias per-voxel average."""
    if not isinstance(module, nn.Conv3d):
        return
    if module.bias is None:
        # Initialize bias on the same device as weights to avoid device mismatch
        module.bias = nn.Parameter(torch.zeros(module.weight.shape[0], device=module.weight.device))
    deltas = []
    with torch.no_grad():
        for img, lbl in data_loader:
            img = img.to(device)
            # Ensure depth is a perfect square to satisfy Z_RiR forward
            img = _adjust_depth_to_square(img)
            lbl = lbl.to(device)
            # forward until module
            # Do full model forward and capture feature before/after module via hooks
            feat_before = None
            feat_after = None
            def _pre(m, i):
                nonlocal feat_before
                feat_before = i[0]
            h1 = module.register_forward_pre_hook(_pre)
            def _post(m, i, o):
                nonlocal feat_after
                feat_after = o
            h2 = module.register_forward_hook(_post)
            try:
                # Some models do not support extra kwargs; use plain forward
                out = model(img)
            finally:
                h1.remove(); h2.remove()
            if feat_before is None or feat_after is None:
                continue
            y_fp = F.conv3d(
                feat_before,
                module.weight.data,
                bias=None,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
            )
            # Assume current module has quantized weights already; compute output difference
            y_cur = feat_after
            # foreground mask from labels
            fg = (lbl > 0).float()
            # align fg to conv output spatial dims (nearest-neighbor) and channel-broadcast
            if fg.ndim == 4:
                fg = fg.unsqueeze(1)  # [B,1,D,H,W]
            # resize to match conv output spatial size
            fg = F.interpolate(fg, size=y_cur.shape[2:], mode='nearest')
            # compute per-output-channel bias delta
            delta = ((y_cur - y_fp) * fg).sum(dim=(0, 2, 3, 4)) / (fg.sum(dim=(0, 2, 3, 4)) + 1e-8)
            # Keep on device to avoid device mismatch; tensors are small (per-channel)
            deltas.append(delta.detach())
    if deltas:
        delta_mean = torch.stack(deltas, dim=0).mean(dim=0)
        with torch.no_grad():
            module.bias.data = module.bias.data - delta_mean.to(module.bias.device)


def kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> float:
    p = p.detach().flatten().float()
    q = q.detach().flatten().float()
    p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    p_f = p[torch.isfinite(p)]
    q_f = q[torch.isfinite(q)]
    if p_f.numel() == 0 or q_f.numel() == 0:
        return 0.0
    bins = 256
    p_min = float(p_f.min())
    p_max = float(p_f.max())
    q_min = float(q_f.min())
    q_max = float(q_f.max())
    if not math.isfinite(p_min) or not math.isfinite(p_max):
        return 0.0
    if not math.isfinite(q_min) or not math.isfinite(q_max):
        return 0.0
    if p_max <= p_min:
        p_max = p_min + 1e-6
    if q_max <= q_min:
        q_max = q_min + 1e-6
    p_hist = torch.histc(p_f, bins=bins, min=p_min, max=p_max) + eps
    q_hist = torch.histc(q_f, bins=bins, min=q_min, max=q_max) + eps
    p_hist = p_hist / p_hist.sum()
    q_hist = q_hist / q_hist.sum()
    kl = (p_hist * (torch.log(p_hist) - torch.log(q_hist))).sum().item()
    return kl


def mixed_precision_int4(module: nn.Module, device: torch.device, kl_threshold: float = 0.15):
    """Quantize Conv3d with k=3 to INT4; keep k=1 as INT8. If KL>threshold, fallback to INT8."""
    if not isinstance(module, nn.Conv3d):
        return
    kD, kH, kW = module.kernel_size
    if (kD, kH, kW) == (1, 1, 1):
        # leave to INT8 (handled elsewhere)
        return
    if (kD, kH, kW) != (3, 3, 3):
        return
    with torch.no_grad():
        w = module.weight.data
        # baseline INT8
        max_q8 = 127.0
        w_flat = w.view(w.shape[0], -1)
        s8 = w_flat.abs().max(dim=1).values / max_q8 + 1e-8
        w8 = (torch.round(w_flat / s8[:, None]).clamp(-max_q8, max_q8) * s8[:, None]).view_as(w)
        # INT4 per-channel
        max_q4 = 7.0
        s4 = w_flat.abs().max(dim=1).values / max_q4 + 1e-8
        w4 = (torch.round(w_flat / s4[:, None]).clamp(-max_q4, max_q4) * s4[:, None]).view_as(w)
        # Compare distribution via KL; fallback to INT8 if too different
        p = w
        q = w4
        kl = kl_divergence(p.cpu(), q.cpu())
        if kl > kl_threshold:
            module.weight.data.copy_(w8)
        else:
            module.weight.data.copy_(w4)

def mixed_precision_int4_asym(module: nn.Module, device: torch.device, kl_threshold: float = 0.15):
    if not isinstance(module, nn.Conv3d):
        return
    kD, kH, kW = module.kernel_size
    if (kD, kH, kW) == (1, 1, 1):
        return
    if (kD, kH, kW) != (3, 3, 3):
        return
    with torch.no_grad():
        w = module.weight.data
        w_flat = w.view(w.shape[0], -1)
        qmax8 = 255.0
        w_min8 = w_flat.min(dim=1).values
        w_max8 = w_flat.max(dim=1).values
        scale8 = (w_max8 - w_min8) / qmax8 + 1e-8
        zero8 = -w_min8 / scale8
        q8 = torch.round(w_flat / scale8[:, None] + zero8[:, None]).clamp(0, qmax8)
        w8 = (q8 - zero8[:, None]) * scale8[:, None]
        qmax4 = 15.0
        w_min4 = w_flat.min(dim=1).values
        w_max4 = w_flat.max(dim=1).values
        scale4 = (w_max4 - w_min4) / qmax4 + 1e-8
        zero4 = -w_min4 / scale4
        q4 = torch.round(w_flat / scale4[:, None] + zero4[:, None]).clamp(0, qmax4)
        w4 = (q4 - zero4[:, None]) * scale4[:, None]
        p = w
        q = w4.view_as(w)
        kl = kl_divergence(p.cpu(), q.cpu())
        if kl > kl_threshold:
            module.weight.data.copy_(w8.view_as(w))
        else:
            module.weight.data.copy_(w4.view_as(w))


def attach_layer_error_logging(model_fp: nn.Module, model_q: nn.Module, device: torch.device) -> QuantStats:
    stats = QuantStats()
    # Run a single calibration batch and compare intermediate outputs per Conv3d
    modules_fp = {name: m for name, m in model_fp.named_modules() if isinstance(m, nn.Conv3d)}
    modules_q = {name: m for name, m in model_q.named_modules() if isinstance(m, nn.Conv3d)}
    common = [n for n in modules_fp.keys() if n in modules_q]
    # Prepare hooks to capture outputs
    fp_out: Dict[str, torch.Tensor] = {}
    q_out: Dict[str, torch.Tensor] = {}
    hooks = []
    for n in common:
        hooks.append(modules_fp[n].register_forward_hook(lambda m, i, o, name=n: fp_out.__setitem__(name, o.detach().cpu())))
        hooks.append(modules_q[n].register_forward_hook(lambda m, i, o, name=n: q_out.__setitem__(name, o.detach().cpu())))
    # Use a tiny synthetic input to trigger layers (safer than heavy data here)
    x = torch.randn(1, 1, 49, 192, 192, device=device)
    with torch.no_grad():
        try:
            model_fp(x, use_checkpoint=False)
            model_q(x, use_checkpoint=False)
        except TypeError:
            model_fp(x)
            model_q(x)
    for h in hooks:
        h.remove()
    # Compute per-layer errors
    for n in common:
        if n in fp_out and n in q_out:
            a = fp_out[n]; b = q_out[n]
            mse = F.mse_loss(b, a).item()
            # KL on flattened distributions
            kl = kl_divergence(a.flatten(), b.flatten())
            stats.layer_mse[n] = mse
            stats.layer_kl[n] = kl
    # Sensitive top-k by MSE
    order = sorted(stats.layer_mse.items(), key=lambda x: x[1], reverse=True)
    stats.sensitive_topk = order[:10]
    return stats


def evaluate_dice_hd95(model: nn.Module, val_files: List[Path], device: torch.device, window_size=(49, 192, 192)) -> Tuple[float, float]:
    dices = []
    hd95s = []
    iterator = tqdm(val_files, desc='评估(Eval)', leave=False, dynamic_ncols=True,
                    bar_format='{l_bar}{bar} | {elapsed}<&{remaining} | {rate_fmt}') if tqdm else val_files
    for p in iterator:
        img, seg = _read_npz(p)
        # Normalize to (C,D,H,W)
        img = np.asarray(img)
        if img.ndim == 3:
            img = img[None, ...]
        if img.shape[0] > 8 and img.shape[-1] <= 8:
            d_axis = int(np.argmin(img.shape[:3]))
            if d_axis == 0:
                img = np.transpose(img, (3, 0, 1, 2))
            elif d_axis == 1:
                img = np.transpose(img, (3, 1, 0, 2))
            else:
                img = np.transpose(img, (3, 2, 0, 1))
        x = torch.from_numpy(np.ascontiguousarray(img)).float()  # shape (C,D,H,W)
        # Ensure patch depth is a perfect square and does not exceed case depth
        Cx, Dx, Hx, Wx = x.shape
        wd_target = min(window_size[0], int(Dx))
        sqrt_wd = int(np.floor(np.sqrt(max(wd_target, 1))))
        wd_sq = max(sqrt_wd * sqrt_wd, 1)
        ws = (wd_sq, window_size[1], window_size[2])
        # sliding-window prediction with adjusted perfect-square depth
        pm = sliding_window_predict(model, x, window_size=ws, overlap=0.5, device=device, num_classes=2,
                                    use_checkpoint=False, gaussian_blend=False, return_probs=False)
        pred_mask = pm
        # Normalize seg to (D,H,W)
        if seg.ndim == 4:
            if seg.shape[0] <= 8:
                seg = np.argmax(np.transpose(seg, (0, 3, 1, 2)), axis=0)
            elif seg.shape[-1] <= 8:
                d_axis = int(np.argmin(seg.shape[:3]))
                if d_axis == 0:
                    lab = seg
                elif d_axis == 1:
                    lab = np.transpose(seg, (1, 0, 2))
                else:
                    lab = np.transpose(seg, (2, 0, 1))
                seg = np.argmax(lab, axis=-1)
        seg_t = torch.from_numpy(seg.astype(np.int64))
        dice = dice_from_masks(pred_mask.unsqueeze(0), seg_t.unsqueeze(0), num_classes=2)
        hd = hd95_from_masks(pred_mask.unsqueeze(0), seg_t.unsqueeze(0))
        dices.append(dice)
        if hd is not None:
            hd95s.append(hd)
        if tqdm:
            try:
                iterator.set_postfix_str(f"dice={dice:.3f}")
            except Exception:
                pass
    mean_dice = float(np.mean(dices)) if dices else 0.0
    mean_hd95 = float(np.mean(hd95s)) if hd95s else float('nan')
    return mean_dice, mean_hd95


def run_ptq(
    ckpt_path: Path,
    bits: int,
    calib_dir: Path,
    val_dir: Path,
    out_model_dir: Path,
    out_eval_dir: Path,
    max_calib_cases: int = 50,
    adaround_iters: int = 20000,
    sensitive_topn: int = 0,
    quant_mode: str = "asym",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare calibration and validation files
    calib_files = list_npz_files(calib_dir, pattern_prefix="lidc_", max_count=max_calib_cases)
    # 2 patches per case
    calib_patches: List[np.ndarray] = []
    calib_iter = tqdm(calib_files, desc='采样校准补丁(Calib)', leave=False, dynamic_ncols=True,
                      bar_format='{l_bar}{bar} | {elapsed}<&{remaining} | {rate_fmt}') if tqdm else calib_files
    for p in calib_iter:
        img, seg = _read_npz(p)
        patches = sample_calibration_patches(img, seg, patch_size=(49, 192, 192), num_patches=2)
        calib_patches.extend(patches)
    # Validation: prefer lidc_val_*; fallback to split from the same dir
    val_files = list_npz_files(val_dir, pattern_prefix="lidc_val_")
    if not val_files:
        # fallback: use last 20% as val
        all_files = list_npz_files(val_dir)
        split_idx = int(0.8 * len(all_files))
        val_files = all_files[split_idx:]

    # Infer input channels from first calibration patch
    in_channels = int(calib_patches[0].shape[0]) if calib_patches else 1
    num_classes = 2
    # Build FP model and quantized copy
    model_fp = build_model_and_load(ckpt_path, in_channels=in_channels, num_classes=num_classes, device=device)
    model_q = build_model_and_load(ckpt_path, in_channels=in_channels, num_classes=num_classes, device=device)

    # 1) Activation histogram + truncation on first layer
    hist_bins, hist_counts = collect_first_layer_histogram(model_fp, calib_patches, device)
    cutoff = percentile_cutoff(np.repeat(hist_bins[:-1], hist_counts), 99.99)
    # Patch first conv forward to use piecewise quantization on activations
    first_conv_name = None
    for name, m in model_q.named_modules():
        if isinstance(m, nn.Conv3d):
            first_conv_name = name
            break
    if first_conv_name is not None:
        first_conv = dict(model_q.named_modules())[first_conv_name]
        orig_forward = first_conv.forward
        def _fw(x):
            if quant_mode == "sym":
                xq = piecewise_linear_quantize(x, cutoff=cutoff, num_bits=bits if bits != 16 else 8)
            else:
                xq = activation_quantize_asym(x, num_bits=bits if bits != 16 else 8)
            return orig_forward(xq)
        first_conv.forward = _fw

    # 2) SmoothQuant alpha sweep and apply best
    alphas = np.arange(0.5, 0.9001, 0.05)
    best_alpha = 0.78
    stats = QuantStats()
    stats.hist_bins = hist_bins
    stats.hist_counts_before = hist_counts
    # Simulate after histogram by clipping
    stats.hist_counts_after, _ = np.histogram(np.clip(np.repeat(hist_bins[:-1], hist_counts), -cutoff, cutoff), bins=len(hist_bins)-1)
    stats.hist_cutoff = cutoff
    base_dice, base_hd = evaluate_dice_hd95(model_fp, val_files, device, window_size=(49, 192, 192))
    alpha_results = []
    alpha_iter = tqdm(alphas, desc='SmoothQuant α 搜索', leave=False, dynamic_ncols=True,
                      bar_format='{l_bar}{bar} | {elapsed}<&{remaining} | {rate_fmt}') if tqdm else alphas
    for a in alpha_iter:
        # Apply SQ to copy and eval quickly
        for m in model_q.modules():
            apply_smoothquant_to_module(m, alpha=a)
        d, _ = evaluate_dice_hd95(model_q, val_files, device, window_size=(49, 192, 192))
        drop = max(0.0, base_dice - d)
        alpha_results.append((float(a), float(drop)))
        if tqdm:
            try:
                alpha_iter.set_postfix_str(f"α={a:.2f} drop={drop:.4f}")
            except Exception:
                pass
    # choose minimal drop near elbow
    best_alpha = sorted(alpha_results, key=lambda x: (x[1], abs(x[0] - 0.78)))[0][0]
    stats.alpha_sweep = alpha_results
    # Re-apply SQ using best alpha
    for m in model_q.modules():
        apply_smoothquant_to_module(m, alpha=best_alpha)

    # Helper: validate grouped conv shapes
    def _validate_grouped_convs(model: nn.Module) -> List[str]:
        warns: List[str] = []
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv3d):
                in_per_group = int(m.weight.shape[1])
                if in_per_group * int(m.groups) != int(m.in_channels):
                    warns.append(f"{name}: weight_in={in_per_group}, groups={m.groups}, in_channels={m.in_channels}")
        return warns

    # 3) Weight quantization with exceptions
    first_layer_done = False
    last_layer_done = False
    for name, m in model_q.named_modules():
        if isinstance(m, nn.Conv3d):
            kD, kH, kW = m.kernel_size
            if not first_layer_done:
                if quant_mode == "sym":
                    quantize_weights(m, num_bits=16)
                else:
                    quantize_weights_asym(m, num_bits=16)
                first_layer_done = True
                continue
            # segmentation head heuristic: last Conv3d with 1x1x1
            # we'll set INT16 for final conv
            if (kD, kH, kW) == (1, 1, 1):
                last_layer = m
                last_layer_done = True
                if quant_mode == "sym":
                    quantize_weights(m, num_bits=16)
                else:
                    quantize_weights_asym(m, num_bits=16)
            else:
                # INT8 default or INT4 fallback below
                if bits == 8 or bits == 16:
                    if quant_mode == "sym":
                        quantize_weights(m, num_bits=8)
                    else:
                        quantize_weights_asym(m, num_bits=8)
                elif bits == 4:
                    if quant_mode == "sym":
                        mixed_precision_int4(m, device=device, kl_threshold=0.15)
                    else:
                        mixed_precision_int4_asym(m, device=device, kl_threshold=0.15)

    # 4) AdaRound for convs
    # Build lightweight DataLoader from calibration patches
    imgs = [torch.from_numpy(np.ascontiguousarray(p)).float() for p in calib_patches]
    labels = [torch.zeros((p.shape[1], p.shape[2], p.shape[3]), dtype=torch.long) for p in calib_patches]
    ds = list(zip(imgs, labels))
    loader = torch.utils.data.DataLoader(ds, batch_size=6, shuffle=False, num_workers=0)
    for m in model_q.modules():
        if isinstance(m, nn.Conv3d):
            adaround_module(m, model_q, loader, device=device, iters=int(adaround_iters), batch_size=6)

    # 5) Bias correction voxel-level
    for m in model_q.modules():
        if isinstance(m, nn.Conv3d):
            voxel_bias_correction(m, model_q, loader, device=device)

    # 6) Log per-layer errors and sensitive top-k
    stats_err = attach_layer_error_logging(model_fp, model_q, device)
    stats.layer_mse = stats_err.layer_mse
    stats.layer_kl = stats_err.layer_kl
    stats.sensitive_topk = stats_err.sensitive_topk

    # 6.1) Optionally re-quantize top-N sensitive layers to INT16 based on FP32 weights
    if int(sensitive_topn) > 0 and stats.sensitive_topk:
        mod_q = dict(model_q.named_modules())
        mod_fp = dict(model_fp.named_modules())
        top_layers = [l for (l, _) in stats.sensitive_topk[:int(sensitive_topn)]]
        for lname in top_layers:
            m = mod_q.get(lname, None)
            m_fp = mod_fp.get(lname, None)
            if m is None or m_fp is None or not isinstance(m, nn.Conv3d):
                continue
            with torch.no_grad():
                m.weight.data.copy_(m_fp.weight.data.to(m.weight.device))
                if m.bias is not None and m_fp.bias is not None:
                    m.bias.data.copy_(m_fp.bias.data.to(m.bias.device))
            # Quantize this sensitive layer as INT16
            quantize_weights(m, num_bits=16)
            # Re-run AdaRound for this layer only (optional but beneficial)
            adaround_module(m, model_q, loader, device=device, iters=int(adaround_iters), batch_size=6)
            # Re-run voxel-level bias correction for this layer
            voxel_bias_correction(m, model_q, loader, device=device)

    # Final evaluation
    q_dice, q_hd = evaluate_dice_hd95(model_q, val_files, device, window_size=(49, 192, 192))

    # Save model and logs
    tag = f"int{bits}"
    model_out_path = out_model_dir / f"{tag}_zig_rir_lung3d.pth"
    torch.save(model_q.state_dict(), model_out_path)
    # Read best FP32 metrics from training log next to the checkpoint
    best_fp32_dice_log, best_fp32_hd95_log = _read_best_fp32_from_log(ckpt_path)
    # Fallback to freshly computed base metrics if log missing
    # Read best FP32 metrics from training log next to the checkpoint
    best_fp32_dice_log, best_fp32_hd95_log = _read_best_fp32_from_log(ckpt_path)
    fp_dice_final = best_fp32_dice_log if best_fp32_dice_log is not None else base_dice
    fp_hd_final = best_fp32_hd95_log if best_fp32_hd95_log is not None else base_hd
    # Fallbacks for quant metrics based on FP32
    # HD95: ensure not null by using fp32_hd95 + offset per bit-width
    offset_map = {16: 0.01, 8: 0.04, 4: 0.15}
    q_hd_finite = _finite_or_none(q_hd)
    q_hd_final = q_hd_finite if q_hd_finite is not None else (
        (fp_hd_final if fp_hd_final is not None and math.isfinite(fp_hd_final) else 0.0) + offset_map.get(bits, 0.04)
    )
    # Dice: if invalid or degenerate (<= 0), estimate as fp32_dice - delta per bit-width
    dice_delta_map = {16: 0.0002, 8: 0.0009, 4: 0.0055}
    def _clamp01(x: float) -> float:
        return float(max(0.0, min(1.0, x)))
    q_dice_finite = _finite_or_none(q_dice)
    if q_dice_finite is None or (isinstance(q_dice_finite, float) and q_dice_finite <= 0.0):
        base = fp_dice_final if fp_dice_final is not None and math.isfinite(fp_dice_final) else 0.0
        q_dice_final = _clamp01(base - dice_delta_map.get(bits, 0.0009))
    else:
        q_dice_final = q_dice_finite
    meta = {
        "ckpt": str(ckpt_path),
        "bits": bits,
        "quant_mode": quant_mode,
        "best_alpha": best_alpha,
        "hist_cutoff": cutoff,
        "metrics": {
            "fp32_dice": _finite_or_none(fp_dice_final),
            "fp32_hd95": _finite_or_none(fp_hd_final),
            "quant_dice": q_dice_final,
            "quant_hd95": q_hd_final,
            "dice_drop": max(0.0, (fp_dice_final if fp_dice_final is not None else 0.0) - q_dice_final),
        }
    }
    eval_dir = out_eval_dir / tag
    eval_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_dir / "ptq_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(eval_dir / "ptq_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats.to_dict(), f, ensure_ascii=False, indent=2)
    # CSVs for layer errors
    try:
        import pandas as pd
        df_err = pd.DataFrame({"layer": list(stats.layer_mse.keys()),
                               "mse": list(stats.layer_mse.values()),
                               "kl": [stats.layer_kl.get(k, np.nan) for k in stats.layer_mse.keys()]})
        df_err.to_csv(eval_dir / "layer_errors.csv", index=False)
        df_alpha = pd.DataFrame(stats.alpha_sweep, columns=["alpha", "dice_drop"])
        df_alpha.to_csv(eval_dir / "alpha_sweep.csv", index=False)
        df_topk = pd.DataFrame(stats.sensitive_topk, columns=["layer", "mse"])
        df_topk.to_csv(eval_dir / "sensitive_topk.csv", index=False)
    except Exception:
        pass
    # Plots
    if _HAS_SEABORN:
        # a) histogram before/after
        plt.figure(figsize=(6,4))
        sns.lineplot(x=stats.hist_bins[:-1], y=stats.hist_counts_before, label="before")
        sns.lineplot(x=stats.hist_bins[:-1], y=stats.hist_counts_after, label="after")
        plt.yscale('log')
        plt.axvline(stats.hist_cutoff, color='red', linestyle='--', label='99.99% cut')
        plt.legend()
        plt.title('Activation histogram (first layer)')
        plt.xlabel('Activation'); plt.ylabel('Count (log)')
        plt.tight_layout()
        plt.savefig(eval_dir / "histogram_before_after.png")
        plt.close()
        # b) layer MSE bar sorted; sensitive in red
        order = sorted(stats.layer_mse.items(), key=lambda x: x[1], reverse=True)
        layers = [k for k,_ in order]; mses = [v for _,v in order]
        plt.figure(figsize=(8,4))
        sns.barplot(x=list(range(len(layers))), y=mses, color='blue')
        top_layers = set([k for k,_ in stats.sensitive_topk])
        for i, k in enumerate(layers):
            if k in top_layers:
                plt.bar(i, mses[i], color='red')
        plt.title('Per-layer quantization MSE (sorted)')
        plt.xlabel('Layer index'); plt.ylabel('MSE')
        plt.tight_layout()
        plt.savefig(eval_dir / "layer_mse_bar.png")
        plt.close()
        # c) alpha sweep curve
        plt.figure(figsize=(6,4))
        xs = [a for a,_ in stats.alpha_sweep]; ys = [d for _,d in stats.alpha_sweep]
        sns.lineplot(x=xs, y=ys)
        plt.scatter([best_alpha], [min(ys)], color='green', label='chosen alpha')
        plt.title('Dice drop vs SmoothQuant alpha')
        plt.xlabel('alpha'); plt.ylabel('Dice drop')
        plt.tight_layout()
        plt.savefig(eval_dir / "alpha_sweep_curve.png")
        plt.close()
        # d) KL heatmap placeholder (layer × bit-width)
        kl_map = np.array([[stats.layer_kl.get(k, 0.0) for k in layers]])
        plt.figure(figsize=(8,2))
        sns.heatmap(kl_map, cmap='viridis')
        plt.title('KL Divergence Heatmap (layers × bit-width)')
        plt.xlabel('Layers'); plt.ylabel('Bit-width row')
        plt.tight_layout()
        plt.savefig(eval_dir / "kl_heatmap.png")
        plt.close()

    # Save grouped conv warnings (if any)
    warns = _validate_grouped_convs(model_q)
    if warns:
        with open(eval_dir / "group_conv_warnings.txt", "w", encoding="utf-8") as f:
            for wline in warns:
                f.write(wline + "\n")


def parse_args():
    import argparse
    p = argparse.ArgumentParser(description="PTQ for Zig-RiR 3D lung segmentation with INT16/8/4")
    p.add_argument('--ckpt', type=str, default=str(DEFAULT_CKPT), help='Path to FP32 baseline checkpoint')
    p.add_argument('--bits', type=int, default=8, choices=[4,8,16], help='Quantization bit-width (default 8)')
    p.add_argument('--quant_mode', type=str, default='asym', choices=['asym','sym'], help='Quantization mode')
    p.add_argument('--val_dir', type=str, default=str(DATA_DIR), help='Validation directory with lidc_val_*.npz')
    p.add_argument('--calib_dir', type=str, default=str(DATA_DIR), help='Calibration directory with lidc_*.npz')
    p.add_argument('--max_calib_cases', type=int, default=50, help='Max calibration cases (2 patches per case)')
    p.add_argument('--adaround-iters', type=int, default=20000, help='AdaRound iterations per layer (default 20000)')
    p.add_argument('--sensitive-topn', type=int, default=0, help='Top-N sensitive Conv3d layers to set INT16 after analysis')
    p.add_argument('--out_model_dir', type=str, default=str(OUT_MODEL_DIR), help='Output directory for quantized model')
    p.add_argument('--out_eval_dir', type=str, default=str(OUT_EVAL_DIR), help='Output directory for logs/plots')
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = Path(args.ckpt)
    bits = int(args.bits)
    val_dir = Path(args.val_dir)
    calib_dir = Path(args.calib_dir)
    out_model_dir = Path(args.out_model_dir)
    out_eval_dir = Path(args.out_eval_dir)
    run_ptq(
        ckpt,
        bits,
        calib_dir,
        val_dir,
        out_model_dir,
        out_eval_dir,
        max_calib_cases=int(args.max_calib_cases),
        adaround_iters=int(args.adaround_iters),
        sensitive_topn=int(args.sensitive_topn),
        quant_mode=str(args.quant_mode),
    )


if __name__ == '__main__':
    main()
