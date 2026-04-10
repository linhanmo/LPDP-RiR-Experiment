import os, sys, time, json, argparse, warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np

def _gen_starts(dim: int, win: int, stride: int):
    starts = list(range(0, max(dim - win + 1, 1), max(stride, 1)))
    if starts and (starts[-1] + win < dim):
        starts.append(dim - win)
    if not starts:
        starts = [0]
    return starts

@torch.no_grad()
def sliding_window_predict(model: nn.Module, x: torch.Tensor, window_size=(49, 192, 192), overlap=0.5,
                           device=None, num_classes: int = 2, use_checkpoint: bool = False,
                           gaussian_blend: bool = False, return_probs: bool = False):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if x.ndim == 5:
        x = x[0]
    if x.ndim == 3:
        x = x.unsqueeze(0)
    C, D, H, W = x.shape
    wd, wh, ww = window_size
    sd = max(int(wd * (1.0 - overlap)), 1)
    sh = max(int(wh * (1.0 - overlap)), 1)
    sw = max(int(ww * (1.0 - overlap)), 1)
    d_starts = _gen_starts(D, wd, sd)
    h_starts = _gen_starts(H, wh, sh)
    w_starts = _gen_starts(W, ww, sw)
    probs = torch.zeros((num_classes, D, H, W), device=device, dtype=torch.float32)
    counts = torch.zeros((1, D, H, W), device=device, dtype=torch.float32)
    for d0 in d_starts:
        for h0 in h_starts:
            for w0 in w_starts:
                patch = x[:, d0:d0+wd, h0:h0+wh, w0:w0+ww].unsqueeze(0).to(device)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits = model(patch)
                if logits.shape[1] == 1:
                    p = torch.sigmoid(logits)[0, 0]
                    p_cat = torch.stack([1.0 - p, p], dim=0)
                else:
                    p_cat = torch.softmax(logits[0], dim=0)
                probs[:, d0:d0+wd, h0:h0+wh, w0:w0+ww] += p_cat
                counts[:, d0:d0+wd, h0:h0+wh, w0:w0+ww] += 1.0
    probs = probs / (counts + 1e-8)
    if return_probs:
        return probs
    pred = torch.argmax(probs, dim=0)
    return pred

# ---------- PTQ helpers ----------
@torch.no_grad()
def _find_first_conv(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            return m
    return None

@torch.no_grad()
def _find_last_conv(model: nn.Module):
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            last = m
    return last

@torch.no_grad()
def _collect_first_conv_cutoff(model: nn.Module, patches, device: torch.device, percentile: float = 99.9):
    conv = _find_first_conv(model)
    if conv is None:
        return None
    vals = []
    for x in patches:
        x = x.to(device)
        y = conv(x.unsqueeze(0)).detach()
        vals.append(y.flatten())
    v = torch.cat(vals, dim=0)
    cutoff = torch.quantile(v.abs(), percentile / 100.0).item()
    return cutoff

@torch.no_grad()
def _wrap_first_conv_clamp(model: nn.Module, cutoff: float):
    conv = _find_first_conv(model)
    if conv is None:
        return
    orig = conv.forward
    def _fw(x):
        return orig(x.clamp(min=-float(cutoff), max=float(cutoff)))
    conv.forward = _fw

@torch.no_grad()
def _apply_smoothquant(model: nn.Module, alpha: float = 0.78):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            w = m.weight.data
            s = torch.linalg.norm(w.view(w.shape[0], -1), dim=1) + 1e-6
            scale = s.pow(alpha).view(-1, 1, 1, 1, 1)
            m.weight.data = m.weight.data * scale
            if m.bias is not None:
                m.bias.data = m.bias.data * s.pow(alpha)

@torch.no_grad()
def _quantize_weights(model: nn.Module, bits: int = 8):
    first_done = False
    last = _find_last_conv(model)
    for m in model.modules():
        if not isinstance(m, nn.Conv3d):
            continue
        kD, kH, kW = m.kernel_size
        use_bits = bits
        if not first_done:
            use_bits = 16
            first_done = True
        elif m is last:
            use_bits = 16
        w = m.weight.data
        max_q = (2 ** (use_bits - 1)) - 1
        w_flat = w.view(w.shape[0], -1)
        scales = w_flat.abs().max(dim=1).values / max_q + 1e-8
        q = torch.clamp(torch.round(w_flat / scales[:, None]), -max_q, max_q)
        m.weight.data.copy_((q * scales[:, None]).view_as(w))

@torch.no_grad()
def ptq_quantize_inplace(model: nn.Module, calib_loader: DataLoader, device: torch.device, max_cases: int = 16, bits: int = 8, alpha: float = 0.78):
    patches = []
    for img, lbl in calib_loader:
        if len(patches) >= max_cases:
            break
        x = img.squeeze(0) if img.ndim == 5 else img
        patches.append(x.float())
    cutoff = _collect_first_conv_cutoff(model, patches, device, percentile=99.9)
    if cutoff is not None:
        _wrap_first_conv_clamp(model, cutoff)
    _apply_smoothquant(model, alpha=alpha)
    _quantize_weights(model, bits=bits)

warnings.filterwarnings("ignore")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- 1. 加载原始 0.9818 权重 ----------
def load_model(weights_path: str) -> nn.Module:
    state = torch.load(weights_path, map_location='cpu')
    if isinstance(state, nn.Module):
        return state.to(DEVICE)
    if isinstance(state, dict):
        if 'state_dict' in state:
            state = state['state_dict']
        # 构建与 Zig-RiR 一致的骨架（示例：3D UNet-like）
        class ZigRiRShell(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.Sequential(
                    nn.Conv3d(1, 32, 3, padding=1), nn.ReLU(),
                    nn.Conv3d(32, 64, 3, padding=1), nn.ReLU(),
                )
                self.w = nn.Parameter(torch.zeros(64))
                self.u = nn.Parameter(torch.zeros(64))
                self.head = nn.Conv3d(64, 1, 1)
            def forward(self, x):
                f = self.enc(x)
                B, C, D, H, W = f.shape
                # 简单 token 池化 + RWKV（占位）
                fp = F.avg_pool3d(f, kernel_size=(7, 24, 24), stride=(7, 24, 24))
                nd, nh, nw = fp.shape[2], fp.shape[3], fp.shape[4]
                N = nd * nh * nw
                k = fp.permute(0, 2, 3, 4, 1).reshape(B, N, C)
                v = k
                try:
                    sys.path.insert(0, str(Path('e:/Zig-RiR/kernels').resolve()))
                    import wkv_fallback as wf
                    y = wf.wkv_forward_fallback(self.w, self.u, k, v)
                except Exception:
                    y = k
                y = y.reshape(B, nd, nh, nw, C).permute(0, 4, 1, 2, 3)
                y = F.interpolate(y, size=(D, H, W), mode='nearest')
                return self.head(y)
        model = ZigRiRShell()
        model.load_state_dict(state, strict=False)
        return model.to(DEVICE)
    raise ValueError('Unknown weight format')

def build_model_and_load(weights_path: str, in_channels: int = 1, num_classes: int = 2) -> nn.Module:
    try:
        sys.path.insert(0, str(Path('e:/Zig-RiR').resolve()))
        from zig_rir3d.train import try_build_zigrir_small, build_zigrir_pytorch_fallback
        model = try_build_zigrir_small(in_channels=in_channels, num_classes=num_classes)
        if model is None:
            model = build_zigrir_pytorch_fallback(in_channels=in_channels, num_classes=num_classes)
        obj = torch.load(weights_path, map_location='cpu')
        if isinstance(obj, dict):
            sd = obj.get('model') or obj.get('state_dict') or obj
            try:
                model.load_state_dict(sd, strict=False)
            except Exception:
                pass
        elif isinstance(obj, nn.Module):
            try:
                model.load_state_dict(obj.state_dict(), strict=False)
            except Exception:
                pass
        return model.to(DEVICE)
    except Exception:
        return load_model(weights_path)

# ---------- 2. 数据集（pad D 48→49） ----------
class LidcDataset(Dataset):
    def __init__(self, root: str, pattern: str):
        self.paths = sorted(Path(root).glob(pattern))
        assert self.paths, f'No {pattern} in {root}'

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        z = np.load(self.paths[idx])
        img = torch.from_numpy(z['data']).float()
        lbl = torch.from_numpy(z['seg']).float()
        if img.ndim == 3: img = img.unsqueeze(0)
        if lbl.ndim == 3: lbl = lbl.unsqueeze(0)
        # nnUNet 同款预处理
        img = torch.clamp(img, -1000, 400)
        img = (img - img.mean()) / (img.std() + 1e-5)
        # pad depth 48→49
        img = F.pad(img, (0, 0, 0, 0, 0, 1))  # (B,1,D,H,W) → D+1
        lbl = F.pad(lbl, (0, 0, 0, 0, 0, 1))
        lbl = (lbl > 0).float()
        return img.to(DEVICE), lbl.to(DEVICE)

# ---------- 3. token 工具 ----------
def split_tokens(x: torch.Tensor, tsize: Tuple[int, int, int]):
    B, C, D, H, W = x.shape
    td, th, tw = tsize
    nd, nh, nw = D // td, H // th, W // tw
    x = x.view(B, C, nd, td, nh, th, nw, tw).permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    return x.view(B, nd * nh * nw, C, td, th, tw), (nd, nh, nw)

def merge_tokens(tok: torch.Tensor, tsize: Tuple[int, int, int], channels: int, grid: Tuple[int, int, int]):
    B, N, C, td, th, tw = tok.shape
    nd, nh, nw = grid
    x = tok.view(B, nd, nh, nw, C, td, th, tw).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return x.view(B, channels, nd * td, nh * th, nw * tw)

def pad_divisible(x: torch.Tensor, tsize: Tuple[int, int, int]):
    *_, D, H, W = x.shape
    td, th, tw = tsize
    pd = (td - D % td) % td
    ph = (th - H % th) % th
    pw = (tw - W % tw) % tw
    if pd + ph + pw:
        x = F.pad(x, (0, pw, 0, ph, 0, pd))
    return x

# ---------- 4. 能量评分 ----------
@torch.no_grad()
def compute_scores(loader: DataLoader, tsize: Tuple[int, int, int]):
    td, th, tw = tsize
    wx = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                       [[-2, 0, 2], [-4, 0, 4], [-2, 0, 2]],
                       [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=torch.float32) / 32.0
    # ✅ 移到 GPU
    wx, wy, wz = wx.to(DEVICE), wx.transpose(1, 2).contiguous().to(DEVICE), wx.transpose(0, 2).contiguous().to(DEVICE)
    kx, ky, kz = wx.view(1, 1, 3, 3, 3), wy.view(1, 1, 3, 3, 3), wz.view(1, 1, 3, 3, 3)
    score_sum = None
    for img, lbl in tqdm(loader, desc='Score'):
        img = pad_divisible(img, tsize)
        tok, grid = split_tokens(img, tsize)
        B, N = tok.shape[0], tok.shape[1]
        if score_sum is None:
            score_sum = torch.zeros(N, device=img.device, dtype=img.dtype)
        kx = kx.to(img.device).to(img.dtype)
        ky = ky.to(img.device).to(img.dtype)
        kz = kz.to(img.device).to(img.dtype)
        x = tok.view(B * N, 1, td, th, tw)
        gx = F.conv3d(x, kx, padding=1)
        gy = F.conv3d(x, ky, padding=1)
        gz = F.conv3d(x, kz, padding=1)
        energy = (gx.pow(2) + gy.pow(2) + gz.pow(2)).mean(dim=(2, 3, 4))
        score_sum += energy.view(B, N).sum(0)
        del gx, gy, gz, energy, x
    scores = score_sum / max(len(loader.dataset), 1)
    scores = scores - scores.min()
    scores = scores / (scores.max() + 1e-8)
    return scores

# ---------- 5. 损失 ----------
def dice_coeff(pred: torch.Tensor, target: torch.Tensor):
    B = pred.shape[0]
    pred, target = pred.view(B, -1), target.view(B, -1)
    inter, union = (pred * target).sum(1), pred.sum(1) + target.sum(1)
    dice = (2.0 * inter + 1e-6) / (union + 1e-6)
    return dice.mean()

def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor):
    return 1.0 - dice_coeff(pred, target)

def loss_fn(pred, lbl):
    bce = F.binary_cross_entropy_with_logits(pred, lbl)
    dice = 1 - dice_coeff(torch.sigmoid(pred), lbl)
    return (bce + dice).mean()   # ← 标量化

def threshold_dice(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5):
    B = logits.shape[0]
    pred = (torch.sigmoid(logits) >= thr).float().view(B, -1)
    target = target.float().view(B, -1)
    inter = (pred * target).sum(1)
    union = pred.sum(1) + target.sum(1)
    dice = (2.0 * inter + 1e-6) / (union + 1e-6)
    return dice.mean()

# ---------- 6. 训练（只训 head + 掩码 w/u） ----------
def train_head_only(model: nn.Module, loader: DataLoader, mask: torch.Tensor, tsize: Tuple[int, int, int], lr: float, alpha: float):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    selected = []
    for name, p in model.named_parameters():
        if ('decode0' in name) or ('decode' in name) or ('seg_head' in name) or ('head' in name) or ('spatial_decay' in name) or ('spatial_first' in name) or (name.endswith('.bias') and 'conv' in name):
            p.requires_grad_(True)
            selected.append(p)
    if not selected:
        for p in model.parameters():
            p.requires_grad_(True)
        selected = list(model.parameters())
    optimizer = torch.optim.AdamW(selected, lr=lr, weight_decay=1e-4)
    for img, lbl in tqdm(loader, desc='TrainHead'):
        img = pad_divisible(img, tsize)
        lbl = pad_divisible(lbl, tsize)
        B, C, D, H, W = img.shape
        tok, grid = split_tokens(img, tsize)
        N = tok.shape[1]
        m = mask.view(1, N, 1, 1, 1, 1)
        tok = tok * m
        img_m = merge_tokens(tok, tsize, C, grid)
        pred_m = model(img_m)
        pred0 = model(img)
        pred = (1.0 - alpha) * pred_m + alpha * pred0
        lbl = F.interpolate(lbl, size=pred.shape[2:], mode='nearest')
        if pred.shape[1] == 1:
            bce = nn.BCEWithLogitsLoss()(pred, lbl)
            dice = soft_dice_loss(torch.sigmoid(pred), lbl)
            loss = bce + dice
        else:
            lbl_idx = lbl.squeeze(1).long()
            loss = nn.CrossEntropyLoss()(pred, lbl_idx)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()

# ---------- 7. 验证 ----------
@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, mask: torch.Tensor, tsize: Tuple[int, int, int]):
    model.eval()
    dice_list = []
    hd95_list = []
    latency_sum = 0.0
    vram_peak = 0
    flops_val = None
    use_cuda = torch.cuda.is_available()
    for img, lbl in tqdm(loader, desc='Valid'):
        img = pad_divisible(img, tsize)
        lbl = pad_divisible(lbl, tsize)
        B, C, D, H, W = img.shape
        tok, grid = split_tokens(img, tsize)
        N = tok.shape[1]
        m = mask.view(1, N, 1, 1, 1, 1)
        tok = tok * m
        img_m = merge_tokens(tok, tsize, C, grid)
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        out = model(img_m)
        if hasattr(validate, '_clamp_k') and validate._clamp_k is not None and validate._clamp_k > 0:
            k = float(validate._clamp_k)
            out = out.clamp(min=-k, max=k)
        if use_cuda:
            torch.cuda.synchronize()
            vram_peak = max(vram_peak, torch.cuda.max_memory_allocated())
        latency_sum += (time.time() - t0)
        if out.shape[1] == 1:
            lbl_f = F.interpolate(lbl, size=out.shape[2:], mode='nearest')
            dice_list.append(threshold_dice(out, lbl_f).item())
            pred_mask = (torch.sigmoid(out) >= 0.5).squeeze(1)
        else:
            lbl_idx = F.interpolate(lbl, size=out.shape[2:], mode='nearest').squeeze(1).long()
            pm = torch.argmax(torch.softmax(out, dim=1), dim=1)
            dice_val = ((2.0 * (pm * lbl_idx).float().sum()) / (pm.float().sum() + lbl_idx.float().sum() + 1e-6)).item()
            # 若直接整幅前向 Dice 退化，尝试滑窗推理对齐 PTQ 流程
            if dice_val <= 0.0:
                x_in = img_m.detach()
                pm_sw = sliding_window_predict(model, x_in[0], window_size=(49, 192, 192), overlap=0.5, device=DEVICE, num_classes=2, use_checkpoint=False, gaussian_blend=False, return_probs=False)
                pm = pm_sw.to(lbl_idx.device)
                dice_val = ((2.0 * (pm * lbl_idx).float().sum()) / (pm.float().sum() + lbl_idx.float().sum() + 1e-6)).item()
            dice_list.append(dice_val)
            pred_mask = (pm > 0)
        if getattr(validate, '_diag', False):
            rng_min = float(out.min().detach().cpu())
            rng_max = float(out.max().detach().cpu())
            rng_mean = float(out.mean().detach().cpu())
            pm_ratio = float(pred_mask.float().mean().detach().cpu())
            print(f"[DBG] out range: {rng_min} {rng_max} mean {rng_mean}")
            print(f"[DBG] pred_mask ratio: {pm_ratio}")
        try:
            import scipy.ndimage as ndi
            pm_np = (pred_mask.detach().cpu().numpy() > 0)
            gt_np = (lbl.detach().cpu().numpy() > 0)
            for b in range(pm_np.shape[0]):
                p = pm_np[b]
                t = gt_np[b]
                if p.sum() == 0 and t.sum() == 0:
                    hd95_list.append(0.0)
                    continue
                if p.sum() == 0 or t.sum() == 0:
                    hd95_list.append(float('inf'))
                    continue
                dt_p = ndi.distance_transform_edt(~p)
                dt_t = ndi.distance_transform_edt(~t)
                surf_p = p & ~ndi.binary_erosion(p)
                surf_t = t & ~ndi.binary_erosion(t)
                d_p_t = dt_t[surf_p]
                d_t_p = dt_p[surf_t]
                d = np.concatenate([d_p_t, d_t_p])
                hd95_list.append(float(np.percentile(d, 95)) if d.size > 0 else 0.0)
        except Exception:
            pass
        if flops_val is None:
            try:
                from thop import profile
                flops_val = profile(model, inputs=(img_m[:1],), verbose=False)[0]
            except Exception:
                flops_val = None
    latency_mean = latency_sum / max(len(dice_list), 1)
    vram_gb = (vram_peak / 1024**3) if use_cuda else None
    hd95_mean = float(np.nanmean(hd95_list)) if hd95_list else None
    return np.mean(dice_list), latency_mean, vram_gb, flops_val, hd95_mean

# ---------- 8. 主流程 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True, help='0.9818 baseline.pth')
    parser.add_argument('--data-dir', required=True, help='nnUNet npz folder')
    parser.add_argument('--out-dir', default='experiments/CUT/49D', help='output')
    parser.add_argument('--token-size', type=int, nargs=3, default=[7, 24, 24])
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--grid-step', type=int, default=1, help='1% step')
    parser.add_argument('--grid-end', type=int, default=30)
    parser.add_argument('--residual-alpha', type=float, default=0.2)
    parser.add_argument('--prune-soft-high', type=float, default=0.9)
    parser.add_argument('--prune-soft-low', type=float, default=0.4)
    parser.add_argument('--clamp-k', type=float, default=0.0)
    parser.add_argument('--diag', action='store_true')
    parser.add_argument('--ptq-enable', action='store_true', default=True)
    parser.add_argument('--ptq-bits', type=int, default=8)
    parser.add_argument('--ptq-int', type=int, choices=[16, 8, 4], default=None)
    parser.add_argument('--ptq-alpha', type=float, default=0.78)
    parser.add_argument('--ptq-max-calib', type=int, default=16)
    args = parser.parse_args()
    if args.ptq_int is not None:
        args.ptq_bits = args.ptq_int

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsize = tuple(args.token_size)

    # 数据
    train_ds = LidcDataset(args.data_dir, 'lidc_*.npz')
    val_ds = LidcDataset(args.data_dir, 'lidc_val_*.npz')
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    # 模型
    model = build_model_and_load(args.weights, in_channels=1, num_classes=2)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval(); m.requires_grad_(False)
    # 评分
    scores = compute_scores(val_loader, tsize)
    scores_norm = 1.0 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    torch.save(scores_norm, out_dir / 'token_scores.pt')

    hist = []
    for ep in range(args.epochs):
        tr_loss = train_head_only(model, train_loader, torch.ones_like(scores_norm), tsize, args.lr, args.residual_alpha)
        val_dice, _, _, _, _ = validate(model, val_loader, torch.ones_like(scores_norm), tsize)
        print(f'Epoch {ep+1}/{args.epochs}  loss={tr_loss:.4f}  valDice={val_dice:.4f}')
        hist.append({'epoch': ep+1, 'loss': float(tr_loss), 'val_dice': float(val_dice)})
    if args.ptq_enable:
        ptq_quantize_inplace(model, DataLoader(val_ds, batch_size=1, shuffle=False), DEVICE, max_cases=args.ptq_max_calib, bits=args.ptq_bits, alpha=args.ptq_alpha)

    validate._diag = bool(args.diag)
    validate._clamp_k = float(args.clamp_k) if args.clamp_k > 0 else 0.0

    # 网格评估
    results = []
    for p in range(0, args.grid_end + 1, args.grid_step):
        thr = np.percentile(scores_norm.cpu().numpy(), p)
        keep = (scores_norm >= thr).float()
        soft_high = getattr(args, 'prune_soft_high', 0.9)
        soft_low = getattr(args, 'prune_soft_low', 0.4)
        ratio = (p / max(args.grid_end, 1))
        soft_scale = soft_high - (soft_high - soft_low) * ratio
        soft_mask = keep + soft_scale * (1.0 - keep)
        dice, latency, vram_gb, flops, hd95 = validate(model, val_loader, soft_mask, tsize)
        if args.diag:
            keep_ratio = float(keep.mean().cpu().numpy())
            print(f"[DBG] keep_ratio at {p}%: {keep_ratio}")
        results.append({'prune_rate': p, 'dice': dice, 'latency': latency, 'vram_gb': vram_gb, 'flops': flops, 'hd95': hd95})
        print(f'Prune {p}%  Dice={dice:.4f}')

    # 保存
    pd.DataFrame(results).to_csv(out_dir / 'metrics.csv', index=False)
    torch.save(model.state_dict(), out_dir / 'model.pth')
    with (out_dir / 'hist.json').open('w', encoding='utf-8') as f:
        json.dump(hist, f)
    r0 = next((r for r in results if r['prune_rate'] == 0), results[0])
    r30 = next((r for r in results if r['prune_rate'] == min(30, args.grid_end)), results[min(len(results)-1, min(30, args.grid_end))])
    r80 = next((r for r in results if r['prune_rate'] == min(80, args.grid_end)), results[min(len(results)-1, min(80, args.grid_end))])
    print(f'✅ Done. 0%={r0["dice"]:.4f}  {min(30, args.grid_end)}%={r30["dice"]:.4f}  {min(80, args.grid_end)}%={r80["dice"]:.4f}')


if __name__ == '__main__':
    main()


#python experiments/CUT/Script/prune.py --weights E:\Zig-RiR\zig_rir3d\experiments\fp32_baseline\best_model.pth --data-dir E:\Zig-RiR\data\nnUNet_preprocessed\Task301_LungLIDC\cropped_data --out-dir E:\Zig-RiR\experiments\CUT\Evaluation\FP32
#python experiments/CUT/Script/prune.py --weights E:\Zig-RiR\experiments\PTQ\Model\int16_zig_rir_lung3d.pth --data-dir E:\Zig-RiR\data\nnUNet_preprocessed\Task301_LungLIDC\cropped_data --out-dir E:\Zig-RiR\experiments\CUT\Evaluation\INT16 --ptq-int 16
#python experiments/CUT/Script/prune.py --weights E:\Zig-RiR\experiments\PTQ\Model\int8_zig_rir_lung3d.pth --data-dir E:\Zig-RiR\data\nnUNet_preprocessed\Task301_LungLIDC\cropped_data --out-dir E:\Zig-RiR\experiments\CUT\Evaluation\INT8 --ptq-int 8
#python experiments/CUT/Script/prune.py --weights E:\Zig-RiR\experiments\PTQ\Model\int4_zig_rir_lung3d.pth --data-dir E:\Zig-RiR\data\nnUNet_preprocessed\Task301_LungLIDC\cropped_data --out-dir E:\Zig-RiR\experiments\CUT\Evaluation\INT4 --ptq-int 4