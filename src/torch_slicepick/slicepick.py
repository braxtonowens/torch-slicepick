"""Torch-accelerated slice picking from tomograms (NumPy volumes).

This module's primary output is the best slice index (z) from a [D, H, W] volume.
Convenience helpers are provided to return the slice array when desired.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

def _get_device(device: str | None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(device)


def _as_torch(x: np.ndarray | torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x
    else:
        t = torch.as_tensor(x)
    if t.dtype != dtype:
        t = t.to(dtype=dtype)
    if t.device != device:
        t = t.to(device=device)
    return t


def _quantile_approx(x: torch.Tensor, q: float, max_samples: int = 5_000_000) -> torch.Tensor:
    x = x.reshape(-1)
    n = x.numel()
    if n <= max_samples:
        return torch.quantile(x, q)
    stride = max(1, n // max_samples)
    xs = x[::stride]
    return torch.quantile(xs, q)


def _otsu_threshold_uint8(im8: torch.Tensor) -> int:
    x = im8.reshape(-1).to(torch.int64)
    hist = torch.bincount(x, minlength=256).to(torch.float32)
    total = hist.sum()
    if total.item() == 0:
        return 0

    prob = hist / total
    omega = torch.cumsum(prob, dim=0)
    mu = torch.cumsum(prob * torch.arange(256, device=im8.device, dtype=torch.float32), dim=0)
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    denom = torch.where(denom > 0, denom, torch.tensor(1.0, device=im8.device))
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    return int(torch.argmax(sigma_b2).item())


def _entropy_8bit(im8: torch.Tensor) -> float:
    x = im8.reshape(-1).to(torch.int64)
    hist = torch.bincount(x, minlength=256).to(torch.float32)
    total = hist.sum()
    if total.item() == 0:
        return 0.0
    p = hist / total
    p = p[p > 0]
    return float((-(p * torch.log2(p))).sum().item())


def _lap_var(gray32: torch.Tensor) -> float:
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=gray32.device, dtype=gray32.dtype).view(1, 1, 3, 3)
    x = gray32.view(1, 1, gray32.shape[0], gray32.shape[1])
    lap = F.conv2d(x, k, padding=1)
    return float(lap.var(unbiased=False).item())


def _edge_density(gray32: torch.Tensor) -> float:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=gray32.device, dtype=gray32.dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=gray32.device, dtype=gray32.dtype).view(1, 1, 3, 3)
    x = gray32.view(1, 1, gray32.shape[0], gray32.shape[1])
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy).squeeze(0).squeeze(0)
    mmax = mag.max().clamp_min(1e-6)
    mag8 = torch.clamp(mag / mmax * 255.0, 0.0, 255.0).to(torch.uint8)
    th = _otsu_threshold_uint8(mag8)
    return float((mag8 >= th).to(torch.float32).mean().item())


def _robust_minmax_normalize(values: torch.Tensor, p_lo: float = 5, p_hi: float = 95) -> torch.Tensor:
    lo = torch.quantile(values, float(p_lo) / 100.0)
    hi = torch.quantile(values, float(p_hi) / 100.0)
    denom = torch.where(hi > lo, hi - lo, torch.tensor(1.0, device=values.device, dtype=values.dtype))
    return torch.clamp((values - lo) / denom, 0.0, 1.0)


def _pool_mean(stack: torch.Tensor) -> torch.Tensor:
    return stack.mean(dim=0)


def pick_slice_index_from_volume(
    volume: np.ndarray,
    *,
    device: str | None = "auto",
    thickness: int = 4,
    alpha: float = 0.3,
    beta: float = 0.5,
    gamma: float = 0.2,
    center_halfwidth_frac: float = 1 / 3,
    refine_within_best: bool = True,
) -> int:
    """Return the best slice index (z) from a [D,H,W] volume."""
    if volume.ndim != 3:
        raise ValueError(f"Expected volume with shape [D,H,W], got {volume.shape}")
    if thickness <= 0:
        raise ValueError("thickness must be > 0")

    D = int(volume.shape[0])
    K = int(np.ceil(D / thickness))
    slab_bounds: list[tuple[int, int]] = []
    centers: list[float] = []
    for k in range(K):
        z0 = k * thickness
        z1 = min((k + 1) * thickness, D)
        slab_bounds.append((z0, z1))
        centers.append((z0 + z1 - 1) / 2.0)

    dev = _get_device(device)
    vol32 = _as_torch(volume, dev, torch.float32)

    # 8-bit volume for entropy (approx global 1–99% scaling)
    if volume.dtype == np.uint8:
        vol8 = _as_torch(volume, dev, torch.uint8)
    else:
        vmin = _quantile_approx(vol32, 0.01)
        vmax = _quantile_approx(vol32, 0.99)
        denom = (vmax - vmin).clamp_min(1e-6)
        vol8 = torch.clamp((vol32 - vmin) / denom * 255.0, 0.0, 255.0).to(torch.uint8)

    Hs: list[float] = []
    Ls: list[float] = []
    Es: list[float] = []

    for (z0, z1) in slab_bounds:
        slab8 = vol8[z0:z1]
        slab32 = vol32[z0:z1]

        # mean pooling only
        pooled8f = _pool_mean(slab8.to(torch.float32))
        pooled8 = torch.clamp(pooled8f.round(), 0.0, 255.0).to(torch.uint8)
        pooled32 = _pool_mean(slab32).to(torch.float32)

        Hs.append(_entropy_8bit(pooled8))
        Ls.append(_lap_var(pooled32))
        Es.append(_edge_density(pooled32))

    Hs_t = torch.tensor(Hs, device=dev, dtype=torch.float32) / 8.0
    Ls_t = _robust_minmax_normalize(torch.tensor(Ls, device=dev, dtype=torch.float32))
    Es_t = _robust_minmax_normalize(torch.tensor(Es, device=dev, dtype=torch.float32))
    base = alpha * Hs_t + beta * Ls_t + gamma * Es_t

    # middleness prior (linear ramp with hard cutoff)
    z_center = (D - 1) / 2.0
    h = max(1.0, D * center_halfwidth_frac)
    d = torch.abs(torch.tensor(centers, device=dev, dtype=torch.float32) - float(z_center))
    W = torch.clamp(1.0 - (d / float(h)), 0.0, 1.0)
    slab_scores_t = base * W

    if refine_within_best:
        k_best = int(torch.argmax(slab_scores_t).item())
        z0, z1 = slab_bounds[k_best]
        H2: list[float] = []
        L2: list[float] = []
        E2: list[float] = []
        for z in range(z0, z1):
            H2.append(_entropy_8bit(vol8[z]))
            L2.append(_lap_var(vol32[z]))
            E2.append(_edge_density(vol32[z]))
        H2_t = torch.tensor(H2, device=dev, dtype=torch.float32) / 8.0
        L2_t = _robust_minmax_normalize(torch.tensor(L2, device=dev, dtype=torch.float32))
        E2_t = _robust_minmax_normalize(torch.tensor(E2, device=dev, dtype=torch.float32))
        score_local = alpha * H2_t + beta * L2_t + gamma * E2_t
        best_slice_idx = z0 + int(torch.argmax(score_local).item())
    else:
        # Approximate best slice as the center slice of the best slab
        k_best = int(torch.argmax(slab_scores_t).item())
        z0, z1 = slab_bounds[k_best]
        best_slice_idx = (z0 + z1) // 2

    return int(best_slice_idx)


def pick_slice_index(path_to_numpy_array: str | Path, *, device: str | None = "auto") -> int:
    """
    Load a .npy tomogram from disk and return the best slice index (z).
    """
    path = Path(path_to_numpy_array)
    vol = np.load(path, allow_pickle=False)
    if not isinstance(vol, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray in {path}, got {type(vol)}")
    return pick_slice_index_from_volume(vol, device=device)


def extract_slice_from_volume(
    volume: np.ndarray,
    *,
    device: str | None = "auto",
    thickness: int = 4,
    alpha: float = 0.3,
    beta: float = 0.5,
    gamma: float = 0.2,
    center_halfwidth_frac: float = 1 / 3,
    refine_within_best: bool = True,
) -> np.ndarray:
    """Return the best slice array from a [D,H,W] volume."""
    z = pick_slice_index_from_volume(
        volume,
        device=device,
        thickness=thickness,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        center_halfwidth_frac=center_halfwidth_frac,
        refine_within_best=refine_within_best,
    )
    return volume[z]


def extract_slice(path_to_numpy_array: str | Path, *, device: str | None = "auto") -> np.ndarray:
    """Load a .npy tomogram from disk and return the best slice array."""
    path = Path(path_to_numpy_array)
    vol = np.load(path, allow_pickle=False)
    if not isinstance(vol, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray in {path}, got {type(vol)}")
    z = pick_slice_index_from_volume(vol, device=device)
    return vol[z]


# Backwards-compatible aliases (kept for now; prefer the new names above).
get_slice_from_volume = extract_slice_from_volume
get_slice = extract_slice
