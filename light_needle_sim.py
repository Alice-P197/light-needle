#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
light_needle_sim.py
===================

相位元件产生"光针"（轴向长焦线 / Bessel 型光束）的标量近轴仿真。

模型与假设
----------
- 标量、近轴、旋转对称；忽略偏振与矢量衍射效应。
- 入射为高斯光束，相位元件位于 z = 0，r <= R 内为纯相位（透过率 1）。
- 柱坐标 Fresnel 衍射积分（J0 核）：

      E(r,z) = k/(i z) * exp(i k z) * exp(i k r^2/(2 z))
               * ∫_0^R E0(r') * exp(i k r'^2/(2 z)) * J0(k r r'/z) * r' dr'

- 相位设计：局部会聚角 theta(r) 在若干径向节点间线性插值，

      phi(r) = -k * ∫_0^r theta(r') dr'

  theta 节点用 L-BFGS-B 最小化平顶区轴向强度的相对标准差得到，
  初值为均匀轴锥 theta = 0.02。theta > 0 保证光线会聚，同时避免
  中心零频（未衍射）分量造成的轴向干涉条纹。

依赖
----
numpy, scipy, matplotlib
测试版本：Python 3.14.2 / numpy 2.4.1 / scipy 1.17.0 / matplotlib 3.10.8

用法
----
    python light_needle_sim.py
    python light_needle_sim.py --wavelength-nm 532 --flat-start-mm 20 --flat-end-mm 34
    python light_needle_sim.py --reoptimize

产物默认写入脚本同目录的 results/。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# 保证中文路径/摘要以 UTF-8 输出（Windows 控制台默认编码可能不是 UTF-8）
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import minimize
from scipy.special import j0


# ---------------------------------------------------------------------------
# 数值核心
# ---------------------------------------------------------------------------

def axial_field(z: np.ndarray, r: np.ndarray, E0: np.ndarray, k: float) -> np.ndarray:
    """轴上的复振幅 E(0,z)；对每个 z 做一维径向积分（J0(0)=1）。"""
    U = np.empty(z.size, dtype=complex)
    for i, zi in enumerate(z):
        integrand = E0 * np.exp(1j * k * r**2 / (2.0 * zi)) * r
        U[i] = k / (1j * zi) * np.exp(1j * k * zi) * trapezoid(integrand, r)
    return U


def transverse_field(z: float, x_out: np.ndarray, r: np.ndarray,
                     E0: np.ndarray, k: float) -> np.ndarray:
    """给定 z 处、径向坐标 x_out (>=0) 上的复振幅。"""
    J = j0(k / z * np.outer(x_out, r))
    integrand = E0 * np.exp(1j * k * r**2 / (2.0 * z)) * r
    U = (k / (1j * z) * np.exp(1j * k * z)
         * np.exp(1j * k * x_out**2 / (2.0 * z))
         * trapezoid(J * integrand[None, :], r, axis=1))
    return U


def xz_intensity(r: np.ndarray, E0: np.ndarray, k: float,
                 z_values: np.ndarray, x_values: np.ndarray) -> np.ndarray:
    """计算 I(x,z)，x>=0 一侧，形状 (n_z, n_x)。"""
    I = np.empty((z_values.size, x_values.size), dtype=float)
    for i, zi in enumerate(z_values):
        J = j0(k / zi * np.outer(x_values, r))
        integrand = E0 * np.exp(1j * k * r**2 / (2.0 * zi)) * r
        U = (k / (1j * zi) * np.exp(1j * k * zi)
             * np.exp(1j * k * x_values**2 / (2.0 * zi))
             * trapezoid(J * integrand[None, :], r, axis=1))
        I[i] = np.abs(U) ** 2
    return I


def fwhm_from_profile(x: np.ndarray, I: np.ndarray) -> float | None:
    """由 x>=0 的单侧剖面估计 FWHM（关于 x=0 对称）。"""
    if I.size < 3 or I[0] <= 0:
        return None
    half = 0.5 * I[0]
    below = np.where(I < half)[0]
    if below.size == 0:
        return None
    j = int(below[0])
    if j == 0:
        return None
    # 在 I[j-1] 与 I[j] 之间线性插值
    x_half = np.interp(half, [I[j], I[j - 1]], [x[j], x[j - 1]])
    return float(2.0 * x_half)


def first_sidelobe_ratio(x: np.ndarray, I: np.ndarray, fwhm: float | None) -> float | None:
    """中心瓣之外第一个旁瓣峰值与主峰之比。"""
    if fwhm is None:
        return None
    d = np.diff(I)
    # 第一个由降转升的局部极小点
    idx = np.where((d[:-1] < 0) & (d[1:] > 0))[0] + 1
    if idx.size == 0:
        return None
    i_min = int(idx[0])
    if x[i_min] < 0.5 * fwhm:
        return None
    return float(I[i_min:].max() / I[0])


# ---------------------------------------------------------------------------
# 相位设计：优化局部轴锥角
# ---------------------------------------------------------------------------

def optimize_theta_nodes(
    r_opt: np.ndarray,
    A_opt: np.ndarray,
    z_opt: np.ndarray,
    window: np.ndarray,
    k: float,
    node_r: np.ndarray,
    theta_init: float,
    maxiter: int,
) -> tuple[np.ndarray, float, bool, str]:
    """最小化平顶区轴向强度的相对标准差，返回 theta 节点。"""
    K = np.exp(1j * k * r_opt[None, :] ** 2 / (2.0 * z_opt[:, None]))
    pref = k / (1j * z_opt) * np.exp(1j * k * z_opt)

    def intensity(theta_nodes: np.ndarray) -> np.ndarray | None:
        theta = np.interp(r_opt, node_r, theta_nodes)
        if np.any(theta <= 2.0e-3):
            return None
        phi = -k * cumulative_trapezoid(theta, r_opt, initial=0.0)
        E = A_opt * np.exp(1j * phi) * r_opt
        U = pref * trapezoid(K * E[None, :], r_opt, axis=1)
        return np.abs(U) ** 2

    def cost(x: np.ndarray) -> float:
        I = intensity(x)
        if I is None:
            return 1.0e9
        Iw = I[window]
        mean = float(Iw.mean())
        if mean <= 0:
            return 1.0e9
        c = float(np.std(Iw) / mean)
        # 轻量正则：节点二阶差分平滑 + 不偏离初始轴锥太远
        c += 1.0e-4 * float(np.sum(np.diff(x, 2) ** 2)) / theta_init**2
        c += 1.0e-3 * float(np.mean((x / theta_init - 1.0) ** 2))
        return c

    x0 = np.full(node_r.size, theta_init)
    c0 = cost(x0)
    res = minimize(
        cost,
        x0,
        method="L-BFGS-B",
        bounds=[(0.008, 0.040)] * node_r.size,
        options={"maxiter": maxiter, "ftol": 1.0e-11},
    )
    x_best = res.x if (res.fun < c0) else x0
    return x_best, float(cost(x_best)), bool(res.success), str(res.message)


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

def _style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def plot_xz(z: np.ndarray, x: np.ndarray, I_xz: np.ndarray,
            flat_start: float, flat_end: float, ripple_pv: float,
            path: Path) -> None:
    I = I_xz / I_xz.max()
    I_full = np.concatenate([I[:, ::-1], I[:, 1:]], axis=1)
    x_full = np.concatenate([-x[::-1], x[1:]])

    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    im = ax.imshow(
        I_full.T,
        origin="lower",
        aspect="auto",
        extent=[z[0] * 1e3, z[-1] * 1e3, x_full[0] * 1e6, x_full[-1] * 1e6],
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax.axvline(flat_start * 1e3, color="white", lw=0.9, ls="--", alpha=0.85)
    ax.axvline(flat_end * 1e3, color="white", lw=0.9, ls="--", alpha=0.85)
    ax.text(0.5 * (flat_start + flat_end) * 1e3, 0.92 * x_full[-1] * 1e6,
            "flat-top window", color="white", ha="center", va="top", fontsize=9)
    ax.text(0.02, 0.96, f"PV ripple {ripple_pv:.1f}%",
            transform=ax.transAxes, color="white", va="top", fontsize=9)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("x (µm)")
    ax.set_title("Light needle: normalized |E(x,z)|²")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("normalized intensity")
    fig.savefig(path)
    plt.close(fig)


def plot_profiles(z_ax: np.ndarray, I_ax: np.ndarray,
                  flat_start: float, flat_end: float,
                  x_t: np.ndarray, I_t: np.ndarray,
                  fwhm: float | None, z_center: float,
                  ripple_pv: float, ripple_std: float,
                  path: Path) -> None:
    win = (z_ax >= flat_start) & (z_ax <= flat_end)
    mean = I_ax[win].mean()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    ax1.plot(z_ax * 1e3, I_ax / mean, color="#2a6fdb", lw=1.6)
    ax1.axvspan(flat_start * 1e3, flat_end * 1e3, color="#f0a35e", alpha=0.18, lw=0)
    ax1.axhline(1.0, color="0.35", lw=0.8, ls="--")
    ax1.set_xlim(z_ax[0] * 1e3, z_ax[-1] * 1e3)
    ax1.set_xlabel("z (mm)")
    ax1.set_ylabel("on-axis intensity / mean")
    ax1.set_title("Axial intensity at x = 0")
    ax1.text(0.03, 0.95,
             f"flat window {flat_start * 1e3:.0f}–{flat_end * 1e3:.0f} mm\n"
             f"PV ripple {ripple_pv:.1f}%  |  std {ripple_std:.1f}%",
             transform=ax1.transAxes, va="top", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

    ax2.plot(x_t * 1e6, I_t / I_t[0], color="#2a6fdb", lw=1.6)
    ax2.axhline(0.5, color="0.35", lw=0.8, ls=":")
    if fwhm is not None:
        ax2.annotate(
            "",
            xy=(-fwhm / 2 * 1e6, 0.52),
            xytext=(fwhm / 2 * 1e6, 0.52),
            arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.9),
        )
        ax2.text(0.0, 0.57, f"FWHM {fwhm * 1e6:.1f} µm",
                 ha="center", va="bottom", fontsize=9)
    ax2.set_xlim(-x_t[-1] * 1e6, x_t[-1] * 1e6)
    ax2.set_xlabel("x (µm)")
    ax2.set_ylabel("normalized intensity")
    ax2.set_title(f"Transverse profile at z = {z_center:.0f} mm")
    fig.savefig(path)
    plt.close(fig)


def plot_phase(r: np.ndarray, phi: np.ndarray, R: float, path: Path,
               n_grid: int = 901) -> None:
    cmap = plt.get_cmap("twilight").copy()
    cmap.set_bad("white")

    def phase_map(x_half: float, n: int) -> np.ndarray:
        xg = np.linspace(-x_half, x_half, n)
        X, Y = np.meshgrid(xg, xg)
        Rg = np.hypot(X, Y)
        wrapped = np.full_like(Rg, np.nan)
        inside = Rg <= R
        wrapped[inside] = np.interp(
            Rg[inside], r, np.mod(phi, 2.0 * np.pi)
        )
        return wrapped

    fig = plt.figure(figsize=(10.8, 7.3))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.15, 0.85],
        hspace=0.38, wspace=0.28,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    im = ax1.imshow(
        np.ma.masked_invalid(phase_map(R, n_grid)),
        extent=[-R * 1e3, R * 1e3, -R * 1e3, R * 1e3],
        origin="lower",
        cmap=cmap,
        vmin=0.0,
        vmax=2.0 * np.pi,
        interpolation="nearest",
    )
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title("Wrapped phase (full aperture)")
    ax1.grid(False)

    zoom = 0.45e-3
    ax1.add_patch(Rectangle(
        (-zoom * 1e3, -zoom * 1e3), 2 * zoom * 1e3, 2 * zoom * 1e3,
        fill=False, ec="cyan", lw=0.9,
    ))
    ax2.imshow(
        np.ma.masked_invalid(phase_map(zoom, 501)),
        extent=[-zoom * 1e3, zoom * 1e3, -zoom * 1e3, zoom * 1e3],
        origin="lower",
        cmap=cmap,
        vmin=0.0,
        vmax=2.0 * np.pi,
        interpolation="nearest",
    )
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("Center zoom (±0.45 mm)")
    ax2.grid(False)

    cb = fig.colorbar(
        im, ax=[ax1, ax2], location="right",
        shrink=0.92, pad=0.02,
    )
    cb.set_label("phase (rad, mod 2π)")

    ax3.plot(r * 1e3, -phi / (2.0 * np.pi), color="#2a6fdb", lw=1.6)
    ax3.set_xlabel("r (mm)")
    ax3.set_ylabel("unwrapped OPD (waves)")
    ax3.set_title("Radial phase profile")
    ax3.text(0.03, 0.95,
             f"max OPD = {-phi[-1] / (2.0 * np.pi):.1f} waves",
             transform=ax3.transAxes, va="top", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Scalar paraxial simulation of a phase-only element "
                    "generating a flat-top light needle."
    )
    p.add_argument("--wavelength-nm", type=float, default=632.8)
    p.add_argument("--element-radius-mm", type=float, default=2.0)
    p.add_argument("--waist-mm", type=float, default=1.0)
    p.add_argument("--z-min-mm", type=float, default=10.0)
    p.add_argument("--z-max-mm", type=float, default=45.0)
    p.add_argument("--flat-start-mm", type=float, default=18.0)
    p.add_argument("--flat-end-mm", type=float, default=32.0)
    p.add_argument("--x-max-um", type=float, default=50.0)
    p.add_argument("--n-theta-nodes", type=int, default=8)
    p.add_argument("--theta-init", type=float, default=0.02)
    p.add_argument("--maxiter", type=int, default=200)
    p.add_argument("--nr-opt", type=int, default=4096)
    p.add_argument("--nz-opt", type=int, default=161)
    p.add_argument("--nr", type=int, default=8192)
    p.add_argument("--nr-xz", type=int, default=4096)
    p.add_argument("--nz", type=int, default=241)
    p.add_argument("--nx", type=int, default=161)
    p.add_argument("--nz-axial", type=int, default=1201)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--reoptimize", action="store_true")
    return p.parse_args()


def params_for_cache(a: argparse.Namespace) -> dict:
    return {
        "wavelength_nm": float(a.wavelength_nm),
        "element_radius_mm": float(a.element_radius_mm),
        "waist_mm": float(a.waist_mm),
        "z_min_mm": float(a.z_min_mm),
        "z_max_mm": float(a.z_max_mm),
        "flat_start_mm": float(a.flat_start_mm),
        "flat_end_mm": float(a.flat_end_mm),
        "n_theta_nodes": int(a.n_theta_nodes),
        "theta_init": float(a.theta_init),
        "nr_opt": int(a.nr_opt),
        "nz_opt": int(a.nz_opt),
        "maxiter": int(a.maxiter),
    }


def load_cached_design(path: Path, expected: dict) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    stored = data.get("params", {})
    if set(stored) != set(expected):
        return None
    for key, value in expected.items():
        if not np.isclose(float(stored[key]), float(value), rtol=0.0, atol=1e-12):
            return None
    if "theta_nodes_rad" not in data or "node_radii_m" not in data:
        return None
    return data


def main() -> int:
    t_start = time.perf_counter()
    args = parse_args()

    if not (args.z_min_mm < args.flat_start_mm < args.flat_end_mm < args.z_max_mm):
        raise SystemExit("必须满足 z_min < flat_start < flat_end < z_max")
    if args.wavelength_nm <= 0 or args.element_radius_mm <= 0 or args.waist_mm <= 0:
        raise SystemExit("波长、元件半径、腰斑必须为正")
    if args.n_theta_nodes < 4:
        raise SystemExit("n-theta-nodes 至少为 4")

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "results"
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lam = args.wavelength_nm * 1e-9
    k = 2.0 * np.pi / lam
    R = args.element_radius_mm * 1e-3
    w = args.waist_mm * 1e-3
    z_min = args.z_min_mm * 1e-3
    z_max = args.z_max_mm * 1e-3
    flat_start = args.flat_start_mm * 1e-3
    flat_end = args.flat_end_mm * 1e-3

    node_r = np.linspace(0.0, R, args.n_theta_nodes)
    cache_path = out_dir / "phase_design.json"
    params = params_for_cache(args)

    design = None
    if not args.reoptimize:
        design = load_cached_design(cache_path, params)

    if design is None:
        print("[design] optimizing local axicon angle ...", file=sys.stderr)
        r_opt = np.linspace(0.0, R, args.nr_opt)
        A_opt = np.exp(-(r_opt / w) ** 2)
        z_opt = np.linspace(z_min, z_max, args.nz_opt)
        win_opt = (z_opt >= flat_start) & (z_opt <= flat_end)
        theta_nodes, cost, ok, message = optimize_theta_nodes(
            r_opt, A_opt, z_opt, win_opt, k, node_r,
            args.theta_init, args.maxiter,
        )
        if not ok:
            print(f"[design] warning: optimizer: {message}", file=sys.stderr)
        print(f"[design] cost = {cost:.6g}", file=sys.stderr)
        design = {
            "params": params,
            "node_radii_m": node_r.tolist(),
            "theta_nodes_rad": theta_nodes.tolist(),
            "cost": float(cost),
            "optimizer_success": bool(ok),
            "optimizer_message": message,
        }
        cache_path.write_text(
            json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        print("[design] loaded cached phase design", file=sys.stderr)

    theta_nodes = np.asarray(design["theta_nodes_rad"], dtype=float)

    # ---- 细网格：轴向剖面与横向剖面 ----
    r = np.linspace(0.0, R, args.nr)
    A = np.exp(-(r / w) ** 2)
    theta = np.interp(r, node_r, theta_nodes)
    phi = -k * cumulative_trapezoid(theta, r, initial=0.0)
    E0 = A * np.exp(1j * phi)

    z_ax = np.linspace(z_min, z_max, args.nz_axial)
    U_ax = axial_field(z_ax, r, E0, k)
    I_ax = np.abs(U_ax) ** 2

    win = (z_ax >= flat_start) & (z_ax <= flat_end)
    Iw = I_ax[win]
    axial_mean = float(Iw.mean())
    ripple_pv = float((Iw.max() - Iw.min()) / axial_mean)
    ripple_std = float(Iw.std() / axial_mean)
    min_over_max = float(Iw.min() / Iw.max())

    z_center = 0.5 * (flat_start + flat_end)
    x_t = np.linspace(0.0, args.x_max_um * 1e-6, args.nx)
    I_t_mid = np.abs(transverse_field(z_center, x_t, r, E0, k)) ** 2
    fwhm_mid = fwhm_from_profile(x_t, I_t_mid)
    sidelobe = first_sidelobe_ratio(x_t, I_t_mid, fwhm_mid)

    fwhm_samples = {}
    for zc in (flat_start, z_center, flat_end):
        I_zc = np.abs(transverse_field(zc, x_t, r, E0, k)) ** 2
        fwhm_samples[f"{zc * 1e3:.0f}"] = fwhm_from_profile(x_t, I_zc)

    # ---- xz 强度图（较粗网格即可，仅用于可视化）----
    print("[sim] computing xz intensity map ...", file=sys.stderr)
    r_xz = np.linspace(0.0, R, args.nr_xz)
    A_xz = np.exp(-(r_xz / w) ** 2)
    theta_xz = np.interp(r_xz, node_r, theta_nodes)
    phi_xz = -k * cumulative_trapezoid(theta_xz, r_xz, initial=0.0)
    E0_xz = A_xz * np.exp(1j * phi_xz)
    z_xz = np.linspace(z_min, z_max, args.nz)
    x_xz = np.linspace(0.0, args.x_max_um * 1e-6, args.nx)
    I_xz = xz_intensity(r_xz, E0_xz, k, z_xz, x_xz)

    # ---- 图 ----
    _style()
    fig_xz = out_dir / "fig1_xz_intensity.png"
    fig_prof = out_dir / "fig2_profiles.png"
    fig_phase = out_dir / "fig3_phase_element.png"

    plot_xz(z_xz, x_xz, I_xz, flat_start, flat_end,
            ripple_pv * 100.0, fig_xz)
    plot_profiles(z_ax, I_ax, flat_start, flat_end,
                  x_t, I_t_mid, fwhm_mid, z_center * 1e3,
                  ripple_pv * 100.0, ripple_std * 100.0, fig_prof)
    plot_phase(r, phi, R, fig_phase)

    # ---- 数据 ----
    npz_path = out_dir / "light_needle_data.npz"
    np.savez(
        npz_path,
        r_m=r,
        phi_rad=phi,
        theta_rad=theta,
        z_axial_m=z_ax,
        I_axial=I_ax,
        z_xz_m=z_xz,
        x_xz_m=x_xz,
        I_xz=I_xz,
        x_transverse_m=x_t,
        I_transverse=I_t_mid,
    )

    summary = {
        "model": "scalar paraxial Fresnel, rotationally symmetric",
        "parameters": {
            "wavelength_nm": args.wavelength_nm,
            "element_radius_mm": args.element_radius_mm,
            "beam_waist_mm": args.waist_mm,
            "z_range_mm": [args.z_min_mm, args.z_max_mm],
            "flat_window_mm": [args.flat_start_mm, args.flat_end_mm],
            "x_max_um": args.x_max_um,
            "n_r": args.nr,
            "n_r_xz": args.nr_xz,
            "n_z_xz": args.nz,
            "n_z_axial": args.nz_axial,
            "n_x": args.nx,
        },
        "phase_design": {
            "method": "local axicon angle, linear interpolation between radial nodes, "
                      "L-BFGS-B minimizing axial std/mean",
            "node_radii_mm": (node_r * 1e3).tolist(),
            "theta_nodes_rad": theta_nodes.tolist(),
            "opd_at_edge_waves": float(-phi[-1] / (2.0 * np.pi)),
            "cost": design.get("cost"),
            "optimizer_success": design.get("optimizer_success"),
        },
        "metrics": {
            "z_center_mm": z_center * 1e3,
            "axial_flatness_pv_percent": ripple_pv * 100.0,
            "axial_std_percent": ripple_std * 100.0,
            "axial_min_over_max": min_over_max,
            "fwhm_um_at_z_center": None if fwhm_mid is None else fwhm_mid * 1e6,
            "fwhm_um_samples": {
                key: None if value is None else value * 1e6
                for key, value in fwhm_samples.items()
            },
            "first_sidelobe_ratio": sidelobe,
        },
        "files": {
            "xz_intensity": fig_xz.name,
            "profiles": fig_prof.name,
            "phase_element": fig_phase.name,
            "data_npz": npz_path.name,
            "phase_design_cache": cache_path.name,
        },
        "runtime_s": float(time.perf_counter() - t_start),
    }

    summary_path = out_dir / "summary.json"
    summary["files"]["summary_json"] = summary_path.name
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
