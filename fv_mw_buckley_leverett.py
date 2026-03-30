
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fv_mw_buckley_leverett.py

Production-oriented 1D Buckley-Leverett solver with:
- conservative finite-volume (FV) transport backbone,
- bounded-interval multiwavelet (MW) reconstruction of the accepted state,
- Berea values built directly into the parser defaults,
- command-line interface for overriding any rock / core / fluid parameter.

Outputs
-------
Figure 1
    Sw versus time at a fixed probe location, produced from the FV/MW solver only.

Figure 2
    Sw versus x at selected PVI values, produced from the MW-reconstructed FV/MW
    solver only. The legend reports both PVI and the corresponding physical time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vampyr import vampyr1d as vp1


# =============================================================================
# Default parameter set: Berea benchmark
# =============================================================================
BEREA_DEFAULTS: Dict[str, float] = {
    "phi": 0.20,
    "Swc": 0.10,
    "Sor": 0.20,
    "mu_w": 1.0e-3,          # Pa s
    "mu_o": 4.0e-3,          # Pa s
    "nw": 2.0,               # Corey exponent for water
    "no": 2.0,               # Corey exponent for oil
    "krw0": 1.0,             # endpoint water relperm
    "kro0": 1.0,             # endpoint oil relperm
    "D": 1.5 * 0.0254,       # 1.5 inch core diameter in meters
    "L": 6.0 * 0.0254,       # 6 inch core length in meters
    "q_mL_min": 1.0,         # injection rate [mL/min]
}


# =============================================================================
# Command-line interface
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "1D Buckley-Leverett solver with conservative FV transport and "
            "bounded-interval MW reconstruction.\n\n"
            "The default physical parameters correspond to the Berea benchmark. "
            "Any of them can be overridden directly from the command line or by "
            "using a JSON input file.\n\n"
            "This script generates Figure 1 and Figure 2 from the FV/MW solver only."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--stone-json",
        type=str,
        default=None,
        help=(
            "Optional JSON file containing rock/core/fluid parameters. "
            "Any explicit command-line value overrides the JSON value."
        ),
    )

    parser.add_argument("--D", type=float, default=BEREA_DEFAULTS["D"], help="Core diameter [m].")
    parser.add_argument("--L", type=float, default=BEREA_DEFAULTS["L"], help="Core length [m].")
    parser.add_argument("--phi", type=float, default=BEREA_DEFAULTS["phi"], help="Porosity [-].")
    parser.add_argument("--Swc", type=float, default=BEREA_DEFAULTS["Swc"], help="Connate water saturation [-].")
    parser.add_argument("--Sor", type=float, default=BEREA_DEFAULTS["Sor"], help="Residual oil saturation [-].")
    parser.add_argument("--sw-init", type=float, default=None, help="Initial water saturation. If omitted, defaults to Swc.")
    parser.add_argument("--sw-inj", type=float, default=None, help="Injected water saturation. If omitted, defaults to 1 - Sor.")
    parser.add_argument("--mu-w", type=float, default=BEREA_DEFAULTS["mu_w"], help="Water viscosity [Pa s].")
    parser.add_argument("--mu-o", type=float, default=BEREA_DEFAULTS["mu_o"], help="Oil viscosity [Pa s].")
    parser.add_argument("--nw", type=float, default=BEREA_DEFAULTS["nw"], help="Corey exponent for water.")
    parser.add_argument("--no", type=float, default=BEREA_DEFAULTS["no"], help="Corey exponent for oil.")
    parser.add_argument("--krw0", type=float, default=BEREA_DEFAULTS["krw0"], help="Endpoint water relative permeability.")
    parser.add_argument("--kro0", type=float, default=BEREA_DEFAULTS["kro0"], help="Endpoint oil relative permeability.")
    parser.add_argument("--q-mL-min", type=float, default=BEREA_DEFAULTS["q_mL_min"], help="Injection rate [mL/min]. Internally converted to m^3/day.")

    parser.add_argument("--nx", type=int, default=512, help="Number of FV cells. Use a power of two for dyadic MW compatibility.")
    parser.add_argument("--cfl", type=float, default=0.85, help="CFL number for SSPRK2.")
    parser.add_argument("--flux", choices=["godunov", "rusanov"], default="godunov", help="Monotone numerical flux used by the conservative FV transport step.")
    parser.add_argument("--t-end-pvi", type=float, default=1.50, help="Final simulated pore volumes injected (PVI).")
    parser.add_argument("--snapshot-pvis", type=float, nargs="*", default=[0.05, 0.10, 0.20, 0.35, 0.50, 0.80, 1.20], help="PVI values used for the spatial profiles in Figure 2.")
    parser.add_argument("--probe-x", type=float, default=None, help="Explicit probe location [m] for Figure 1. Overrides --probe-mode if provided.")
    parser.add_argument("--probe-mode", choices=["mid", "fraction", "shock-at-pvi"], default="mid", help="Automatic rule for selecting the probe location when --probe-x is not given.")
    parser.add_argument("--probe-fraction", type=float, default=0.5, help="Fraction of core length used when --probe-mode fraction is selected. Example: 0.5 means x=L/2.")
    parser.add_argument("--probe-pvi", type=float, default=0.35, help="Target PVI used when --probe-mode shock-at-pvi is selected. The probe is placed at the estimated shock position at that PVI.")
    parser.add_argument("--probe-samples", type=int, default=300, help="Number of probe-time samples used to build Figure 1.")

    parser.add_argument("--mw-order", type=int, default=8, help="Bounded-interval MW order.")
    parser.add_argument("--mw-precision", type=float, default=1e-7, help="MW projection precision.")
    parser.add_argument("--state-filter-every", type=int, default=0, help="If > 0, every N accepted time steps the FV state is projected to MW and reconstructed back. 0 disables the optional post-filter.")
    parser.add_argument("--state-filter-relax", type=float, default=0.10, help="Relaxation factor for the optional state post-filter. 0 means no effect, 1 means full replacement by the MW-reconstructed state.")

    parser.add_argument("--outdir", type=str, default="OUT_FV_MW_BL", help="Output directory.")
    parser.add_argument("--prefix", type=str, default="fv_mw_buckley_leverett", help="Output file prefix.")
    return parser.parse_args()


# =============================================================================
# Utilities
# =============================================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def require_power_of_two(n: int) -> None:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError("--nx must be a power of two for dyadic MW compatibility.")


def clamp(x, lo: float, hi: float):
    return np.minimum(np.maximum(x, lo), hi)


def merge_input_parameters(args: argparse.Namespace) -> Dict[str, float]:
    params: Dict[str, float] = dict(BEREA_DEFAULTS)

    if args.stone_json is not None:
        with open(args.stone_json, "r", encoding="utf-8") as handle:
            params.update(json.load(handle))

    cli_map = {
        "D": args.D, "L": args.L, "phi": args.phi, "Swc": args.Swc, "Sor": args.Sor,
        "sw_init": args.sw_init, "sw_inj": args.sw_inj, "mu_w": args.mu_w, "mu_o": args.mu_o,
        "nw": args.nw, "no": args.no, "krw0": args.krw0, "kro0": args.kro0, "q_mL_min": args.q_mL_min,
    }
    for key, value in cli_map.items():
        if value is not None:
            params[key] = value

    params.setdefault("sw_init", params["Swc"])
    params.setdefault("sw_inj", 1.0 - params["Sor"])
    return params


# =============================================================================
# Physical model: Buckley-Leverett with Corey constitutive laws
# =============================================================================
@dataclass
class CoreyBL:
    phi: float
    Swc: float
    Sor: float
    Sw_init: float
    Sw_inj: float
    mu_w: float
    mu_o: float
    nw: float
    no: float
    krw0: float
    kro0: float
    q_m3_day: float
    A: float

    @property
    def v(self) -> float:
        return self.q_m3_day / self.A

    @property
    def flux_prefactor(self) -> float:
        return self.v / self.phi

    @property
    def Sw_lo(self) -> float:
        return min(self.Swc, self.Sw_init, self.Sw_inj)

    @property
    def Sw_hi(self) -> float:
        return max(self.Swc, self.Sw_init, self.Sw_inj)

    def Se(self, Sw):
        den = self.Sw_inj - self.Swc
        if den <= 0.0:
            raise ValueError("Invalid saturation endpoints: need sw_inj > Swc.")
        return clamp((Sw - self.Swc) / den, 0.0, 1.0)

    def krw(self, Sw):
        return self.krw0 * self.Se(Sw) ** self.nw

    def kro(self, Sw):
        return self.kro0 * (1.0 - self.Se(Sw)) ** self.no

    def fw(self, Sw):
        Sw = clamp(np.asarray(Sw, dtype=float), self.Sw_lo, self.Sw_hi)
        lw = self.krw(Sw) / self.mu_w
        lo = self.kro(Sw) / self.mu_o
        return lw / (lw + lo + 1e-30)

    def F(self, Sw):
        return self.flux_prefactor * self.fw(Sw)

    def dF(self, Sw):
        Sw = np.asarray(Sw, dtype=float)
        h = 1e-6
        Sp = clamp(Sw + h, self.Sw_lo, self.Sw_hi)
        Sm = clamp(Sw - h, self.Sw_lo, self.Sw_hi)
        return (self.F(Sp) - self.F(Sm)) / np.maximum(Sp - Sm, 1e-15)

    def max_wave_speed(self, n: int = 4000) -> float:
        s = np.linspace(self.Sw_lo, self.Sw_hi, n)
        return float(np.max(np.abs(self.dF(s))))


# =============================================================================
# Bounded-interval MW reconstruction
# =============================================================================
class PiecewiseConstantCells:
    def __init__(self, values: np.ndarray):
        self.values = np.asarray(values, dtype=float)
        self.nx = len(self.values)

    def __call__(self, x):
        xi = float(x[0] if isinstance(x, (list, tuple, np.ndarray)) else x)
        xi = min(max(xi, 0.0), 1.0)
        j = min(int(xi * self.nx), self.nx - 1)
        return float(self.values[j])


class MWCellAverageProjector:
    def __init__(self, nx: int, mw_order: int, mw_precision: float):
        self.nx = int(nx)
        self.prec = float(mw_precision)
        self.mra = vp1.MultiResolutionAnalysis(box=[0, 1], order=int(mw_order))
        self.P_eps = vp1.ScalingProjector(self.mra, self.prec)

        qx, qw = np.polynomial.legendre.leggauss(8)
        self.qx = 0.5 * (qx + 1.0)
        self.qw = 0.5 * qw

    def project_tree(self, values: np.ndarray):
        return self.P_eps(PiecewiseConstantCells(values)).crop(self.prec)

    def reconstruct_cell_averages(self, tree) -> np.ndarray:
        out = np.zeros(self.nx, dtype=float)
        for j in range(self.nx):
            a = j / self.nx
            b = (j + 1) / self.nx
            vals = np.array([tree([float(a + (b - a) * q)]) for q in self.qx], dtype=float)
            out[j] = float(np.dot(self.qw, vals))
        return out

    def project_and_reconstruct(self, values: np.ndarray) -> Tuple[np.ndarray, object]:
        tree = self.project_tree(values)
        return self.reconstruct_cell_averages(tree), tree


# =============================================================================
# Conservative finite-volume transport
# =============================================================================
def rusanov_flux_scalar(sl: float, sr: float, model: CoreyBL) -> float:
    sl = float(np.clip(sl, model.Sw_lo, model.Sw_hi))
    sr = float(np.clip(sr, model.Sw_lo, model.Sw_hi))
    Fl = float(model.F(np.array([sl]))[0])
    Fr = float(model.F(np.array([sr]))[0])
    a = max(abs(float(model.dF(np.array([sl]))[0])), abs(float(model.dF(np.array([sr]))[0])))
    return 0.5 * (Fl + Fr) - 0.5 * a * (sr - sl)


def godunov_flux_scalar(sl: float, sr: float, model: CoreyBL, nscan: int = 400) -> float:
    sl = float(np.clip(sl, model.Sw_lo, model.Sw_hi))
    sr = float(np.clip(sr, model.Sw_lo, model.Sw_hi))
    if abs(sr - sl) < 1e-14:
        return float(model.F(np.array([sl]))[0])
    if sl <= sr:
        return float(np.min(model.F(np.linspace(sl, sr, nscan))))
    return float(np.max(model.F(np.linspace(sr, sl, nscan))))


def compute_rhs_fv(S: np.ndarray, model: CoreyBL, dx: float, flux_name: str) -> np.ndarray:
    nx = len(S)
    fluxes = np.zeros(nx + 1, dtype=float)

    S_left_bc = model.Sw_inj
    S_right_bc = float(S[-1])

    flux_func = godunov_flux_scalar if flux_name == "godunov" else rusanov_flux_scalar

    fluxes[0] = flux_func(S_left_bc, S[0], model)
    for i in range(nx - 1):
        fluxes[i + 1] = flux_func(S[i], S[i + 1], model)
    fluxes[nx] = flux_func(S[-1], S_right_bc, model)

    return -(fluxes[1:] - fluxes[:-1]) / dx


def advance_ssprk2(S: np.ndarray, dt: float, model: CoreyBL, dx: float, flux_name: str) -> np.ndarray:
    k1 = compute_rhs_fv(S, model, dx, flux_name)
    S1 = clamp(S + dt * k1, model.Sw_lo, model.Sw_hi)
    k2 = compute_rhs_fv(S1, model, dx, flux_name)
    Snew = 0.5 * S + 0.5 * (S1 + dt * k2)
    return clamp(Snew, model.Sw_lo, model.Sw_hi)


def apply_optional_mw_state_filter(S: np.ndarray, model: CoreyBL, projector: MWCellAverageProjector, relax: float) -> Tuple[np.ndarray, np.ndarray]:
    S_mw, _ = projector.project_and_reconstruct(S)
    S_mw = clamp(S_mw, model.Sw_lo, model.Sw_hi)
    theta = max(0.0, min(1.0, float(relax)))
    S_new = (1.0 - theta) * S + theta * S_mw
    return clamp(S_new, model.Sw_lo, model.Sw_hi), S_mw


# =============================================================================
# Plotting helpers
# =============================================================================
def setup_publication_style() -> None:
    plt.rcParams.update({
        "font.size": 13,
        "axes.labelsize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "axes.linewidth": 1.0,
        "lines.linewidth": 1.8,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })



def savefig_png_pdf(fig: plt.Figure, stem: str) -> None:
    """
    Save the same figure in both PNG and PDF format.
    """
    fig.savefig(f"{stem}.png")
    fig.savefig(f"{stem}.pdf")


def estimate_shock_saturation(model: CoreyBL, n: int = 20001) -> float:
    """
    Estimate the Buckley-Leverett shock saturation from the tangent construction:
        f'(S_s) = (f(S_s)-f(S_init)) / (S_s-S_init)
    using the current model only.
    """
    s = np.linspace(model.Sw_init, model.Sw_inj, n)
    f = model.fw(s)
    df = np.gradient(f, s)
    slope = (f - model.fw(np.array([model.Sw_init]))[0]) / np.maximum(s - model.Sw_init, 1e-30)
    idx = int(np.argmin(np.abs(df - slope)))
    return float(s[idx])


def resolve_probe_location(model: CoreyBL, L: float, A: float, args: argparse.Namespace) -> Tuple[float, str]:
    """
    Resolve the probe location used for Figure 1.

    Priority:
      1) explicit --probe-x
      2) automatic rule from --probe-mode
    """
    if args.probe_x is not None:
        x = float(args.probe_x)
        return min(max(x, 0.0), L), f"explicit probe x = {x:.6g} m"

    if args.probe_mode == "mid":
        x = 0.5 * L
        return x, "probe mode = mid (x = L/2)"

    if args.probe_mode == "fraction":
        frac = min(max(float(args.probe_fraction), 0.0), 1.0)
        x = frac * L
        return x, f"probe mode = fraction (x = {frac:.6g} L)"

    if args.probe_mode == "shock-at-pvi":
        pvi = max(float(args.probe_pvi), 0.0)
        q_m3_day = model.q_m3_day
        t_days = pvi * (model.phi * L * A) / max(q_m3_day, 1e-30)
        Sshock = estimate_shock_saturation(model)
        vshock = model.F(np.array([Sshock]))[0]
        x = float(vshock * t_days)
        x = min(max(x, 0.0), L)
        return x, f"probe mode = shock-at-pvi (PVI = {pvi:.6g})"

    x = 0.5 * L
    return x, "probe mode fallback = mid"

# =============================================================================
# Main driver
# =============================================================================
def main() -> None:
    args = parse_args()
    require_power_of_two(args.nx)
    ensure_dir(args.outdir)
    setup_publication_style()

    params = merge_input_parameters(args)

    D = float(params["D"])
    L = float(params["L"])
    A = math.pi * (D ** 2) / 4.0
    q_m3_day = float(params["q_mL_min"]) * 1.0e-6 * 60.0 * 24.0

    model = CoreyBL(
        phi=float(params["phi"]),
        Swc=float(params["Swc"]),
        Sor=float(params["Sor"]),
        Sw_init=float(params["sw_init"]),
        Sw_inj=float(params["sw_inj"]),
        mu_w=float(params["mu_w"]),
        mu_o=float(params["mu_o"]),
        nw=float(params["nw"]),
        no=float(params["no"]),
        krw0=float(params["krw0"]),
        kro0=float(params["kro0"]),
        q_m3_day=q_m3_day,
        A=A,
    )

    nx = int(args.nx)
    dx = L / nx
    x_centers = (np.arange(nx, dtype=float) + 0.5) * dx
    x_plot_cm = x_centers * 100.0

    max_speed = model.max_wave_speed()
    dt_cfl = args.cfl * dx / max(max_speed, 1e-14)
    t_end_days = float(args.t_end_pvi) * (model.phi * L * A) / (q_m3_day + 1e-30)

    probe_x, probe_info = resolve_probe_location(model, L, A, args)
    probe_idx = int(np.argmin(np.abs(x_centers - probe_x)))

    projector = MWCellAverageProjector(nx=nx, mw_order=args.mw_order, mw_precision=args.mw_precision)

    S = np.full(nx, model.Sw_init, dtype=float)

    snapshot_pvis = sorted([float(p) for p in args.snapshot_pvis])
    snapshot_times = [float(p) * (model.phi * L * A) / (q_m3_day + 1e-30) for p in snapshot_pvis]
    snapshot_index = 0

    mw_snapshots: List[np.ndarray] = []

    probe_times: List[float] = [0.0]
    probe_values: List[float] = [float(S[probe_idx])]
    probe_times_target = np.linspace(0.0, t_end_days, int(args.probe_samples))
    next_probe_target = 1

    t = 0.0
    step_count = 0
    last_mw_state = S.copy()

    while t < t_end_days - 1e-15:
        dt = min(dt_cfl, t_end_days - t)
        Snew = advance_ssprk2(S=S, dt=dt, model=model, dx=dx, flux_name=args.flux)
        step_count += 1

        if args.state_filter_every > 0 and (step_count % args.state_filter_every == 0):
            Snew, last_mw_state = apply_optional_mw_state_filter(
                S=Snew, model=model, projector=projector, relax=args.state_filter_relax
            )
        else:
            last_mw_state, _ = projector.project_and_reconstruct(Snew)
            last_mw_state = clamp(last_mw_state, model.Sw_lo, model.Sw_hi)

        tnew = t + dt

        while snapshot_index < len(snapshot_times) and snapshot_times[snapshot_index] <= tnew + 1e-15:
            mw_snapshots.append(last_mw_state.copy())
            snapshot_index += 1

        while next_probe_target < len(probe_times_target) and probe_times_target[next_probe_target] <= tnew + 1e-15:
            tau = (probe_times_target[next_probe_target] - t) / max(dt, 1e-30)
            sval = (1.0 - tau) * S[probe_idx] + tau * Snew[probe_idx]
            probe_times.append(float(probe_times_target[next_probe_target]))
            probe_values.append(float(sval))
            next_probe_target += 1

        t = tnew
        S = Snew

    while len(mw_snapshots) < len(snapshot_times):
        mw_snapshots.append(last_mw_state.copy())

    # Figure 1: FV/MW solver only
    fig1, ax1 = plt.subplots(figsize=(8.4, 5.6))
    ax1.plot(np.array(probe_times) * 24.0 * 60.0, probe_values, "--", label="FV/MW solver")
    ax1.set_xlabel("time [min]")
    ax1.set_ylabel(f"$S_w$ at $x={x_centers[probe_idx]*100.0:.2f}$ cm")
    ax1.grid(True, alpha=0.35)
    ax1.legend(frameon=True)
    savefig_png_pdf(fig1, os.path.join(args.outdir, f"{args.prefix}_Figure1_Sw_vs_t_probe"))
    plt.close(fig1)

    # Figure 2: MW-reconstructed FV/MW solver only
    fig2, ax2 = plt.subplots(figsize=(9.0, 6.4))
    colors = plt.cm.viridis(np.linspace(0.10, 0.90, len(snapshot_pvis)))
    for color, pvi, t_days, mw_state in zip(colors, snapshot_pvis, snapshot_times, mw_snapshots):
        t_min = t_days * 24.0 * 60.0
        ax2.plot(
            x_plot_cm,
            mw_state,
            color=color,
            linestyle="-",
            label=f"PVI={pvi:.2f}, t={t_min:.1f} min",
        )

    ax2.set_xlabel("x [cm]")
    ax2.set_ylabel("$S_w$ [-]")
    ax2.grid(True, alpha=0.35)
    ax2.legend(ncol=2, frameon=True, loc="upper center", bbox_to_anchor=(0.52, 0.98), fontsize=11)
    savefig_png_pdf(fig2, os.path.join(args.outdir, f"{args.prefix}_Figure2_Sw_vs_x"))
    plt.close(fig2)

    summary = {
        "defaults": "Berea benchmark values are built directly into the parser defaults.",
        "params": params,
        "flux": args.flux,
        "nx": nx,
        "dx_m": dx,
        "dt_cfl_days": dt_cfl,
        "t_end_days": t_end_days,
        "mw_order": args.mw_order,
        "mw_precision": args.mw_precision,
        "state_filter_every": args.state_filter_every,
        "state_filter_relax": args.state_filter_relax,
        "probe_x_m": probe_x,
        "probe_mode": args.probe_mode,
        "probe_fraction": args.probe_fraction,
        "probe_pvi": args.probe_pvi,
        "probe_resolution": probe_info,
        "snapshot_pvis": snapshot_pvis,
        "snapshot_times_days": snapshot_times,
        "figure1_png": os.path.join(args.outdir, f"{args.prefix}_Figure1_Sw_vs_t_probe.png"),
        "figure1_pdf": os.path.join(args.outdir, f"{args.prefix}_Figure1_Sw_vs_t_probe.pdf"),
        "figure2_png": os.path.join(args.outdir, f"{args.prefix}_Figure2_Sw_vs_x.png"),
        "figure2_pdf": os.path.join(args.outdir, f"{args.prefix}_Figure2_Sw_vs_x.pdf"),
    }
    with open(os.path.join(args.outdir, f"{args.prefix}_run_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== FV/MW Buckley-Leverett production solver ===")
    print("Default physical parameters: Berea benchmark")
    print("Figures contain solver results only: no external reference curves are plotted.")
    print(f"flux               = {args.flux}")
    print(f"nx                 = {nx}")
    print(f"dx                 = {dx:.6g} m")
    print(f"dt_CFL             = {dt_cfl:.6g} days")
    print(f"t_end              = {t_end_days:.6g} days")
    print(f"MW order           = {args.mw_order}")
    print(f"MW precision       = {args.mw_precision}")
    print(f"probe x            = {probe_x*100.0:.3f} cm")
    print(f"{probe_info}")
    print("Done.")
    print(f"Figure 1 written to: {summary['figure1_png']} and {summary['figure1_pdf']}")
    print(f"Figure 2 written to: {summary['figure2_png']} and {summary['figure2_pdf']}")


if __name__ == "__main__":
    main()
