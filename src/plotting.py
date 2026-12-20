"""Publication-grade 600-DPI vector (PDF) + PNG figure generator for Paper 08 (RESS / CMAME):
Corridor-Scale Hydrogen Pipeline Network Digital Twin & Multi-Asset Fleet Optimization.

Visual identity harmonized identically with baseline Paper 01:
  - SciencePlots ['science', 'notebook', 'grid'] aesthetic + built-in fallback rcParams
  - Okabe-Ito / Paul Tol colorblind-safe PALETTE
  - Inward major & minor ticks on all four spines
  - Crisp 5%-6% interior white specimen padding on 2D spatio-temporal heatmaps
  - Bright scientific colormaps (coolwarm, RdYlBu_r, Spectral_r, YlOrRd)
"""
from __future__ import annotations
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import AutoMinorLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable


ROOT = os.path.dirname(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

# Okabe-Ito / Paul Tol colorblind-safe palette (identical to Paper 01)
PALETTE = [
    "#0072B2",  # 0: Deep scientific blue
    "#D55E00",  # 1: Vermilion
    "#009E73",  # 2: Bluish green
    "#CC79A7",  # 3: Reddish purple
    "#E69F00",  # 4: Amber
    "#56B4E9",  # 5: Sky blue
    "#8C564B",  # 6: Warm brown
    "#222222",  # 7: Charcoal
]

C_BLUE = PALETTE[0]
C_VERM = PALETTE[1]
C_GREEN = PALETTE[2]
C_PURPLE = PALETTE[3]
C_AMBER = PALETTE[4]
C_SKY = PALETTE[5]
C_BROWN = PALETTE[6]
C_CHAR = PALETTE[7]

POLICY_STYLE = {
    "Periodic 5-Yr TSO": (C_CHAR, "--", "o"),
    "Myopic Greedy RBI": (C_VERM, "-.", "s"),
    "Independent Asset POMDP": (C_AMBER, ":", "^"),
    "Constrained Deep RL (PyTorch)": (C_PURPLE, "-", "D"),
    "Spatial-VoI Whittle POMDP (Proposed)": (C_GREEN, "-", "P"),
}


def apply_pub_style() -> None:
    try:
        import scienceplots  # noqa: F401
    except ImportError:
        pass
    if "science" in plt.style.available:
        styles = ["science", "notebook", "grid"]
        if not shutil.which("latex") and "no-latex" in plt.style.available:
            styles.append("no-latex")
        plt.style.use(styles)

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "axes.linewidth": 0.85,
        "axes.axisbelow": True,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.minor.size": 2.2,
        "ytick.minor.size": 2.2,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "grid.color": "#94A3B8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.42,
        "legend.fontsize": 7.6,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "lines.linewidth": 1.8,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


apply_pub_style()


def _save(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def _enable_minor_ticks(ax, logx: bool = False, logy: bool = False) -> None:
    if not logx:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if not logy:
        ax.yaxis.set_minor_locator(AutoMinorLocator())


def plot_fig1_corridor_architecture() -> None:
    """Figure 1: 500-km National H2 Corridor Topology + Hierarchical Spatial Twin & Fleet Optimization."""
    fig = plt.figure(figsize=(12.2, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.25], wspace=0.14)

    # Panel (a): 500-km Corridor Schematic (10 Pigging Zones, 4 Compressor Stations, Interleaved Steel Batches)
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(-15, 515)
    ax0.set_ylim(-0.3, 5.2)

    # Draw 10 contiguous 50-km pigging zones with interleaved steel batch coloring
    batch_cols = [C_BLUE, C_GREEN, C_AMBER, C_VERM, C_PURPLE, C_SKY, C_BROWN, "#0F766E", "#4338CA", "#B45309"]
    for seg in range(100):
        x0 = seg * 5.0
        b_id = (seg // 5) % 10
        ax0.add_patch(mpatches.Rectangle((x0, 2.2), 5.0, 0.55, facecolor=batch_cols[b_id], edgecolor="white", lw=0.25, alpha=0.88))

    # Pigging zone brackets (Z0..Z9, 50 km each)
    for z in range(10):
        zx0, zx1 = z * 50.0, (z + 1) * 50.0
        ax0.plot([zx0, zx0], [2.05, 2.90], color=C_CHAR, lw=1.0)
        ax0.text(zx0 + 25.0, 1.72, f"Z{z+1}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_CHAR)
    ax0.plot([500.0, 500.0], [2.05, 2.90], color=C_CHAR, lw=1.0)
    ax0.text(250.0, 1.25, "10 Contiguous 50-km ILI EMAT Pigging Zones (100 Segments, Fixed Launch Cost $C_{\\rm mob}$)",
             ha="center", fontsize=7.8, color=C_CHAR)

    # Compressor stations (every 125 km -> sawtooth pressure profile)
    for cs_x in [0.0, 125.0, 250.0, 375.0]:
        ax0.scatter([cs_x], [3.35], marker="^", s=70, c=C_VERM, edgecolors=C_CHAR, lw=0.7, zorder=6)
    ax0.text(250.0, 3.85, "Compressor Stations (80 bar H$_2$ Sawtooth Hoop-Stress Profile)",
             ha="center", fontsize=7.8, color=C_VERM, fontweight="bold")
    # Pressure sawtooth curve above pipeline
    xs_p = np.linspace(0, 500, 400)
    p_prof = 2.95 + 0.35 * (1.0 - np.mod(xs_p, 125.0) / 125.0)
    ax0.plot(xs_p, p_prof, color=C_VERM, lw=1.1, ls="--", alpha=0.85)

    # Illustrate Cross-Zone Steel Vintage Batch Message Passing (Batch 1 in Z1 -> sister in Z6!)
    ax0.annotate("", xy=(262.5, 2.18), xytext=(12.5, 2.18),
                 arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=1.6, connectionstyle="arc3,rad=0.28"))
    ax0.text(138.0, 0.32, "Hierarchical Spatial-Batch Learning (Spatial VoI):\nPigging Zone 1 immediately updates uninspected\nsister vintage batch in Zone 6 via Schur complement!",
             ha="center", va="center", fontsize=7.4, color=C_BLUE, fontweight="bold",
             bbox=dict(facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8, pad=3.0))

    ax0.text(250.0, 4.65, "Colored blocks = 10 interleaved steel mill vintage batches ($\\rho_{\\rm batch}$ frailty + Matérn-3/2)",
             ha="center", fontsize=7.6, color="#334155")
    ax0.set_xlabel("Corridor chainage $x$ [km] (500-km Hydrogen Backbone)")
    ax0.set_yticks([])
    ax0.grid(False)
    _enable_minor_ticks(ax0)
    ax0.set_title("(a) 500-km Spatially Correlated H$_2$ Corridor Topology", fontweight="bold", pad=6)

    # Panel (b): Closed-Loop Hierarchical Digital Twin & Fleet Optimizer Architecture
    ax1 = fig.add_subplot(gs[1])
    ax1.axis("off")
    ax1.set_xlim(0, 12)
    ax1.set_ylim(0, 8.2)
    ax1.set_title("(b) Hierarchical Bayesian Twin & Budgeted Fleet Optimizer", fontweight="bold", pad=6)

    boxes = [
        (0.3, 5.5, 5.2, 2.1, "#EFF6FF", C_BLUE,
         "1. Hierarchical Spatial-Batch Twin\n"
         "• Per-segment flaw belief $(\\mu_{a,i}, \\sigma^2_{a,i})$\n"
         "• Joint $N\\times N$ frailty $(\\mu_\\eta, \\Sigma_\\eta)$\n"
         "• Exact cross-zone Schur update"),
        (6.4, 5.5, 5.3, 2.1, "#ECFDF5", C_GREEN,
         "2. Spatial-VoI Whittle Fleet POMDP\n"
         "• Closed-form dig Whittle index $W_i$\n"
         "• Cross-zone Spatial VoI pigging score\n"
         "• Overflow zone derating ($>B_{\\rm dig}$)"),
        (0.3, 1.0, 5.2, 2.2, "#FAF5FF", C_PURPLE,
         "3. Risk-Constrained Deep RL (PyTorch)\n"
         "• Permutation-equivariant Zone/Seg MLPs\n"
         "• Primal-dual safety multiplier $\\lambda_t$\n"
         "• Zero-shot scaling ($N=20\\to 500$)"),
        (6.4, 1.0, 5.3, 2.2, "#FFFBEB", C_AMBER,
         "4. Coupled TSO Field Execution\n"
         "• Hard budgets: $\\leq 3$ pig zones, $\\leq 5$ digs/yr\n"
         "• ROSEN EMAT POD + sizing + false calls\n"
         "• BS 7910 FAD rupture limit & 3% NPV"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        ax1.add_patch(mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=1.35))
        ax1.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=7.5, color="#0F172A")

    ax1.annotate("", xy=(6.25, 6.55), xytext=(5.65, 6.55), arrowprops=dict(arrowstyle="->", color=C_CHAR, lw=1.6))
    ax1.annotate("", xy=(9.05, 3.35), xytext=(9.05, 5.35), arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.6))
    ax1.annotate("", xy=(6.25, 2.1), xytext=(5.65, 2.1), arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.5, ls="--"))
    ax1.annotate("", xy=(2.9, 5.35), xytext=(2.9, 3.35), arrowprops=dict(arrowstyle="<-", color=C_BLUE, lw=1.4, ls=":"))
    ax1.annotate("EMAT pigging\n& dig feedback", xy=(2.9, 5.35), xytext=(6.25, 4.35),
                 fontsize=7.3, color=C_VERM, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.4, connectionstyle="arc3,rad=0.15"))

    _save(fig, "fig1_corridor_architecture")


def plot_fig2_main_benchmark() -> None:
    """Figure 2: 300-Corridor Paired CRN Benchmark (900,000 seg-yr/policy): Stacked NPV, Safety, & Pareto."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "study1_main_benchmark.csv"))
    short_names = [
        "Periodic\n5-Yr TSO",
        "Myopic\nGreedy RBI",
        "Indep.\nPOMDP",
        "Constrained\nDeep RL",
        "Spatial-VoI\nWhittle",
    ]
    x = np.arange(len(df))

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), gridspec_kw={"wspace": 0.30})

    # Panel (a): Stacked 30-Year NPV Cost Breakdown (€100k units -> convert to €M by * 0.1!)
    ax = axes[0]
    c_pig = df["cost_pig"].values * 0.1
    c_dig = df["cost_dig"].values * 0.1
    c_der = df["cost_derate"].values * 0.1
    c_fail = df["cost_fail"].values * 0.1
    tot = df["mean_cost_npv"].values * 0.1
    se = df["se_cost_npv"].values * 0.1 * 1.96

    ax.bar(x, c_pig, 0.58, color=C_BLUE, edgecolor=C_CHAR, lw=0.6, label="EMAT Pigging")
    ax.bar(x, c_dig, 0.58, bottom=c_pig, color=C_GREEN, edgecolor=C_CHAR, lw=0.6, label="Excavation / Repair")
    ax.bar(x, c_der, 0.58, bottom=c_pig + c_dig, color=C_AMBER, edgecolor=C_CHAR, lw=0.6, label="Zone Derating")
    ax.bar(x, c_fail, 0.58, bottom=c_pig + c_dig + c_der, color=C_VERM, edgecolor=C_CHAR, lw=0.6, label="Rupture Risk")
    ax.errorbar(x, tot, yerr=se, fmt="none", ecolor=C_CHAR, elinewidth=1.2, capsize=3, zorder=6)

    for i, t_val in enumerate(tot):
        ax.text(i, t_val + se[i] + 0.55, f"€{t_val:.1f}M", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.4)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylim(0, max(tot) * 1.40)
    ax.set_ylabel("30-Yr Corridor NPV Cost [€M]")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=2, fontsize=6.6)
    ax.set_title("(a) 30-Yr Corridor Cost Breakdown", fontweight="bold")

    # Panel (b): Annual Rupture Rate per 1,000 Segment-Years
    ax = axes[1]
    fr = df["annual_fail_per_1000seg"].values
    cols = [POLICY_STYLE[p][0] for p in df["policy"]]
    bars = ax.bar(x, fr, 0.58, color=cols, edgecolor=C_CHAR, lw=0.7, alpha=0.92)
    ax.axhline(1.0, color=C_VERM, ls="--", lw=1.35, label="Safety cap (1.0 / 10³ seg-yr)")
    for b, v in zip(bars, fr):
        ax.text(b.get_x() + b.get_width() / 2, v + max(fr) * 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.4)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylim(0, max(max(fr) * 1.24, 1.25))
    ax.set_ylabel("Annual Rupture Rate [per 10³ seg-yr]")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.1)
    ax.set_title("(b) Corridor Safety Performance", fontweight="bold")

    # Panel (c): Cost-Safety Pareto Plane
    ax = axes[2]
    for i, row in df.iterrows():
        pol = row["policy"]
        col, _, mk = POLICY_STYLE[pol]
        ax.scatter(row["annual_fail_per_1000seg"], row["mean_cost_npv"] * 0.1,
                   c=col, marker=mk, s=95, edgecolors=C_CHAR, lw=0.8, zorder=5,
                   label=short_names[i].replace("\n", " "))
    ax.axvline(1.0, color=C_VERM, ls="--", lw=1.1, alpha=0.7)
    ax.set_xlim(0.4, 6.0)
    ax.set_xlabel("Annual Rupture Rate [per 10³ seg-yr]")
    ax.set_ylabel("30-Yr Corridor NPV Cost [€M]")
    ax.grid(True)
    _enable_minor_ticks(ax)
    ax.legend(loc="lower right", fontsize=6.9)
    ax.set_title("(c) Fleet Cost–Safety Pareto Plane", fontweight="bold")

    _save(fig, "fig2_main_fleet_benchmark")


def plot_fig3_corridor_spatial_trace() -> None:
    """Figure 3: Single-Corridor 30-Year Spatio-Temporal Digital Twin & Cross-Zone Bayesian Learning."""
    tr = np.load(os.path.join(RESULTS_DIR, "study5_corridor_trace.npz"))
    curves = np.load(os.path.join(RESULTS_DIR, "study1_curves.npz"))

    x_km = tr["x_km"]
    eta_true = tr["eta_true"]
    mu_eta = tr["mu_eta_hist"]
    std_eta = tr["std_eta_hist"]
    a_true = tr["a_true_hist"]
    pig_map = tr["pig_map"]
    dig_map = tr["dig_map"]
    T, N = a_true.shape

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.95), gridspec_kw={"wspace": 0.32})

    # Panel (a): True vs. Inferred Steel-Batch Frailty eta(x) along 500-km Corridor
    ax = axes[0]
    ax.plot(x_km, eta_true, color=C_CHAR, lw=1.9, label="True $\\eta(x)$")
    ax.plot(x_km, mu_eta[8], color=C_AMBER, ls="--", lw=1.4, label="Twin $\\hat{\\eta}$ (Yr 8)")
    ax.plot(x_km, mu_eta[-1], color=C_BLUE, lw=1.8, label="Twin $\\hat{\\eta}$ (Yr 30)")
    ax.fill_between(x_km, mu_eta[-1] - 1.96 * std_eta[-1], mu_eta[-1] + 1.96 * std_eta[-1],
                    color=C_BLUE, alpha=0.18, label="95% Posterior CI")
    ax.axhline(0.0, color="#64748B", ls=":", lw=0.8)
    ax.set_xlabel("Corridor chainage $x$ [km]")
    ax.set_ylabel("Log-susceptibility $\\eta(x)$ [-]")
    ax.set_xlim(0, 500)
    ax.grid(True)
    _enable_minor_ticks(ax)
    ax.legend(loc="upper right", fontsize=6.9)
    ax.set_title("(a) Hierarchical Batch Frailty Tracking", fontweight="bold")

    # Panel (b): Spatio-Temporal Crack Depth a(x, t) Heatmap with Paper 01 White Padding + Interventions
    ax = axes[1]
    yrs = np.arange(1, T + 1)
    X, Y = np.meshgrid(x_km, yrs)
    im = ax.pcolormesh(X, Y, a_true, shading="gouraud", cmap="coolwarm", vmin=0.5, vmax=6.5, rasterized=True)
    # Overlay actual excavations as crisp white-edged black triangles
    dig_y, dig_x_idx = np.where(dig_map > 0.5)
    if len(dig_y) > 0:
        ax.scatter(x_km[dig_x_idx], dig_y + 1, marker="^", s=26, c="#0F172A", edgecolors="white", lw=0.5, zorder=6, label="Excavation")
    # Crisp 5% interior white padding matching Paper 01
    ax.add_patch(mpatches.Rectangle((x_km[0], 1.0), x_km[-1] - x_km[0], T - 1.0, facecolor="none", edgecolor="#334155", lw=0.5, zorder=7))
    ax.set_xlim(-22, 522)
    ax.set_ylim(-0.6, T + 1.6)
    ax.grid(False)
    _enable_minor_ticks(ax)
    ax.set_xlabel("Corridor chainage $x$ [km]")
    ax.set_ylabel("Operation year $t$ [yr]")
    ax.set_title("(b) 30-Yr Crack Depth $a(x,t)$ & Repairs", fontweight="bold")
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5.2%", pad=0.06)
    cb = plt.colorbar(im, cax=cax)
    cb.set_label("Flaw depth $a$ [mm]", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.5, direction="in")
    if len(dig_y) > 0:
        ax.legend(loc="lower right", fontsize=7.0)

    # Panel (c): Fleet-Wide Cumulative Rupture Trajectory over 30 Years (200-Corridor Mean)
    ax = axes[2]
    for pol_key, short_lbl in [
        ("Periodic 5-Yr TSO", "Periodic 5-Yr TSO"),
        ("Independent Asset POMDP", "Indep. Asset POMDP"),
        ("Constrained Deep RL (PyTorch)", "Constrained Deep RL"),
        ("Spatial-VoI Whittle POMDP (Proposed)", "Spatial-VoI Whittle"),
    ]:
        arr = np.cumsum(curves[f"fail_{pol_key}"])
        col, ls, mk = POLICY_STYLE[pol_key]
        ax.plot(yrs, arr, color=col, ls=ls, marker=mk, markevery=5, ms=5.0, lw=1.9, label=short_lbl)
    ax.set_xlabel("Operation year $t$ [yr]")
    ax.set_ylabel("Cumulative ruptures per 500-km corridor")
    ax.set_xlim(1, T)
    ax.grid(True)
    _enable_minor_ticks(ax)
    ax.legend(loc="upper left", fontsize=7.0)
    ax.set_title("(c) 30-Yr Cumulative Corridor Ruptures", fontweight="bold")

    _save(fig, "fig3_corridor_spatial_trace")


def plot_fig4_spatial_voi_sweep() -> None:
    """Figure 4: Spatial & Steel-Batch Correlation Sweep Quantifying Pure Spatial VoI."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "study2_spatial_correlation_sweep.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"wspace": 0.28})

    # Panel (a): Expected 30-Yr Corridor NPV Cost vs. Batch Correlation rho_batch
    ax = axes[0]
    for pol in [
        "Periodic 5-Yr TSO",
        "Independent Asset POMDP",
        "Constrained Deep RL (PyTorch)",
        "Spatial-VoI Whittle POMDP (Proposed)",
    ]:
        sub = df[df["policy"] == pol].sort_values("rho_batch")
        col, ls, mk = POLICY_STYLE[pol]
        ax.errorbar(sub["rho_batch"], sub["mean_cost_npv"] * 0.1, yerr=sub["se_cost_npv"] * 0.1 * 1.96,
                    color=col, ls=ls, marker=mk, ms=6.0, capsize=3, lw=1.9, label=pol.replace(" (Proposed)", ""))
    ax.set_xlabel("Steel-batch correlation fraction $\\rho_{\\rm batch}$ [-]")
    ax.set_ylabel("30-Yr Corridor NPV Cost [€M]")
    ax.set_xticks([0.0, 0.30, 0.65, 0.85])
    ax.set_ylim(38, 300)
    ax.grid(True)
    _enable_minor_ticks(ax)
    ax.legend(loc="upper center", ncol=2, fontsize=7.0)
    ax.set_title("(a) Fleet Cost vs. Batch Frailty Correlation", fontweight="bold")

    # Panel (b): Pure Spatial-VoI Cost Savings & Rupture Reduction vs. Independent POMDP
    ax = axes[1]
    sub_ind = df[df["policy"] == "Independent Asset POMDP"].sort_values("rho_batch")
    sub_wh = df[df["policy"] == "Spatial-VoI Whittle POMDP (Proposed)"].sort_values("rho_batch")
    rhos = sub_wh["rho_batch"].values
    savings_pct = (sub_ind["mean_cost_npv"].values - sub_wh["mean_cost_npv"].values) / sub_ind["mean_cost_npv"].values * 100.0
    fail_red_pct = (sub_ind["annual_fail_per_1000seg"].values - sub_wh["annual_fail_per_1000seg"].values) / sub_ind["annual_fail_per_1000seg"].values * 100.0

    x = np.arange(len(rhos))
    w = 0.35
    b1 = ax.bar(x - w / 2, savings_pct, w, color=C_GREEN, edgecolor=C_CHAR, lw=0.65, label="30-Yr NPV Cost Saving vs. Indep. [%]")
    b2 = ax.bar(x + w / 2, fail_red_pct, w, color=C_BLUE, edgecolor=C_CHAR, lw=0.65, label="Rupture Rate Reduction vs. Indep. [%]")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\rho={r:.2f}$" for r in rhos], fontsize=8.2)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylabel("Improvement over Independent POMDP [%]")
    ax.set_ylim(0.0, max(float(np.max(savings_pct)), float(np.max(fail_red_pct))) * 1.24)
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=7.3)
    ax.set_title("(b) Pure Value of Spatial Information (Spatial VoI)", fontweight="bold")

    _save(fig, "fig4_spatial_voi_sweep")


def plot_fig5_stress_tests() -> None:
    """Figure 5: Operational Stress Tests (Crew Crunch, H2 Ramp-Up, High EMAT Noise & False Calls)."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "study3_stress_tests.csv"))
    scenarios = [
        ("Baseline (5 digs/yr, 100% H2)", "Baseline\n(5 digs/yr)"),
        ("Crew Crunch (2 digs/yr)", "Crew Crunch\n(2 digs/yr)"),
        ("H2 Ramp-Up (20->100% Yr 10)", "H$_2$ Ramp-Up\n(20→100% Yr 10)"),
        ("High Noise & False Calls", "High EMAT Noise\n& False Calls"),
    ]
    pols = [
        ("Periodic 5-Yr TSO", "Periodic TSO"),
        ("Myopic Greedy RBI", "Greedy RBI"),
        ("Independent Asset POMDP", "Indep. POMDP"),
        ("Constrained Deep RL (PyTorch)", "Constrained RL"),
        ("Spatial-VoI Whittle POMDP (Proposed)", "Spatial Whittle"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"wspace": 0.25})
    x = np.arange(len(scenarios))
    w = 0.155

    for panel_idx, (col_key, scale, ylabel, title) in enumerate([
        ("mean_cost_npv", 0.1, "30-Yr Corridor NPV Cost [€M]", "(a) Lifecycle Cost Across Operational Regimes"),
        ("annual_fail_per_1000seg", 1.0, "Annual Rupture Rate [per 10³ seg-yr]", "(b) Rupture Safety Across Operational Regimes"),
    ]):
        ax = axes[panel_idx]
        for j, (p_full, p_short) in enumerate(pols):
            vals = [float(df[(df["scenario"] == sc) & (df["policy"] == p_full)][col_key].values[0]) * scale for sc, _ in scenarios]
            col = POLICY_STYLE[p_full][0]
            ax.bar(x + (j - 2) * w, vals, w, color=col, edgecolor=C_CHAR, lw=0.55, alpha=0.92, label=p_short)
        if panel_idx == 0:
            ax.set_ylim(0, 315)
        else:
            ax.axhline(1.0, color=C_VERM, ls="--", lw=1.25, label="Safety cap (1.0)")
            ax.set_ylim(0, 7.6)
        ax.set_xticks(x)
        ax.set_xticklabels([s_lbl for _, s_lbl in scenarios], fontsize=7.8)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y")
        ax.legend(loc="upper right", fontsize=6.8, ncol=3)
        ax.set_title(title, fontweight="bold")

    _save(fig, "fig5_resilience_stress_tests")


def plot_fig6_scalability_and_rl() -> None:
    """Figure 6: National Backbone Scalability (N = 20 -> 500 segments) & PyTorch Constrained RL Convergence."""
    df_sc = pd.read_csv(os.path.join(RESULTS_DIR, "study4_scalability.csv"))
    df_rl = pd.read_csv(os.path.join(RESULTS_DIR, "rl_training_history.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.95), gridspec_kw={"wspace": 0.30})

    # Panel (a): Decision & Bayesian Update Latency vs. Network Size N
    ax = axes[0]
    ns = df_sc["n_segments"].values
    ax.loglog(ns, df_sc["whittle_decision_ms"].values, color=C_GREEN, marker="P", ms=6.5, lw=2.0, label="Spatial-VoI Whittle Decision")
    ax.loglog(ns, df_sc["rl_decision_ms"].values, color=C_PURPLE, marker="D", ms=5.8, lw=1.9, ls="--", label="PyTorch Constrained RL Inference")
    ax.loglog(ns, df_sc["bayes_update_ms"].values, color=C_BLUE, marker="o", ms=5.8, lw=1.8, ls="-.", label="Exact Schur-Complement Update")
    ax.axhline(100.0, color=C_CHAR, ls=":", lw=1.0, alpha=0.7)
    ax.text(22, 65.0, "Real-time 100 ms budget", fontsize=7.5, color="#334155")
    ax.set_ylim(0.3, 240.0)
    ax.set_xlabel("Corridor size $N$ [segments] (5 km/seg $\\to$ up to 2,500 km)")
    ax.set_ylabel("Wall-clock latency per year [ms]")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=7.4)
    ax.set_title("(a) Real-Time National Network Scalability", fontweight="bold")

    # Panel (b): PyTorch Primal-Dual Constrained RL Training Convergence
    ax = axes[1]
    ep = df_rl["episode"].values
    cost_m = df_rl["cost_npv"].values * 0.1
    # 10-episode moving average for clean visualization
    cost_ma = pd.Series(cost_m).rolling(10, min_periods=1).mean().values
    lam = df_rl["lambda_safe"].values

    l1, = ax.plot(ep, cost_m, color=C_PURPLE, alpha=0.25, lw=1.0, label="Episode NPV cost")
    l2, = ax.plot(ep, cost_ma, color=C_PURPLE, lw=2.1, label="10-ep moving avg. cost [€M]")
    ax.set_xlabel("Primal-dual RL training episode")
    ax.set_ylabel("30-Yr Corridor NPV Cost [€M]", color=C_PURPLE)
    ax.tick_params(axis="y", colors=C_PURPLE)
    ax.grid(True)
    _enable_minor_ticks(ax)

    ax_r = ax.twinx()
    l3, = ax_r.plot(ep, lam, color=C_VERM, ls="--", lw=1.8, label="Dual safety multiplier $\\lambda_t$")
    ax_r.set_ylabel("Safety Lagrange multiplier $\\lambda_t$", color=C_VERM)
    ax_r.tick_params(axis="y", colors=C_VERM)
    ax_r.set_ylim(1.2, 7.2)

    lines = [l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.3)
    ax.set_title("(b) Primal-Dual Constrained RL Training", fontweight="bold")

    _save(fig, "fig6_scalability_and_rl_convergence")


def generate_all_figures() -> None:
    print("Generating 6 publication-quality 600-DPI SciencePlots figures for Paper 08...")
    plot_fig1_corridor_architecture()
    plot_fig2_main_benchmark()
    plot_fig3_corridor_spatial_trace()
    plot_fig4_spatial_voi_sweep()
    plot_fig5_stress_tests()
    plot_fig6_scalability_and_rl()
    print(f"All 6 figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()
