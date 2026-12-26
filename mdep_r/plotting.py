# -*- coding: utf-8 -*-
"""Nonlinear Dynamics paper-style plotting utilities (unified Morandi publication style)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# UNIFIED MORANDI PUBLICATION STYLE
# =============================================================================
C_BLUE = "#2B5B75"       # Primary steel blue (MDEP-GPR / primary)
C_BLUE_LT = "#6699B3"    # Light steel blue (95% CI fill)
C_ROSE = "#8F3D58"       # Dusty rose (MDEP-KAN / secondary)
C_TEAL = "#4E8077"       # Sage teal (Linear AR / 3rd)
C_OCHRE = "#C48C5E"      # Warm ochre
C_LAVENDER = "#7D6B91"   # Muted lavender
C_SLATE = "#6F8FA6"      # Slate blue
C_TAUPE = "#7E7872"      # Warm taupe (Persistence)


def _apply_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 1.0,
        "axes.edgecolor": "black",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "legend.frameon": True,
        "legend.edgecolor": "#CCCCCC",
        "legend.facecolor": "white",
    })


def _style_closed_axes(ax):
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)
        sp.set_edgecolor("black")


def plot_embedding_diagnostics(emb, Z_full, E_full, save_path, view_angle=(24, -135)):
    """4-panel Fig. 2 style: MI curve, FNN curve, Original Series, 3D Reconstructed Attractor."""
    _apply_pub_style()
    fig = plt.figure(figsize=(12.0, 9.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    # (a) MI vs tau (Iteration 1)
    ax1 = fig.add_subplot(gs[0, 0])
    if len(emb.mi_curves_all_) > 0:
        mi_mat = emb.mi_curves_all_[0]
        taus = np.arange(1, mi_mat.shape[1] + 1)
        palette = [C_BLUE, C_ROSE, C_TEAL, C_LAVENDER]
        for vi in range(min(4, mi_mat.shape[0])):
            ax1.plot(
                taus, mi_mat[vi], "-", color=palette[vi % len(palette)],
                lw=1.5, label=f"Var {emb.active_vars_[vi] + 1}",
            )
        bv, bt, bval = emb.chosen_pairs_all_[0]
        ax1.plot(
            bt, bval, "o", color="black", ms=6.0,
            markeredgecolor="white", markeredgewidth=0.7,
            zorder=5, label=f"Selected (Var {bv + 1}, $\\tau$={bt})",
        )
    ax1.set_title("(a) Mutual Information vs. Time Delay", fontsize=11, fontweight="bold", pad=7)
    ax1.set_xlabel(r"Time Delay ($\tau$)", fontsize=10)
    ax1.set_ylabel("Mutual Information", fontsize=10)
    ax1.legend(fontsize=8.5, loc="best")
    _style_closed_axes(ax1)

    # (b) FNN vs Dim
    ax2 = fig.add_subplot(gs[0, 1])
    if len(emb.fnn_dims_) > 0:
        ax2.plot(
            emb.fnn_dims_, emb.fnn_vals_, "-o", color=C_BLUE, lw=1.8, ms=5.8,
            markeredgecolor="white", markeredgewidth=0.7, label="FNN Ratio",
        )
        ax2.axhline(
            emb.fnn_threshold, color=C_ROSE, linestyle="--", lw=1.4,
            label=f"Threshold ({emb.fnn_threshold:.4f})",
        )
        ax2.set_xticks(emb.fnn_dims_)
    ax2.set_title("(b) False Nearest Neighbors vs. Dimension", fontsize=11, fontweight="bold", pad=7)
    ax2.set_xlabel(r"Embedding Dimension ($T_m$)", fontsize=10)
    ax2.set_ylabel("FNN Ratio", fontsize=10)
    ax2.legend(fontsize=8.5, loc="best")
    _style_closed_axes(ax2)

    # (c) Original Time Series
    ax3 = fig.add_subplot(gs[1, 0])
    t = np.arange(1, len(Z_full) + 1)
    ax3.plot(t, Z_full[:, emb.target_col], "-", color=C_BLUE, lw=1.2, label=f"Target (Var {emb.target_col + 1})")
    if Z_full.shape[1] > 1:
        other = 1 if emb.target_col == 0 else 0
        ax3.plot(t, Z_full[:, other], "-", color=C_ROSE, lw=1.05, alpha=0.85, label=f"Var {other + 1}")
    ax3.set_title("(c) Standardized Input Time Series", fontsize=11, fontweight="bold", pad=7)
    ax3.set_xlabel("Time Step ($k$)", fontsize=10)
    ax3.set_ylabel("Standardized Value", fontsize=10)
    ax3.legend(fontsize=8.5, loc="best")
    _style_closed_axes(ax3)

    # (d) 3D Reconstructed Attractor (3 solid black axis lines only)
    ax4 = fig.add_subplot(gs[1, 1], projection="3d")
    ax4.view_init(elev=view_angle[0], azim=view_angle[1])
    if E_full.shape[1] >= 3:
        ax4.plot(E_full[:, 2], E_full[:, 1], E_full[:, 0], color=C_BLUE, lw=0.95)
    else:
        ax4.plot(E_full[:, 0], E_full[:, -1], np.zeros(len(E_full)), color=C_BLUE, lw=0.95)
    L_u = emb.diagnostics_["Uzal_L"]
    kg = emb.diagnostics_["KaplanGlass_Lambda"]
    ax4.set_title(
        f"(d) Reconstructed Attractor ($L_{{Uzal}}={L_u:.2f},\\ \\Lambda_{{KG}}={kg:.2f}$)",
        fontsize=10.5, fontweight="bold", pad=7,
    )
    ax4.set_xlabel("Dimension 1", fontsize=10, labelpad=2)
    ax4.set_ylabel("Dimension 2", fontsize=10, labelpad=2)
    ax4.set_zlabel("Dimension 3", fontsize=10, labelpad=2)
    ax4.set_xticks([]); ax4.set_yticks([]); ax4.set_zticks([])
    ax4.grid(False)
    for axis in (ax4.xaxis, ax4.yaxis, ax4.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
        axis.line.set_color("black")
        axis.line.set_linewidth(0.95)
    np.save(os.path.join(os.path.dirname(save_path), "E_full.npy"), E_full)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_prediction_panel(y_true, gpr_mu, gpr_sd, m_gpr, kan_mu, kan_sd, m_kan, horizon, save_path):
    """Side-by-side prediction plots for MDEP-GPR and MDEP-KAN in unified Morandi style."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), dpi=300, facecolor="white")
    x = np.arange(1, len(y_true) + 1)
    yr = max(float(np.max(y_true) - np.min(y_true)), 1e-8)

    # (a) MDEP-GPR
    ax = axes[0]
    ax.fill_between(
        x, gpr_mu - 1.96 * gpr_sd, gpr_mu + 1.96 * gpr_sd,
        color=C_BLUE_LT, alpha=0.26, linewidth=0, label="95% CI",
    )
    ax.plot(x, y_true, "-", color=C_ROSE, lw=1.35, label="True")
    ax.plot(x, gpr_mu, "--", color=C_BLUE, lw=1.45, label="Pred")
    ax.set_ylim(float(np.min(y_true)) - 0.14 * yr, float(np.max(y_true)) + 0.36 * yr)
    ax.set_title(
        f"(a) MDEP-GPR ($h={horizon}$ | NRMSE: {m_gpr['NRMSE_pct']:.2f}%, "
        f"$\\rho$: {m_gpr['Pearson_r']:.4f}, Cov95: {m_gpr['Cov95']*100:.1f}%)",
        fontsize=9.8, fontweight="bold", pad=7,
    )
    ax.set_xlabel("Time Step ($k$)", fontsize=10)
    ax.set_ylabel("Target Value", fontsize=10)
    ax.legend(fontsize=8.5, ncol=3, loc="upper right")
    _style_closed_axes(ax)

    # (b) MDEP-KAN
    ax = axes[1]
    if kan_sd is not None and np.any(np.asarray(kan_sd) > 0):
        ax.fill_between(
            x, kan_mu - kan_sd, kan_mu + kan_sd,
            color=C_SLATE, alpha=0.22, linewidth=0, label=r"$\pm 1$ SD",
        )
    ax.plot(x, y_true, "-", color=C_ROSE, lw=1.35, label="True")
    ax.plot(x, kan_mu, "--", color=C_BLUE, lw=1.45, label="Pred")
    ax.set_ylim(float(np.min(y_true)) - 0.14 * yr, float(np.max(y_true)) + 0.36 * yr)
    ax.set_title(
        f"(b) MDEP-KAN ($h={horizon}$ | NRMSE: {m_kan['NRMSE_pct']:.2f}%, "
        f"$\\rho$: {m_kan['Pearson_r']:.4f})",
        fontsize=9.8, fontweight="bold", pad=7,
    )
    ax.set_xlabel("Time Step ($k$)", fontsize=10)
    ax.set_ylabel("Target Value", fontsize=10)
    ax.legend(fontsize=8.5, ncol=3, loc="upper right")
    _style_closed_axes(ax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_multistep_comparison(df_multi, save_path):
    """Plot NRMSE (%) vs Prediction Horizon h across all methods in unified Morandi style."""
    _apply_pub_style()
    all_csv = os.path.join(os.path.dirname(save_path), "metrics_all_methods.csv")
    if os.path.exists(all_csv):
        df_all = pd.read_csv(all_csv)
        piv = df_all.pivot(index="Horizon", columns="Method", values="NRMSE_pct").reset_index()
        col_map = {
            "MDEP-R GPR": "MDEP_GPR_pct",
            "MDEP-GPR": "MDEP_GPR_pct",
            "MDEP-R KAN": "MDEP_KAN_pct",
            "MDEP-KAN": "MDEP_KAN_pct",
            "Vanilla GPR": "Vanilla_GPR_pct",
            "Linear AR": "Linear_AR_pct",
            "SVR/KRR": "SVR_KRR_pct",
            "RC (ESN)": "RC_ESN_pct",
            "Persistence": "Persistence_pct",
        }
        df_plot = piv.rename(columns=col_map)
    else:
        df_plot = df_multi.rename(columns={
            "MDEPR_GPR_pct": "MDEP_GPR_pct",
            "MDEPR_KAN_pct": "MDEP_KAN_pct",
        })

    # (col, label, marker, ls, color, lw, ms, zorder)
    specs_all = [
        ("Persistence_pct", "Persistence", "d", ":", C_TAUPE, 1.4, 5.2, 2),
        ("RC_ESN_pct", "RC (ESN)", "X", "-.", C_SLATE, 1.45, 5.4, 3),
        ("SVR_KRR_pct", "SVR/KRR", "P", "--", C_OCHRE, 1.45, 5.4, 3),
        ("Linear_AR_pct", "Linear AR", "^", "-.", C_TEAL, 1.5, 5.4, 3),
        ("Vanilla_GPR_pct", "Vanilla GPR", "v", "--", C_LAVENDER, 1.5, 5.4, 3),
        ("MDEP_KAN_pct", "MDEP-KAN", "s", "-", C_ROSE, 2.1, 6.4, 4),
        ("MDEP_GPR_pct", "MDEP-GPR", "o", "-", C_BLUE, 2.5, 6.8, 5),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=300, facecolor="white")

    for ax, specs, title in [
        (axes[0], specs_all, "(a) All Methods (Full Scale)"),
        (axes[1], specs_all[1:], "(b) Zoomed Comparison (Excluding Persistence)"),
    ]:
        for col, label, mk, ls, clr, lw, ms, zo in specs:
            if col in df_plot.columns:
                ax.plot(
                    df_plot["Horizon"], df_plot[col],
                    linestyle=ls, color=clr, lw=lw, marker=mk, markersize=ms,
                    markerfacecolor=clr, markeredgecolor="white", markeredgewidth=0.7,
                    alpha=0.96 if zo >= 4 else 0.86, zorder=zo, label=label,
                )
        ax.set_xlabel(r"Prediction Horizon ($h$ steps)", fontsize=10.5)
        ax.set_ylabel("Normalized RMSE (%)", fontsize=10.5)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax.margins(x=0.06, y=0.09)
        ax.legend(fontsize=8.5, loc="upper left")
        _style_closed_axes(ax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)