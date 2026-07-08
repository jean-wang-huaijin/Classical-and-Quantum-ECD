import numpy as np
import matplotlib.pyplot as plt

from qECD_1D_fn import simulate, prob_in_window_int, qecd_theory_integral
from sECD_1d_fn import run_fixed_V0_sweep, run_scaled_V0_sweep


# Shared sweep defaults. Keep these aligned with the standalone diagnostics
# unless a comparison plot intentionally changes the regime.
A = 1.0
B = 0
B_QECD = B
B_SECD = B
E = 1.0
LAMBDA_C = 0.5
U0 = 1

OMEGA_LIST = np.logspace(0.4, 2, num=40)

QECD_T_MAX_INITIAL = 0.7
QECD_T_MAX_FACTOR = 2.0
QECD_SIGMA_EPSILON_FACTOR = 0.1

SECD_N_PATHS_MC = 8000
SECD_INTERVAL_GRID_N = 50001


def qecd_theory_runtime(omega, V0, a=A, b=B_QECD):
    return np.array([
        qecd_theory_integral(a=a, b=b, omega=omega_val, V0=V0_val)
        for omega_val, V0_val in zip(omega, V0)
    ])


def scale_theory_to_simulation(theory, simulation):
    theory = np.asarray(theory, dtype=float)
    simulation = np.asarray(simulation, dtype=float)
    valid = np.isfinite(theory) & np.isfinite(simulation) & (theory > 0)

    if not np.any(valid):
        return np.full_like(theory, np.nan), np.nan

    factor = np.nanmax(simulation[valid] / theory[valid])
    return factor * theory, factor


def print_secd_progress(idx, omega, beta, V0):
    print(
        f"sECD idx={idx}, omega={omega:.6g}, "
        f"beta={beta:.6g}, V0={V0:.6g}"
    )


def run_qecd_sweep(
    omega_list,
    a=A,
    b=B_QECD,
    V0_mode="ratio",
    V0=1.0,
    V0_over_beta=0.1,
    p0=0.0,
    t_max_initial=QECD_T_MAX_INITIAL,
    t_max_factor=QECD_T_MAX_FACTOR,
    sigma_epsilon_factor=QECD_SIGMA_EPSILON_FACTOR,
):
    beta_list = a**2 * omega_list**2 / 8
    if V0_mode == "ratio":
        V0_list = V0_over_beta * beta_list
    elif V0_mode == "fixed":
        V0_list = np.full_like(beta_list, V0, dtype=float)
    else:
        raise ValueError("V0_mode must be 'ratio' or 'fixed'.")

    t_hit_single_list = []
    t_hit_total_list = []
    t_max_used_list = []
    sigma_list = []
    detection_epsilon_list = []
    t_max_curr = t_max_initial

    for omega_val, beta, V0_val in zip(omega_list, beta_list, V0_list):
        sigma_epsilon = sigma_epsilon_factor / omega_val
        x, t_saved, prob_matrix, a_out, _, _, _ = simulate(
            a,
            b,
            omega_val,
            V0_val,
            p0=p0,
            sigma=sigma_epsilon,
            t_max=t_max_curr,
        )
        _, t_hit_single, t_hit_total = prob_in_window_int(
            x,
            t_saved,
            prob_matrix,
            center=a_out,
            epsilon=sigma_epsilon,
        )

        t_hit_single_list.append(t_hit_single if t_hit_single is not None else np.nan)
        t_hit_total_list.append(t_hit_total if t_hit_total is not None else np.nan)
        t_max_used_list.append(t_max_curr)
        sigma_list.append(sigma_epsilon)
        detection_epsilon_list.append(sigma_epsilon)

        print(
            f"qECD omega={omega_val:.6g}, beta={beta:.6g}, "
            f"V0={V0_val:.6g}, sigma=epsilon={sigma_epsilon:.6g}, "
            f"t_hit_total={t_hit_total}"
        )

        if t_hit_single is not None and np.isfinite(t_hit_single) and t_hit_single > 0:
            t_max_curr = t_max_factor * t_hit_single

    t_hit_total = np.array(t_hit_total_list, dtype=float)
    theory = qecd_theory_runtime(
        omega=omega_list,
        V0=V0_list,
        a=a,
        b=b,
    )
    theory_scaled, theory_factor = scale_theory_to_simulation(theory, t_hit_total)

    return {
        "omega": np.array(omega_list),
        "beta": np.array(beta_list),
        "V0": np.array(V0_list),
        "t_hit_single": np.array(t_hit_single_list, dtype=float),
        "t_hit_total": t_hit_total,
        "t_max_used": np.array(t_max_used_list, dtype=float),
        "sigma": np.array(sigma_list, dtype=float),
        "detection_epsilon": np.array(detection_epsilon_list, dtype=float),
        "theory": theory,
        "theory_scaled": theory_scaled,
        "theory_factor": theory_factor,
    }


def plot_qecd_secd_comparison(
    qecd_results,
    secd_results,
    x_key="beta",
    title="qECD and sECD comparison",
    xlabel=None,
    save_path=None,
    show_mc=True,
    show_lb=False,
    show_qecd_theory=True,
):
    x_qecd = qecd_results[x_key]
    x_secd = secd_results[x_key]

    if xlabel is None:
        xlabel = rf"${x_key}$"

    fig, ax = plt.subplots(figsize=(8, 4.8))
    qecd_theory_color = "#0072B2"
    qecd_sim_color = "#D55E00"
    secd_theory_color = "#009E73"
    secd_sim_color = "#CC79A7"

    if show_qecd_theory:
        ax.plot(
            x_qecd,
            qecd_results["theory_scaled"],
            marker="s",
            linestyle="--",
            color=qecd_theory_color,
            linewidth=1.5,
            markersize=4,
            label=r"qECD theory",
        )

    ax.plot(
        x_qecd,
        qecd_results["t_hit_total"],
        marker="o",
        color=qecd_sim_color,
        markersize=4,
        linestyle="none",
        label=r"qECD simulation",
    )

    ax.plot(
        x_secd,
            secd_results["integral"],
            marker="d",
            linestyle="--",
            color=secd_theory_color,
            linewidth=1.5,
            markersize=4,
            label=r"sECD theory",
    )

    if show_mc:
        ax.errorbar(
            x_secd,
            secd_results["mc_mean"],
            yerr=secd_results["mc_se"],
            fmt=".",
            color=secd_sim_color,
            capsize=2.5,
            linestyle="none",
            label="sECD simulation",
        )

    if show_lb:
        ax.plot(
            x_secd,
            secd_results["LB"],
            marker="d",
            linestyle=":",
            color=secd_theory_color,
            linewidth=1.2,
            markersize=4,
            label=r"sECD lower-bound term",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("hitting time", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

    return fig, ax


def make_fixed_V0_comparison(
    omega_list=OMEGA_LIST,
    a=A,
    V0=1.0,
    b_qecd=B_QECD,
    b_secd=B_SECD,
    save_path="comparison_fixed_V0.png",
):
    qecd_results = run_qecd_sweep(
        omega_list=omega_list,
        a=a,
        b=b_qecd,
        V0_mode="fixed",
        V0=V0,
    )
    secd_results = run_fixed_V0_sweep(
        omega_list=omega_list,
        a=a,
        b=b_secd,
        V0=V0,
        E=E,
        lambda_c=LAMBDA_C,
        u0=U0,
        n_paths_mc=SECD_N_PATHS_MC,
        n_grid=SECD_INTERVAL_GRID_N,
        progress=print_secd_progress,
        shift_min=True,
    )
    fig, ax = plot_qecd_secd_comparison(
        qecd_results,
        secd_results,
        x_key="beta",
        xlabel=r"$\beta=a^2\omega^2/8$",
        title=rf"Fixed $V_0={V0:g}$ qECD/sECD comparison",
        save_path=save_path,
    )
    return qecd_results, secd_results, fig, ax


def make_scaled_V0_comparison(
    omega_list=OMEGA_LIST,
    a=A,
    V0_over_beta=10,
    b_qecd=B_QECD,
    b_secd=B_SECD,
    save_path="comparison_scaled_V0.png",
):
    qecd_results = run_qecd_sweep(
        omega_list=omega_list,
        a=a,
        b=b_qecd,
        V0_mode="ratio",
        V0_over_beta=V0_over_beta,
    )
    secd_results = run_scaled_V0_sweep(
        omega_list=omega_list,
        kappa_V0=V0_over_beta,
        a=a,
        b=b_secd,
        E=E,
        lambda_c=LAMBDA_C,
        u0=U0,
        n_paths_mc=SECD_N_PATHS_MC,
        n_grid=SECD_INTERVAL_GRID_N,
        progress=print_secd_progress,
        shift_min=True,
    )
    fig, ax = plot_qecd_secd_comparison(
        qecd_results,
        secd_results,
        x_key="beta",
        xlabel=r"$\beta=a^2\omega^2/8$",
        title=rf"$V_0={V0_over_beta:g}\beta$ qECD/sECD comparison",
        save_path=save_path,
    )
    return qecd_results, secd_results, fig, ax


if __name__ == "__main__":
    make_scaled_V0_comparison()
