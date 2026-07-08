import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from scipy.integrate import quad
from scipy.signal import savgol_filter


def qecd_unshifted_potential(x, a=1.0, b=0, omega=1.0):
    x = np.asarray(x)
    return omega**2 * (x**2 - a**2)**2 / (8 * a**2) + b * x


def qecd_potential_minimum(a=1.0, b=0, omega=1.0):
    if omega == 0:
        if b == 0:
            return 0.0
        raise ValueError("The unshifted potential is unbounded when omega=0 and b != 0.")

    c = omega**2 / (2 * a**2)
    roots = np.roots([c, 0.0, -c * a**2, b])
    real_roots = roots[np.isclose(roots.imag, 0.0, atol=1e-10)].real
    if len(real_roots) == 0:
        real_roots = np.array([0.0])

    values = qecd_unshifted_potential(real_roots, a=a, b=b, omega=omega)
    return float(np.min(values))


def qecd_shifted_potential(x, a=1.0, b=0, omega=1.0, V0=1.0, V_shift=None):
    if V_shift is None:
        V_shift = qecd_potential_minimum(a=a, b=b, omega=omega)
    return qecd_unshifted_potential(x, a=a, b=b, omega=omega) - V_shift + V0


def qecd_theory_integral(a=1.0, b=0, omega=1.0, V0=1.0):
    V_shift = qecd_potential_minimum(a=a, b=b, omega=omega)

    def integrand(x):
        return 1 / np.sqrt(qecd_shifted_potential(
            x,
            a=a,
            b=b,
            omega=omega,
            V0=V0,
            V_shift=V_shift,
        ))

    value, _ = quad(integrand, -a, a, epsabs=1e-10, epsrel=1e-10, limit=300)
    return value**2

def simulate(
    a=1.0, 
    b=0,
    ω=1.0,
    V0=1.0,
    x_min=-6.0, 
    x_max=6.0, 
    N_x=25000,
    t_max=1.0, 
    N_t=5000,
    x0=None, 
    p0=0.0, 
    sigma=0.1,
    save_every=5,
):
    if x0 is None:
        x0 = -1.0 * a

    # --- 2. Setup Grid ---
    x = np.linspace(x_min, x_max, N_x)
    dx = x[1] - x[0]
    dt = t_max / N_t

    # --- 3. Initial State ---
    # A Gaussian wave packet with initial momentum p0
    psi0 = np.exp(-(x - x0)**2 / (4 * sigma**2)) * np.exp(1j * p0 * x)
    psi0 /= np.sqrt(np.sum(np.abs(psi0)**2) * dx)
    psi = psi0.astype(complex)

    # --- 4. Construct Hamiltonian and Crank-Nicolson Matrices ---
    # V(x) evaluated at midpoints between grid points for a stable discretization
    x_mid = (x[:-1] + x[1:]) / 2
    V_mid_base= ω**2*(x_mid**2 - a**2)**2/ (8 * a**2) + b * x_mid
    V_mid = V_mid_base - V_mid_base.min() + V0
    
    # Diagonals of the Hamiltonian matrix H (for interior points, size N_x-2)
    main_diag_H = (V_mid[:-1] + V_mid[1:]) / dx**2
    off_diag_H = -V_mid[1:-1] / dx**2

    # Setup for scipy.linalg.solve_banded: A is a tridiagonal matrix
    A_banded = np.zeros((3, N_x - 2), dtype=complex)
    A_banded[0, 1:] = 0.5j * dt * off_diag_H
    A_banded[1, :]  = 1 + 0.5j * dt * main_diag_H
    A_banded[2, :-1]= 0.5j * dt * off_diag_H

    # Function to compute the right-hand side (rhs = B * psi) efficiently
    def apply_B(psi_interior):
        rhs = (1 - 0.5j * dt * main_diag_H) * psi_interior
        rhs[:-1] -= 0.5j * dt * off_diag_H * psi_interior[1:]
        rhs[1:]  -= 0.5j * dt * off_diag_H * psi_interior[:-1]
        return rhs

    # --- 5. Time Evolution: accumulate probability density ---
    # Store |psi|^2 at every saved time step into a 2D array (shape: N_t_save x N_x)
    N_t_save = N_t // save_every
    prob_matrix = np.zeros((N_t_save, N_x))
    t_saved = np.zeros(N_t_save)

    for i in range(N_t):
        rhs = apply_B(psi[1:-1])
        psi[1:-1] = solve_banded((1, 1), A_banded, rhs)
        if i % save_every == 0:
            idx = i // save_every
            prob_matrix[idx] = np.abs(psi)**2
            t_saved[idx] = i * dt

    return x, t_saved, prob_matrix, a, b, ω, V0


def plot_potential(x, a, b, ω=1, V0=1, save_path=None):
    V_init = ω**2*(x**2 - a**2)**2 / (8 * a**2) + b * x
    V = V_init - np.min(V_init) + V0
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, V, 'b-', linewidth=2)
    ax.axvline(-a, color='black', linestyle=':', linewidth=1.5, label=r'$x = \pm a$')
    ax.axvline( a, color='black', linestyle=':', linewidth=1.5)
    ax.set_xlabel('Position $x$', fontsize=12)
    ax.set_ylabel('$V(x)$', fontsize=12)
    ax.set_title(r'Potential $V(x) = ω^2(x^2 - a^2)^2/(8a^2) + bx + V_0$', fontsize=14)
    # ax.set_xlim(x[0], x[-1])
    ax.set_xlim(-2, 2)
    ax.set_ylim(0, 5)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
    return fig, ax


def plot_heatmap(x, t_saved, prob_matrix, a=None, save_path=None):
    prob_normalized = prob_matrix / prob_matrix.max(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(
        prob_normalized,
        aspect='auto',
        origin='lower',
        extent=[x[0], x[-1], t_saved[0], t_saved[-1]],
        # extent=[-2, 2, t_saved[0], t_saved[-1]],
        cmap='viridis',
        vmin=0, vmax=1,
    )
    plt.colorbar(im, ax=ax, label=r'$|\psi(x,t)|^2$')
    if a is not None:
        ax.axvline(-a, color='red', linestyle=':', linewidth=2)
        ax.axvline( a, color='red', linestyle=':', linewidth=2)
    ax.set_xlabel('Position $x$', fontsize=12)
    ax.set_ylabel('Time $t$', fontsize=12)
    ax.set_title(r'Wavefunction Probability Density $|\psi(x,t)|^2$', fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
    return fig, ax


def prob_in_window(x, t_saved, prob_matrix, center, epsilon):
    dx = x[1] - x[0]
    mask = (x >= center - epsilon) & (x <= center + epsilon)
    p = prob_matrix[:, mask].sum(axis=1) * dx
    crossings = np.where(p > 0.5)[0]
    t_cross = t_saved[crossings[0]] if len(crossings) > 0 else None
    return p, t_cross


def prob_in_window_int(x, t_saved, prob_matrix, center, epsilon):
    # Find integrated probability within a spatial region
    dx = x[1] - x[0]
    mask = (x >= center - epsilon) & (x <= center + epsilon)
    p = prob_matrix[:, mask].sum(axis=1) * dx
    
    t_2 = t_saved[1:]**2

    # p_int = np.array([p[0:i].sum() for i in range(1,len(p))])

    dt_saved = np.diff(t_saved)
    p_int = np.cumsum(0.5 * (p[:-1] + p[1:]) * dt_saved)        # success probability integrated over time

    ratio = t_2/p_int

    window = 50
    ratio_smooth = np.convolve(ratio, np.ones(window)/window, mode='same')
    # ratio_smooth = savgol_filter(ratio, window_length=5, polyorder=3)

    t_diff = np.diff(ratio_smooth)
    turning_pts = np.where(t_diff >0)[0]
    t_hit_single = t_saved[turning_pts[0]+1] if len(turning_pts) >0 else None   # single trial run time
    t_hit_total = ratio_smooth[turning_pts[0]+1] if len(turning_pts) >0 else None   # total run time

    return ratio_smooth, t_hit_single, t_hit_total

def plot_heatmap_potential(
    x,
    t_saved,
    prob_matrix,
    a,
    b,
    ω=1,
    V0=1,
    x_min=-3,
    x_max=3,
    save_path=None,
):
    x_mask = (x >= x_min) & (x <= x_max)
    x_plot = x[x_mask]
    prob_plot = prob_matrix[:, x_mask]

    prob_normalized = prob_plot / prob_plot.max(axis=1, keepdims=True)

    V_init_full = ω**2 * (x**2 - a**2)**2 / (8 * a**2) + b * x
    V_full = V_init_full - np.min(V_init_full) + V0
    V_plot = V_full[x_mask]

    fig = plt.figure(figsize=(10, 8))

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[30, 1],
        height_ratios=[3, 1],
        hspace=0.08,
        wspace=0.05,
    )

    ax_heatmap = fig.add_subplot(gs[0, 0])
    ax_potential = fig.add_subplot(gs[1, 0], sharex=ax_heatmap)
    cax = fig.add_subplot(gs[0, 1])

    im = ax_heatmap.imshow(
        prob_normalized,
        aspect="auto",
        origin="lower",
        extent=[x_plot[0], x_plot[-1], t_saved[0], t_saved[-1]],
        cmap="viridis",
        vmin=0,
        vmax=1,
    )

    fig.colorbar(im, cax=cax, label=r"$|\psi(x,t)|^2$")

    ax_heatmap.axvline(-a, color="red", linestyle=":", linewidth=2)
    ax_heatmap.axvline(a, color="red", linestyle=":", linewidth=2)
    ax_heatmap.set_ylabel("Time $t$", fontsize=12)
    ax_heatmap.set_title(r"Wavefunction Probability Density and Potential", fontsize=14)

    ax_potential.plot(x_plot, V_plot, "b-", linewidth=2)
    ax_potential.axvline(-a, color="black", linestyle=":", linewidth=1.5, label=r"$x=\pm a$")
    ax_potential.axvline(a, color="black", linestyle=":", linewidth=1.5)
    ax_potential.set_xlabel("Position $x$", fontsize=12)
    ax_potential.set_ylabel("$V(x)$", fontsize=12)
    ax_potential.set_ylim(0, 10)
    ax_potential.set_xlim(x_min, x_max)
    ax_potential.grid(True, alpha=0.3)
    ax_potential.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
    return fig, (ax_heatmap, ax_potential)
