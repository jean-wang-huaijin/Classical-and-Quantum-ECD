import numpy as np
from scipy.integrate import quad, cumulative_trapezoid


DEFAULT_INTERVAL_GRID_N = 50001
DEFAULT_N_PATHS_MC = 8000


def beta_from_omega(omega, a=1.0):
    return a**2 * omega**2 / 8.0


def V0_from_omega(omega, kappa_V0=1.0, a=1.0):
    return kappa_V0 * beta_from_omega(omega, a=a)


def unshifted_potential(theta, a=1.0, b=0.0, omega=1.0):
    theta = np.asarray(theta)
    return omega**2 * (theta**2 - a**2)**2 / (8.0 * a**2) + b * theta


def potential_minimum(a=1.0, b=0.0, omega=1.0):
    if omega == 0:
        if b == 0:
            return 0.0
        raise ValueError("The unshifted potential is unbounded when omega=0 and b != 0.")

    c = omega**2 / (2.0 * a**2)
    roots = np.roots([c, 0.0, -c * a**2, b])
    real_roots = roots[np.isclose(roots.imag, 0.0, atol=1e-10)].real
    if len(real_roots) == 0:
        real_roots = np.array([0.0])

    values = unshifted_potential(real_roots, a=a, b=b, omega=omega)
    return float(np.min(values))


def potential(
    theta,
    a=1.0,
    b=0.0,
    omega=1.0,
    V0=1.0,
    shift_min=False,
    V_shift=None,
):
    V = unshifted_potential(theta, a=a, b=b, omega=omega)
    if shift_min:
        if V_shift is None:
            V_shift = potential_minimum(a=a, b=b, omega=omega)
        V = V - V_shift
    return V + V0


def p_momentum(
    theta,
    a=1.0,
    b=0.0,
    omega=1.0,
    V0=1.0,
    E=1.0,
    shift_min=False,
    V_shift=None,
):
    V = potential(
        theta,
        a=a,
        b=b,
        omega=omega,
        V0=V0,
        shift_min=shift_min,
        V_shift=V_shift,
    )
    if np.any(V <= 0):
        raise ValueError("Potential became non-positive. Increase V0 or reduce |b|.")
    return np.sqrt(E / V)


def clustered_interval_grid(a=1.0, n=DEFAULT_INTERVAL_GRID_N):
    r = np.linspace(0.0, 1.0, n)
    return -a * np.cos(np.pi * r)


def expected_hitting_time_integral(
    a=1.0,
    b=0.0,
    omega=3.0,
    V0=1.0,
    E=1.0,
    lambda_c=0.5,
    u0=1,
    n_grid=DEFAULT_INTERVAL_GRID_N,
    shift_min=False,
):
    theta = clustered_interval_grid(a=a, n=n_grid)
    V_shift = potential_minimum(a=a, b=b, omega=omega) if shift_min else None

    p_vals = p_momentum(
        theta,
        a=a,
        b=b,
        omega=omega,
        V0=V0,
        E=E,
        shift_min=shift_min,
        V_shift=V_shift,
    )
    inv_p_vals = 1.0 / p_vals

    T_det = 0.5 * np.trapezoid(p_vals, theta)
    L = np.trapezoid(inv_p_vals, theta)

    cumulative_inv_p = cumulative_trapezoid(inv_p_vals, theta, initial=0.0)
    inner_right = cumulative_inv_p[-1] - cumulative_inv_p
    B_interval = np.trapezoid(inner_right * p_vals, theta)

    def p_scalar(x):
        return float(
            p_momentum(
                x,
                a=a,
                b=b,
                omega=omega,
                V0=V0,
                E=E,
                shift_min=shift_min,
                V_shift=V_shift,
            )
        )

    tail_left, tail_err = quad(
        p_scalar,
        -np.inf,
        -a,
        epsabs=1e-10,
        epsrel=1e-10,
        limit=300,
    )

    interval_noise = lambda_c * B_interval
    tail_total = (lambda_c * L + (1 if u0 == -1 else 0)) * tail_left
    total = T_det + interval_noise + tail_total

    pieces = {
        "T_det": float(T_det),
        "L": float(L),
        "B_interval": float(B_interval),
        "tail_left": float(tail_left),
        "interval_noise": float(interval_noise),
        "tail_total": float(tail_total),
        "LB_fixedV0": float(interval_noise + lambda_c * L * tail_left),
        "LB_scaledV0": float(lambda_c * L * tail_left),
        "q": float(1.0 / (1.0 + lambda_c * L)),
        "tail_quad_error": float(tail_err),
    }

    return float(total), pieces


def build_interval_grid(
    a=1.0,
    b=0.0,
    omega=3.0,
    V0=1.0,
    E=1.0,
    n_grid=DEFAULT_INTERVAL_GRID_N,
    shift_min=False,
):
    theta = clustered_interval_grid(a=a, n=n_grid)
    V_shift = potential_minimum(a=a, b=b, omega=omega) if shift_min else None
    p_vals = p_momentum(
        theta,
        a=a,
        b=b,
        omega=omega,
        V0=V0,
        E=E,
        shift_min=shift_min,
        V_shift=V_shift,
    )

    x_grid = cumulative_trapezoid(1.0 / p_vals, theta, initial=0.0)
    R_grid = cumulative_trapezoid(0.5 * p_vals, theta, initial=0.0)

    return {
        "theta": theta,
        "x": x_grid,
        "R": R_grid,
        "L": float(x_grid[-1]),
        "T_det": float(R_grid[-1]),
    }


def R_of_x(x, grid):
    return np.interp(x, grid["x"], grid["R"])


def interval_segment_cost(x0, x1, grid):
    return np.abs(R_of_x(x1, grid) - R_of_x(x0, grid))


def simulate_interval_attempts_vectorized(
    n_attempts,
    grid,
    lambda_c=0.5,
    rng=None,
    max_rounds=1_000_000,
):
    if rng is None:
        rng = np.random.default_rng()

    L = grid["L"]

    x = np.zeros(n_attempts)
    u = np.ones(n_attempts)
    cost = np.zeros(n_attempts)
    success = np.zeros(n_attempts, dtype=bool)
    done = np.zeros(n_attempts, dtype=bool)

    for _ in range(max_rounds):
        active = ~done
        if not np.any(active):
            break

        idx = np.flatnonzero(active)
        tau = rng.exponential(1.0 / lambda_c, size=len(idx))

        x_old = x[idx]
        u_old = u[idx]

        right_mask = u_old > 0
        if np.any(right_mask):
            loc = idx[right_mask]
            tau_r = tau[right_mask]
            x_r = x_old[right_mask]

            hit = x_r + tau_r >= L

            if np.any(hit):
                loc_hit = loc[hit]
                x_hit = x_r[hit]
                cost[loc_hit] += interval_segment_cost(x_hit, L, grid)
                success[loc_hit] = True
                done[loc_hit] = True

            if np.any(~hit):
                loc_move = loc[~hit]
                x_start = x_r[~hit]
                x_new = x_start + tau_r[~hit]
                cost[loc_move] += interval_segment_cost(x_start, x_new, grid)
                x[loc_move] = x_new
                u[loc_move] = -1.0

        left_mask = ~right_mask
        if np.any(left_mask):
            loc = idx[left_mask]
            tau_l = tau[left_mask]
            x_l = x_old[left_mask]

            fail = x_l - tau_l <= 0.0

            if np.any(fail):
                loc_fail = loc[fail]
                x_fail = x_l[fail]
                cost[loc_fail] += interval_segment_cost(x_fail, 0.0, grid)
                success[loc_fail] = False
                done[loc_fail] = True

            if np.any(~fail):
                loc_move = loc[~fail]
                x_start = x_l[~fail]
                x_new = x_start - tau_l[~fail]
                cost[loc_move] += interval_segment_cost(x_start, x_new, grid)
                x[loc_move] = x_new
                u[loc_move] = 1.0

    if not np.all(done):
        raise RuntimeError("Some interval attempts did not exit. Increase max_rounds.")

    return success, cost


def simulate_mc_hitting_times(
    a=1.0,
    b=0.0,
    omega=3.0,
    V0=1.0,
    E=1.0,
    lambda_c=0.5,
    u0=1,
    n_paths=DEFAULT_N_PATHS_MC,
    n_grid=DEFAULT_INTERVAL_GRID_N,
    seed=0,
    shift_min=False,
):
    _, pieces = expected_hitting_time_integral(
        a=a,
        b=b,
        omega=omega,
        V0=V0,
        E=E,
        lambda_c=lambda_c,
        u0=u0,
        n_grid=n_grid,
        shift_min=shift_min,
    )

    grid = build_interval_grid(
        a=a,
        b=b,
        omega=omega,
        V0=V0,
        E=E,
        n_grid=n_grid,
        shift_min=shift_min,
    )
    rng = np.random.default_rng(seed)

    total = np.zeros(n_paths)
    done_paths = np.zeros(n_paths, dtype=bool)

    tail_left = pieces["tail_left"]

    if u0 == -1:
        total += tail_left

    while not np.all(done_paths):
        active_idx = np.flatnonzero(~done_paths)
        success, interval_cost = simulate_interval_attempts_vectorized(
            n_attempts=len(active_idx),
            grid=grid,
            lambda_c=lambda_c,
            rng=rng,
        )

        total[active_idx] += interval_cost

        succ_idx = active_idx[success]
        fail_idx = active_idx[~success]

        done_paths[succ_idx] = True

        if len(fail_idx) > 0:
            total[fail_idx] += tail_left

    return {
        "mean": float(np.mean(total)),
        "stderr": float(np.std(total, ddof=1) / np.sqrt(n_paths)),
    }


def _empty_sweep_results():
    return {
        "omega": [],
        "beta": [],
        "V0": [],
        "integral": [],
        "T_det": [],
        "LB": [],
        "mc_mean": [],
        "mc_se": [],
        "L": [],
        "B_interval": [],
        "tail_left": [],
        "interval_noise": [],
        "tail_total": [],
    }


def _append_sweep_row(results, omega, beta, V0, integral, pieces, LB, sim):
    results["omega"].append(omega)
    results["beta"].append(beta)
    results["V0"].append(V0)
    results["integral"].append(integral)
    results["T_det"].append(pieces["T_det"])
    results["LB"].append(LB)
    results["mc_mean"].append(sim["mean"])
    results["mc_se"].append(sim["stderr"])
    results["L"].append(pieces["L"])
    results["B_interval"].append(pieces["B_interval"])
    results["tail_left"].append(pieces["tail_left"])
    results["interval_noise"].append(pieces["interval_noise"])
    results["tail_total"].append(pieces["tail_total"])


def _finalize_sweep_results(results):
    return {key: np.array(value) for key, value in results.items()}


def run_fixed_V0_sweep(
    omega_list,
    a=1.0,
    b=0.0,
    V0=1.0,
    E=1.0,
    lambda_c=0.5,
    u0=1,
    n_paths_mc=DEFAULT_N_PATHS_MC,
    n_grid=DEFAULT_INTERVAL_GRID_N,
    seed_start=1000,
    progress=None,
    shift_min=False,
):
    results = _empty_sweep_results()

    for idx, omega in enumerate(omega_list):
        beta = beta_from_omega(omega, a=a)
        if progress is not None:
            progress(idx=idx, omega=omega, beta=beta, V0=V0)

        integral, pieces = expected_hitting_time_integral(
            a=a,
            b=b,
            omega=omega,
            V0=V0,
            E=E,
            lambda_c=lambda_c,
            u0=u0,
            n_grid=n_grid,
            shift_min=shift_min,
        )
        sim = simulate_mc_hitting_times(
            a=a,
            b=b,
            omega=omega,
            V0=V0,
            E=E,
            lambda_c=lambda_c,
            u0=u0,
            n_paths=n_paths_mc,
            n_grid=n_grid,
            seed=seed_start + idx,
            shift_min=shift_min,
        )
        _append_sweep_row(
            results,
            omega=omega,
            beta=beta,
            V0=V0,
            integral=integral,
            pieces=pieces,
            LB=pieces["LB_fixedV0"],
            sim=sim,
        )

    return _finalize_sweep_results(results)


def run_scaled_V0_sweep(
    omega_list,
    kappa_V0=1.0,
    a=1.0,
    b=0.0,
    E=1.0,
    lambda_c=0.5,
    u0=1,
    n_paths_mc=DEFAULT_N_PATHS_MC,
    n_grid=DEFAULT_INTERVAL_GRID_N,
    seed_start=1000,
    progress=None,
    shift_min=False,
):
    results = _empty_sweep_results()

    for idx, omega in enumerate(omega_list):
        beta = beta_from_omega(omega, a=a)
        V0_now = V0_from_omega(omega, kappa_V0=kappa_V0, a=a)
        if progress is not None:
            progress(idx=idx, omega=omega, beta=beta, V0=V0_now)

        integral, pieces = expected_hitting_time_integral(
            a=a,
            b=b,
            omega=omega,
            V0=V0_now,
            E=E,
            lambda_c=lambda_c,
            u0=u0,
            n_grid=n_grid,
            shift_min=shift_min,
        )
        sim = simulate_mc_hitting_times(
            a=a,
            b=b,
            omega=omega,
            V0=V0_now,
            E=E,
            lambda_c=lambda_c,
            u0=u0,
            n_paths=n_paths_mc,
            n_grid=n_grid,
            seed=seed_start + idx,
            shift_min=shift_min,
        )
        _append_sweep_row(
            results,
            omega=omega,
            beta=beta,
            V0=V0_now,
            integral=integral,
            pieces=pieces,
            LB=pieces["LB_scaledV0"],
            sim=sim,
        )

    return _finalize_sweep_results(results)
