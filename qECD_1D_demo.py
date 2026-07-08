import numpy as np
import matplotlib.pyplot as plt
from qECD_1D_fn import simulate, plot_heatmap, plot_potential, prob_in_window_int, prob_in_window
from qECD_1D_fn import simulate, plot_heatmap_potential


# Simulating wavefunction over time

ω_val = 4
a_val = 1.0
V0_over_beta = 0.3
beta = a_val**2 * ω_val**2 / 8
V0_val = V0_over_beta * beta

x, t_saved, prob_matrix, a, b, ω, V0 = simulate(a=a_val, b=0, ω=ω_val, V0=V0_val, p0=0.0, t_max=0.6)

# plot_heatmap(x, t_saved, prob_matrix, a=a, save_path='heatmap.png')
# plot_potential(x, a, b, ω=ω, V0=V0, save_path='potential_plot.png')

plot_heatmap_potential(
    x,
    t_saved,
    prob_matrix,
    a=a,
    b=b,
    ω=ω,
    V0=V0,
    x_min=-3,
    x_max=3,
    save_path="heatmap_potential.png",
)


# # Simulating probability

# p, t_cross = prob_in_window(x, t_saved, prob_matrix, center=a, epsilon=0.5)
# ratio, t_hit = prob_in_window_int(x, t_saved, prob_matrix, center=a, epsilon=0.2)

# fig, ax = plt.subplots()
# ax.plot(t_saved[1:], ratio)
# ax.set_title('ratio(t)')
# ax.set_yscale('log')
# plt.tight_layout()
# plt.show()
