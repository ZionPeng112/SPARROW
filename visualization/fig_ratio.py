import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 16,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.linewidth': 1.2,
    'axes.labelsize': 18,
    'axes.titlesize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.figsize': (10, 7),
    'lines.linewidth': 2,
    'lines.markersize': 8,
    'grid.alpha': 0.3,
    'axes.grid': True,
    'grid.linewidth': 0.5
})

gamma_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# RL-based methods
rlawm_data   = [0.723, 0.834, 0.891, 0.923, 0.951, 0.939, 0.912, 0.876, 0.834]
sparrow_data = [0.748, 0.856, 0.911, 0.943, 0.975, 0.961, 0.934, 0.897, 0.852]
morphmark_data = [0.678, 0.756, 0.823, 0.867, 0.892, 0.876, 0.845, 0.812, 0.789]
crmark_data    = [0.634, 0.723, 0.789, 0.834, 0.856, 0.843, 0.821, 0.798, 0.767]

# Logit-based methods
kgw_data      = [0.567, 0.654, 0.723, 0.789, 0.812, 0.798, 0.776, 0.743, 0.712]
remark_data   = [0.589, 0.673, 0.741, 0.806, 0.829, 0.814, 0.793, 0.761, 0.728]
semstamp_data = [0.554, 0.638, 0.708, 0.771, 0.798, 0.783, 0.758, 0.724, 0.693]
watme_data    = [0.541, 0.621, 0.694, 0.756, 0.781, 0.769, 0.743, 0.711, 0.678]

fig, ax = plt.subplots(figsize=(9, 5))

# SPARROW — most prominent
ax.plot(gamma_values, sparrow_data, 'P-', color='#1ABC9C', linewidth=3.5,
        markersize=11, label='SPARROW', markerfacecolor='#1ABC9C',
        markeredgecolor='white', markeredgewidth=2, zorder=15)

# RLAWM
ax.plot(gamma_values, rlawm_data, 'o-', color='#E74C3C', linewidth=3,
        markersize=10, label='RLAWM', markerfacecolor='#E74C3C',
        markeredgecolor='white', markeredgewidth=2, zorder=10)

# Other RL-based
ax.plot(gamma_values, morphmark_data, 's--', color='#3498DB', linewidth=2.5,
        markersize=9, label='MorphMark', markerfacecolor='#3498DB',
        markeredgecolor='white', markeredgewidth=1.5)

ax.plot(gamma_values, crmark_data, '^-.', color='#F39C12', linewidth=2.5,
        markersize=9, label='CRMark', markerfacecolor='#F39C12',
        markeredgecolor='white', markeredgewidth=1.5)

# Logit-based methods (thinner, muted colors)
ax.plot(gamma_values, kgw_data, 'd:', color='#9B59B6', linewidth=2,
        markersize=8, label='KGW', markerfacecolor='#9B59B6',
        markeredgecolor='white', markeredgewidth=1.5)

ax.plot(gamma_values, remark_data, 'v:', color='#7F8C8D', linewidth=2,
        markersize=8, label='REMARK', markerfacecolor='#7F8C8D',
        markeredgecolor='white', markeredgewidth=1.5)

ax.plot(gamma_values, semstamp_data, 'h:', color='#E67E22', linewidth=2,
        markersize=8, label='SemStamp', markerfacecolor='#E67E22',
        markeredgecolor='white', markeredgewidth=1.5)

ax.plot(gamma_values, watme_data, 'x:', color='#2C3E50', linewidth=2,
        markersize=8, label='WatME', markerfacecolor='#2C3E50',
        markeredgecolor='white', markeredgewidth=1.5)

ax.set_xlabel('Green Vocabulary Ratio (γ)', fontsize=18, fontweight='bold')
ax.set_ylabel('TPR@1%', fontsize=18, fontweight='bold')
ax.set_xlim(0.05, 0.95)
ax.set_ylim(0.50, 1.00)
ax.set_xticks(gamma_values)
ax.set_yticks(np.arange(0.5, 1.05, 0.1))
ax.grid(True, linestyle='-', alpha=0.2, linewidth=0.5)
ax.set_axisbelow(True)

legend = ax.legend(loc='lower right', frameon=True, fancybox=True,
                   shadow=True, ncol=2, fontsize=15)
legend.get_frame().set_facecolor('#FFFFFF')
legend.get_frame().set_alpha(0.9)
legend.get_frame().set_edgecolor('#CCCCCC')
legend.get_frame().set_linewidth(1)

for spine in ax.spines.values():
    spine.set_linewidth(1.2)
    spine.set_color('#333333')

plt.tight_layout()
plt.show()
