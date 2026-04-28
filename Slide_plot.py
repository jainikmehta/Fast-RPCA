import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.covariance import MinCovDet

# ==========================================
# 1. Generate Simulated Data
# ==========================================
np.random.seed(42)

# Normal Data (Background pixels over time)
n_samples = 150
X_normal = np.random.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], n_samples)

# True Anomaly (The actual object we WANT to detect, e.g., a small drone)
X_true_anomaly = np.array([[-3.5, 4.5], [-3.2, 4.2], [-3.8, 4.8], [-3.0, 4.0]]) 

# Jitter Data (Camera moves, shifting the whole background AND the true anomaly)
shift = np.array([2.0, -1.5])
X_jitter_bg = X_normal + shift
X_jitter_anomaly = X_true_anomaly + shift

# Gross Corruption (A massive distractor object passing through)
n_outliers = 35
X_gross_corruption = np.random.multivariate_normal([5, -2], [[0.8, 0.4], [0.4, 0.8]], n_outliers)

# Datasets for fitting the models
X_fit_normal = np.vstack([X_normal, X_true_anomaly])
X_fit_corrupted = np.vstack([X_normal, X_true_anomaly, X_gross_corruption])

# ==========================================
# 2. Helper Functions
# ==========================================
def format_plot(ax, title):
    ax.set_xlim(-5, 8)
    ax.set_ylim(-6, 6)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])

def draw_pca_axes(ax, mean, components, variances, color):
    for length, vector in zip(variances, components):
        # Scale for visibility, using a fractional power to keep secondary axis visible
        v = vector * 2.0 * (length ** 0.35) 
        arrowprops = dict(arrowstyle='->', linewidth=3, shrinkA=0, shrinkB=0, color=color)
        ax.annotate('', mean + v, mean, arrowprops=arrowprops)

def draw_robust_pca_axes(ax, mcd, color):
    evals, evecs = np.linalg.eigh(mcd.covariance_)
    idx = np.argsort(evals)[::-1]
    evecs = evecs[:, idx].T
    evals = evals[idx]
    draw_pca_axes(ax, mcd.location_, evecs, evals, color)

# ==========================================
# 3. Model Fitting & Plotting
# ==========================================
fig, axes = plt.subplots(3, 2, figsize=(11, 13))
plt.subplots_adjust(hspace=0.3, wspace=0.1)

# --- ROW 1: GMM ---
gmm = GaussianMixture(n_components=1, covariance_type='full', random_state=42)
gmm.fit(X_normal) # Train strictly on normal background

# GMM Normal
ax = axes[0, 0]
ax.scatter(X_normal[:, 0], X_normal[:, 1], s=15, alpha=0.6, color='gray', label='Normal Background')
ax.scatter(X_true_anomaly[:, 0], X_true_anomaly[:, 1], s=35, color='lime', edgecolors='black', label='True Anomaly', zorder=5)
# Plot contours
xx, yy = np.meshgrid(np.linspace(-5, 8, 100), np.linspace(-6, 6, 100))
Z = -gmm.score_samples(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax.contour(xx, yy, Z, levels=np.linspace(Z.min(), Z.min() + 5, 4), cmap='Reds', alpha=0.5)
ax.legend(loc='upper right', fontsize=9)
format_plot(ax, "GMM: Ideal Conditions")

# GMM Jitter (Failure)
ax = axes[0, 1]
# Plot the shifted background as 'red' because GMM will flag it all as anomalous
ax.scatter(X_jitter_bg[:, 0], X_jitter_bg[:, 1], s=15, color='red', alpha=0.7, label='False Anomalies (Shifted BG)')
ax.scatter(X_jitter_anomaly[:, 0], X_jitter_anomaly[:, 1], s=35, color='lime', edgecolors='black', label='True Anomaly', zorder=5)
ax.contour(xx, yy, Z, levels=np.linspace(Z.min(), Z.min() + 5, 4), cmap='Reds', alpha=0.5)
ax.legend(loc='upper right', fontsize=9)
format_plot(ax, "GMM: Fails on Camera Jitter\n(Flags background as anomaly)")


# --- ROW 2: Standard PCA ---
pca_normal = PCA(n_components=2).fit(X_fit_normal)
pca_corrupted = PCA(n_components=2).fit(X_fit_corrupted)

# PCA Normal
ax = axes[1, 0]
ax.scatter(X_normal[:, 0], X_normal[:, 1], s=15, alpha=0.6, color='gray')
ax.scatter(X_true_anomaly[:, 0], X_true_anomaly[:, 1], s=35, color='lime', edgecolors='black', zorder=5)
draw_pca_axes(ax, pca_normal.mean_, pca_normal.components_, pca_normal.explained_variance_, 'blue')
format_plot(ax, "Standard PCA: Ideal Conditions")

# PCA Corrupted (Failure)
ax = axes[1, 1]
ax.scatter(X_normal[:, 0], X_normal[:, 1], s=15, alpha=0.6, color='gray')
ax.scatter(X_gross_corruption[:, 0], X_gross_corruption[:, 1], s=20, color='red', label='Gross Corruption')
ax.scatter(X_true_anomaly[:, 0], X_true_anomaly[:, 1], s=35, color='lime', edgecolors='black', label='True Anomaly', zorder=5)
draw_pca_axes(ax, pca_corrupted.mean_, pca_corrupted.components_, pca_corrupted.explained_variance_, 'red')
ax.legend(loc='upper right', fontsize=9)
format_plot(ax, "Standard PCA: Fails on Gross Corruptions\n(Axes severely skewed by distractor)")


# --- ROW 3: Robust PCA ---
mcd_normal = MinCovDet().fit(X_fit_normal)
mcd_corrupted = MinCovDet().fit(X_fit_corrupted)

# RPCA Normal
ax = axes[2, 0]
ax.scatter(X_normal[:, 0], X_normal[:, 1], s=15, alpha=0.6, color='gray')
ax.scatter(X_true_anomaly[:, 0], X_true_anomaly[:, 1], s=35, color='lime', edgecolors='black', zorder=5)
draw_robust_pca_axes(ax, mcd_normal, 'green')
format_plot(ax, "Robust PCA: Ideal Conditions")

# RPCA Corrupted (Success)
ax = axes[2, 1]
ax.scatter(X_normal[:, 0], X_normal[:, 1], s=15, alpha=0.6, color='gray')
ax.scatter(X_gross_corruption[:, 0], X_gross_corruption[:, 1], s=20, color='red', label='Gross Corruption (Ignored)')
ax.scatter(X_true_anomaly[:, 0], X_true_anomaly[:, 1], s=35, color='lime', edgecolors='black', label='True Anomaly', zorder=5)
draw_robust_pca_axes(ax, mcd_corrupted, 'green')
ax.legend(loc='upper right', fontsize=9)
format_plot(ax, "Robust PCA: Succeeds on Corruptions\n(Ignores distractor, maintains axes)")

# Final adjustments
fig.suptitle("Background Subtraction: Why Robust PCA Wins", fontsize=18, fontweight='bold', y=0.94)

plt.savefig("rpca_comparison_final.png", dpi=300, bbox_inches='tight', transparent=True)
plt.show()