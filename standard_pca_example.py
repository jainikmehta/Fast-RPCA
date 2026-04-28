import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- Configuration ---
plt.rcParams.update({'font.size': 11})
MAIN_TITLE_SIZE = 16
ANNOTATION_SIZE = 12

# --- Define the matrices ---
# Your specific diagonal matrix example
X = np.array([[15, 5, 5],
              [5, 15, 5],
              [5, 5, 15]])

# Scenario A: Standard PCA Smear (Average = 8.33)
L_PCA = np.full((3, 3), 8.33)
S_PCA = X - L_PCA

# Scenario B: Ideal Isolation (Robust PCA Solution, Background = 5)
L_ideal = np.full((3, 3), 5)
S_ideal = X - L_ideal

# --- Define the Plots ---
fig = plt.figure(figsize=(16, 9))
fig.suptitle("Robust PCA vs. Standard PCA: Why the $\ell_1$-Norm Wins", fontsize=MAIN_TITLE_SIZE, fontweight='bold')

# Custom grid layout
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.5], hspace=0.3, wspace=0.2)

# Color maps
cmap_raw = 'Greys'
cmap_s = 'coolwarm' 
VMIN_S, VMAX_S = -5, 15 
VMIN_RAW, VMAX_RAW = 0, 16 

def plot_matrix(ax, data, title, cmap, vmin, vmax, annot_color='black'):
    im = ax.imshow(data, cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, pad=12, fontweight='bold')
    
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            # Highlight negative ghosting artifacts in red
            text_color = 'red' if data[i, j] < 0 else annot_color
            # Format to 1 decimal place if it's a float, otherwise integer
            val_str = f"{data[i, j]:.1f}" if data[i, j] % 1 != 0 else f"{data[i, j]:.0f}"
            if val_str == "-0.0" or val_str == "0.0": val_str = "0"
            ax.text(j, i, val_str, ha='center', va='center', color=text_color, fontweight='bold', size=ANNOTATION_SIZE)
    return im

# --- ROW 1: THE INPUT & PROBLEM ---
# (0, 0): Raw Input X 
ax0 = fig.add_subplot(gs[0, 0])
plot_matrix(ax0, X, r"Raw Video Matrix $\mathbf{X}$", cmap_raw, VMIN_RAW, VMAX_RAW)
ax0.text(1, 2.8, "Diagonal Anomaly Path", color='black', ha='center', fontweight='bold')

# (0, 1) & (0, 2): Text explaining the shift in logic
ax1 = fig.add_subplot(gs[0, 1:])
ax1.set_axis_off()
ax1.set_title("The Robust PCA Objective: Principal Component Pursuit", fontsize=14, fontweight='bold', y=0.85)
logic_text = (
    r"Robust PCA abandons the rigid $\ell_2$-norm. Instead, it evaluates matrices based on:" "\n\n"
    r"$\min_{L, S} \|L\|_* + \lambda \|S\|_1$" "\n\n"
    r"1. $\mathbf{\|L\|_*}$ (Nuclear Norm): Forces the background to be Rank-1." "\n"
    r"2. $\mathbf{\|S\|_1}$ ($\ell_1$-Norm): Sums the absolute values. It severely penalizes 'ghosting' artifacts!"
)
ax1.text(0.5, 0.4, logic_text, ha='center', va='center', wrap=True, fontsize=12, linespacing=1.8)

# --- ROW 2: THE OUTPUT COMPARISON ---
# (1, 0): Standard PCA SMEAR
ax2 = fig.add_subplot(gs[1, 0])
plot_matrix(ax2, S_PCA, r"A) Standard PCA Smear ($S_{PCA}$)", cmap_s, VMIN_S, VMAX_S)
ax2.text(1, 2.8, "Negative (-3.3) Ghosting Artifacts", color='red', ha='center', fontweight='bold')

# (1, 1): Perfect Isolation
ax3 = fig.add_subplot(gs[1, 1])
plot_matrix(ax3, S_ideal, r"B) Robust PCA Ideal ($S_{ideal}$)", cmap_s, VMIN_S, VMAX_S)
ax3.text(1, 2.8, "Clean Isolation (0 background)", color='blue', ha='center', fontweight='bold')

# (1, 2): THE NORM COMPARISON TEXT BOX 
ax4 = fig.add_subplot(gs[1, 2])
ax4.set_axis_off()
ax4.set_title(r"The Scoreboard: Why $\ell_1$-Norm chooses the Ideal", fontsize=14, fontweight='bold', y=0.85)

comparison_text = (
    r"Both scenarios achieve a Rank-1 background. The tie-breaker is the $\ell_1$-norm of S:" "\n\n"
    r"$\ell_1$ Penalty for $S_{PCA}$ (A - Smear): $\mathbf{40}$" "\n"
    r"$3 \times (6.7) + 6 \times (|-3.3|) \approx 20 + 20 = 40$" "\n\n"
    r"$\ell_1$ Penalty for $S_{ideal}$ (B - Clean): $\mathbf{30}$" "\n"
    r"$3 \times (10) + 6 \times (0) = 30 + 0 = 30$" "\n\n"
    r"By mathematically penalizing every single non-zero pixel (the 'ghosts'), Robust PCA "
    r"realizes that the pristine, isolated extraction actually yields the lowest mathematical score. "
    r"The anomaly is perfectly separated!"
)
ax4.text(0.5, 0.35, comparison_text, ha='center', va='center', wrap=True, fontsize=12, linespacing=1.6)

# --- Final styling ---
fig.subplots_adjust(top=0.88, bottom=0.05, left=0.05, right=0.95)

plt.savefig("robust_pca_wins_l1_norm.png", dpi=300) 
# plt.show()