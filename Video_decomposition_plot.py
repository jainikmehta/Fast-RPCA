import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Set up the figure with a white background
fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.axis('off')

# --- 1. Draw Video Frames (2D Matrices) ---
frame_width = 1.5
frame_height = 2.0
frame_x_start = 0.5
frame_y_start = 2.0

colors = ['#4A90E2', '#50E3C2', '#F5A623'] # Distinct colors for frames
labels = ['Frame 1', 'Frame 2', '... Frame n']

for i in range(3):
    # Offset each frame slightly to look like a sequence
    x = frame_x_start + (i * 1.8)
    
    if i == 2: # Add ellipsis gap
        ax.text(x - 0.5, frame_y_start + frame_height/2, "...", fontsize=24, fontweight='bold', va='center', ha='center')
        x += 0.5

    # Draw the frame
    rect = patches.Rectangle((x, frame_y_start), frame_width, frame_height, 
                             linewidth=2, edgecolor='black', facecolor=colors[i], alpha=0.7)
    ax.add_patch(rect)
    
    # Add grid lines to represent pixels
    for j in range(1, 4):
        ax.plot([x, x + frame_width], [frame_y_start + j*(frame_height/4), frame_y_start + j*(frame_height/4)], color='black', alpha=0.3)
    for j in range(1, 3):
        ax.plot([x + j*(frame_width/3), x + j*(frame_width/3)], [frame_y_start, frame_y_start + frame_height], color='black', alpha=0.3)
        
    ax.text(x + frame_width/2, frame_y_start - 0.3, labels[i], ha='center', fontsize=12, fontweight='bold')

ax.text(frame_x_start + 2.5, frame_y_start + frame_height + 0.4, "2D Video Frames\n(Each $M \\times N$ pixels)", 
        ha='center', fontsize=14, fontweight='bold')

# --- 2. Draw the Flattening Arrows ---
arrow_x = 7.0
arrow_y = 3.0
ax.annotate('', xy=(arrow_x + 1.2, arrow_y), xytext=(arrow_x, arrow_y),
            arrowprops=dict(facecolor='black', width=3, headwidth=10))
ax.text(arrow_x + 0.6, arrow_y + 0.3, "Flatten\n(Vectorize)", ha='center', fontsize=12, fontweight='bold')

# --- 3. Draw the Final Matrix (1D Columns) ---
matrix_x_start = 9.0
col_width = 0.5
col_height = 4.0
matrix_y_start = 1.0

# Matrix Brackets
ax.text(matrix_x_start - 0.4, matrix_y_start + col_height/2, "[", fontsize=80, va='center', ha='center', fontfamily='monospace')
ax.text(matrix_x_start + 2.5 + col_width, matrix_y_start + col_height/2, "]", fontsize=80, va='center', ha='center', fontfamily='monospace')

for i in range(3):
    x = matrix_x_start + (i * 1.0)
    
    if i == 2:
        ax.text(x - 0.25, matrix_y_start + col_height/2, "...", fontsize=20, fontweight='bold', va='center', ha='center')
        x += 0.5

    # Draw the column vector
    rect = patches.Rectangle((x, matrix_y_start), col_width, col_height, 
                             linewidth=2, edgecolor='black', facecolor=colors[i], alpha=0.7)
    ax.add_patch(rect)
    
    # Add horizontal lines to represent flattened pixels
    for j in range(1, 12):
        ax.plot([x, x + col_width], [matrix_y_start + j*(col_height/12), matrix_y_start + j*(col_height/12)], color='black', alpha=0.3)
        
    ax.text(x + col_width/2, matrix_y_start - 0.3, f"Col {1 if i==0 else (2 if i==1 else 'n')}", ha='center', fontsize=10)

ax.text(matrix_x_start + 1.25, matrix_y_start + col_height + 0.4, "Spatiotemporal Matrix $X$\n($MN \\times n$)", 
        ha='center', fontsize=14, fontweight='bold')

# Set layout limits to ensure everything fits
ax.set_xlim(0, 13)
ax.set_ylim(0, 6)

# Save with a solid white background
plt.savefig("frame_to_vector_illustration.png", dpi=300, bbox_inches='tight', transparent=False, facecolor='white')
plt.show()