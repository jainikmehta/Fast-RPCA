import numpy as np
import cv2
import time
from sklearn.utils.extmath import randomized_svd

def rpca_ialm_standard(X, lam=None, tol=1e-5, max_iter=100):
    """Standard RPCA using Inexact ALM with full SVD."""
    Y = X / np.maximum(np.linalg.norm(X, 2), np.linalg.norm(X, np.inf) / lam if lam else 1.0)
    L, S = np.zeros_like(X), np.zeros_like(X)
    if lam is None: lam = 1 / np.sqrt(np.max(X.shape))
    mu, rho = 1.25 / np.linalg.norm(X, 2), 1.5
    
    for i in range(max_iter):
        # Update S
        temp_S = X - L + (1/mu) * Y
        S = np.maximum(temp_S - lam/mu, 0) + np.minimum(temp_S + lam/mu, 0)
        
        # Update L using FULL SVD
        temp_L = X - S + (1/mu) * Y
        U, sig, Vh = np.linalg.svd(temp_L, full_matrices=False)
        svp = (sig > 1/mu).sum()
        L = U[:, :svp] @ np.diag(sig[:svp] - 1/mu) @ Vh[:svp, :]
        
        # Check convergence
        Z = X - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu * 1e7)
        if np.linalg.norm(Z, 'fro') / np.linalg.norm(X, 'fro') < tol:
            break
    return L, S

def rpca_ialm_randomized(X, lam=None, tol=1e-5, max_iter=100, max_rank=10):
    """Accelerated RPCA using Randomized SVD. max_rank assumes a mostly static background."""
    Y = X / np.maximum(np.linalg.norm(X, 2), np.linalg.norm(X, np.inf) / lam if lam else 1.0)
    L, S = np.zeros_like(X), np.zeros_like(X)
    if lam is None: lam = 1 / np.sqrt(np.max(X.shape))
    mu, rho = 1.25 / np.linalg.norm(X, 2), 1.5
    
    for i in range(max_iter):
        # Update S
        temp_S = X - L + (1/mu) * Y
        S = np.maximum(temp_S - lam/mu, 0) + np.minimum(temp_S + lam/mu, 0)
        
        # Update L using RANDOMIZED SVD
        temp_L = X - S + (1/mu) * Y
        U, sig, Vh = randomized_svd(temp_L, n_components=max_rank, random_state=42)
        svp = (sig > 1/mu).sum()
        L = U[:, :svp] @ np.diag(sig[:svp] - 1/mu) @ Vh[:svp, :]
        
        # Check convergence
        Z = X - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu * 1e7)
        if np.linalg.norm(Z, 'fro') / np.linalg.norm(X, 'fro') < tol:
            break
    return L, S

def benchmark_and_save_rpca(input_path, output_path, max_frames=100, scale=0.4):
    """Reads video, benchmarks both algorithms, prints FPS, and saves side-by-side output."""
    cap = cv2.VideoCapture(input_path)
    frames = []
    
    print("Extracting video frames...")
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
    cap.release()
    
    if not frames:
        print("No frames were read. Check your video path.")
        return
        
    shape = frames[0].shape
    X = np.array([f.flatten() for f in frames]).T 
    X = X.astype(float) / 255.0 
    
    print(f"\nMatrix Shape: {X.shape} ({X.shape[0]} pixels x {X.shape[1]} frames)")
    
    # Run Standard IALM
    print("Running Standard IALM RPCA...")
    start_time = time.time()
    L_std, S_std = rpca_ialm_standard(X)
    std_time = time.time() - start_time
    print(f"Standard Time: {std_time:.2f}s | FPS: {X.shape[1]/std_time:.2f}")
    
    # Run Randomized IALM
    print("\nRunning Randomized IALM RPCA...")
    start_time = time.time()
    L_rand, S_rand = rpca_ialm_randomized(X, max_rank=5) 
    rand_time = time.time() - start_time
    print(f"Randomized Time: {rand_time:.2f}s | FPS: {X.shape[1]/rand_time:.2f}")
    print(f"Speedup Factor: {std_time/rand_time:.2f}x")

    # --- Video Saving Logic ---
    print(f"\nReconstructing and saving the Randomized RPCA output to {output_path}...")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # Width is multiplied by 3 for side-by-side viewing
    out = cv2.VideoWriter(output_path, fourcc, 20.0, (shape[1]*3, shape[0]), isColor=False)
    
    for i in range(X.shape[1]):
        # Reshape the columns back into 2D image arrays and scale to 0-255
        orig = (X[:, i].reshape(shape) * 255).astype(np.uint8)
        
        # Clip values between 0 and 1 before scaling to prevent overflow artifacts
        low_rank = (np.clip(L_rand[:, i], 0, 1).reshape(shape) * 255).astype(np.uint8)
        
        # Take the absolute value of S so moving objects appear as white on black
        sparse = (np.clip(np.abs(S_rand[:, i]), 0, 1).reshape(shape) * 255).astype(np.uint8)
        
        # Concatenate horizontally: [Original | Background | Foreground]
        combined_frame = np.hstack((orig, low_rank, sparse))
        out.write(combined_frame)
        
    out.release()
    print("Done! Video successfully saved.")

# Execution 
# Replace 'traffic.mp4' with your downloaded benchmark video
import os
base_dir = os.path.dirname(os.path.abspath(__file__))
in_path = os.path.join(base_dir, 'Dataset', 'Flying_Plane.mp4')
out_path = os.path.join(base_dir, 'Dataset', 'rpca_comparison_flying_plane_30.mp4')
benchmark_and_save_rpca(in_path, out_path, max_frames=30)