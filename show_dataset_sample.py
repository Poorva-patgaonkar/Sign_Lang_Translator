"""
Interactive Dataset Visualizer for Indian Sign Language (ISL).
Loads and displays the exact 3D skeleton and motion trajectory for any of the 51 vocabulary classes.
"""
import os
import sys
import glob
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Hand skeleton connections (21 MediaPipe landmark pairs)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17)              # Palm base
]


def visualize_sign(sign_name: str, signer: str = "signer_1", data_dir: str = "data"):
    sign_dir = os.path.join(data_dir, signer, sign_name)
    if not os.path.exists(sign_dir):
        print(f"[Error] Sign '{sign_name}' not found under {sign_dir}.")
        print("Available signs in dataset:")
        all_signs = sorted(os.listdir(os.path.join(data_dir, signer)))
        print(", ".join(all_signs))
        return

    files = glob.glob(os.path.join(sign_dir, "*.npy"))
    if not files:
        print(f"[Error] No .npy files found in {sign_dir}.")
        return

    sample_path = files[0]
    seq = np.load(sample_path)  # shape (30, 126)
    print(f"\nLoaded '{sign_name}' sample: {sample_path} (Shape: {seq.shape})")

    # Determine which hands are active
    # Left hand is 0:63, Right hand is 63:126
    left_active = np.any(np.abs(seq[:, :63]) > 1e-4)
    right_active = np.any(np.abs(seq[:, 63:]) > 1e-4)

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection="3d")

    # Plot 3 time slices: start (t=0), middle (t=15), end (t=29)
    time_indices = [0, 15, 29]
    colors = ["#3b82f6", "#10b981", "#ef4444"]
    alphas = [0.4, 0.7, 1.0]

    for t_idx, col, alpha in zip(time_indices, colors, alphas):
        frame = seq[t_idx]

        # Draw Right Hand
        if right_active:
            rh = frame[63:].reshape(21, 3)
            ax.scatter(rh[:, 0], rh[:, 2], rh[:, 1], c=col, s=30, alpha=alpha, label=f"Right Hand (t={t_idx})")
            for p1, p2 in HAND_CONNECTIONS:
                ax.plot([rh[p1, 0], rh[p2, 0]], [rh[p1, 2], rh[p2, 2]], [rh[p1, 1], rh[p2, 1]], c=col, alpha=alpha, linewidth=1.5)

        # Draw Left Hand
        if left_active:
            lh = frame[:63].reshape(21, 3)
            ax.scatter(lh[:, 0], lh[:, 2], lh[:, 1], c=col, s=30, alpha=alpha, marker="^", label=f"Left Hand (t={t_idx})")
            for p1, p2 in HAND_CONNECTIONS:
                ax.plot([lh[p1, 0], lh[p2, 0]], [lh[p1, 2], lh[p2, 2]], [lh[p1, 1], lh[p2, 1]], c=col, alpha=alpha, linewidth=1.5, linestyle="--")

    ax.set_xlabel("X (Left <-> Right)")
    ax.set_ylabel("Z (Depth)")
    ax.set_zlabel("Y (Vertical Height)")
    ax.set_title(f"3D Gesture Trajectory: '{sign_name.upper()}' (Dataset Sample)", fontsize=13, fontweight="bold")
    ax.view_init(elev=20, azim=-60)
    plt.tight_layout()

    out_img = f"sample_visual_{sign_name}.png"
    plt.savefig(out_img, dpi=180)
    print(f"Saved 3D trajectory plot to: {out_img}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize 3D ISL Dataset Samples")
    parser.add_argument("--sign", type=str, default="hello", help="Name of the sign class (e.g. hello, C, water, 1)")
    parser.add_argument("--signer", type=str, default="signer_1", help="Signer profile (signer_1 to signer_5)")
    args = parser.parse_args()

    visualize_sign(args.sign, signer=args.signer)
