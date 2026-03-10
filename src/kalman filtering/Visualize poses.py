import pickle as pkl
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# CONFIG: choose which run to visualize
# ----------------------------
PKL_FILE = "captured_poses_slow.pkl"  # or captured_poses_static.pkl

SOL1_NPZ = "poses_kf_fullR.npz"
SOL2_NPZ = "poses_kf_cam_fullR_world.npz"
SOL3_NPZ = "poses_kf_pixel_world.npz"

# ----------------------------
# 1) Load raw PKL
# ----------------------------
with open(PKL_FILE, "rb") as f:
    captured_poses = pkl.load(f)

# Your tuple format: (t, success, O_T_OBJ, t_C_raw, t_C_filt, corners, capture_time, captured_flag)
timestamps = np.array([t for t, *_ in captured_poses])

# raw world (O frame) from O_T_OBJ
positions_O = np.array([T[:3, 3] for _, _, T, *_ in captured_poses])

# raw camera translation from t_C_raw (3x1)
positions_C = np.array([t_C_raw[:, 0].tolist() for _, _, _, t_C_raw, *_ in captured_poses])

# corners for pixel plots
corners = [corners for _, _, _, _, _, corners, _, _ in captured_poses]
corners = [c for c in corners if c is not None]
corner1 = [c[0][0][0] for c in corners]
corner2 = [c[0][0][1] for c in corners]
corner3 = [c[0][0][2] for c in corners]
corner4 = [c[0][0][3] for c in corners]

# ----------------------------
# 2) Load solution outputs (filtered trajectories)
# ----------------------------
# Solution 1: world-frame KF
sol1 = np.load(SOL1_NPZ)
t1 = sol1["times"]
O_raw_sol1 = sol1["poses"]
O_kf_sol1  = sol1["kf_positions"]

# Solution 2: camera-frame KF + world output
sol2 = np.load(SOL2_NPZ)
t2 = sol2["times"]
C_raw_sol2 = sol2["posC_raw"]
C_kf_sol2  = sol2["posC_kf"]
O_raw_sol2 = sol2["posO_raw"]
O_kf_sol2  = sol2["posO_kf"]

# Solution 3: pixel EKF + world output
sol3 = np.load(SOL3_NPZ)
t3 = sol3["times"]
C_raw_sol3 = sol3["posC_raw"]
C_ekf_sol3 = sol3["posC_kf"]
O_raw_sol3 = sol3["posO_raw"]
O_ekf_sol3 = sol3["posO_kf"]

# ----------------------------
# 3) Plot camera-frame XYZ vs time (raw + Sol2 + Sol3)
# ----------------------------
labels = ["x", "y", "z"]
for ax_i in range(3):
    plt.figure()
    plt.plot(t2, C_raw_sol2[:, ax_i], alpha=0.35, label=f"Raw C {labels[ax_i]}")
    plt.plot(t2, C_kf_sol2[:, ax_i], label=f"Solution 2 (KF in C) {labels[ax_i]}")
    plt.plot(t3, C_ekf_sol3[:, ax_i], label=f"Solution 3 (Pixel EKF → C) {labels[ax_i]}")
    plt.xlabel("Time [s]")
    plt.ylabel(f"{labels[ax_i]} [m]")
    plt.title(f"Camera-frame {labels[ax_i]}(t): raw vs Solution 2 vs Solution 3")
    plt.grid(True)
    plt.legend()

# ----------------------------
# 4) Plot world-frame XYZ vs time (raw + Sol1 + Sol2 + Sol3)
# ----------------------------
for ax_i in range(3):
    plt.figure()
    plt.plot(t1, O_raw_sol1[:, ax_i], alpha=0.35, label=f"Raw O {labels[ax_i]}")
    plt.plot(t1, O_kf_sol1[:, ax_i], label=f"Solution 1 (Full-R KF in O) {labels[ax_i]}")
    plt.plot(t2, O_kf_sol2[:, ax_i], label=f"Solution 2 (KF in C → O) {labels[ax_i]}")
    plt.plot(t3, O_ekf_sol3[:, ax_i], label=f"Solution 3 (Pixel EKF → O) {labels[ax_i]}")
    plt.xlabel("Time [s]")
    plt.ylabel(f"{labels[ax_i]} [m]")
    plt.title(f"World-frame {labels[ax_i]}(t): raw vs Sol1 vs Sol2 vs Sol3")
    plt.grid(True)
    plt.legend()

# ----------------------------
# 5) 3D Trajectory in camera frame (raw + Sol2 + Sol3)
# ----------------------------
ax = plt.figure().add_subplot(111, projection="3d")
ax.plot(C_raw_sol2[:, 0], C_raw_sol2[:, 1], C_raw_sol2[:, 2], alpha=0.35, label="Raw C")
ax.plot(C_kf_sol2[:, 0],  C_kf_sol2[:, 1],  C_kf_sol2[:, 2],  label="Solution 2 KF (C)")
ax.plot(C_ekf_sol3[:, 0], C_ekf_sol3[:, 1], C_ekf_sol3[:, 2], label="Solution 3 Pixel EKF (C)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("3D Trajectory (Camera frame)")
ax.legend()

# ----------------------------
# 6) 3D Trajectory in world frame (raw + Sol1 + Sol2 + Sol3)
# ----------------------------
ax = plt.figure().add_subplot(111, projection="3d")
ax.plot(O_raw_sol1[:, 0], O_raw_sol1[:, 1], O_raw_sol1[:, 2], alpha=0.35, label="Raw O")
ax.plot(O_kf_sol1[:, 0],  O_kf_sol1[:, 1],  O_kf_sol1[:, 2],  label="Solution 1 KF (O)")
ax.plot(O_kf_sol2[:, 0],  O_kf_sol2[:, 1],  O_kf_sol2[:, 2],  label="Solution 2 KF (C→O)")
ax.plot(O_ekf_sol3[:, 0], O_ekf_sol3[:, 1], O_ekf_sol3[:, 2], label="Solution 3 Pixel EKF (→O)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("3D Trajectory (World frame)")
ax.legend()

# ----------------------------
# 7) Corner pixel plot (unchanged from your script)
# ----------------------------
plt.figure()
plt.plot(corner1, label="corner1", alpha=0.7)
plt.plot(corner2, label="corner2", alpha=0.7)
plt.plot(corner3, label="corner3", alpha=0.7)
plt.plot(corner4, label="corner4", alpha=0.7)
plt.xlabel("Frame index")
plt.ylabel("Pixel coordinate")
plt.title("Aruco corners (pixel space)")
plt.grid(True)
plt.legend()

plt.show()
