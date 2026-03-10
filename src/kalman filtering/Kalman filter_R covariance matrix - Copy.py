import pickle
import numpy as np

# ============================================================
# FILES
# ============================================================
DYNAMIC_PKL = "captured_poses_slow.pkl"        # dynamic motion
STATIC_PKL  = "captured_poses_static.pkl"     # static calibration (marker not moving)
OUT_NPZ     = "poses_kf_fullR.npz"

# ============================================================
# KF TUNING (keep fixed for fair comparison)
# ============================================================
q_pos = 1e-6
q_vel = 5e-4

P_pos0 = 1e-3
P_vel0 = 10.0

R_EPS = 1e-12   # regularization for numerical stability


# ============================================================
# HELPERS (MATCHES YOUR 8-FIELD STRUCTURE)
# ============================================================
def load_positions_O_from_8field_pkl(pkl_path):
    """
    Entry format (length=8):
    (t, success, O_T_OBJ, t_C_raw, t_C_filt, corners, capture_time, captured_flag)

    Returns:
      times (N,), poses_O (N,3) extracted from O_T_OBJ[:3,3]
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    times = []
    poses = []

    for entry in data:
        # unpack by index to avoid issues
        t = entry[0]
        success = entry[1]
        O_T_OBJ = entry[2]

        if not success:
            continue

        T = np.asarray(O_T_OBJ)
        if T.shape != (4, 4):
            continue

        poses.append(T[0:3, 3])
        times.append(t)

    times = np.asarray(times)
    poses = np.asarray(poses)

    if poses.size == 0:
        raise ValueError(f"No valid poses loaded from {pkl_path}")

    idx = np.argsort(times)
    return times[idx], poses[idx]


def process_matrices(dt, q_pos, q_vel):
    """Constant-velocity state transition F and diagonal process noise Q."""
    F = np.eye(6)
    F[0, 3] = dt
    F[1, 4] = dt
    F[2, 5] = dt

    Q = np.zeros((6, 6))
    Q[0, 0] = q_pos * dt
    Q[1, 1] = q_pos * dt
    Q[2, 2] = q_pos * dt
    Q[3, 3] = q_vel * dt
    Q[4, 4] = q_vel * dt
    Q[5, 5] = q_vel * dt

    return F, Q


def finite_diff(pos, times):
    dt = np.diff(times)
    valid = dt > 0
    mean_dt = np.mean(dt[valid]) if np.any(valid) else 1.0
    dt[~valid] = mean_dt
    v = np.diff(pos, axis=0) / dt[:, None]
    return v, mean_dt


def estimate_peak_lag(raw, filt, times):
    i_raw = np.argmax(raw)
    i_filt = np.argmax(filt)
    return i_filt - i_raw, times[i_filt] - times[i_raw]


# ============================================================
# 1) LOAD DATA
# ============================================================
times, poses = load_positions_O_from_8field_pkl(DYNAMIC_PKL)
times_static, poses_static = load_positions_O_from_8field_pkl(STATIC_PKL)

N = poses.shape[0]
print("Dynamic samples:", N)
print("Static samples :", poses_static.shape[0])

var_raw = np.var(poses, axis=0)
print("Raw variance [x,y,z]:", var_raw)


# ============================================================
# 2) FULL (NON-DIAGONAL) R FROM STATIC DATA  (SOLUTION 1)
# ============================================================
R_full = np.cov(poses_static.T)
R_full += np.eye(3) * R_EPS

print("\nFull measurement covariance R (from static):")
print(R_full)


# ============================================================
# 3) INITIALIZE KF
# ============================================================
x = np.zeros(6)
x[0:3] = poses[0]      # initial position
x[3:6] = 0.0           # initial velocity

P = np.eye(6) * P_pos0
P[3:6, 3:6] = np.eye(3) * P_vel0

H = np.zeros((3, 6))
H[0, 0] = 1.0
H[1, 1] = 1.0
H[2, 2] = 1.0


# ============================================================
# 4) RUN KF
# ============================================================
kf_positions = np.zeros_like(poses)

for k in range(N):
    if k == 0:
        dt = 0.0
    else:
        dt = float(times[k] - times[k - 1])
        if dt <= 0:
            dt = 1e-3

    F, Q = process_matrices(dt, q_pos, q_vel)

    # Predict
    x = F @ x
    P = F @ P @ F.T + Q

    # Update
    z = poses[k]
    y = z - (H @ x)
    S = H @ P @ H.T + R_full
    K = P @ H.T @ np.linalg.inv(S)

    x = x + K @ y
    P = (np.eye(6) - K @ H) @ P

    kf_positions[k] = x[0:3]


# ============================================================
# 5) METRICS
# ============================================================
var_kf = np.var(kf_positions, axis=0)
rmse_kf = np.sqrt(np.mean((kf_positions - poses) ** 2, axis=0))

vel_raw, mean_dt = finite_diff(poses, times)
vel_kf, _ = finite_diff(kf_positions, times)

std_vel_raw = np.std(vel_raw, axis=0)
std_vel_kf = np.std(vel_kf, axis=0)

lag_samples_y, lag_time_y = estimate_peak_lag(poses[:, 1], kf_positions[:, 1], times)

print("\n===== Solution 1: Full-R KF (3D pose space) =====")
print("Variance [x,y,z]:")
print("  Raw:", var_raw)
print("  KF :", var_kf)

print("\nRMSE vs raw [x,y,z]:")
print("  KF :", rmse_kf)

print("\nStd of velocity [x,y,z]:")
print("  Raw:", std_vel_raw)
print("  KF :", std_vel_kf)

print("\nPeak-based lag on y-axis:")
print(f"  KF: {lag_time_y:.6f} s ({lag_samples_y} samples)")


# ============================================================
# 6) SAVE OUTPUT FOR VISUALIZATION
# ============================================================
np.savez(
    OUT_NPZ,
    times=times,
    poses=poses,
    kf_positions=kf_positions,
    R_full=R_full,
    q_pos=q_pos,
    q_vel=q_vel,
    P_pos0=P_pos0,
    P_vel0=P_vel0
)

print(f"\nSaved output to {OUT_NPZ}")
