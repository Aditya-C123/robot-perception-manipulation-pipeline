import pickle
import numpy as np

# =========================
# USER INPUTS
# =========================
DYNAMIC_PKL = "captured_poses_slow.pkl"          # dynamic run
STATIC_PKL  = "captured_poses_static.pkl"        # static run (marker not moving)
O_T_C_TXT   = "O_T_C.txt"                        # 4x4 extrinsic (world<-camera)

OUT_NPZ     = "poses_kf_cam_aniso_1b.npz"

# KF tuning (keep fixed for fair comparison)
q_pos = 1e-6
q_vel = 5e-4

# Initial covariance
P_pos0 = 1e-3
P_vel0 = 10.0

# Numerical stabilizer
R_EPS = 1e-12

# If your world y-axis is the axis you always use for lag,
# set this index accordingly (0=x, 1=y, 2=z)
LAG_AXIS = 1


# =========================
# HELPERS
# =========================
def load_O_T_C(txt_path: str) -> np.ndarray:
    """Load 4x4 transform matrix from a text file."""
    T = np.loadtxt(txt_path)
    T = np.array(T, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"O_T_C must be 4x4, got {T.shape}")
    return T


def load_from_pkl_8tuple(pkl_path: str):
    """
    Load your 8-tuple format:
    data[0] example:
      (t, success, O_T_OBJ, t_C, t_C_filt, corners, capture_time, captured_flag)

    Returns:
      times: (N,)
      posO:  (N,3) world positions from O_T_OBJ translation
      posC:  (N,3) camera positions from t_C (3x1)
      corners_list: list (N) or None entries
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    times, posO, posC = [], [], []
    corners_list = []

    for entry in data:
        if len(entry) != 8:
            raise ValueError(f"Expected 8-tuple entries but got len={len(entry)} in {pkl_path}")

        t, success, O_T_OBJ, t_C, t_C_filt, corners, capture_time, captured_flag = entry
        if not success:
            continue

        O_T_OBJ = np.array(O_T_OBJ, dtype=float)
        pO = O_T_OBJ[:3, 3].reshape(3)

        t_C = np.array(t_C, dtype=float)  # expected shape (3,1) or (3,)
        pC = t_C.reshape(-1)
        if pC.shape[0] != 3:
            raise ValueError(f"t_C must contain 3 values, got shape {t_C.shape}")

        times.append(float(t))
        posO.append(pO)
        posC.append(pC)
        corners_list.append(corners)

    times = np.array(times)
    posO  = np.array(posO)
    posC  = np.array(posC)

    # sort by time
    idx = np.argsort(times)
    return times[idx], posO[idx], posC[idx], [corners_list[i] for i in idx]


def finite_diff(pos: np.ndarray, times: np.ndarray):
    """Velocity by finite differences with safe dt handling. Returns (vel, mean_dt)."""
    dt = np.diff(times)
    valid = dt > 0
    mean_dt = np.mean(dt[valid]) if np.any(valid) else 1.0
    dt[~valid] = mean_dt
    v = np.diff(pos, axis=0) / dt[:, None]
    return v, mean_dt


def estimate_peak_lag(raw_1d: np.ndarray, filt_1d: np.ndarray, times: np.ndarray):
    """
    Peak-based lag: + means filtered peak occurs later than raw peak.
    Returns (lag_samples, lag_time_seconds).
    """
    i_raw = int(np.argmax(raw_1d))
    i_flt = int(np.argmax(filt_1d))
    return (i_flt - i_raw), float(times[i_flt] - times[i_raw])


def process_matrices(dt: float, q_pos: float, q_vel: float):
    """Constant-velocity model: state [x,y,z,vx,vy,vz]."""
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


# =========================
# 1) LOAD DATA
# =========================
O_T_C = load_O_T_C(O_T_C_TXT)
R_OC = O_T_C[:3, :3]
t_OC = O_T_C[:3, 3]

times_dyn, posO_raw_dyn, posC_raw_dyn, corners_dyn = load_from_pkl_8tuple(DYNAMIC_PKL)
times_sta, posO_raw_sta, posC_raw_sta, corners_sta = load_from_pkl_8tuple(STATIC_PKL)

print(f"Dynamic samples: {len(times_dyn)}")
print(f"Static samples : {len(times_sta)}")

# Basic sanity
if len(times_dyn) < 5:
    raise RuntimeError("Too few dynamic samples to run filtering.")
if len(times_sta) < 20:
    print("[WARN] Static sample count is small; R estimate may be noisy.")

# =========================
# 2) BUILD ANISOTROPIC R_C FROM STATIC CAMERA DATA
# =========================
# We model uncertainty aligned with camera axes: x/y lateral, z depth.
# Estimate per-axis variances from static camera positions:
varC = np.var(posC_raw_sta, axis=0)  # [var_x, var_y, var_z] in camera frame

# Optional: enforce anisotropy if your static dataset is too "clean" to reveal it.
# Many systems show var_z >> var_x,var_y; if not, you may still enforce:
# varC[2] = max(varC[2], 5.0 * max(varC[0], varC[1]))

R_C = np.diag(varC) + np.eye(3) * R_EPS

print("\n[Solution 1b] Camera-frame anisotropic R_C (diag from static):")
print("varC:", varC)
print("R_C:\n", R_C)

# =========================
# 3) KALMAN FILTER IN CAMERA FRAME
# =========================
N = len(times_dyn)

# State x = [xC, yC, zC, vxC, vyC, vzC]
x = np.zeros(6)
x[0:3] = posC_raw_dyn[0]
x[3:6] = 0.0

P = np.eye(6) * P_pos0
P[3:6, 3:6] = np.eye(3) * P_vel0

# Measurement model z = H x + v
H = np.zeros((3, 6))
H[0, 0] = 1.0
H[1, 1] = 1.0
H[2, 2] = 1.0

posC_kf = np.zeros_like(posC_raw_dyn)
posC_kf[0] = x[0:3]

for k in range(1, N):
    dt = float(times_dyn[k] - times_dyn[k - 1])
    if dt <= 0:
        dt = 1e-3

    F, Q = process_matrices(dt, q_pos=q_pos, q_vel=q_vel)

    # Predict
    x = F @ x
    P = F @ P @ F.T + Q

    # Update (camera measurement)
    z = posC_raw_dyn[k]
    y_res = z - (H @ x)
    S = H @ P @ H.T + R_C
    K = P @ H.T @ np.linalg.inv(S)

    x = x + K @ y_res
    P = (np.eye(6) - K @ H) @ P

    posC_kf[k] = x[0:3]

# =========================
# 4) TRANSFORM FILTERED CAMERA POSE TO WORLD
# =========================
# pO = R_OC * pC + t_OC
posO_kf = (R_OC @ posC_kf.T).T + t_OC.reshape(1, 3)

# =========================
# 5) METRICS (camera + world), inline with your style
# =========================
# Camera metrics: compare rawC vs filteredC
varC_raw = np.var(posC_raw_dyn, axis=0)
varC_kf  = np.var(posC_kf, axis=0)

rmseC_kf = np.sqrt(np.mean((posC_kf - posC_raw_dyn) ** 2, axis=0))

velC_raw, mean_dt = finite_diff(posC_raw_dyn, times_dyn)
velC_kf,  _       = finite_diff(posC_kf, times_dyn)

stdvC_raw = np.std(velC_raw, axis=0)
stdvC_kf  = np.std(velC_kf, axis=0)

lag_samp_C, lag_time_C = estimate_peak_lag(
    posC_raw_dyn[:, LAG_AXIS], posC_kf[:, LAG_AXIS], times_dyn
)

# World metrics: compare rawO vs filtered world output
varO_raw = np.var(posO_raw_dyn, axis=0)
varO_kf  = np.var(posO_kf, axis=0)

rmseO_kf = np.sqrt(np.mean((posO_kf - posO_raw_dyn) ** 2, axis=0))

velO_raw, _ = finite_diff(posO_raw_dyn, times_dyn)
velO_kf,  _ = finite_diff(posO_kf, times_dyn)

stdvO_raw = np.std(velO_raw, axis=0)
stdvO_kf  = np.std(velO_kf, axis=0)

lag_samp_O, lag_time_O = estimate_peak_lag(
    posO_raw_dyn[:, LAG_AXIS], posO_kf[:, LAG_AXIS], times_dyn
)

print("\n==================== Solution 1b Results ====================")
print("[CAMERA] Variance raw / KF:", varC_raw, varC_kf)
print("[CAMERA] RMSE KF vs raw  :", rmseC_kf)
print("[CAMERA] Std vel raw / KF:", stdvC_raw, stdvC_kf)
print(f"[CAMERA] Peak-lag on axis {LAG_AXIS}: {lag_time_C:.6f} s ({lag_samp_C} samples)")

print("\n[WORLD]  Variance raw / KF:", varO_raw, varO_kf)
print("[WORLD]  RMSE KF vs raw  :", rmseO_kf)
print("[WORLD]  Std vel raw / KF:", stdvO_raw, stdvO_kf)
print(f"[WORLD]  Peak-lag on axis {LAG_AXIS}: {lag_time_O:.6f} s ({lag_samp_O} samples)")

# =========================
# 6) SAVE OUTPUT FOR VISUALIZATION
# =========================
np.savez(
    OUT_NPZ,
    times=times_dyn,

    # Raw + filtered in CAMERA
    posC_raw=posC_raw_dyn,
    posC_kf=posC_kf,

    # Raw + filtered in WORLD
    posO_raw=posO_raw_dyn,
    posO_kf=posO_kf,

    # Optionally store corners for your pixel plots (may contain None entries)
    corners=np.array(corners_dyn, dtype=object),

    # Parameters for reproducibility
    R_C=R_C,
    varC_static=varC,
    q_pos=q_pos,
    q_vel=q_vel,
    P_pos0=P_pos0,
    P_vel0=P_vel0,
    O_T_C=O_T_C
)

print(f"\nSaved: {OUT_NPZ}")
