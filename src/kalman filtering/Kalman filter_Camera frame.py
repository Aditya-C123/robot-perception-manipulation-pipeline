import pickle
import numpy as np

# ============================================================
# INPUTS
# ============================================================
DYNAMIC_PKL = "captured_poses_slow.pkl"
STATIC_PKL  = "captured_poses_static.pkl"

O_T_C_TXT   = "O_T_C.txt"   # 4x4 transform from your calibration

# ============================================================
# OUTPUT
# ============================================================
OUT_NPZ = "poses_kf_cam_fullR_world.npz"

# ============================================================
# KF TUNING (keep same as Solution 1 for fair comparison)
# ============================================================
q_pos = 1e-6
q_vel = 5e-4
P_pos0 = 1e-3
P_vel0 = 10.0
R_EPS  = 1e-12


# ============================================================
# HELPERS
# ============================================================
def load_txt_matrix(path, shape):
    A = np.loadtxt(path, dtype=float)
    A = np.asarray(A)
    if A.shape != shape:
        raise ValueError(f"{path} must be shape {shape}, got {A.shape}")
    return A


def invert_T(T):
    """Invert a rigid 4x4 transform."""
    R = T[:3, :3]
    t = T[:3, 3]
    Tinv = np.eye(4)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3]  = -R.T @ t
    return Tinv


def vec3_from_3x1(v):
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.size != 3:
        raise ValueError(f"Expected 3 elements, got {np.asarray(v).shape}")
    return a


def load_from_8field_pkl(pkl_path):
    """
    Your entry format (len=8):
    (t, success, O_T_OBJ, t_C_raw, t_C_filt, corners, capture_time, captured_flag)

    Returns:
      times (N,)
      posC_raw (N,3) from t_C_raw
      posO_raw (N,3) from O_T_OBJ[:3,3]
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    times, posC, posO = [], [], []

    for entry in data:
        t = entry[0]
        success = entry[1]
        if not success:
            continue

        O_T_OBJ = np.asarray(entry[2])
        if O_T_OBJ.shape != (4, 4):
            continue

        t_C_raw = entry[3]

        times.append(float(t))
        posO.append(O_T_OBJ[:3, 3])
        posC.append(vec3_from_3x1(t_C_raw))

    times = np.asarray(times)
    posC  = np.asarray(posC)
    posO  = np.asarray(posO)

    if posC.size == 0:
        raise ValueError(f"No valid entries found in {pkl_path}")

    idx = np.argsort(times)
    return times[idx], posC[idx], posO[idx]


def process_matrices(dt, q_pos, q_vel):
    """Constant-velocity model."""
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


def transform_points(T_A_B, p_B):
    """
    Apply 4x4 transform to Nx3 points:
      p_A = R*p_B + t
    """
    R = T_A_B[:3, :3]
    t = T_A_B[:3, 3]
    return (p_B @ R.T) + t  # (N,3)


def choose_best_O_T_C_direction(O_T_C, posC_raw, posO_raw):
    """
    Decide whether O_T_C maps C->O (p_O = O_T_C * p_C) or O->C.
    We pick the direction that best matches the already-logged posO_raw.
    """
    O_T_C_inv = invert_T(O_T_C)

    # Hypothesis 1: O_T_C is C->O
    posO_from_C_h1 = transform_points(O_T_C, posC_raw)
    err1 = np.mean(np.linalg.norm(posO_from_C_h1 - posO_raw, axis=1))

    # Hypothesis 2: O_T_C is O->C, so C->O is inverse
    posO_from_C_h2 = transform_points(O_T_C_inv, posC_raw)
    err2 = np.mean(np.linalg.norm(posO_from_C_h2 - posO_raw, axis=1))

    if err1 <= err2:
        print(f"[OK] Using O_T_C as C->O (mean error {err1:.6f} m, vs {err2:.6f} m)")
        return O_T_C
    else:
        print(f"[OK] Using inverse(O_T_C) as C->O (mean error {err2:.6f} m, vs {err1:.6f} m)")
        return O_T_C_inv


# ============================================================
# 1) LOAD DATA
# ============================================================
times, posC_raw, posO_raw = load_from_8field_pkl(DYNAMIC_PKL)
times_s, posC_static, posO_static = load_from_8field_pkl(STATIC_PKL)

print("Dynamic samples:", posC_raw.shape[0])
print("Static samples :", posC_static.shape[0])

# ============================================================
# 2) FULL R IN CAMERA FRAME FROM STATIC DATA  (SOLUTION 2)
# ============================================================
R_full_C = np.cov(posC_static.T) + np.eye(3) * R_EPS
print("\nFull measurement covariance R (camera frame):")
print(R_full_C)

# ============================================================
# 3) KF INIT (CAMERA FRAME)
# ============================================================
x = np.zeros(6)
x[:3] = posC_raw[0]
x[3:] = 0.0

P = np.eye(6) * P_pos0
P[3:6, 3:6] = np.eye(3) * P_vel0

H = np.zeros((3, 6))
H[0, 0] = 1.0
H[1, 1] = 1.0
H[2, 2] = 1.0

# ============================================================
# 4) RUN KF ON CAMERA POSITIONS
# ============================================================
N = posC_raw.shape[0]
kf_posC = np.zeros_like(posC_raw)

for k in range(N):
    dt = 0.0 if k == 0 else float(times[k] - times[k-1])
    if dt <= 0:
        dt = 1e-3

    F, Q = process_matrices(dt, q_pos, q_vel)

    # Predict
    x = F @ x
    P = F @ P @ F.T + Q

    # Update
    z = posC_raw[k]
    innov = z - (H @ x)
    S = H @ P @ H.T + R_full_C
    K = P @ H.T @ np.linalg.inv(S)

    x = x + K @ innov
    P = (np.eye(6) - K @ H) @ P

    kf_posC[k] = x[:3]

# ============================================================
# 5) CAMERA->WORLD TRANSFORM (FILTERED OUTPUT)
# ============================================================
O_T_C = load_txt_matrix(O_T_C_TXT, (4, 4))
C_T_O = invert_T(O_T_C)

# Auto-detect direction so your world output matches your logged posO_raw best
T_C_to_O = choose_best_O_T_C_direction(O_T_C, posC_raw, posO_raw)

# Transform raw + filtered camera positions into world frame
posO_fromC_raw = transform_points(T_C_to_O, posC_raw)
posO_kf         = transform_points(T_C_to_O, kf_posC)

# ============================================================
# 6) METRICS (REPORT BOTH CAMERA + WORLD)
# ============================================================
# Camera metrics
var_raw_C = np.var(posC_raw, axis=0)
var_kf_C  = np.var(kf_posC, axis=0)
rmse_kf_C = np.sqrt(np.mean((kf_posC - posC_raw) ** 2, axis=0))
vel_raw_C, _ = finite_diff(posC_raw, times)
vel_kf_C,  _ = finite_diff(kf_posC, times)
std_vel_raw_C = np.std(vel_raw_C, axis=0)
std_vel_kf_C  = np.std(vel_kf_C, axis=0)
lag_samp_y_C, lag_time_y_C = estimate_peak_lag(posC_raw[:, 1], kf_posC[:, 1], times)

# World metrics (compare against the logged world positions)
var_raw_O = np.var(posO_raw, axis=0)
var_kf_O  = np.var(posO_kf, axis=0)
rmse_kf_O = np.sqrt(np.mean((posO_kf - posO_raw) ** 2, axis=0))
vel_raw_O, _ = finite_diff(posO_raw, times)
vel_kf_O,  _ = finite_diff(posO_kf, times)
std_vel_raw_O = np.std(vel_raw_O, axis=0)
std_vel_kf_O  = np.std(vel_kf_O, axis=0)
lag_samp_y_O, lag_time_y_O = estimate_peak_lag(posO_raw[:, 1], posO_kf[:, 1], times)

print("\n===== Solution 2: KF in CAMERA frame + world output =====")

print("\n[CAMERA] Variance raw / KF:", var_raw_C, var_kf_C)
print("[CAMERA] RMSE KF vs raw:", rmse_kf_C)
print("[CAMERA] Std vel raw / KF:", std_vel_raw_C, std_vel_kf_C)
print(f"[CAMERA] Peak-lag on y: {lag_time_y_C:.6f} s ({lag_samp_y_C} samples)")

print("\n[WORLD] Variance raw / KF:", var_raw_O, var_kf_O)
print("[WORLD] RMSE KF vs raw:", rmse_kf_O)
print("[WORLD] Std vel raw / KF:", std_vel_raw_O, std_vel_kf_O)
print(f"[WORLD] Peak-lag on y: {lag_time_y_O:.6f} s ({lag_samp_y_O} samples)")

# ============================================================
# 7) SAVE NPZ FOR VISUALIZATION / COMPARISON WITH SOLUTION 1
# ============================================================
np.savez(
    OUT_NPZ,
    times=times,

    # Camera frame
    posC_raw=posC_raw,
    posC_kf=kf_posC,
    R_full_C=R_full_C,

    # World frame (logged + derived from camera transform)
    posO_raw=posO_raw,
    posO_fromC_raw=posO_fromC_raw,
    posO_kf=posO_kf,

    # Transforms used
    O_T_C=O_T_C,
    C_T_O=C_T_O,
    C_to_O_used=T_C_to_O,

    # KF params
    q_pos=q_pos,
    q_vel=q_vel,
    P_pos0=P_pos0,
    P_vel0=P_vel0
)

print(f"\nSaved output to {OUT_NPZ}")
