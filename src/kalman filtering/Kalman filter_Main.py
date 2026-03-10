import pickle
import numpy as np

FILENAME = "motion_planner_data_clean.pkl"

with open(FILENAME, "rb") as f:
    data = pickle.load(f)

poses = []
times = []

for entry in data:
    t, capture_time, success, O_T_OBJ = entry
    if not success:
        continue
    T = np.array(O_T_OBJ)
    p = T[0:3, 3]
    poses.append(p)
    times.append(t)

poses = np.array(poses)   # shape (N, 3)
times = np.array(times)   # shape (N,)
print("Valid detections:", poses.shape[0])

# Ensure times are sorted (should already be)
sort_idx = np.argsort(times)
times = times[sort_idx]
poses = poses[sort_idx]

var_raw = np.var(poses, axis=0)  # [var_x, var_y, var_z]
print("Raw variance [x,y,z]:", var_raw)


# ---------- 2. Build Kalman filter (constant-velocity model) ----------

N = poses.shape[0]

state_dim = 6
meas_dim = 3

x = np.zeros((state_dim,))
x[0:3] = poses[0]
x[3:6] = 0.0

P = np.eye(state_dim) * 1e-3      # small pos uncertainty
P[3:6, 3:6] = np.eye(3) * 10.0    # large vel uncertainty (faster adaptation)

# Measurement matrix
H = np.zeros((meas_dim, state_dim))
H[0, 0] = 1.0
H[1, 1] = 1.0
H[2, 2] = 1.0

# ---- New: set R based on expected marker noise, not trajectory variance ----
# Load static calibration:
static = np.load("static_measurements.npy")     # Nx3

meas_var = np.var(static, axis=0)               # actual measured noise
R = np.diag(meas_var)

print("Using R from static measurement:", R)

# ---- New: process noise tuned for smooth but responsive motion ----
q_pos = 1e-6
q_vel = 5e-4

def process_matrices(dt):
    F = np.eye(state_dim)
    F[0, 3] = dt
    F[1, 4] = dt
    F[2, 5] = dt

    Q = np.zeros((state_dim, state_dim))
    Q[0, 0] = q_pos * dt
    Q[1, 1] = q_pos * dt
    Q[2, 2] = q_pos * dt
    Q[3, 3] = q_vel * dt
    Q[4, 4] = q_vel * dt
    Q[5, 5] = q_vel * dt

    return F, Q


# ---------- 3. Run Kalman filter over all measurements ----------

kf_positions = np.zeros_like(poses)  # filtered positions

for k in range(N):
    if k == 0:
        dt = 0.0
    else:
        dt = times[k] - times[k-1]
        if dt <= 0:
            dt = 1e-3

    # Build F, Q based on dt
    F, Q = process_matrices(dt)

    # ---- Predict step ----
    x = F @ x
    P = F @ P @ F.T + Q

    # ---- Update step ----
    z = poses[k]  # measurement [x_meas, y_meas, z_meas]
    y_res = z - H @ x          # innovation
    S = H @ P @ H.T + R        # innovation covariance
    K = P @ H.T @ np.linalg.inv(S)  # Kalman gain

    x = x + K @ y_res
    P = (np.eye(state_dim) - K @ H) @ P

    # Store filtered position
    kf_positions[k] = x[0:3]


# ---------- 4. Compare variances and save results ----------

var_kf = np.var(kf_positions, axis=0)

print("Raw variance [x,y,z]:", var_raw)
print("KF variance [x,y,z]:", var_kf)

np.savez("poses_kf.npz",
         times=times,
         poses=poses,
         kf_positions=kf_positions,
         R=np.diag(R),
         q_pos=q_pos,
         q_vel=q_vel)

print("Saved poses_kf.npz")
