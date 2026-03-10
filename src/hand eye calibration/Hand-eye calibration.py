import os
import time
import pickle
import numpy as np
import cv2

HOSTNAME = "172.16.0.2"        # Panda IP
MARKER_LENGTH = 0.078          # Unit: m (Aruco marker size)
MARKER_ID = 0                  # Aruco marker ID

DATASET_PKL = "handeye_dataset_option1.pkl"
OUT_B_T_C_TXT = "B_T_C_option1.txt"
OUT_E_T_T_TXT = "E_T_T_option1.txt"
OUT_REPORT_TXT = "handeye_validation_report.txt"

# Capture
N_SAMPLES_TARGET = 40          # Number of captures
MIN_TIME_BETWEEN_CAPTURES = 0.25
SETTLE_TIME_SEC = 0.05         # To be confirmed

DISPLAY = True                 # uses cv2.imshow;
WINDOW_NAME = "Hand-eye capture (c=capture, q=quit)"

# Per sample quality filtering, which sample to keep and which to reject
MAX_REPROJ_RMSE_PX = 2.5       # drop samples with reprojection RMSE above this
MIN_VIEW_ANGLE_DEG = 8.0       # drop samples with too-fronto-parallel poses (weak constraints)

# Pairing for AX=XB
PAIR_STRATEGY = "random"       # "random" or "consecutive"
MAX_PAIRS = 600
MIN_PAIR_ROT_DEG = 5.0         # discard motion pairs with too little relative rotation
MIN_PAIR_TRANS_M = 0.002       # discard motion pairs with too little translation

RNG_SEED = 0                   # Control randomness of random pair selection, for reproducibility

# Create 4x4 homogeneous transform from R,t
def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T

# Calculate inverse of homogeneous transform
def invert_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

# Forces R to become a valid 3D rotation matrix, even if R is corrupted by noise or numerical errors
def enforce_rotation(R):
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn

# Defines the rotation angle (in degrees) of a rotation matrix R
def rotation_angle_deg(R):
    tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))

# Rodrigues vector to Rotation matrix using open CV function
def rodrigues_to_R(rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3, 1))
    return R

# To convert rotation matrices to quaternions and used for averaging rotations
def rotmat_to_quat_wxyz(R):
    # (w,x,y,z)
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    q = np.empty(4, dtype=float)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        q[0] = 0.25 * S
        q[1] = (R[2, 1] - R[1, 2]) / S
        q[2] = (R[0, 2] - R[2, 0]) / S
        q[3] = (R[1, 0] - R[0, 1]) / S
    else:  # If the trace is non positive or small (rotation angle near 180 deg)
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q[0] = (R[2, 1] - R[1, 2]) / S
            q[1] = 0.25 * S
            q[2] = (R[0, 1] + R[1, 0]) / S
            q[3] = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q[0] = (R[0, 2] - R[2, 0]) / S
            q[1] = (R[0, 1] + R[1, 0]) / S
            q[2] = 0.25 * S
            q[3] = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q[0] = (R[1, 0] - R[0, 1]) / S
            q[1] = (R[0, 2] + R[2, 0]) / S
            q[2] = (R[1, 2] + R[2, 1]) / S
            q[3] = 0.25 * S
    q = q / np.linalg.norm(q)
    return q

def quat_to_rotmat_wxyz(q):
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=float)
    return enforce_rotation(R)

# Average a list of rotation matrices via quartenion averaging
def mean_rotation_quat(R_list):
    Q = []
    for R in R_list:
        q = rotmat_to_quat_wxyz(R)
        if q[0] < 0:  # enforce hemisphere
            q = -q
        Q.append(q)
    Q = np.stack(Q, axis=0)  # Nx4
    M = Q.T @ Q
    eigvals, eigvecs = np.linalg.eigh(M)
    q_mean = eigvecs[:, np.argmax(eigvals)]
    q_mean = q_mean / np.linalg.norm(q_mean)
    return quat_to_rotmat_wxyz(q_mean)

# 3D coordinates of the 4 corners of Aruco marker in it's own frame
def marker_object_points(L):
    return np.array(
        [
            [-L/2,  L/2, 0.0],
            [ L/2,  L/2, 0.0],
            [ L/2, -L/2, 0.0],
            [-L/2, -L/2, 0.0],
        ],
        dtype=np.float64
    )

# SolvePnP and compute reprojection RMSE
def solve_pnp_and_reproj(corners_px, K, dist, marker_length):
    obj_pts = marker_object_points(marker_length)
    img_pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)

    ok, rvec, tvec = cv2.solvePnP(
        obj_pts, img_pts, K, dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)

    if not ok:
        return False, None, None, np.inf

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = proj - img_pts
    rmse = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    return True, rvec.reshape(3), tvec.reshape(3), rmse

# Compute view angle of marker w.r.t camera optical axis using rvec
def view_angle_deg_from_rvec(rvec):
    # Marker normal is +Z in marker frame; camera sees it rotated by R
    R = rodrigues_to_R(rvec)
    # Rotate the normal to camera frame
    n_c = R @ np.array([0.0, 0.0, 1.0])
    # angle between normal and camera optical axis (+Z):
    c = np.clip(n_c[2] / (np.linalg.norm(n_c) + 1e-12), -1.0, 1.0)
    ang = np.degrees(np.arccos(c))
    # ang=0 means facing camera; near 90 means edge-on
    return float(ang)

# AX=XB solver (least squares)
# Rotation via nullspace of (I⊗R_A - R_B^T⊗I) vec(R)=0
# Translation via stacked LS: (R_A - I) t = R t_B - t_A

def solve_AX_XB(A_list, B_list):
    if len(A_list) != len(B_list) or len(A_list) < 3:
        raise ValueError("Need >=3 valid motion pairs for AX=XB.")

    # Rotation solve
    M = []
    I = np.eye(3)
    for A, B in zip(A_list, B_list):
        R_A = A[:3, :3]
        R_B = B[:3, :3]
        M.append(np.kron(I, R_A) - np.kron(R_B.T, I))
    M = np.vstack(M)

    _, _, Vt = np.linalg.svd(M)
    vecR = Vt[-1, :]
    R = enforce_rotation(vecR.reshape(3, 3))

    # Translation solve
    C = []
    d = []
    for A, B in zip(A_list, B_list):
        R_A = A[:3, :3]
        t_A = A[:3, 3]
        t_B = B[:3, 3]
        C.append(R_A - np.eye(3))
        d.append(R @ t_B - t_A)
    C = np.vstack(C)
    d = np.hstack(d)

    t, *_ = np.linalg.lstsq(C, d, rcond=None)
    X = make_T(R, t)
    return X

# Generate motion pairs (A_ij, B_ij) from (B_T_E_list, C_T_T_list)
def build_pairs(B_T_E_list, C_T_T_list, max_pairs=600, strategy="random", seed=0):
    N = len(B_T_E_list)
    if N != len(C_T_T_list):
        raise ValueError("B_T_E_list and C_T_T_list must be same length.")

    # candidate index pairs
    if strategy == "consecutive":
        cand = [(i, i+1) for i in range(N-1)]
    else:
        all_pairs = [(i, j) for i in range(N) for j in range(i+1, N)]
        rng = np.random.default_rng(seed)
        rng.shuffle(all_pairs)
        cand = all_pairs[:min(max_pairs * 3, len(all_pairs))]  # oversample, then filter

    A_list, B_list, kept = [], [], []
    for i, j in cand:
        A_ij = invert_T(B_T_E_list[i]) @ B_T_E_list[j]
        B_ij = invert_T(C_T_T_list[i]) @ C_T_T_list[j]

        rotA = rotation_angle_deg(A_ij[:3, :3])
        rotB = rotation_angle_deg(B_ij[:3, :3])
        transA = np.linalg.norm(A_ij[:3, 3])
        transB = np.linalg.norm(B_ij[:3, 3])

        if rotA < MIN_PAIR_ROT_DEG or rotB < MIN_PAIR_ROT_DEG:
            continue
        if transA < MIN_PAIR_TRANS_M or transB < MIN_PAIR_TRANS_M:
            continue

        A_list.append(A_ij)
        B_list.append(B_ij)
        kept.append((i, j))

        if len(A_list) >= max_pairs:
            break

    if len(A_list) < 10:
        raise RuntimeError(
            f"Too few valid motion pairs after filtering: {len(A_list)}. "
            f"Collect more samples with larger orientation/translation changes."
        )

    return A_list, B_list, kept

# Estimate B_T_C from all samples and X_E_T_T
def estimate_B_T_C(B_T_E_list, C_T_T_list, X_E_T_T):
    candidates = []
    for B_T_E, C_T_T in zip(B_T_E_list, C_T_T_list):
        B_T_C_i = B_T_E @ X_E_T_T @ invert_T(C_T_T)
        B_T_C_i[:3, :3] = enforce_rotation(B_T_C_i[:3, :3])
        candidates.append(B_T_C_i)

    ts = np.array([T[:3, 3] for T in candidates])
    Rs = [T[:3, :3] for T in candidates]

    t_mean = np.mean(ts, axis=0)
    R_mean = mean_rotation_quat(Rs)
    return make_T(R_mean, t_mean), candidates

# Validation report incluing all translation and rotation errors (per sample) with different metrics
def validation_report(B_T_E_list, C_T_T_list, X_E_T_T, B_T_C_mean):
    trans_err = []
    rot_err = []
    for B_T_E, C_T_T in zip(B_T_E_list, C_T_T_list):
        B_T_T_robot = B_T_E @ X_E_T_T
        B_T_T_cam = B_T_C_mean @ C_T_T
        T_err = invert_T(B_T_T_cam) @ B_T_T_robot
        trans_err.append(np.linalg.norm(T_err[:3, 3]))
        rot_err.append(rotation_angle_deg(T_err[:3, :3]))

    trans_err = np.array(trans_err)
    rot_err = np.array(rot_err)

    return {
        "n": int(len(trans_err)),
        "trans_err_m": trans_err,
        "rot_err_deg": rot_err,
        "trans_mean_m": float(np.mean(trans_err)),
        "trans_median_m": float(np.median(trans_err)),
        "trans_p95_m": float(np.percentile(trans_err, 95)),
        "trans_max_m": float(np.max(trans_err)),
        "rot_mean_deg": float(np.mean(rot_err)),
        "rot_median_deg": float(np.median(rot_err)),
        "rot_p95_deg": float(np.percentile(rot_err, 95)),
        "rot_max_deg": float(np.max(rot_err)),
    }

# Write validation report to text file
def write_report(rep, path):
    txt = []
    txt.append("Hand-Eye Validation (Marker on EE, eye-to-hand, AX=XB)")
    txt.append(f"Samples used: {rep['n']}")
    txt.append(
        "Translation error [mm]: "
        f"mean={rep['trans_mean_m']*1000:.2f}, "
        f"median={rep['trans_median_m']*1000:.2f}, "
        f"p95={rep['trans_p95_m']*1000:.2f}, "
        f"max={rep['trans_max_m']*1000:.2f}"
    )
    txt.append(
        "Rotation error [deg]:   "
        f"mean={rep['rot_mean_deg']:.2f}, "
        f"median={rep['rot_median_deg']:.2f}, "
        f"p95={rep['rot_p95_deg']:.2f}, "
        f"max={rep['rot_max_deg']:.2f}"
    )
    txt = "\n".join(txt) + "\n"
    print(txt)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)

# Marker with specified ID from detected corners/ids
def select_corners_by_id(corners, ids, marker_id):
    """
    corners: list of (1,4,2)
    ids: (M,1) or (M,)
    Returns (4,2) corners for that marker_id, or None.
    """
    if ids is None or corners is None:
        return None
    ids_flat = np.asarray(ids).reshape(-1)
    for k, mid in enumerate(ids_flat):
        if int(mid) == int(marker_id):
            return np.asarray(corners[k][0], dtype=np.float64)  # (4,2)
    return None

# Captures dataset interactively using panda_py and pose_estimator
def capture_dataset():
    import panda_py
    from pose_estimator import PoseEstimator 

    panda = panda_py.Panda(HOSTNAME)


    pose_est = PoseEstimator(np.loadtxt("realsense_extrinsic.txt"), marker_length=MARKER_LENGTH)
    K = np.asarray(pose_est.mtx, dtype=np.float64)
    dist = np.asarray(pose_est.dist, dtype=np.float64)

    dataset = []
    if os.path.exists(DATASET_PKL):
        with open(DATASET_PKL, "rb") as f:
            dataset = pickle.load(f)
        print(f"Loaded existing dataset with {len(dataset)} samples from {DATASET_PKL}")

    # CAPTURE INSTRUCTIONS
    # Attach ArUco marker rigidly to the Panda gripper tip.")
    # Move robot through diverse poses:")
    # Rotate wrist joints; change orientation strongly.")
    # Keep marker visible; avoid motion blur; avoid edge-of-FOV.")
    # Press 'c' to capture a sample, 'q' to finish)

    last_cap = 0.0

    while True:
        image, corners, ids, success, (rvec_raw, tvec_raw), capture_time = pose_est.estimate()

        # Visualization
        key = 255
        if DISPLAY and image is not None:
            disp = image.copy()
            if corners is not None and ids is not None:
                cv2.aruco.drawDetectedMarkers(disp, corners, ids)
            cv2.putText(disp, f"samples: {len(dataset)}/{N_SAMPLES_TARGET}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(WINDOW_NAME, disp)
            key = cv2.waitKey(1) & 0xFF

        # Quit
        if key == ord("q"):
            break

        # Capture
        if key == ord("c"):
            now = time.time()
            if now - last_cap < MIN_TIME_BETWEEN_CAPTURES:
                continue
            last_cap = now

            if not success:
                print("[SKIP] pose_estimator success=False")
                continue

            c_px = select_corners_by_id(corners, ids, MARKER_ID)
            if c_px is None:
                print(f"[SKIP] marker ID {MARKER_ID} not found in this frame")
                continue

            # Optional settle pause if you jogged robot then pressed capture
            time.sleep(SETTLE_TIME_SEC)

            # Robot FK
            q = panda.get_state().q
            B_T_E = panda_py.fk(q)

            # SolvePnP ourselves + reprojection RMSE
            ok, rvec, tvec, reproj_rmse = solve_pnp_and_reproj(c_px, K, dist, MARKER_LENGTH)
            if not ok:
                print("[SKIP] solvePnP failed")
                continue

            view_ang = view_angle_deg_from_rvec(rvec)
            if reproj_rmse > MAX_REPROJ_RMSE_PX:
                print(f"[SKIP] reproj_rmse={reproj_rmse:.2f}px > {MAX_REPROJ_RMSE_PX}px")
                continue
            if view_ang < MIN_VIEW_ANGLE_DEG:
                print(f"[SKIP] view_angle={view_ang:.1f}deg < {MIN_VIEW_ANGLE_DEG}deg (too fronto-parallel)")
                continue

            sample = {
                "time_wall": float(now),
                "capture_time": float(capture_time) if capture_time is not None else float("nan"),
                "success": True,
                "marker_id": int(MARKER_ID),
                "B_T_E": np.asarray(B_T_E, dtype=np.float64),
                "q": np.asarray(q, dtype=np.float64),
                "corners_px": np.asarray(c_px, dtype=np.float64),      # (4,2)
                "rvec": np.asarray(rvec, dtype=np.float64).reshape(3),
                "tvec": np.asarray(tvec, dtype=np.float64).reshape(3),
                "reproj_rmse_px": float(reproj_rmse),
                "view_angle_deg": float(view_ang),
            }

            dataset.append(sample)
            with open(DATASET_PKL, "wb") as f:
                pickle.dump(dataset, f)

            print(f"[CAP] {len(dataset)}/{N_SAMPLES_TARGET} | rmse={reproj_rmse:.2f}px | view={view_ang:.1f}deg")

            if len(dataset) >= N_SAMPLES_TARGET:
                print("Reached target sample count.")
                break

    if DISPLAY:
        cv2.destroyAllWindows()
    pose_est.stop()

    print(f"\nSaved dataset: {DATASET_PKL} ({len(dataset)} samples)")
    return dataset

# Load dataset from pkl and filter samples

def load_dataset_only(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    B_T_E_list = []
    C_T_T_list = []
    reproj_list = []

    for s in data:
        if not s.get("success", False):
            continue
        if int(s.get("marker_id", MARKER_ID)) != int(MARKER_ID):
            continue

        # Quality gate (in case you logged without filtering previously)
        rmse = float(s.get("reproj_rmse_px", 0.0))
        if rmse > MAX_REPROJ_RMSE_PX:
            continue

        B_T_E = np.asarray(s["B_T_E"], dtype=np.float64)
        rvec = np.asarray(s["rvec"], dtype=np.float64).reshape(3)
        tvec = np.asarray(s["tvec"], dtype=np.float64).reshape(3)

        C_T_T = make_T(enforce_rotation(rodrigues_to_R(rvec)), tvec)
        B_T_E_list.append(B_T_E)
        C_T_T_list.append(C_T_T)
        reproj_list.append(rmse)

    if len(B_T_E_list) < 12:
        raise RuntimeError(
            f"Need more valid samples after filtering. Got {len(B_T_E_list)}. "
            f"Capture ~25–50 with strong orientation diversity."
        )

    return B_T_E_list, C_T_T_list, np.array(reproj_list, dtype=float)


def main():
    # Option 1 CAPTURE
    # Uncomment to capture interactively each time
    # capture_dataset()

    # Option 2
    B_T_E_list, C_T_T_list, reproj = load_dataset_only(DATASET_PKL)
    print(f"Loaded {len(B_T_E_list)} valid samples from {DATASET_PKL}")
    print(f"Reprojection RMSE [px]: mean={np.mean(reproj):.2f}, p95={np.percentile(reproj,95):.2f}")

    # --------- 3) BUILD PAIRS ----------
    A_list, B_list, kept_pairs = build_pairs(
        B_T_E_list, C_T_T_list,
        max_pairs=MAX_PAIRS,
        strategy=PAIR_STRATEGY,
        seed=RNG_SEED
    )
    print(f"Using {len(A_list)} motion pairs (after filtering) for AX=XB")

    #  4) SOLVE AX=XB FOR X = E_T_T 
    X_E_T_T = solve_AX_XB(A_list, B_list)
    np.savetxt(OUT_E_T_T_TXT, X_E_T_T, fmt="%.10f")
    print(f"Saved E_T_T to {OUT_E_T_T_TXT}")

    #  5) ESTIMATE B_T_C 
    B_T_C_mean, B_T_C_candidates = estimate_B_T_C(B_T_E_list, C_T_T_list, X_E_T_T)
    np.savetxt(OUT_B_T_C_TXT, B_T_C_mean, fmt="%.10f")
    print(f"Saved B_T_C to {OUT_B_T_C_TXT}")

    # Candidate scatter (sanity)
    ts = np.array([T[:3, 3] for T in B_T_C_candidates])
    print(f"B_T_C translation candidates std [mm]: {np.std(ts, axis=0)*1000}")

    #  6) VALIDATE
    rep = validation_report(B_T_E_list, C_T_T_list, X_E_T_T, B_T_C_mean)
    write_report(rep, OUT_REPORT_TXT)
    print(f"Saved validation report to {OUT_REPORT_TXT}")

    print("\nOUTPUT SUMMARY")
    print("B_T_C (Base -> Camera):\n", B_T_C_mean)
    print("\nE_T_T (EE -> Target mount):\n", X_E_T_T)

    print("\nGuidelines (rough):")
    print("  - Good: translation mean < ~3–5 mm, rotation mean < ~0.5–1.0 deg")
    print("  - If worse: capture more samples with stronger wrist rotations,")
    print("             reduce blur, keep marker away from image edges,")
    print("             ensure correct marker_length and intrinsics.")

if __name__ == "__main__":
    main()
