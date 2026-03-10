import numpy as np
import cv2

# ============================================================
# Minimal compute_X module for simulation
# Matches your "final" script logic: build_pairs + solve_AX_XB
# ============================================================

# Defaults (can be overridden by passing args to compute_X)
PAIR_STRATEGY = "random"   # "random" or "consecutive"
MAX_PAIRS = 600
MIN_PAIR_ROT_DEG = 5.0
MIN_PAIR_TRANS_M = 0.002
RNG_SEED = 0


# -------------------------
# SE(3) helpers
# -------------------------
def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def invert_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def enforce_rotation(R):
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn


def rotation_angle_deg(R):
    tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


# -------------------------
# AX = XB solver (same as your final script)
# Rotation via nullspace of (I⊗R_A - R_B^T⊗I) vec(R)=0
# Translation via LS: (R_A - I) t = R t_B - t_A
# -------------------------
def solve_AX_XB(A_list, B_list):
    if len(A_list) != len(B_list) or len(A_list) < 3:
        raise ValueError("Need >=3 valid motion pairs for AX=XB.")

    I = np.eye(3)

    def build_M(formulation):
        M_rows = []
        for A, B in zip(A_list, B_list):
            R_A = enforce_rotation(A[:3, :3])
            R_B = enforce_rotation(B[:3, :3])

            if formulation == 1:
                # vec column-stacking convention often written as:
                # (I ⊗ R_A - R_B^T ⊗ I) vec(R) = 0
                M_rows.append(np.kron(I, R_A) - np.kron(R_B.T, I))
            elif formulation == 2:
                # alternative valid vec convention:
                # (R_A ⊗ I - I ⊗ R_B^T) vec(R) = 0
                M_rows.append(np.kron(R_A, I) - np.kron(I, R_B.T))
            else:
                raise ValueError("Bad formulation")
        return np.vstack(M_rows)

    def rot_residual(R):
        s = 0.0
        for A, B in zip(A_list, B_list):
            R_A = enforce_rotation(A[:3, :3])
            R_B = enforce_rotation(B[:3, :3])
            s += np.linalg.norm(R_A @ R - R @ R_B, ord="fro")
        return s

    def solve_translation(R):
        C = []
        d = []
        for A, B in zip(A_list, B_list):
            R_A = enforce_rotation(A[:3, :3])
            t_A = A[:3, 3]
            t_B = B[:3, 3]
            C.append(R_A - np.eye(3))
            d.append(R @ t_B - t_A)
        C = np.vstack(C)
        d = np.hstack(d)
        t, *_ = np.linalg.lstsq(C, d, rcond=None)
        return t

    best = None

    # Try both kron formulations + both reshape orders + transpose variants
    for formulation in (1, 2):
        M = build_M(formulation)
        _, _, Vt = np.linalg.svd(M)
        vecR = Vt[-1, :]

        candidates = [
            vecR.reshape(3, 3, order="F"),
            vecR.reshape(3, 3, order="C"),
            vecR.reshape(3, 3, order="F").T,
            vecR.reshape(3, 3, order="C").T,
        ]

        for R0 in candidates:
            R = enforce_rotation(R0)
            t = solve_translation(R)
            X = make_T(R, t)

            score = rot_residual(R)  # rotation part dominates correctness
            # (optional) add small translation consistency penalty:
            score += 0.01 * np.linalg.norm(t)

            if best is None or score < best[0]:
                best = (score, X, formulation, R0)

    # return best X
    return best[1]

# -------------------------
# Pair generation (same logic as your final script)
# -------------------------
def build_pairs(
    B_T_E_list,
    C_T_T_list,
    max_pairs=MAX_PAIRS,
    strategy=PAIR_STRATEGY,
    seed=RNG_SEED,
    min_pair_rot_deg=MIN_PAIR_ROT_DEG,
    min_pair_trans_m=MIN_PAIR_TRANS_M,
):
    N = len(B_T_E_list)
    if N != len(C_T_T_list):
        raise ValueError("B_T_E_list and C_T_T_list must be same length.")

    # Candidate index pairs
    if strategy == "consecutive":
        cand = [(i, i + 1) for i in range(N - 1)]
    else:
        all_pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        rng = np.random.default_rng(seed)
        rng.shuffle(all_pairs)
        # oversample then filter (same as your final script)
        cand = all_pairs[: min(max_pairs * 3, len(all_pairs))]

    A_list, B_list, kept = [], [], []
    for i, j in cand:
        A_ij = invert_T(B_T_E_list[i]) @ B_T_E_list[j]
        B_ij = invert_T(C_T_T_list[i]) @ C_T_T_list[j]

        rotA = rotation_angle_deg(A_ij[:3, :3])
        rotB = rotation_angle_deg(B_ij[:3, :3])
        transA = np.linalg.norm(A_ij[:3, 3])
        transB = np.linalg.norm(B_ij[:3, 3])

        if rotA < min_pair_rot_deg or rotB < min_pair_rot_deg:
            continue
        if transA < min_pair_trans_m or transB < min_pair_trans_m:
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

def compute_X(B_T_E_list, C_T_T_list):
    A_list, B_list, _ = build_pairs(B_T_E_list, C_T_T_list)
    X_E_T_T = solve_AX_XB(A_list, B_list)
    return X_E_T_T



