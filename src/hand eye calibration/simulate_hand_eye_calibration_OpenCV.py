from robot_visualization import AxesVisualizer, Robot
from compute_X import compute_X
import pyvista as pv
import numpy as np
import time
from scipy.spatial.transform import Rotation as R
import os

print("RUNNING FILE:", os.path.abspath(__file__))

# Create a plotter
plotter = pv.Plotter()

# TODO: load a list of informative joint positions from file
N = 40
q0 = np.array([0.0, -0.78539816, 0.0, -2.35619449, 0.0, 1.57079633, 0.78539816])

q_list = []
for k in range(N):
    s = 2.0 * np.pi * k / N

    q = q0.copy()

    # Vary arm configuration a bit (translation + different kinematic chains)
    q[0] += 0.4 * np.sin(s)           # q1
    q[3] += 0.3 * np.cos(0.7 * s)     # q4
    q[1] += 0.25 * np.cos(0.9 * s)    # q2
    q[2] += 0.20 * np.sin(1.1 * s)    # q3
    # Strong wrist orientation excitation (most important)
    q[5] += 0.9 * np.sin(1.3 * s)     # q6
    q[6] += 0.9 * np.cos(1.7 * s)     # q7

    q_list.append(q)

print(f"Generated {len(q_list)} joint targets.")
print("First q:", q_list[0])
print("Last  q:", q_list[-1])

def invert_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

E_T_T_true = np.eye(4)
E_T_T_true[0:3, 3] = np.array([0.0, 0.0, 0.1])  # 10 cm offset along z-axis of end-effector
E_T_T_true[:3, :3] = R.from_euler("xy", [15, 10], degrees=True).as_matrix()
B_T_C_true = np.eye(4)
B_T_C_true[0:3, 3] = np.array([0.6, 0.2, 0.8])  # 5 cm offset along x-axis of robot base

axes = AxesVisualizer(plotter, origin=[0, 0, 0], scale=1.0)
axes_cam = AxesVisualizer(plotter, origin=[0, 0, 0], scale=0.15)
axes_tgt = AxesVisualizer(plotter, origin=[0, 0, 0], scale=0.15)
axes_ee  = AxesVisualizer(plotter, origin=[0, 0, 0], scale=0.15)

# Load a robot from URDF
robot = Robot("model/fer_franka_hand_identified.urdf", plotter=plotter, color="lightgray", opacity=1.0)

B_T_E_list = []
C_T_T_list = []

B_T_C_inv = invert_T(B_T_C_true)

for idx, q_target in enumerate(q_list):
    # print(f"Moving to position {idx+1}/{len(q_list)}: {q_target}")
    # print(q_target)
    # Update robot visualization to the target joint configuration
    robot.update(q_target)

    # TODO: simulate pose estimation (Target to camera)
    B_T_E = robot.robot.link_fk(q_target, "fer_hand_tcp")
    B_T_E = np.array(B_T_E)
    # print(f"Reached {idx+1}/{len(q_list)} | EE position [m]: {B_T_E[:3,3]}")

    B_T_T = B_T_E @ E_T_T_true
    C_T_T = B_T_C_inv @ B_T_T

    B_T_E_list.append(B_T_E)
    C_T_T_list.append(C_T_T)

    # Visualize the current pose
    axes_ee.update(position=B_T_E[:3, 3], rotation=B_T_E[:3, :3])
    axes_tgt.update(position=B_T_T[:3, 3], rotation=B_T_T[:3, :3])
    axes_cam.update(position=B_T_C_true[:3, 3], rotation=B_T_C_true[:3, :3])

print("Collected samples:")
print("B_T_E_list:", len(B_T_E_list))
print("C_T_T_list:", len(C_T_T_list))
    
# TODO: run calibration algorithm here
E_T_T_est = compute_X(B_T_E_list, C_T_T_list, B_T_C_true)
print("\nE_T_T_est:\n", E_T_T_est)
print("\nE_T_T_true:\n", E_T_T_true)

i = 0
left  = B_T_E_list[i] @ E_T_T_est
right = B_T_C_true @ C_T_T_list[i]
Terr = invert_T(right) @ left

print("Consistency trans [mm]:", np.linalg.norm(Terr[:3,3]) * 1000)
print("Consistency rot [deg]:", R.from_matrix(Terr[:3, :3]).magnitude() * 180 / np.pi)

# Show the visualization
plotter.show()