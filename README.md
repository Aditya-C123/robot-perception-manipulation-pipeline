# robot-perception-manipulation-pipeline
ROS2-based perception-to-control pipeline for robotic manipulation including pose estimation, Kalman filtering, and coordinate transformations.
## Overview

The system integrates:

- Vision-based pose estimation
- Kalman filtering for state estimation
- Camera-to-robot coordinate transformation
- Motion planning interface for robotic manipulation

The pipeline was developed and evaluated on a physical robotic manipulator.

## System Architecture

Perception → State Estimation → Coordinate Transformation → Motion Planning

## Key Components

### Pose Estimation
ArUco marker detection using OpenCV with Intel RealSense RGB-D camera.

### State Estimation
Custom Kalman filter for robust pose tracking under measurement noise and partial occlusion.

### Calibration
Eye-to-hand calibration to map camera frame coordinates to robot base frame.

### Motion Interface
Integration with motion planning pipeline for reactive manipulation.

## Tools

Python  
ROS2  
OpenCV  
Intel RealSense  
NumPy  

## Author

Aditya Chaudhary  
M.Sc. Electromobility – Robotics & Autonomous Systems  
FAU Erlangen-Nürnberg
