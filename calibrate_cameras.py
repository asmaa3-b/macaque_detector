# calibrate_cameras.py
"""
Estimate camera extrinsics (rotation and translation) for cam0, cam1, cam2
from known 3D checkerboard points and 2D image observations.

Outputs:
    - Prints R and t for each camera
    - Saves all extrinsics to camera_extrinsics.json

Coordinate convention:
    World frame == checkerboard frame used in observations.json (points_3d).
    The estimated [R | t] maps world coordinates to camera coordinates:
        X_cam = R * X_world + t
"""

import json
import os
from typing import Dict, Any

import numpy as np
import cv2


def load_intrinsics(path: str) -> Dict[str, Any]:

    """
    Load the camera intrinsic parameters from a JSON file.

    The file "intrinsics.json" contains, for each camera:
        - K: 3x3 intrinsic matrix
        - distortion: lens distortion parameters
        - width, height: image size
    """
    with open(path, "r") as f:
        data = json.load(f)
    return data


def load_observations(path: str) -> Dict[str, Any]:

    """
    Load checkerboard observations from a JSON file.

    The file "observations.json" contains, for each camera:
        - points_3d: 3D positions of checkerboard corners (in meters)
        - points_2d: 2D pixel coordinates of the same corners in the image
    """
    with open(path, "r") as f:
        data = json.load(f)
    return data


def estimate_extrinsics(points_3d, points_2d, K, dist_coeffs):
    """
    Estimate camera pose using PnP.

    Args:
        points_3d: (N, 3) array of 3D points in world/checkerboard frame.
        points_2d: (N, 2) array of corresponding 2D image points (pixels).
        K: (3, 3) camera intrinsic matrix.
        dist_coeffs: (5,) distortion coefficients.

    Returns:
        R: (3, 3) rotation matrix
        t: (3, 1) translation vector
    """
    # Convert inputs to NumPy arrays with explicit numeric types.
    points_3d = np.asarray(points_3d, dtype=np.float32)
    points_2d = np.asarray(points_2d, dtype=np.float32)
    K = np.asarray(K, dtype=np.float64)
    dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64)

    # Use OpenCV's solvePnP with the iterative method to estimate the pose.
    # It returns:
    #   rvec - a 3D rotation vector (Rodrigues representation)
    #   tvec - a 3D translation vector
    success, rvec, tvec = cv2.solvePnP(
        objectPoints=points_3d,
        imagePoints=points_2d,
        cameraMatrix=K,
        distCoeffs=dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        # If the optimization fails, stop and report the problem.
        raise RuntimeError("solvePnP failed to find a valid solution")


    # Convert the rotation vector into a 3x3 rotation matrix.
    R, _ = cv2.Rodrigues(rvec)  # (3, 3)
    return R, tvec  # tvec is (3, 1)


def main():
    # File names for inputs. They must be in the same folder as this script.
    intrinsics_path = "intrinsics.json"
    observations_path = "observations.json"
    # Basic safety checks: stop with a clear error message if a file is missing.
    if not os.path.exists(intrinsics_path):
        raise FileNotFoundError(intrinsics_path)
    if not os.path.exists(observations_path):
        raise FileNotFoundError(observations_path)

    # Load all camera intrinsics and checkerboard observations.
    intrinsics = load_intrinsics(intrinsics_path)
    observations = load_observations(observations_path)


    # The observations JSON stores a dictionary "cameras"
    # with entries "cam0", "cam1", "cam2", each containing points_3d and points_2d.
    cameras_obs = observations["cameras"]


    # This dictionary will collect the final extrinsics for all cameras
    # and will be written to camera_extrinsics.json at the end.
    extrinsics_out = {}

    # Loop over all cameras present in the observations file.
    for cam_name, cam_data in cameras_obs.items():
        print(f"\n=== Estimating extrinsics for {cam_name} ===")

        # Extract the 3D and 2D points for this camera.
        points_3d = cam_data["points_3d"]
        points_2d = cam_data["points_2d"]

        # Get the intrinsic parameters of this camera.
        K = intrinsics[cam_name]["K"]
        dist = intrinsics[cam_name]["distortion"]

        # Run the PnP-based estimation.
        R, t = estimate_extrinsics(points_3d, points_2d, K, dist)

        # Print results in a human-readable form for quick inspection.
        print("Intrinsic matrix K:")
        print(np.array(K))
        print("Rotation matrix R (world -> camera):")
        print(R)
        print("Translation vector t (world -> camera):")
        print(t.reshape(-1))


        # Store the results in a Python dictionary, converting arrays to lists
        # so that they can be saved as JSON.
        extrinsics_out[cam_name] = {
            "K": K,
            "R": R.tolist(),
            "t": t.reshape(-1).tolist(),
            "convention": "X_cam = R * X_world + t",
        }

    
    # Save all extrinsics to a JSON file so they can be reused later
    # without re-running the calibration.
    out_path = "camera_extrinsics.json"
    with open(out_path, "w") as f:
        json.dump(extrinsics_out, f, indent=2)
    print(f"\nSaved extrinsics to {os.path.abspath(out_path)}")

# This block makes sure main() is only executed when the script is run directly,
# not when it is imported from another Python file.
if __name__ == "__main__":
    main()

