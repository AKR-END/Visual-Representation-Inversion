import os
import json
import math
import numpy as np
import cv2

# --- Configuration ---
IMG_SZ = 256
OUTPUT_DIR = "synthetic_two_frame_videos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colors (BGR)
BACKGROUND_COLOR = (30, 30, 30)
SHAPE_COLORS = {
    "circle": (220, 100, 100),
    "square": (100, 220, 100),
    "triangle": (100, 100, 220),
}

# Utility: affine matrix for rotation about a point
def rotation_matrix(angle_deg, center):
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    cx, cy = center
    # 2x3 affine matrix for cv2.warpAffine
    M = np.array([
        [cos_a, -sin_a, cx - cos_a * cx + sin_a * cy],
        [sin_a,  cos_a, cy - sin_a * cx - cos_a * cy]
    ], dtype=np.float32)
    return M

# Utility: translation affine matrix
def translation_matrix(tx, ty):
    M = np.array([
        [1, 0, tx],
        [0, 1, ty]
    ], dtype=np.float32)
    return M

# Shape rendering
def render_shapes(shapes):
    """
    shapes: list of dicts with keys:
      - type: 'circle'|'square'|'triangle'
      - position: (x,y) center
      - scale: float (size scalar)
      - rotation: degrees (only used for square/triangle)
    Returns: HxWx3 uint8 image
    """
    canvas = np.full((IMG_SZ, IMG_SZ, 3), BACKGROUND_COLOR, dtype=np.uint8)
    for s in shapes:
        t = s["type"]
        color = SHAPE_COLORS[t]
        cx, cy = s["position"]
        sz = int(30 * s["scale"])  # base size 30
        rot = s.get("rotation", 0.0)

        if t == "circle":
            cv2.circle(canvas, (int(cx), int(cy)), sz, color, -1, lineType=cv2.LINE_AA)
        elif t == "square":
            # create square and rotate
            half = sz
            pts = np.array([
                [-half, -half],
                [ half, -half],
                [ half,  half],
                [-half,  half]
            ], dtype=np.float32)
            theta = math.radians(rot)
            R = np.array([[math.cos(theta), -math.sin(theta)],
                          [math.sin(theta),  math.cos(theta)]], dtype=np.float32)
            rotated = (pts @ R.T) + np.array([cx, cy], dtype=np.float32)
            cv2.fillPoly(canvas, [rotated.astype(np.int32)], color, lineType=cv2.LINE_AA)
        elif t == "triangle":
            # equilateral triangle pointing up, then rotate
            h = sz * math.sqrt(3)
            pts = np.array([
                [0, -2/3 * h],
                [-sz, 1/3 * h],
                [ sz, 1/3 * h]
            ], dtype=np.float32)
            theta = math.radians(rot)
            R = np.array([[math.cos(theta), -math.sin(theta)],
                          [math.sin(theta),  math.cos(theta)]], dtype=np.float32)
            rotated = (pts @ R.T) + np.array([cx, cy], dtype=np.float32)
            cv2.fillPoly(canvas, [rotated.astype(np.int32)], color, lineType=cv2.LINE_AA)
        else:
            raise ValueError(f"Unknown shape type {t}")
    return canvas

# Apply a global affine transform to a whole image (for camera motion)
def warp_image(img, M):
    return cv2.warpAffine(img, M, (IMG_SZ, IMG_SZ), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=BACKGROUND_COLOR)

# Apply a transform to shape parameters (for constructing frame2)
def transform_shape(shape, global_M=None, object_M=None):
    # Apply affine to position and rotation if relevant.
    pos = np.array([shape["position"][0], shape["position"][1], 1.0], dtype=np.float32)
    if global_M is not None:
        pos = global_M @ pos
    if object_M is not None:
        pos = object_M @ pos
    new_shape = shape.copy()
    new_shape["position"] = (float(pos[0]), float(pos[1]))

    # Update rotation if this shape has its own rotation (e.g., for object rotation)
    if "rotation" in shape:
        new_rot = shape["rotation"]
        # If object_M encodes a rotation, extract that angle (approximate)
        if object_M is not None:
            # object_M is 2x3; extract rotation angle from upper-left 2x2
            a, b = object_M[0, 0], object_M[0, 1]
            c, d = object_M[1, 0], object_M[1, 1]
            angle = math.degrees(math.atan2(c, a))  # approximate
            new_rot = (new_rot + angle) % 360
        new_shape["rotation"] = new_rot
    return new_shape

# Base shapes (frame 1)
def base_shapes():
    return [
        {"type": "circle", "position": (80, 80), "scale": 1.0, "rotation": 0.0},
        {"type": "square", "position": (180, 70), "scale": 1.2, "rotation": 10.0},
        {"type": "triangle", "position": (120, 170), "scale": 0.9, "rotation": -5.0},
    ]

def scenario_A_translation(version_idx):
    # Two versions with large translations
    if version_idx == 0:
        global_t = (50, 30)   # big right/down
    else:
        global_t = (-45, 60)  # big left/up
    shapes1 = base_shapes()
    frame1 = render_shapes(shapes1)
    M_global = translation_matrix(*global_t)
    shapes2 = [transform_shape(s, global_M=M_global) for s in shapes1]
    frame2 = render_shapes(shapes2)
    metadata = {
        "scenario": "A_pure_translation_large",
        "version": version_idx,
        "global_translation": global_t,
        "object_motion": None
    }
    return frame1, frame2, metadata

def scenario_B_rotation(version_idx):
    # Two versions with large rotations, second one around an off-center pivot
    if version_idx == 0:
        angle = 45  # degrees about center
        center = (IMG_SZ / 2, IMG_SZ / 2)
    else:
        angle = -60
        center = (IMG_SZ * 0.3, IMG_SZ * 0.7)  # off-center pivot
    shapes1 = base_shapes()
    frame1 = render_shapes(shapes1)
    M_global = rotation_matrix(angle, center)
    shapes2 = [transform_shape(s, global_M=M_global) for s in shapes1]
    frame2 = render_shapes(shapes2)
    metadata = {
        "scenario": "B_pure_rotation_large",
        "version": version_idx,
        "global_rotation_deg": angle,
        "rotation_center": center,
        "object_motion": None
    }
    return frame1, frame2, metadata

def scenario_C_single_object_translation(version_idx):
    # Two versions: move triangle by large vectors
    if version_idx == 0:
        obj_vec = (60, 0)   # big right
    else:
        obj_vec = (0, -70)  # big up
    shapes1 = base_shapes()
    frame1 = render_shapes(shapes1)
    shapes2 = []
    for s in shapes1:
        if s["type"] == "triangle":
            M_obj = translation_matrix(*obj_vec)
            shapes2.append(transform_shape(s, object_M=M_obj))
        else:
            shapes2.append(s.copy())
    frame2 = render_shapes(shapes2)
    metadata = {
        "scenario": "C_single_object_translation_large",
        "version": version_idx,
        "moved_object": "triangle",
        "object_translation": obj_vec,
        "global_motion": None
    }
    return frame1, frame2, metadata

def scenario_D_single_object_rotation(version_idx):
    # Two versions: square rotates by large angles
    if version_idx == 0:
        angle = 90
    else:
        angle = 180
    shapes1 = base_shapes()
    frame1 = render_shapes(shapes1)
    shapes2 = []
    for s in shapes1:
        if s["type"] == "square":
            s2 = s.copy()
            s2["rotation"] = (s2.get("rotation", 0.0) + angle) % 360
            shapes2.append(s2)
        else:
            shapes2.append(s.copy())
    frame2 = render_shapes(shapes2)
    metadata = {
        "scenario": "D_single_object_rotation_large",
        "version": version_idx,
        "rotated_object": "square",
        "object_rotation_deg": angle,
        "global_motion": None
    }
    return frame1, frame2, metadata

# Main driver: generate all 2 versions of each scenario
def main():
    all_metadata = []
    for scenario_fn, name in [
        (scenario_A_translation, "A_translation"),
        (scenario_B_rotation, "B_rotation"),
        (scenario_C_single_object_translation, "C_obj_translation"),
        (scenario_D_single_object_rotation, "D_obj_rotation"),
    ]:
        for version in [0, 1]:
            f1, f2, meta = scenario_fn(version)
            base_name = f"{meta['scenario']}_v{version}"
            p1 = os.path.join(OUTPUT_DIR, f"{base_name}_frame1.png")
            p2 = os.path.join(OUTPUT_DIR, f"{base_name}_frame2.png")
            cv2.imwrite(p1, f1)
            cv2.imwrite(p2, f2)
            # Save metadata alongside
            with open(os.path.join(OUTPUT_DIR, f"{base_name}_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            all_metadata.append(meta)
            print(f"Written {p1}, {p2}, metadata")
    # Optionally dump summary
    with open(os.path.join(OUTPUT_DIR, "all_metadata_summary.json"), "w") as f:
        json.dump(all_metadata, f, indent=2)

if __name__ == "__main__":
    main()