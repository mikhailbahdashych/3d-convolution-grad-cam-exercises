"""Data utility functions."""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Dict, List


def load_masks(mask_dir: str, num_frames: int, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Load segmentation masks for a video.

    Args:
        mask_dir: Directory containing mask PNG files (00001_mask.png, etc.)
        num_frames: Number of frames to load
        target_size: Optional (height, width) to resize masks

    Returns:
        np.ndarray: Masks with shape (T, H, W), values 0 or 1
    """
    from pathlib import Path

    mask_dir = Path(mask_dir)
    masks = []

    for i in range(1, num_frames + 1):
        mask_path = mask_dir / f"{i:05d}_mask.png"

        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            # Resize if needed
            if target_size:
                mask = cv2.resize(mask, (target_size[1], target_size[0]))

            # Normalize to 0-1
            mask = (mask > 127).astype(np.float32)
            masks.append(mask)
        else:
            # If mask doesn't exist, use all ones (no masking)
            if target_size:
                masks.append(np.ones((target_size[0], target_size[1]), dtype=np.float32))
            elif masks:
                masks.append(np.ones_like(masks[-1]))
            else:
                masks.append(np.ones((112, 112), dtype=np.float32))

    return np.array(masks)


def load_video(video_path: str, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Load video from file.

    Args:
        video_path: Path to video file
        target_size: Optional (height, width) to resize frames

    Returns:
        np.ndarray: Video frames with shape (T, H, W, C)
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize if needed
        if target_size:
            frame = cv2.resize(frame, (target_size[1], target_size[0]))

        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"No frames loaded from video: {video_path}")

    return np.array(frames)


def extract_clip(
    frames: np.ndarray,
    start_idx: int,
    clip_length: int,
    temporal_jitter: bool = False,
) -> np.ndarray:
    """
    Extract a clip of specified length from video frames.

    Args:
        frames: Video frames with shape (T, H, W, C)
        start_idx: Starting frame index
        clip_length: Number of frames in clip
        temporal_jitter: If True, add random temporal jittering

    Returns:
        np.ndarray: Clip with shape (clip_length, H, W, C)
    """
    num_frames = len(frames)

    # Handle temporal jittering
    if temporal_jitter:
        # Add random offset within a small range
        jitter_range = min(4, num_frames - start_idx - clip_length)
        if jitter_range > 0:
            jitter = np.random.randint(-jitter_range, jitter_range + 1)
            start_idx = max(0, min(start_idx + jitter, num_frames - clip_length))

    # Extract clip
    end_idx = start_idx + clip_length

    # Handle boundary cases
    if end_idx > num_frames:
        # Pad with last frame if needed
        clip = frames[start_idx:]
        padding_needed = clip_length - len(clip)
        if padding_needed > 0:
            last_frame = frames[-1][np.newaxis, ...]
            padding = np.repeat(last_frame, padding_needed, axis=0)
            clip = np.concatenate([clip, padding], axis=0)
    else:
        clip = frames[start_idx:end_idx]

    return clip


def load_labels(label_path: str) -> np.ndarray:
    """
    Load labels from CSV file.

    Args:
        label_path: Path to label CSV file

    Returns:
        np.ndarray: Labels array
    """
    import pandas as pd

    df = pd.read_csv(label_path, header=None, names=["frame", "col1", "col2"])

    # Extract exercise labels from col2 (third column)
    # -001 = background/no exercise, 0000-0016 = exercise classes
    labels = df["col2"].values

    return labels


def get_subject_id(filename: str) -> str:
    """
    Extract subject ID from filename.

    Args:
        filename: Filename (e.g., '001_d26arrd1.mp4')

    Returns:
        str: Subject ID (e.g., '001_d26arrd1')
    """
    return Path(filename).stem


def compute_class_weights(label_counts: dict, num_classes: int) -> np.ndarray:
    """
    Compute class weights for handling imbalance.

    Args:
        label_counts: Dictionary mapping class_id to count
        num_classes: Total number of classes

    Returns:
        np.ndarray: Class weights
    """
    total_samples = sum(label_counts.values())
    weights = np.zeros(num_classes)

    for class_id, count in label_counts.items():
        if count > 0:
            weights[class_id] = total_samples / (num_classes * count)

    return weights


# Keypoint indices for YOLO pose (17 keypoints)
KEYPOINT_NAMES = [
    "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE"
]

# Keypoints relevant for exercise recognition (focus on arms and upper body)
ATTENTION_KEYPOINTS = [
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_HIP", "RIGHT_HIP",
]


def load_skeleton_data(skeleton_path: str) -> Dict[int, Dict[str, Tuple[float, float]]]:
    """
    Load skeleton keypoints from CSV file.

    Args:
        skeleton_path: Path to skeleton CSV file

    Returns:
        Dictionary mapping frame_number -> {landmark_name: (x, y)}
    """
    df = pd.read_csv(skeleton_path)

    skeleton_data = {}
    for _, row in df.iterrows():
        frame_num = int(row["frame_number"])
        landmark = row["landmark"]
        x, y = float(row["x"]), float(row["y"])

        if frame_num not in skeleton_data:
            skeleton_data[frame_num] = {}
        skeleton_data[frame_num][landmark] = (x, y)

    return skeleton_data


def create_skeleton_attention_mask(
    skeleton_data: Dict[int, Dict[str, Tuple[float, float]]],
    frame_indices: List[int],
    spatial_size: int = 112,
    sigma: float = 8.0,
    keypoints: List[str] = None,
) -> np.ndarray:
    """
    Create spatial attention masks from skeleton keypoints.

    Places Gaussian blobs at keypoint locations to create soft attention masks.

    Args:
        skeleton_data: Dictionary from load_skeleton_data()
        frame_indices: List of frame indices for the clip
        spatial_size: Output spatial size (height=width)
        sigma: Gaussian blob standard deviation (larger = more spread)
        keypoints: List of keypoint names to use (default: ATTENTION_KEYPOINTS)

    Returns:
        np.ndarray: Attention masks with shape (T, H, W), values 0-1
    """
    if keypoints is None:
        keypoints = ATTENTION_KEYPOINTS

    num_frames = len(frame_indices)
    masks = np.zeros((num_frames, spatial_size, spatial_size), dtype=np.float32)

    # Create coordinate grids for Gaussian computation
    y_grid, x_grid = np.ogrid[0:spatial_size, 0:spatial_size]

    for t, frame_idx in enumerate(frame_indices):
        if frame_idx not in skeleton_data:
            # No skeleton data for this frame - use uniform attention
            masks[t] = 0.5
            continue

        frame_keypoints = skeleton_data[frame_idx]
        frame_mask = np.zeros((spatial_size, spatial_size), dtype=np.float32)

        for kp_name in keypoints:
            if kp_name not in frame_keypoints:
                continue

            # Get normalized coordinates (0-1) and convert to pixel coordinates
            x_norm, y_norm = frame_keypoints[kp_name]

            # Skip invalid coordinates
            if x_norm <= 0 or y_norm <= 0 or x_norm >= 1 or y_norm >= 1:
                continue

            x_px = x_norm * spatial_size
            y_px = y_norm * spatial_size

            # Create Gaussian blob at this keypoint
            gaussian = np.exp(-((x_grid - x_px) ** 2 + (y_grid - y_px) ** 2) / (2 * sigma ** 2))
            frame_mask = np.maximum(frame_mask, gaussian)

        # Normalize mask to 0-1 range
        if frame_mask.max() > 0:
            # Add base attention (don't completely zero out other areas)
            masks[t] = 0.3 + 0.7 * frame_mask
        else:
            # No valid keypoints - use uniform attention
            masks[t] = 0.5

    return masks


def create_skeleton_attention_mask_for_clip(
    skeleton_data: Dict[int, Dict[str, Tuple[float, float]]],
    start_idx: int,
    clip_length: int,
    spatial_size: int = 112,
    sigma: float = 10.0,
) -> np.ndarray:
    """
    Convenience function to create attention mask for a clip.

    Args:
        skeleton_data: Dictionary from load_skeleton_data()
        start_idx: Starting frame index (0-indexed)
        clip_length: Number of frames in clip
        spatial_size: Output spatial size
        sigma: Gaussian blob size

    Returns:
        np.ndarray: Attention masks with shape (T, H, W)
    """
    # Skeleton data uses 1-indexed frames in the CSV
    frame_indices = [start_idx + i + 1 for i in range(clip_length)]
    return create_skeleton_attention_mask(
        skeleton_data, frame_indices, spatial_size, sigma
    )
