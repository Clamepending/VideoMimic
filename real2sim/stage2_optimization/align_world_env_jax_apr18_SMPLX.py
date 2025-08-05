import os
import os.path as osp
import glob
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import h5py
import tyro
import smplx
import jax
import jax.numpy as jnp
import jaxlie
import jaxls
import jax_dataclasses as jdc
from jaxls import VarValues
import pickle
import json
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Literal
from scipy.spatial import KDTree
import re
from smplx.lbs import batch_rodrigues
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# from fncsmpl_jax_hongsuk import SmplModel, SmplShaped, SmplShapedAndPosed, SmplMesh
from VideoMimic.real2sim.utilities.fncsmpl_jax_hongsuk import SmplxModel, SmplxShaped, SmplxShapedAndPosed, SmplxMesh
# Import from your existing code
from utilities.align_world_env_and_SMPL_mar5 import (
    load_dict_from_hdf5, save_dict_to_hdf5, get_megasam_init_data,
    get_pose2d_init_data, get_bbox_init_data,
    rotation_6d_to_matrix, matrix_to_rotation_6d,
    gaussian_filter, bilateral_filter, draw_2d_keypoints,
    get_mask_init_data
)

from visualization.vis_temporal_env_SMPLX_human_mar5 import show_env_dynamic_human_in_viser


from utilities.joint_names import (
    COCO_WHOLEBODY_KEYPOINTS, ORIGINAL_SMPLX_JOINT_NAMES,
 SMPL_45_KEYPOINTS, SMPL_KEYPOINTS
)

def get_smplx_init_data(data_path, frame_list):
    """
    get the smplx params from the data_path, which is the directory path to the smplx_combined_xxxxx.pkl
    """

    smplx_params_dict = {}
    for frame_idx in frame_list:
        # Try the alternative naming pattern first
        smpl_data_path = osp.join(data_path, f'smplx_combined_{frame_idx:05d}.pkl')
        # if not osp.exists(smpl_data_path):
        #     # Try the original naming pattern
        #     smpl_data_path = osp.join(data_path, f'smpl_params_{frame_idx:05d}.pkl')
        
        if not osp.exists(smpl_data_path):
            continue
        with open(smpl_data_path, 'rb') as f:
            smplx_param = pickle.load(f)
            # keys are person_ids and values are 'smpl_params': {'global_orient': (1, 3, 3), 'body_pose': (53, 3, 3), 'betas': (10)} idk about this yet might not be accurate

            smplx_params_dict[frame_idx] = smplx_param

    return smplx_params_dict

# Get indices for main body joints
coco_main_body_start_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('left_shoulder')
coco_main_body_end_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('right_heel') 
coco_main_body_joint_idx = list(range(coco_main_body_start_joint_idx, coco_main_body_end_joint_idx + 1))
coco_main_body_joint_names = COCO_WHOLEBODY_KEYPOINTS[coco_main_body_start_joint_idx:coco_main_body_end_joint_idx + 1]
smplx_main_body_joint_idx = [ORIGINAL_SMPLX_JOINT_NAMES.index(joint_name) for joint_name in coco_main_body_joint_names]

# Get indices for left hand joints
coco_left_hand_start_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('left_thumb1') # skip left_hand_root because SMPLX has no left_hand_root
coco_left_hand_end_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('left_pinky3')
coco_left_hand_joint_idx = list(range(coco_left_hand_start_joint_idx, coco_left_hand_end_joint_idx + 1))
coco_left_hand_joint_names = COCO_WHOLEBODY_KEYPOINTS[coco_left_hand_start_joint_idx:coco_left_hand_end_joint_idx + 1]
smplx_left_hand_joint_idx = [ORIGINAL_SMPLX_JOINT_NAMES.index(joint_name) for joint_name in coco_left_hand_joint_names]

# Get indices for right hand joints
coco_right_hand_start_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('right_thumb1') # skip right_hand_root because SMPLX has no right_hand_root
coco_right_hand_end_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('right_pinky3')
coco_right_hand_joint_idx = list(range(coco_right_hand_start_joint_idx, coco_right_hand_end_joint_idx + 1))
coco_right_hand_joint_names = COCO_WHOLEBODY_KEYPOINTS[coco_right_hand_start_joint_idx:coco_right_hand_end_joint_idx + 1]
smplx_right_hand_joint_idx = [ORIGINAL_SMPLX_JOINT_NAMES.index(joint_name) for joint_name in coco_right_hand_joint_names]

# Add hand joints to the whole body joint indices for optimization
coco_hand_joint_idx = coco_left_hand_joint_idx + coco_right_hand_joint_idx
smplx_hand_joint_idx = smplx_left_hand_joint_idx + smplx_right_hand_joint_idx

# Convert to JAX arrays for use in JIT-compiled functions
coco_hand_joint_idx_array = jnp.array(coco_hand_joint_idx)
smplx_hand_joint_idx_array = jnp.array(smplx_hand_joint_idx)

# Create adjusted SMPLX main body joint indices (subtract 1 because Ts_world_joint doesn't have pelvis)
new_smplx_main_body_joint_idx = [smplx_main_body_joint_idx[i] - 1 for i in range(len(smplx_main_body_joint_idx))]
new_smplx_main_body_joint_idx_array = jnp.array(new_smplx_main_body_joint_idx)

# Create hip indices for local pose alignment
left_hip_idx_in_main_body_joints = coco_main_body_joint_names.index('left_hip')
right_hip_idx_in_main_body_joints = coco_main_body_joint_names.index('right_hip')
left_hip_idx_array = jnp.array(left_hip_idx_in_main_body_joints)
right_hip_idx_array = jnp.array(right_hip_idx_in_main_body_joints)


assert len(smplx_main_body_joint_idx) == len(coco_main_body_joint_idx)

coco_main_body_skeleton = [    # Torso
    [5 - coco_main_body_start_joint_idx, 6 - coco_main_body_start_joint_idx],   # left_shoulder to right_shoulder
    [5 - coco_main_body_start_joint_idx, 11 - coco_main_body_start_joint_idx],  # left_shoulder to left_hip
    [6 - coco_main_body_start_joint_idx, 12 - coco_main_body_start_joint_idx],  # right_shoulder to right_hip
    [11 - coco_main_body_start_joint_idx, 12 - coco_main_body_start_joint_idx], # left_hip to right_hip
    
    # Left arm
    [5 - coco_main_body_start_joint_idx, 7 - coco_main_body_start_joint_idx],   # left_shoulder to left_elbow
    [7 - coco_main_body_start_joint_idx, 9 - coco_main_body_start_joint_idx],   # left_elbow to left_wrist
    
    # Right arm
    [6 - coco_main_body_start_joint_idx, 8 - coco_main_body_start_joint_idx],   # right_shoulder to right_elbow
    [8 - coco_main_body_start_joint_idx, 10 - coco_main_body_start_joint_idx],  # right_elbow to right_wrist
    
    # Left leg
    [11 - coco_main_body_start_joint_idx, 13 - coco_main_body_start_joint_idx], # left_hip to left_knee
    [13 - coco_main_body_start_joint_idx, 15 - coco_main_body_start_joint_idx], # left_knee to left_ankle
    [15 - coco_main_body_start_joint_idx, 19 - coco_main_body_start_joint_idx], # left_ankle to left_heel
    
    # Right leg
    [12 - coco_main_body_start_joint_idx, 14 - coco_main_body_start_joint_idx], # right_hip to right_knee
    [14 - coco_main_body_start_joint_idx, 16 - coco_main_body_start_joint_idx], # right_knee to right_ankle
    [16 - coco_main_body_start_joint_idx, 22 - coco_main_body_start_joint_idx], # right_ankle to right_heel
]

# for projection loss
# smpl_whole_body_joint_idx = [SMPL_45_KEYPOINTS.index(joint_name) for joint_name in COCO_WHOLEBODY_KEYPOINTS if joint_name in SMPL_45_KEYPOINTS]

# smpl_whole_body_joint_names = [SMPL_45_KEYPOINTS[joint_idx] for joint_idx in smplx_whole_body_joint_idx]
# coco_whole_body_joint_idx = [COCO_WHOLEBODY_KEYPOINTS.index(joint_name) for joint_name in smpl_whole_body_joint_names]
# TEMP
smplx_whole_body_joint_idx = smplx_main_body_joint_idx
coco_whole_body_joint_idx = coco_main_body_joint_idx
assert len(smplx_whole_body_joint_idx) == len(coco_whole_body_joint_idx)

coco_foot_joint_idx = [
    COCO_WHOLEBODY_KEYPOINTS.index('right_heel'), 
    COCO_WHOLEBODY_KEYPOINTS.index('left_heel'), 
    COCO_WHOLEBODY_KEYPOINTS.index('right_big_toe'), 
    COCO_WHOLEBODY_KEYPOINTS.index('left_big_toe'), 
    COCO_WHOLEBODY_KEYPOINTS.index('right_small_toe'), 
    COCO_WHOLEBODY_KEYPOINTS.index('left_small_toe')
]

def estimate_initial_trans(joints3d, joints2d, focal, princpt, skeleton, r_hip_idx, l_hip_idx, device='cuda'):
    """
    use focal length and bone lengths to approximate distance from camera
    joints3d: (J, 3), xyz in meters
    joints2d: (J, 2+1), xy pixels + confidence
    focal: scalar
    princpt: (2,), x, y
    skeleton: list of edges (bones)

    returns:
        init_trans: (3,), x, y, z in meters, translation vector of the pelvis (root) joint
    """
    # Convert inputs to torch tensors if they aren't already
    # joints3d = torch.as_tensor(joints3d, device=device)
    # joints2d = torch.as_tensor(joints2d, device=device)
    # focal = torch.as_tensor(focal, device=device)
    # princpt = torch.as_tensor(princpt, device=device)

    # Calculate bone lengths and confidence for each bone
    bone3d_array = []  # 3D bone lengths in meters
    bone2d_array = []  # 2D bone lengths in pixels
    conf2d = []        # Confidence scores for each bone

    for edge in skeleton:
        # 3D bone length
        joint1_3d = joints3d[edge[0]]
        joint2_3d = joints3d[edge[1]]
        bone_length_3d = torch.norm(joint1_3d - joint2_3d)
        bone3d_array.append(bone_length_3d)

        # 2D bone length
        joint1_2d = joints2d[edge[0], :2]  # xy coordinates
        joint2_2d = joints2d[edge[1], :2]  # xy coordinates
        bone_length_2d = torch.norm(joint1_2d - joint2_2d)
        bone2d_array.append(bone_length_2d)

        # Confidence score for this bone (minimum of both joint confidences)
        bone_conf = torch.min(joints2d[edge[0], 2], joints2d[edge[1], 2])
        conf2d.append(bone_conf)

    # Convert to torch tensors
    bone3d_array = torch.stack(bone3d_array)
    bone2d_array = torch.stack(bone2d_array)
    conf2d = torch.stack(conf2d)

    mean_bone3d = torch.mean(bone3d_array)
    mean_bone2d = torch.mean(bone2d_array * (conf2d > 0.0))

    # Estimate z using the ratio of 3D to 2D bone lengths
    # z = f * (L3d / L2d) where f is focal length
    z = mean_bone3d / mean_bone2d * focal
    
    # Find pelvis (root) joint position in 2D
    pelvis_2d = (joints2d[r_hip_idx, :2] + joints2d[l_hip_idx, :2]) / 2

    # Back-project 2D pelvis position to 3D using estimated z
    x = (pelvis_2d[0] - princpt[0]) * z / focal
    y = (pelvis_2d[1] - princpt[1]) * z / focal

    init_trans = torch.stack([x, y, z])
    return init_trans


def bilinear_interpolation(map_to_be_sampled, pixels, device, mode='bilinear'):
    """
    Perform bilinear interpolation to sample values from a grid given pixel coordinates
    using torch.nn.functional.grid_sample.
    
    Args:
    map_to_be_sampled (torch.Tensor): Input grid of shape (N, C, H, W) containing floating point values.
    pixels (torch.Tensor): Pixel coordinates of shape (N, P, 2) containing floating point values.
    
    Returns:
    torch.Tensor: Sampled values of shape (N,C,P,1) containing floating point values.
    """
    N, C, H, W = map_to_be_sampled.shape
    P = pixels.shape[1]
    
    # Normalize pixel coordinates to [-1, 1] range as expected by grid_sample
    pixels_normalized = 2 * pixels / torch.tensor([[W - 1, H - 1]], device=device) - 1
    
    # Reshape pixels to (N, P, 1, 2) as expected by grid_sample
    pixels_normalized = pixels_normalized.unsqueeze(2)
    
    # Perform sampling
    sampled_values = F.grid_sample(map_to_be_sampled, pixels_normalized, mode=mode, align_corners=True)
    
    # Reshape output to (N,C,P,1)
    return sampled_values

def interpolate_frames(
    valid_mask: np.ndarray,
    smplx_joints: np.ndarray,
    megasam_joints: np.ndarray,
    joint_confidences: np.ndarray,
    init_global_orient: np.ndarray,
    init_root_trans: np.ndarray,
    smplx_betas: np.ndarray,
    smplx_body_pose: np.ndarray,
    vitpose_joints: np.ndarray,
    vitpose_confidences: np.ndarray,
    smplx_wholebody_joints: np.ndarray,
    threshold: int = 2,
    get_one_motion: bool = False
):
    """
    Interpolate values for invalid frames based on valid frames.

    Args:
        valid_mask: A boolean array indicating valid frames.
        smplx_joints: Array of SMPLX joints.
        megasam_joints: Array of SAM joints.
        joint_confidences: Array of joint confidence values.
        init_global_orient: Array of initial global orientations.
        threshold: Maximum number of consecutive invalid frames to allow interpolation.

    Returns:
        Updated arrays with interpolated values.
    """
    num_persons, num_frames = valid_mask.shape
    
    # Iterate through each frame
    for p_idx in range(num_persons):
        secured_one_motion = False
        f_idx = 0
        while f_idx < num_frames:
            if valid_mask[p_idx, f_idx] == 0:  # If the current frame is invalid
                start = f_idx
                while f_idx < num_frames and valid_mask[p_idx, f_idx] == 0:
                    f_idx += 1
                end = f_idx
                invalid_length = end - start
                if invalid_length <= threshold:
                    for f_idx in range(start, end):
                        left_idx = start - 1
                        right_idx = end if end < num_frames else num_frames - 1
                        if left_idx >= 0 and right_idx < num_frames:
                            alpha = (f_idx - left_idx) / (right_idx - left_idx)
                            smplx_joints[p_idx, f_idx] = (1 - alpha) * smplx_joints[p_idx, left_idx] + alpha * smplx_joints[p_idx, right_idx]
                            megasam_joints[p_idx, f_idx] = (1 - alpha) * megasam_joints[p_idx, left_idx] + alpha * megasam_joints[p_idx, right_idx]
                            joint_confidences[p_idx, f_idx] = (1 - alpha) * joint_confidences[p_idx, left_idx] + alpha * joint_confidences[p_idx, right_idx]
                            init_global_orient[p_idx, f_idx] = (1 - alpha) * init_global_orient[p_idx, left_idx] + alpha * init_global_orient[p_idx, right_idx]
                            init_root_trans[p_idx, f_idx] = (1 - alpha) * init_root_trans[p_idx, left_idx] + alpha * init_root_trans[p_idx, right_idx]
                            smplx_betas[p_idx, f_idx] = (1 - alpha) * smplx_betas[p_idx, left_idx] + alpha * smplx_betas[p_idx, right_idx]
                            smplx_body_pose[p_idx, f_idx] = (1 - alpha) * smplx_body_pose[p_idx, left_idx] + alpha * smplx_body_pose[p_idx, right_idx]
                            vitpose_joints[p_idx, f_idx] = (1 - alpha) * vitpose_joints[p_idx, left_idx] + alpha * vitpose_joints[p_idx, right_idx]
                            vitpose_confidences[p_idx, f_idx] = (1 - alpha) * vitpose_confidences[p_idx, left_idx] + alpha * vitpose_confidences[p_idx, right_idx]
                            smplx_wholebody_joints[p_idx, f_idx] = (1 - alpha) * smplx_wholebody_joints[p_idx, left_idx] + alpha * smplx_wholebody_joints[p_idx, right_idx]
                            valid_mask[p_idx, f_idx] = 1.
                else:
                    for f_idx in range(start, end):
                        joint_confidences[p_idx, f_idx] = 0
                        smplx_joints[p_idx, f_idx] = np.zeros(smplx_joints.shape[2:])
                        megasam_joints[p_idx, f_idx] = np.zeros(megasam_joints.shape[2:])
                        init_global_orient[p_idx, f_idx] = np.zeros(init_global_orient.shape[2:])
                        init_root_trans[p_idx, f_idx] = np.zeros(init_root_trans.shape[2:])
                        valid_mask[p_idx, f_idx] = 0.
                        smplx_betas[p_idx, f_idx] = np.zeros(smplx_betas.shape[2:])
                        smplx_body_pose[p_idx, f_idx] = np.zeros(smplx_body_pose.shape[2:])
                        vitpose_joints[p_idx, f_idx] = np.zeros(vitpose_joints.shape[2:])
                        vitpose_confidences[p_idx, f_idx] = np.zeros(vitpose_confidences.shape[2:])
                        smplx_wholebody_joints[p_idx, f_idx] = np.zeros(smplx_wholebody_joints.shape[2:])
                    if get_one_motion and secured_one_motion:
                        for f_idx in range(end, num_frames):
                            valid_mask[p_idx, f_idx] = 0.
                            smplx_joints[p_idx, f_idx] = np.zeros(smplx_joints.shape[2:])
                            megasam_joints[p_idx, f_idx] = np.zeros(megasam_joints.shape[2:])
                            joint_confidences[p_idx, f_idx] = 0
                            init_global_orient[p_idx, f_idx] = np.zeros(init_global_orient.shape[2:])
                            init_root_trans[p_idx, f_idx] = np.zeros(init_root_trans.shape[2:])
                            vitpose_joints[p_idx, f_idx] = np.zeros(vitpose_joints.shape[2:])
                            vitpose_confidences[p_idx, f_idx] = np.zeros(vitpose_confidences.shape[2:])
                            smplx_wholebody_joints[p_idx, f_idx] = np.zeros(smplx_wholebody_joints.shape[2:])
                        break
                f_idx = end
            else:
                f_idx += 1
                secured_one_motion = True
    return valid_mask, smplx_joints, megasam_joints, joint_confidences, init_global_orient, init_root_trans, smplx_betas, smplx_body_pose, vitpose_joints, vitpose_confidences, smplx_wholebody_joints


# JAX-based variable classes
class ScaleVar(
    jaxls.Var[jnp.ndarray], 
    default_factory=lambda: jnp.array([1.0]),
    retract_fn=lambda val, delta: jnp.abs(val + delta), 
    tangent_dim=1, 
):
    pass

class RootTranslationVar(
    jaxls.Var[jnp.ndarray], 
    default_factory=lambda: jnp.zeros(3),
):
    pass
class RootRotationVar(
    jaxls.Var[jnp.ndarray], 
    default_factory=lambda: jnp.array([1., 0., 0., 0.]),
    retract_fn=lambda val, delta: (
        jaxlie.SO3(val) @ jaxlie.SO3.exp(delta.reshape(3))
    ).wxyz,
    tangent_dim=3,
):
    pass
# 21 because of smplx instead of 23
class LocalPoseVar(
    jaxls.Var[jnp.ndarray], 
    default_factory=lambda: jnp.array([[1., 0., 0., 0.]]*21), 
    retract_fn=lambda val, delta: (
        jaxlie.SO3(val) @ jaxlie.SO3.exp(delta.reshape(21, 3))
    ).wxyz,
    tangent_dim=21 * 3,
):
    pass

class JawPoseVar(
    jaxls.Var[jnp.ndarray],
    default_factory=lambda: jnp.array([[1., 0., 0., 0.]]*3),
    retract_fn=lambda val, delta: (
        jaxlie.SO3(val) @ jaxlie.SO3.exp(delta.reshape(3, 3))
    ).wxyz,
    tangent_dim=3 * 3,
):
    pass

class LeftHandPoseVar(
    jaxls.Var[jnp.ndarray],
    default_factory=lambda: jnp.array([[1., 0., 0., 0.]]*15),
    retract_fn=lambda val, delta: (
        jaxlie.SO3(val) @ jaxlie.SO3.exp(delta.reshape(15, 3))
    ).wxyz,
    tangent_dim=15 * 3,
):
    pass

class RightHandPoseVar(
    jaxls.Var[jnp.ndarray],
    default_factory=lambda: jnp.array([[1., 0., 0., 0.]]*15),
    retract_fn=lambda val, delta: (
        jaxlie.SO3(val) @ jaxlie.SO3.exp(delta.reshape(15, 3))
    ).wxyz,
    tangent_dim=15 * 3,
):
    pass

def alignment_cost(
    var_values: jaxls.VarValues,
    var_scale: ScaleVar,
    var_root_translation: RootTranslationVar,
    init_root_trans: jnp.ndarray,
    smplx_joints: jnp.ndarray,
    megasam_joints: jnp.ndarray,
    joint_confidences: jnp.ndarray,
    alignment_weight: float = 1.0,
) -> jnp.ndarray:
    """
    Compute the cost for aligning SMPL joints with SAM joints.
    
    Args:
        var_values: Variable values from the optimizer
        var_scale: Global scale variable for environment
        var_root_translation: Root translation variable for person
        smplx_joints: SMPLX joint positions (J, 3)
        megasam_joints: SAM joint positions (J, 3)
        joint_confidences: Joint confidence values (J,)
        alignment_weight: Weight for the alignment cost
        
    Returns:
        Residual vector for the factor
    """
    scale = var_values[var_scale][0]  # Extract single scale value
    root_trans = var_values[var_root_translation]

    # Apply scale to SAM joints and add root translation to SMPL joints
    scaled_megasam_joints = megasam_joints * scale

    transformed_smplx_joints = smplx_joints + init_root_trans + root_trans
    
    # Compute weighted residual based on confidence
    joint_delta = (scaled_megasam_joints - transformed_smplx_joints) * joint_confidences[:, None]
    
    # Scale by weight and return flattened residual
    return joint_delta.flatten() * alignment_weight

def alignment_cost_with_residual_root_rotation(
    var_values: jaxls.VarValues,
    var_scale: ScaleVar,
    var_root_translation: RootTranslationVar,
    init_root_trans: jnp.ndarray,
    var_root_rotation: RootRotationVar,
    smplx_joints: jnp.ndarray,
    megasam_joints: jnp.ndarray,
    joint_confidences: jnp.ndarray,
    alignment_weight: float = 1.0,
) -> jnp.ndarray:
    """
    Compute the cost for aligning SMPL joints with SAM joints.
    
    Args:
        var_values: Variable values from the optimizer
        var_scale: Global scale variable for environment
        var_root_translation: Root translation variable for person
        var_root_rotation: Root rotation variable for person
        init_global_orient: Initial global orientation (3, 3)
        smplx_joints: SMPLX joint positions (J, 3)
        megasam_joints: SAM joint positions (J, 3)
        joint_confidences: Joint confidence values (J,)
        alignment_weight: Weight for the alignment cost
        
    Returns:
        Residual vector for the factor
    """
    
    # J = 18
    
    
    scale = var_values[var_scale][0]  # Extract single scale value
    root_trans = var_values[var_root_translation]

    # Apply scale to SAM joints and add root translation to SMPL joints
    scaled_megasam_joints = megasam_joints * scale
    root_rot = var_values[var_root_rotation]
    
    transformation = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(root_rot), init_root_trans + root_trans)

    smplx_joints = jaxlie.SE3.from_translation(smplx_joints)

    transformed_smplx_joints = transformation @ smplx_joints
    
    # print(f" shapes of transformed_smplx_joints: {transformed_smplx_joints.translation().shape}")
    # print(f" shapes of scaled_megasam_joints: {scaled_megasam_joints.shape}")
    # print(f" shapes of joint_confidences: {joint_confidences.shape}")
    
    # Compute weighted residual based on confidence
    joint_delta = (scaled_megasam_joints - transformed_smplx_joints.translation()) * joint_confidences[:, None]
    
    # Scale by weight and return flattened residual
    return joint_delta.flatten() * alignment_weight

def projected_alignment_cost(
    var_values: jaxls.VarValues,
    var_scale: ScaleVar,
    var_root_translation: RootTranslationVar,
    init_root_trans: jnp.ndarray,
    extrinsic: jnp.ndarray,
    intrinsic: jnp.ndarray,
    smplx_wholebody_joints: jnp.ndarray,
    pose2d_vitpose_joints: jnp.ndarray,
    pose2d_vitpose_confidences: jnp.ndarray,
    alignment_weight: float = 1.0,
) -> jnp.ndarray:
    """
    Compute the cost for aligning SMPL joints with SAM joints.
    
    Args:
        var_values: Variable values from the optimizer
        var_scale: Global scale variable for environment
        var_root_translation: Root translation variable for person
        extrinsic: Extrinsics matrix (4, 4)
        intrinsic: Intrinsics matrix (3, 3)
        smplx_wholebody_joints: SMPLX joint positions (J whole body, 3)
        pose2d_vitpose_joints: VITPOSE joint positions (J, 2)
        pose2d_vitpose_confidences: VITPOSE joint confidence values (J,)
        alignment_weight: Weight for the alignment cost
        
    Returns:
        Residual vector for the factor
    """
    scale = var_values[var_scale][0]  # Extract single scale value
    root_trans = var_values[var_root_translation]

    transformed_smplx_wholebody_joints = smplx_wholebody_joints + init_root_trans + root_trans
    # transformed_smplx_wholebody_joints = jaxlie.SE3.from_translation(transformed_smplx_wholebody_joints)
    # Project the SMPL joints to the image plane
    # Apply scale to extrinsics
    # scaled_translation = extrinsic[:3, 3] * scale
    # rotation = extrinsic[:3, :3]
    # cam2world = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3.from_matrix(rotation), scaled_translation)
    # world2cam = cam2world.inverse()
    # cam_smplx_wholebody_joints = world2cam @ transformed_smplx_wholebody_joints # (J, 3)
    # projected_smplx_wholebody_joints = (intrinsic @ cam_smplx_wholebody_joints.translation().T).T # (J, 3)
    # projected_smplx_wholebody_joints = projected_smplx_wholebody_joints[:, :2] / projected_smplx_wholebody_joints[:, 2:3] # (J, 2)
    
    world2cam = jnp.linalg.inv(extrinsic)
    world2cam_rotation = world2cam[:3, :3]
    world2cam_translation = world2cam[:3, 3]
    scaled_world2cam_translation = world2cam_translation * scale
    world2cam_scaled = jnp.concatenate([world2cam_rotation, scaled_world2cam_translation[..., None]], axis=-1)
    cam_joints_sample = world2cam_scaled @ jnp.concatenate([transformed_smplx_wholebody_joints, jnp.ones_like(transformed_smplx_wholebody_joints)[:, :1]], axis=-1).T
    cam_joints_sample = cam_joints_sample[:3, :].T
    # projection
    cam_joints_sample_proj = intrinsic @ cam_joints_sample.T
    projected_smplx_wholebody_joints = cam_joints_sample_proj[:2, :] / (1e-6 + cam_joints_sample_proj[2, :])
    projected_smplx_wholebody_joints = projected_smplx_wholebody_joints.T


    # Compute weighted residual based on confidence
    joint_delta = (pose2d_vitpose_joints - projected_smplx_wholebody_joints) * pose2d_vitpose_confidences[:, None]
    
    # Scale by weight and return flattened residual
    return joint_delta.flatten() * alignment_weight 

def projected_alignment_cost_with_residual_root_rotation(
    var_values: jaxls.VarValues,
    var_scale: ScaleVar,
    var_root_translation: RootTranslationVar,
    init_root_trans: jnp.ndarray,
    var_root_rotation: RootRotationVar,
    extrinsic: jnp.ndarray,
    intrinsic: jnp.ndarray,
    smplx_wholebody_joints: jnp.ndarray,
    pose2d_vitpose_joints: jnp.ndarray,
    pose2d_vitpose_confidences: jnp.ndarray,
    alignment_weight: float = 1.0,
) -> jnp.ndarray:
    """
    Compute the cost for aligning SMPL joints with SAM joints.
    
    Args:
        var_values: Variable values from the optimizer
        var_scale: Global scale variable for environment
        var_root_translation: Root translation variable for person
        var_root_rotation: Root rotation variable for person
        extrinsic: Extrinsics matrix (4, 4)
        intrinsic: Intrinsics matrix (3, 3)
        smplx_wholebody_joints: SMPLX joint positions (J whole body, 3)
        pose2d_vitpose_joints: VITPOSE joint positions (J, 2)
        pose2d_vitpose_confidences: VITPOSE joint confidence values (J,)
        alignment_weight: Weight for the alignment cost
        
    Returns:
        Residual vector for the factor
    """
    scale = var_values[var_scale][0]  # Extract single scale value
    root_trans = var_values[var_root_translation]
    root_rot = var_values[var_root_rotation]


    
    transformation = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(root_rot), init_root_trans + root_trans)

    smplx_wholebody_joints = jaxlie.SE3.from_translation(smplx_wholebody_joints)

    transformed_smplx_wholebody_joints = transformation @ smplx_wholebody_joints
    transformed_smplx_wholebody_joints = transformed_smplx_wholebody_joints.translation()

    world2cam = jnp.linalg.inv(extrinsic)
    world2cam_rotation = world2cam[:3, :3]
    world2cam_translation = world2cam[:3, 3]
    scaled_world2cam_translation = world2cam_translation * scale
    world2cam_scaled = jnp.concatenate([world2cam_rotation, scaled_world2cam_translation[..., None]], axis=-1)
    cam_joints_sample = world2cam_scaled @ jnp.concatenate([transformed_smplx_wholebody_joints, jnp.ones_like(transformed_smplx_wholebody_joints)[:, :1]], axis=-1).T
    cam_joints_sample = cam_joints_sample[:3, :].T
    # projection
    cam_joints_sample_proj = intrinsic @ cam_joints_sample.T
    projected_smplx_wholebody_joints = cam_joints_sample_proj[:2, :] / (1e-6 + cam_joints_sample_proj[2, :])
    projected_smplx_wholebody_joints = projected_smplx_wholebody_joints.T


    # Compute weighted residual based on confidence
    joint_delta = (pose2d_vitpose_joints - projected_smplx_wholebody_joints) * pose2d_vitpose_confidences[:, None]
    
    # Scale by weight and return flattened residual
    return joint_delta.flatten() * alignment_weight 


def local_pose_alignment_cost(
    var_values: jaxls.VarValues,
    var_scale: ScaleVar,
    var_local_pose: LocalPoseVar,
    var_jaw_pose: JawPoseVar,
    var_left_hand_pose: LeftHandPoseVar,
    var_right_hand_pose: RightHandPoseVar,
    init_smplx_body_pose: jnp.ndarray,  # (54, 3, 3)
    var_root_rotation: RootRotationVar,
    init_global_orient: jnp.ndarray,
    shaped_body: SmplxShaped,
    megasam_joints: jnp.ndarray,
    joint_confidences: jnp.ndarray,
    local_pose_alignment_weight: float = 1.0,
    use_residual_root_rotation: jnp.ndarray = False,
):
    scale = var_values[var_scale][0]  # Extract single scale value

    # Apply scale to SAM joints and add root translation to SMPL joints
    scaled_megasam_joints = megasam_joints * jax.lax.stop_gradient(scale)

    # root align the scaled_megasam_joints
    pelvis = (scaled_megasam_joints[left_hip_idx_array] + scaled_megasam_joints[right_hip_idx_array]) / 2.
    scaled_megasam_joints = scaled_megasam_joints - pelvis[None, ...]

    if isinstance(use_residual_root_rotation, jnp.ndarray):
        residual_root_rotation = var_values[var_root_rotation]
        global_orient = jaxlie.SO3(residual_root_rotation) @ jaxlie.SO3.from_matrix(init_global_orient)
        global_orient_se3 = jaxlie.SE3.from_rotation(global_orient)
    else:
        global_orient_se3 = jaxlie.SE3.from_rotation(jaxlie.SO3.from_matrix(init_global_orient))
        
    # print shapes
    # print("init_smplx_body_pose shape:", init_smplx_body_pose.shape)
    # print("var_values[var_local_pose] shape:", var_values[var_local_pose].shape)
    # print(f"var_values[var_local_pose] converted to jaxlie.SO3: {jaxlie.SO3(var_values[var_local_pose])}")
    # print(f"init_smplx_body_pose converted to jaxlie.SO3: {jaxlie.SO3.from_matrix(init_smplx_body_pose)}")
    # print(f"global_orient converted to jaxlie.SO3: {jaxlie.SO3(init_global_orient)}")
    # print(f"global_orient_se3: {global_orient_se3}")

    # Compose each part (21 body, 3 jaw/eyes, 15 left hand, 15 right hand)
    body_quats = jaxlie.SO3(var_values[var_local_pose]) @ jaxlie.SO3.from_matrix(init_smplx_body_pose[:21])
    jaw_quats = jaxlie.SO3(var_values[var_jaw_pose]) @ jaxlie.SO3.from_matrix(init_smplx_body_pose[21:24])
    left_hand_quats = jaxlie.SO3(var_values[var_left_hand_pose]) @ jaxlie.SO3.from_matrix(init_smplx_body_pose[24:39])
    right_hand_quats = jaxlie.SO3(var_values[var_right_hand_pose]) @ jaxlie.SO3.from_matrix(init_smplx_body_pose[39:54])

    # Concatenate all quaternions
    smplx_body_pose_quats = jnp.concatenate([
        body_quats.wxyz,
        jaw_quats.wxyz,
        left_hand_quats.wxyz,
        right_hand_quats.wxyz
    ], axis=0)

    shaped_body_with_pose = shaped_body.with_pose(
        T_world_root=global_orient_se3.wxyz_xyz,
        local_quats=smplx_body_pose_quats,
    )
    #shaped_body_with_pose.Ts_world_joint: (23, 7)
    # adjust the indexing; tsworldjoints don't have pelvis
    smplx_joints = shaped_body_with_pose.Ts_world_joint[new_smplx_main_body_joint_idx_array, -3:] # (J, 3)

    joint_delta = (scaled_megasam_joints - smplx_joints) * joint_confidences[:, None]

    return joint_delta.flatten() * local_pose_alignment_weight



def temporal_smoothness_cost(
    var_values: jaxls.VarValues,
    var_root_trans_t: RootTranslationVar,
    var_root_trans_t_plus_1: RootTranslationVar,
    init_root_trans_t: jnp.ndarray,
    init_root_trans_t_plus_1: jnp.ndarray,
    weight: float = 0.1
) -> jnp.ndarray:
    """
    Compute temporal smoothness cost for root translations.
    
    Args:
        var_values: Variable values from the optimizer
        var_root_trans_t: Root translation variable at time t
        var_root_trans_t_plus_1: Root translation variable at time t+1
        init_root_trans_t: Initial root translation at time t
        init_root_trans_t_plus_1: Initial root translation at time t+1
        weight: Weight for smoothness constraint
        
    Returns:
        Residual vector for the factor
    """
    trans_t = var_values[var_root_trans_t] + init_root_trans_t
    trans_t_plus_1 = var_values[var_root_trans_t_plus_1] + init_root_trans_t_plus_1
    
    # Compute difference between consecutive translations
    delta = (trans_t_plus_1 - trans_t) * weight
    
    return delta


def root_rotation_regularization_cost(
    var_values: jaxls.VarValues,
    var_root_rotation: RootRotationVar,
    weight: float = 0.1
) -> jnp.ndarray:
    """
    Regularization cost for the residual rotation matrix to be close to the identity matrix.
    
    Args:
        var_values: Variable values from the optimizer
        var_root_rotation: Root rotation variable for person
        weight: Weight for the regularization
        
    Returns:
        Residual vector for the factor
    """
    residual_rotation = var_values[var_root_rotation]  # Get the residual rotation matrix
    identity_matrix = jnp.eye(3)  # Identity matrix

    # Compute the difference between the residual rotation and the identity matrix
    residual_rotation_matrix = jaxlie.SO3(residual_rotation).as_matrix()

    rotation_difference = residual_rotation_matrix - identity_matrix
    # rotation_difference = residual_rotation - identity_matrix

    # Compute the cost as the Frobenius norm of the difference
    cost = rotation_difference.flatten()

    return cost * weight  # Scale by the weight

def local_pose_rotation_regularization_cost(
    var_values: jaxls.VarValues,
    var_local_pose: LocalPoseVar,
    weight: float = 0.1
) -> jnp.ndarray:
    residual_rotation = var_values[var_local_pose] # (23, 4)
    residual_rotation_matrix = jaxlie.SO3(residual_rotation).as_matrix()
    identity_matrix = jnp.eye(3)
    rotation_difference = residual_rotation_matrix - identity_matrix[None, :, :]
    cost = rotation_difference.flatten()
    return cost * weight

def hand_pose_alignment_cost(
    var_values: jaxls.VarValues,
    var_scale: ScaleVar,
    var_left_hand_pose: LeftHandPoseVar,
    var_right_hand_pose: RightHandPoseVar,
    init_smplx_body_pose: jnp.ndarray,  # (54, 3, 3)
    var_root_rotation: RootRotationVar,
    init_global_orient: jnp.ndarray,
    shaped_body: SmplxShaped,
    vitpose_joints: jnp.ndarray,  # (J whole body, 2)
    vitpose_confidences: jnp.ndarray,  # (J whole body)
    extrinsic: jnp.ndarray,  # (4, 4)
    intrinsic: jnp.ndarray,  # (3, 3)
    hand_alignment_weight: float = 1.0,
    use_residual_root_rotation: jnp.ndarray = False,
):
    """
    Compute hand pose alignment cost using 2D keypoints from ViTPose.
    """
    scale = var_values[var_scale][0]  # Extract single scale value

    if isinstance(use_residual_root_rotation, jnp.ndarray):
        residual_root_rotation = var_values[var_root_rotation]
        global_orient = jaxlie.SO3(residual_root_rotation) @ jaxlie.SO3.from_matrix(init_global_orient)
        global_orient_se3 = jaxlie.SE3.from_rotation(global_orient)
    else:
        global_orient_se3 = jaxlie.SE3.from_rotation(jaxlie.SO3.from_matrix(init_global_orient))

    # Compose hand poses with initial poses
    left_hand_quats = jaxlie.SO3(var_values[var_left_hand_pose]) @ jaxlie.SO3.from_matrix(init_smplx_body_pose[24:39])
    right_hand_quats = jaxlie.SO3(var_values[var_right_hand_pose]) @ jaxlie.SO3.from_matrix(init_smplx_body_pose[39:54])

    # Create full body pose with optimized hand poses
    body_quats = jaxlie.SO3.from_matrix(init_smplx_body_pose[:21])
    jaw_quats = jaxlie.SO3.from_matrix(init_smplx_body_pose[21:24])

    # Concatenate all quaternions
    smplx_body_pose_quats = jnp.concatenate([
        body_quats.wxyz,
        jaw_quats.wxyz,
        left_hand_quats.wxyz,
        right_hand_quats.wxyz
    ], axis=0)

    shaped_body_with_pose = shaped_body.with_pose(
        T_world_root=global_orient_se3.wxyz_xyz,
        local_quats=smplx_body_pose_quats,
    )

    # Get hand joint positions from SMPLX
    smplx_hand_joints = shaped_body_with_pose.Ts_world_joint[smplx_hand_joint_idx_array, -3:]  # (J hand, 3)

    # Project 3D hand joints to 2D using camera parameters
    world2cam = jnp.linalg.inv(extrinsic)
    world2cam_rotation = world2cam[:3, :3]
    world2cam_translation = world2cam[:3, 3]
    scaled_world2cam_translation = world2cam_translation * scale
    world2cam_scaled = jnp.concatenate([world2cam_rotation, scaled_world2cam_translation[..., None]], axis=-1)
    
    cam_joints_sample = world2cam_scaled @ jnp.concatenate([smplx_hand_joints, jnp.ones_like(smplx_hand_joints)[:, :1]], axis=-1).T
    cam_joints_sample = cam_joints_sample[:3, :].T
    
    # Project to 2D
    cam_joints_sample_proj = intrinsic @ cam_joints_sample.T
    projected_hand_joints = cam_joints_sample_proj[:2, :] / (1e-6 + cam_joints_sample_proj[2, :])
    projected_hand_joints = projected_hand_joints.T

    # Get corresponding 2D keypoints from ViTPose
    vitpose_hand_joints = vitpose_joints[coco_hand_joint_idx_array, :2]  # (J hand, 2)
    vitpose_hand_confidences = vitpose_confidences[coco_hand_joint_idx_array]  # (J hand)

    # Compute weighted residual based on confidence
    joint_delta = (vitpose_hand_joints - projected_hand_joints) * vitpose_hand_confidences[:, None]

    return joint_delta.flatten() * hand_alignment_weight


def hand_pose_rotation_regularization_cost(
    var_values: jaxls.VarValues,
    var_left_hand_pose: LeftHandPoseVar,
    var_right_hand_pose: RightHandPoseVar,
    weight: float = 0.1
) -> jnp.ndarray:
    """Regularization cost for hand poses to be close to identity."""
    left_hand_rotation = var_values[var_left_hand_pose]  # (15, 4)
    right_hand_rotation = var_values[var_right_hand_pose]  # (15, 4)
    
    left_hand_rotation_matrix = jaxlie.SO3(left_hand_rotation).as_matrix()
    right_hand_rotation_matrix = jaxlie.SO3(right_hand_rotation).as_matrix()
    
    identity_matrix = jnp.eye(3)
    left_rotation_difference = left_hand_rotation_matrix - identity_matrix[None, :, :]
    right_rotation_difference = right_hand_rotation_matrix - identity_matrix[None, :, :]
    
    cost = jnp.concatenate([left_rotation_difference.flatten(), right_rotation_difference.flatten()])
    return cost * weight


def root_translation_regularization_cost(
    var_values: jaxls.VarValues,
    var_scale: ScaleVar,
    var_root_translation: RootTranslationVar,
    camera_extrinsics: jax.Array,
    weight: float = 0.1
) -> jnp.ndarray:
    # penalize the root translation having negative z values
    root_transl = var_values[var_root_translation]
    scale = var_values[var_scale][0]
    root_transl = jaxlie.SE3.from_translation(root_transl)
    scaled_translation = camera_extrinsics[:3, 3] * scale
    cam2world = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3.from_matrix(camera_extrinsics[:3, :3]), scaled_translation)
    world2cam = cam2world.inverse()
    root_transl_in_world = world2cam @ root_transl
    root_z_cost = - root_transl_in_world.translation()[2:]
    root_z_cost = jnp.clip(root_z_cost, 0, 100)
    return root_z_cost.flatten() * weight

    # TEMP
    root_trans = var_values[var_root_translation]

    cost = jnp.clip(10 - jnp.linalg.norm(root_trans, axis=-1), 0)
    return cost.flatten() * weight


@jdc.jit
def optimize_world_and_humans(
    smplx_models_with_shape_jax_tuple: Tuple[SmplxShaped],
    smplx_joints: jax.Array,  # (num_persons, num_frames, J, 3)
    megasam_joints: jax.Array,   # (num_persons, num_frames, J, 3)
    joint_confidences: jax.Array,  # (num_persons, num_frames, J)
    init_global_orient: jax.Array, # (num_persons, num_frames, 3, 3)
    init_root_trans: jax.Array, # (num_persons, num_frames, 3)
    init_smplx_body_pose: jax.Array, # (num_persons, num_frames, 23, 3, 3)
    camera_extrinsics: jax.Array, # (num_frames, 4, 4)
    camera_intrinsics: jax.Array, # (num_frames, 3, 3)
    vitpose_joints: jax.Array, # (num_persons, num_frames, J whole body, 2)
    vitpose_confidences: jax.Array, # (num_persons, num_frames, J whole body)
    smplx_wholebody_joints: jax.Array, # (num_persons, num_frames, J whole body, 3)
    person_frame_mask: jax.Array, # (num_persons, num_frames) binary float mask
    num_iterations: jdc.Static[int] = 300,
    root_3d_trans_alignment_weight: float = 1.0,
    pose2d_alignment_weight: float = 1.0,
    smoothness_weight: float = 0.1,
    rot_reg_weight: float = 1.0,
    finger_rot_reg_weight: float = 0.018,
    local_pose_alignment_weight: float = 1.0,
    hand_alignment_weight: float = 0.5,
    res_rot_smooth_weight: float = 1.0,
    local_pose_smooth_weight: float = 1.0,
    hand_pose_smooth_weight: float = 1.0,
    init_scale: float = 1.0,
    use_residual_root_rotation: jdc.Static[bool] = False,
    use_local_pose_alignment: jdc.Static[bool] = False,
    use_hand_pose_alignment: jdc.Static[bool] = False,
):
    """
    Optimize the global scale of the environment and human positions using JAX.
    
    Args:
        smplx_joints: JAX array of SMPLX joints
        megasam_joints: JAX array of SAM joints
        joint_confidences: JAX array of joint confidences
        person_frame_mask: Binary float mask indicating valid frames per person
        num_iterations: Number of optimization iterations
        alignment_weight: Weight for alignment cost
        smoothness_weight: Weight for temporal smoothness
        scale_reg_weight: Weight for scale regularization
        init_scale: Initial scale value
        
    Returns:
        Optimized scale and root translations
    """
    
    num_persons, num_frames, num_joints, _ = smplx_joints.shape
    
    # Define variables
    var_scale = ScaleVar(0) # .with_value(jnp.array([init_scale]))
    
    # Create root translation variables for each person and frame
    var_root_translations = []
    for p in range(num_persons):
        person_vars = []
        for f in range(num_frames):
            var_idx = p * num_frames + f
            var = RootTranslationVar(var_idx) # .with_value(jnp.zeros(3))
            person_vars.append(var)
        var_root_translations.append(person_vars)
    
    # Create root rotation variables for each person and frame
    var_root_rotations = []
    for p in range(num_persons):
        person_vars = []
        for f in range(num_frames):
            var_idx = p * num_frames + f
            # init_global_orient_6d_rot = matrix_to_rotation_6d_jax(init_global_orient[None, p, f])[0]
            var = RootRotationVar(var_idx)
            person_vars.append(var)
        var_root_rotations.append(person_vars)
    
    # Create local pose variables for each person and frame
    var_local_poses = []
    var_jaw_poses = []
    var_left_hand_poses = []
    var_right_hand_poses = []
    for p in range(num_persons):
        person_vars_local = []
        person_vars_jaw = []
        person_vars_left_hand = []
        person_vars_right_hand = []
        for f in range(num_frames):
            var_idx = p * num_frames + f
            var_local = LocalPoseVar(var_idx)
            var_jaw = JawPoseVar(var_idx)
            var_left_hand = LeftHandPoseVar(var_idx)
            var_right_hand = RightHandPoseVar(var_idx)
            person_vars_local.append(var_local)
            person_vars_jaw.append(var_jaw)
            person_vars_left_hand.append(var_left_hand)
            person_vars_right_hand.append(var_right_hand)
        var_local_poses.append(person_vars_local)
        var_jaw_poses.append(person_vars_jaw)
        var_left_hand_poses.append(person_vars_left_hand)
        var_right_hand_poses.append(person_vars_right_hand)
    
    # Define factors for the optimization
    factors = []
    
    # Add alignment factors for each person and frame
    for p in range(num_persons):
        for f in range(num_frames):
            var_idx = p * num_frames + f
            if use_residual_root_rotation:
                align_factor_fn = jaxls.Cost(
                    compute_residual=alignment_cost_with_residual_root_rotation,
                    args=(
                        var_scale,
                        var_root_translations[p][f],
                        init_root_trans[p, f],
                        var_root_rotations[p][f],
                        smplx_joints[p, f],
                        megasam_joints[p, f],
                        joint_confidences[p, f],
                        root_3d_trans_alignment_weight * person_frame_mask[p, f],
                    ),
                )
            else:
                align_factor_fn = jaxls.Cost(
                    compute_residual=alignment_cost,
                    args=(
                        var_scale,
                        var_root_translations[p][f],
                        init_root_trans[p, f],
                        smplx_joints[p, f],
                        megasam_joints[p, f],
                        joint_confidences[p, f],
                        root_3d_trans_alignment_weight * person_frame_mask[p, f],
                    ),
                )
            factors.append(align_factor_fn)

            if use_residual_root_rotation:
                # for projection loss
                projection_align_factor_fn = jaxls.Cost(
                    compute_residual=projected_alignment_cost_with_residual_root_rotation,
                    args=(
                        var_scale,
                        var_root_translations[p][f],
                        init_root_trans[p, f],
                        var_root_rotations[p][f],
                        camera_extrinsics[f],
                        camera_intrinsics[f],
                        smplx_wholebody_joints[p, f],
                        vitpose_joints[p, f],
                        vitpose_confidences[p, f],
                        pose2d_alignment_weight * person_frame_mask[p, f],
                    ),
                )
            else:
                projection_align_factor_fn = jaxls.Cost(
                    compute_residual=projected_alignment_cost,
                    args=(
                        var_scale,
                        var_root_translations[p][f],
                        init_root_trans[p, f],
                        camera_extrinsics[f],
                        camera_intrinsics[f],
                        smplx_wholebody_joints[p, f],
                        vitpose_joints[p, f],
                        vitpose_confidences[p, f],
                        pose2d_alignment_weight * person_frame_mask[p, f],
                    ),
                )
            factors.append(projection_align_factor_fn)
            
    # Add temporal smoothness translation factors for each person
    for p in range(num_persons):
        for f in range(num_frames - 1):
            factors.append(
                jaxls.Cost(
                    compute_residual=temporal_smoothness_cost,
                    args=(
                        var_root_translations[p][f],
                        var_root_translations[p][f + 1],
                        init_root_trans[p, f],
                        init_root_trans[p, f + 1],
                        smoothness_weight * person_frame_mask[p, f] * person_frame_mask[p, f + 1],
                    ),
                )
            )
    
    if use_residual_root_rotation:
        # Add regularization for the root rotation
        for p in range(num_persons):
            for f in range(num_frames):
                factors.append(
                    jaxls.Cost(
                        compute_residual=root_rotation_regularization_cost,
                        args=(
                            var_root_rotations[p][f],
                            rot_reg_weight * person_frame_mask[p, f],  # Weight for the regularization
                        ),
                    )
                )

    if use_local_pose_alignment:
        for p in range(num_persons):
            for f in range(num_frames):
                if use_residual_root_rotation:
                    use_res_rot_flag = jnp.ones(1)
                    root_rot = var_root_rotations[p][f]
                else:
                    use_res_rot_flag = None
                    root_rot = None
                    
                factors.append(
                    jaxls.Cost(
                        compute_residual=local_pose_alignment_cost,
                        args=(
                            var_scale,
                            var_local_poses[p][f],
                            var_jaw_poses[p][f],
                            var_left_hand_poses[p][f],
                            var_right_hand_poses[p][f],
                            init_smplx_body_pose[p, f],
                            root_rot,
                            init_global_orient[p, f],
                            smplx_models_with_shape_jax_tuple[p],
                            megasam_joints[p, f],
                            joint_confidences[p, f],
                            local_pose_alignment_weight * person_frame_mask[p, f],
                            use_res_rot_flag,
                        ),
                    )
                )

                factors.append(
                    jaxls.Cost(
                        compute_residual=local_pose_rotation_regularization_cost,
                        args=(
                            var_local_poses[p][f],
                            rot_reg_weight * person_frame_mask[p, f],  # Weight for the regularization
                        ),
                    )
                )

    if use_hand_pose_alignment:
        for p in range(num_persons):
            for f in range(num_frames):
                if use_residual_root_rotation:
                    use_res_rot_flag = jnp.ones(1)
                    root_rot = var_root_rotations[p][f]
                else:
                    use_res_rot_flag = None
                    root_rot = None
                    
                factors.append(
                    jaxls.Cost(
                        compute_residual=hand_pose_alignment_cost,
                        args=(
                            var_scale,
                            var_left_hand_poses[p][f],
                            var_right_hand_poses[p][f],
                            init_smplx_body_pose[p, f],
                            root_rot,
                            init_global_orient[p, f],
                            smplx_models_with_shape_jax_tuple[p],
                            vitpose_joints[p, f],
                            vitpose_confidences[p, f],
                            camera_extrinsics[f],
                            camera_intrinsics[f],
                            hand_alignment_weight * person_frame_mask[p, f],
                            use_res_rot_flag,
                        ),
                    )
                )

                factors.append(
                    jaxls.Cost(
                        compute_residual=hand_pose_rotation_regularization_cost,
                        args=(
                            var_left_hand_poses[p][f],
                            var_right_hand_poses[p][f],
                            finger_rot_reg_weight * person_frame_mask[p, f],  # Weight for the regularization
                        ),
                    )
                )

    # Add temporal smoothness rotation factors for each person for global rotation and local rotation if they are used
    for p in range(num_persons):
        for f in range(num_frames - 1):
            if use_residual_root_rotation:
                factors.append(
                    jaxls.Cost(
                        compute_residual=lambda vals, var1, var2: (jaxlie.SO3(vals[var1]).inverse() @ jaxlie.SO3(vals[var2])).log().flatten() * res_rot_smooth_weight * person_frame_mask[p, f] * person_frame_mask[p, f + 1],
                        args=(
                            var_root_rotations[p][f],
                            var_root_rotations[p][f + 1],
                        ),
                    )
                )
            if use_local_pose_alignment:
                factors.append(
                    jaxls.Cost(
                        # compute_residual=lambda vals, val1, val2: (vals[val1] - vals[val2]).flatten() * smoothness_weight * person_frame_mask[p, f] * person_frame_mask[p, f + 1],
                        compute_residual=lambda vals, var1, var2: (jaxlie.SO3(vals[var1]).inverse() @ jaxlie.SO3(vals[var2])).log().flatten() * local_pose_smooth_weight * person_frame_mask[p, f] * person_frame_mask[p, f + 1],
                        args=(
                            var_local_poses[p][f],
                            var_local_poses[p][f + 1],
                        ),
                    )
                )
            
            if use_hand_pose_alignment:
                factors.append(
                    jaxls.Cost(
                        compute_residual=lambda vals, var1, var2: (jaxlie.SO3(vals[var1]).inverse() @ jaxlie.SO3(vals[var2])).log().flatten() * hand_pose_smooth_weight * person_frame_mask[p, f] * person_frame_mask[p, f + 1],
                        args=(
                            var_left_hand_poses[p][f],
                            var_left_hand_poses[p][f + 1],
                        ),
                    )
                )
                factors.append(
                    jaxls.Cost(
                        compute_residual=lambda vals, var1, var2: (jaxlie.SO3(vals[var1]).inverse() @ jaxlie.SO3(vals[var2])).log().flatten() * hand_pose_smooth_weight * person_frame_mask[p, f] * person_frame_mask[p, f + 1],
                        args=(
                            var_right_hand_poses[p][f],
                            var_right_hand_poses[p][f + 1],
                        ),
                    )
                )
    
    # Create variable list
    variables = [var_scale]
    for p in range(num_persons):
        for f in range(num_frames):
            # if person_frame_mask[p, f]:
            variables.append(var_root_translations[p][f])
            if use_residual_root_rotation:
                variables.append(var_root_rotations[p][f])
            if use_local_pose_alignment:
                variables.append(var_local_poses[p][f])
                variables.append(var_jaw_poses[p][f])
                variables.append(var_left_hand_poses[p][f])
                variables.append(var_right_hand_poses[p][f])
    
    
    
    print(f"variables shape: {len(variables)}")
    print(f"factors shape: {len(factors)}")
    # Create factor graph
    graph = jaxls.FactorGraph.make(
        factors=factors,
        variables=variables,
        use_onp=False
    )
    
    # Solve the optimization
    solved_values = graph.solve(
        linear_solver="dense_cholesky",
        trust_region=jaxls.TrustRegionConfig(),
        termination=jaxls.TerminationConfig(
            # gradient_tolerance=1e-6,
            # parameter_tolerance=1e-7,
            max_iterations=num_iterations,
        ),
        verbose=True
    )
    
    # Extract results
    optimized_scale = solved_values[var_scale][0]
    
    # Convert nested list of translations to 2D matrix
    optimized_root_residual_translations = jnp.array([
        [jnp.array(solved_values[var_root_translations[p][f]]) for f in range(num_frames)]
        for p in range(num_persons)
    ])

    if use_residual_root_rotation:
        optimized_root_rotations = jnp.array([
            [jnp.array(solved_values[var_root_rotations[p][f]]) for f in range(num_frames)]
            for p in range(num_persons)
        ])
    else:
        optimized_root_rotations = None

    if use_local_pose_alignment:
        optimized_local_poses = jnp.array([
            [jnp.array(solved_values[var_local_poses[p][f]]) for f in range(num_frames)]
            for p in range(num_persons)
        ])
        optimized_jaw_poses = jnp.array([
            [jnp.array(solved_values[var_jaw_poses[p][f]]) for f in range(num_frames)]
            for p in range(num_persons)
        ])
        optimized_left_hand_poses = jnp.array([
            [jnp.array(solved_values[var_left_hand_poses[p][f]]) for f in range(num_frames)]
            for p in range(num_persons)
        ])
        optimized_right_hand_poses = jnp.array([
            [jnp.array(solved_values[var_right_hand_poses[p][f]]) for f in range(num_frames)]
            for p in range(num_persons)
        ])
    else:
        optimized_local_poses = None
        optimized_jaw_poses = None
        optimized_left_hand_poses = None
        optimized_right_hand_poses = None

    return optimized_scale, optimized_root_residual_translations, optimized_root_rotations, optimized_local_poses, optimized_jaw_poses, optimized_left_hand_poses, optimized_right_hand_poses

def rotation_matrix_to_axis_angle_torch(R):
    """
    Convert rotation matrix to axis-angle representation using PyTorch.
    
    Args:
        R: (..., 3, 3) rotation matrix tensor
    
    Returns:
        axis_angle: (..., 3) axis-angle vector tensor
    """
    batch_shape = R.shape[:-2]
    R_flat = R.view(-1, 3, 3)
    
    # Calculate the angle
    trace = torch.diagonal(R_flat, dim1=-2, dim2=-1).sum(dim=-1)  # trace of each matrix
    angle = torch.acos(torch.clamp((trace - 1) / 2, -1, 1))
    
    # Handle different cases
    axis_angle = torch.zeros_like(R_flat[..., 0])  # (..., 3)
    
    # Case 1: No rotation (angle ≈ 0)
    no_rotation = torch.abs(angle) < 1e-6
    
    # Case 2: 180 degree rotation
    pi_rotation = torch.abs(angle - np.pi) < 1e-6
    
    # Case 3: General case
    general_case = ~(no_rotation | pi_rotation)
    
    # Handle general case
    if general_case.any():
        sin_angle = torch.sin(angle[general_case])
        axis = torch.stack([
            R_flat[general_case, 2, 1] - R_flat[general_case, 1, 2],
            R_flat[general_case, 0, 2] - R_flat[general_case, 2, 0],
            R_flat[general_case, 1, 0] - R_flat[general_case, 0, 1]
        ], dim=-1) / (2 * sin_angle.unsqueeze(-1))
        
        axis_angle[general_case] = axis * angle[general_case].unsqueeze(-1)
    
    # Handle 180 degree rotation using eigenvector method
    if pi_rotation.any():
        R_pi = R_flat[pi_rotation]
        # Find eigenvector corresponding to eigenvalue 1
        # For 180 degree rotation, axis can be found from diagonal elements
        diag = torch.diagonal(R_pi, dim1=-2, dim2=-1)
        max_diag_idx = torch.argmax(diag, dim=-1)
        
        axis_180 = torch.zeros_like(R_pi[..., 0])
        for i in range(R_pi.shape[0]):
            idx = max_diag_idx[i]
            if idx == 0:
                axis_180[i, 0] = torch.sqrt((R_pi[i, 0, 0] + 1) / 2)
                axis_180[i, 1] = R_pi[i, 0, 1] / (2 * axis_180[i, 0])
                axis_180[i, 2] = R_pi[i, 0, 2] / (2 * axis_180[i, 0])
            elif idx == 1:
                axis_180[i, 1] = torch.sqrt((R_pi[i, 1, 1] + 1) / 2)
                axis_180[i, 0] = R_pi[i, 0, 1] / (2 * axis_180[i, 1])
                axis_180[i, 2] = R_pi[i, 1, 2] / (2 * axis_180[i, 1])
            else:
                axis_180[i, 2] = torch.sqrt((R_pi[i, 2, 2] + 1) / 2)
                axis_180[i, 0] = R_pi[i, 0, 2] / (2 * axis_180[i, 2])
                axis_180[i, 1] = R_pi[i, 1, 2] / (2 * axis_180[i, 2])
        
        axis_angle[pi_rotation] = axis_180 * angle[pi_rotation].unsqueeze(-1)
    
    return axis_angle.view(*batch_shape, 3)

def get_smplx_output(smplx_params, device, smplx_model):
    """Utility that converts a SMPL-X parameter dict (with separate jaw/hand poses) into a batched
    SMPL-X forward pass. Rotation matrices are converted to axis-angle as expected by the
    `smplx` library."""

    # Required parts -------------------------------------------------------------------------
    body_pose_mat = torch.as_tensor(smplx_params['body_pose'], dtype=torch.float32, device=device)  # (21,3,3)
    global_orient_mat = torch.as_tensor(smplx_params['global_orient'], dtype=torch.float32, device=device)  # (1,3,3)
    betas = torch.as_tensor(smplx_params['betas'], dtype=torch.float32, device=device)  # (10,)

    body_pose_aa = rotation_matrix_to_axis_angle_torch(body_pose_mat[None, ...])  # (1,21,3)
    global_orient_aa = rotation_matrix_to_axis_angle_torch(global_orient_mat[None, ...])  # (1,3)

    batch_size = 1
    dtype = torch.float32

    # Optional / additional parts ------------------------------------------------------------
    def _mat_to_aa(mat: torch.Tensor) -> torch.Tensor:
        """(n,3,3) -> (n,3) axis-angle"""
        return rotation_matrix_to_axis_angle_torch(mat.unsqueeze(0))[0]

    # Jaw (take the first matrix if 3 are provided – jaw, leye, reye)
    if 'jaw_pose' in smplx_params and smplx_params['jaw_pose'].size != 0:
        jaw_pose_aa = _mat_to_aa(torch.as_tensor(smplx_params['jaw_pose'], dtype=torch.float32, device=device)[0:1])[None, :]  # (1,3)
    else:
        jaw_pose_aa = torch.zeros([batch_size, 3], dtype=dtype, device=device)

    # Eyes are kept zero for now
    leye_pose_aa = torch.zeros([batch_size, 3], dtype=dtype, device=device)
    reye_pose_aa = torch.zeros([batch_size, 3], dtype=dtype, device=device)

    # Hand poses: flatten axis-angle for 15 joints (15*3=45)
    # MIGHT NEED TO MODIFY to use 6 PCA cocmpoennts for hand pose
    def _hand_to_aa(key: str):
        if key in smplx_params and smplx_params[key].size != 0:
            mat = torch.as_tensor(smplx_params[key], dtype=torch.float32, device=device)  # (15,3,3)
            aa = rotation_matrix_to_axis_angle_torch(mat.unsqueeze(0)).view(batch_size, -1)  # (1,45)
            return aa
        return torch.zeros([batch_size, 45], dtype=dtype, device=device)

    left_hand_aa = _hand_to_aa('left_hand_pose')
    right_hand_aa = _hand_to_aa('right_hand_pose')

    # Expression (unused for now)
    expression = torch.zeros([batch_size, 10], dtype=dtype, device=device)

    smplx_output = smplx_model(
        body_pose=body_pose_aa.view(batch_size, -1),  # (1,63)
        betas=betas.unsqueeze(0),
        global_orient=global_orient_aa,
        jaw_pose=jaw_pose_aa,
        leye_pose=leye_pose_aa,
        reye_pose=reye_pose_aa,
        left_hand_pose=left_hand_aa,
        right_hand_pose=right_hand_aa,
        expression=expression,
        pose2rot=True,
    )
    return smplx_output

def quat_to_rotmat_np(quat):
    # Use scipy or custom conversion, but here use torch for consistency
    q = torch.from_numpy(quat)
    rot = quat_to_rotmat_torch(q)  # (N, 3, 3)
    return rot.numpy()
def quat_to_rotmat_torch(quat):
    """
    Convert quaternions to rotation matrices.
    
    Args:
        quat: Tensor of shape (b, 4) where quaternions are in [w, x, y, z] format
              w is the scalar part, x, y, z are the vector parts
    
    Returns:
        Tensor of shape (b, 3, 3) containing rotation matrices
    """
    # Normalize quaternions to unit quaternions
    quat = quat / torch.norm(quat, dim=1, keepdim=True)
    
    # Extract quaternion components
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    
    # Compute rotation matrix elements
    # First row
    r00 = 1 - 2 * (y*y + z*z)
    r01 = 2 * (x*y - w*z)
    r02 = 2 * (x*z + w*y)
    
    # Second row
    r10 = 2 * (x*y + w*z)
    r11 = 1 - 2 * (x*x + z*z)
    r12 = 2 * (y*z - w*x)
    
    # Third row
    r20 = 2 * (x*z - w*y)
    r21 = 2 * (y*z + w*x)
    r22 = 1 - 2 * (x*x + y*y)
    
    # Stack into rotation matrix
    batch_size = quat.shape[0]
    rotmat = torch.zeros(batch_size, 3, 3, dtype=quat.dtype, device=quat.device)
    
    rotmat[:, 0, 0] = r00
    rotmat[:, 0, 1] = r01
    rotmat[:, 0, 2] = r02
    rotmat[:, 1, 0] = r10
    rotmat[:, 1, 1] = r11
    rotmat[:, 1, 2] = r12
    rotmat[:, 2, 0] = r20
    rotmat[:, 2, 1] = r21
    rotmat[:, 2, 2] = r22
    
    return rotmat

def run_jax_alignment(
    world_env_path: str, 
    bbox_dir: str='./demo_data/input_masks/arthur_tyler_pass_by_nov20/cam01/json_data', 
    pose2d_dir: str='./demo_data/input_2d_poses/arthur_tyler_pass_by_nov20/cam01', 
    smplx_dir: str='./demo_data/input_3d_meshes/arthur_tyler_pass_by_nov20/cam01', 
    out_dir: str = './demo_data/optim_video_output_align3r_apr21',
    get_one_motion: bool = True,
    use_g1_shape: bool = False,
    vis: bool = False,
    use_motion_prob: bool = False,
    num_iterations: int = 300,  
    root_3d_trans_alignment_weight: float = 1.0,
    pose2d_alignment_weight: float = 1.0,
    smoothness_weight: float = 0.5,
    rot_reg_weight: float = 1.5, # was 1.5
    local_pose_alignment_weight: float = 0.05, # changed from 0.05 to see if it fixes the body_pose not being optimized
    hand_alignment_weight: float = 0.5,  # Weight for hand pose alignment
    res_rot_smooth_weight: float = 1.0,
    local_pose_smooth_weight: float = 1.0,
    hand_pose_smooth_weight: float = 1.0,  # Weight for hand pose temporal smoothness
    init_scale: float = 1.0,
    gradient_thr: float = 0.01, # 0.01
    joint3d_conf_threshold: float = 0.3, #0.2
    joint2d_conf_threshold: float = 0.5, #0.2
    optimize_root_rotation: bool = True,
    optimize_local_pose: bool = True,
    optimize_hand_pose: bool = True,  # Enable hand pose optimization
    post_temporal_smoothing: bool = False,
    frame_missing_thr: int = 3
):
    """
    Main function to optimize the world environment and human positions.
    
    Args:
        world_env_path: Path to the world environment data
        bbox_dir: Path to bounding box data
        pose2d_dir: Path to 2D pose data
        smplx_dir: Path to SMPL model data
        out_dir: Output directory
        get_one_motion: Whether to get one trajectory; for example, if there are multiple discontinued human motion due to low confidence or detection failure, only process the first one
        vis: Whether to visualize results
        num_iterations: Number of optimization iterations
        root_3d_trans_alignment_weight: Weight for root 3D translation alignment cost
        pose2d_alignment_weight: Weight for pose2D alignment cost
        smoothness_weight: Weight for temporal smoothness of root translation
        rot_reg_weight: Weight for scale regularization
        local_pose_alignment_weight: Weight for local pose alignment cost
    """

    device = 'cuda'

    if use_g1_shape:
        # smpl_model_path = "./body_models/smpl/SMPL_MALE.pkl"
        smplx_model_path = "./assets/body_models/smplx/SMPLX_MALE.pkl"
    else:
        # smpl_model_path = "./body_models/smpl/SMPL_MALE.pkl"
        smplx_model_path = "./assets/body_models/smplx/SMPLX_MALE.pkl"
    # frame_sample_ratio = 1
    # Extract frame sample ratio from the world_env_path
    # ex) ./demo_data/input_megasam/megasam_reconstruction_results_arthur_jumping_nov20_cam01_frame_0_150_subsample_1.h5 
    frame_sample_ratio = int(world_env_path.split('_subsample_')[-1].split('.')[0])

    # Create output directory
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    print("Loading initial data...")
    if 'h5' in world_env_path:
        # Load world environment data
        with h5py.File(world_env_path, 'r') as f:
            world_env = load_dict_from_hdf5(f)
    else:
        with open(world_env_path, 'rb') as f:
            world_env = pickle.load(f)

    video_name = osp.basename(world_env_path).split('.h5')[0]
    print(f"Video name: {video_name}")

    # Extract MegaSAM data
    monst3r_ga_output = world_env["monst3r_ga_output"]
    frame_names, pts3d_dict, depths_dict, im_K_dict, im_poses_dict, dynamic_masks_dict = get_megasam_init_data(monst3r_ga_output, device='cuda')

    # # TEMP
    frame_names = frame_names[:300]
    new_monst3r_ga_output = {}
    for frame_name in frame_names:
        new_monst3r_ga_output[frame_name] = monst3r_ga_output[frame_name]
    monst3r_ga_output = new_monst3r_ga_output

    frame_list = [int(f.split('_')[-1]) for f in frame_names]

    # Load SMPL data
    smplx_params_dict = get_smplx_init_data(smplx_dir, frame_list)
    print("Frames with SMPL-X data:", list(smplx_params_dict.keys()), "| frame list: ", frame_list)
    
    for frame_idx in smplx_params_dict:
        print(f"Frame {frame_idx} has persons: {list(smplx_params_dict[frame_idx].keys())}")
    
    # Load 2D pose data
    pose2d_params_dict = get_pose2d_init_data(pose2d_dir, frame_list)
    
    # Load bounding box data
    bbox_params_dict = get_bbox_init_data(bbox_dir, frame_list)

    # Load mask data
    mask_dir = osp.join(bbox_dir, '..', 'mask_data')
    mask_params_dict = get_mask_init_data(mask_dir, frame_list)
    
    import PIL
    def crop_img(img, size=512):
        # Resize image to fit within 'size' while maintaining aspect ratio and aligning to multiple of 8
        h0, w0 = img.size
        if h0 >= w0:
            h1 = size
            w1 = int(w0 * (size / h0))
        else:
            w1 = size
            h1 = int(h0 * (size / w0))

        # Align to a multiple of 8
        w1 = (w1 + 7) // 8 * 8
        h1 = (h1 + 7) // 8 * 8

        # Crop and resize
        img = img.resize((h1, w1), PIL.Image.LANCZOS)
        return img

    def process_dynamic_masks(msk, size=512):
        # Load and stack valid masks

        msk = PIL.Image.fromarray(((msk > 0) * 255).astype(np.uint8))
        msk = crop_img(msk, size)
        msk = np.array(msk) > 0  # Convert to boolean (True if dynamic)
        return msk

    load_gsam2_mask = True
    if load_gsam2_mask:
        for frame_idx, frame_name in zip(frame_list, frame_names):
            frame_mask = mask_params_dict[frame_idx]
            frame_mask = process_dynamic_masks(frame_mask)
            monst3r_ga_output[frame_name]["dynamic_msk"] = frame_mask

            
    # Change the dynamic mask to be the motion mask | human mask
    if use_motion_prob:
        for frame_name in frame_names:
            motion_prob = monst3r_ga_output[frame_name]["motion_prob"] # (64, 36)
            human_mask = monst3r_ga_output[frame_name]["dynamic_msk"] # (512, 288)
            # resize motion prob to dynamic mask size
            motion_prob = cv2.resize(motion_prob, (human_mask.shape[1], human_mask.shape[0]), interpolation=cv2.INTER_LINEAR)

            motion_prob_of_human = motion_prob[human_mask]
            motion_prob_of_human_mean = motion_prob_of_human.mean()
            # motion_mask = motion_prob < motion_prob_of_human_mean 
            motion_mask = motion_prob < motion_prob.mean()

            monst3r_ga_output[frame_name]["dynamic_msk"] = motion_mask | human_mask

    # Get person IDs from metadata (usually results in person_ids = [1])
    with open(osp.join(bbox_dir, '..', 'meta_data.json'), 'r') as f:
        meta_data = json.load(f)
    
    from collections import Counter
    person_id_list = [
        # meta_data["most_persistent_id"],
        meta_data["largest_area_id"],
        # meta_data["highest_confidence_id"]
    ]
    person_id_counter = Counter(person_id_list)
    majority_voted_person_id = person_id_counter.most_common(1)[0][0]
    person_ids = [majority_voted_person_id]
 
    
    print('\033[95m' + f"Selected person ID: {majority_voted_person_id}" + '\033[0m')
    
    # Process and extract human data
    """ Preprocess the data """
    print('\033[92m' + "Preprocess the data..." + '\033[0m' + f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    ########### Sanitize the human data: smpl params, pose2d params, bbox params 
    human_init_params_per_frame_per_person = defaultdict(dict) 

    for frame_idx in frame_list:
        # all the data should be present for the frame
        if frame_idx not in smplx_params_dict.keys() or frame_idx not in pose2d_params_dict.keys() or frame_idx not in bbox_params_dict.keys():
            continue

        smplx_params = smplx_params_dict[frame_idx] # get the smpl params for the current frame
        pose2d_params = pose2d_params_dict[frame_idx] # get the pose2d params for the current frame
        bbox_params = bbox_params_dict[frame_idx] # get the bbox params for the current frame
        human_init_params_per_person = {}
        for person_id in person_ids: # in hype dance example, person_ids = [1] so just one iteration
            try:
                person_smplx_params = smplx_params[person_id]['smplx_params']
                # print(f"smpl params: {smplx_params[person_id]['smplx_params']['body_pose']}")
                person_pose2d_params = pose2d_params[person_id]
                # print(f"pose2d params: {person_pose2d_params}")
                person_bbox_params = bbox_params[person_id]
            except Exception as e:
                print(f"smplx_params keys: {smplx_params.keys()}")
                print(f"smplx_params {person_id} keys: {smplx_params[person_id].keys()}")
                print(f"Skipping person {person_id} in frame {frame_idx}: {e}")
                continue

            human_init_params_per_person[person_id] = {
                'smplx_params': person_smplx_params,
                'pose2d_params': person_pose2d_params,
                'bbox_params': person_bbox_params,
            }
        
        if human_init_params_per_person:
            human_init_params_per_frame_per_person[frame_idx] = human_init_params_per_person
    
    # human_init_params_per_frame_per_person: {frame_idx: {person_id: {smplx_params, pose2d_params, bbox_params}}}
    
    
    print("Reshape the human data according to the Monst3r input image size...")
    # Convert affine transform to torch tensor and add homogeneous row
    frame_name = frame_names[0]
    affine_transform = torch.tensor(monst3r_ga_output[frame_name]['affine_matrix'], device=device, dtype=torch.float32)
    homogeneous_row = torch.tensor([[0, 0, 1]], device=device, dtype=torch.float32)
    affine_transform = torch.cat([affine_transform, homogeneous_row], dim=0)
    # Get inverse transform
    affine_transform = torch.linalg.inv(affine_transform)

    human_init_params_per_frame_per_person_transformed = defaultdict(dict)
    for frame_idx, frame_name in zip(frame_list, frame_names):
        human_init_params_per_person_transformed = {}
        human_init_params_per_person = human_init_params_per_frame_per_person[frame_idx]
        # print(f"human_init_params_per_person: {human_init_params_per_person}")
        for person_id, person_info in human_init_params_per_person.items():
            pose2d = torch.tensor(person_info['pose2d_params']['keypoints'], device=device, dtype=torch.float32) # (133, 2+1), COCO_WHOLEBODY_KEYPOINTS order
            bbox = torch.tensor(person_info['bbox_params'], device=device, dtype=torch.float32) # (4, ), np.,ndarray
            smplx_params = person_info['smplx_params']
            smplx_params_tensor = {key: torch.tensor(smplx_params[key], device=device, dtype=torch.float32) for key in smplx_params.keys()}
            if 'body_pose' in smplx_params_tensor:
                smplx_params_tensor['body_pose'] = smplx_params_tensor['body_pose'][:21, :, :] # cut out the 2 extra hand joints in SMPL
            
            # add jaw, left and right hand pose to the smplx params (ensure keys exist)
            smplx_params_tensor['jaw_pose'] = smplx_params_tensor.get('jaw_pose', torch.zeros(3, 3, 3, device=device))
            # add left and right hand pose to the smplx params
            smplx_params_tensor['left_hand_pose'] = smplx_params_tensor.get('left_hand_pose', torch.zeros(15, 3, 3))
            smplx_params_tensor['right_hand_pose'] = smplx_params_tensor.get('right_hand_pose', torch.zeros(15, 3, 3))
            if 'betas' not in smplx_params_tensor:
                smplx_params_tensor['betas'] = torch.zeros(10, device=device)
            # body_pose: (21, 3, 3), torch.tensor
            # betas: (10), torch.tensor
            # global_orient: (1, 3, 3), torch.tensor
  
            # make bbox confidence as average of pose2d confidence
            bbox = torch.cat([bbox[:4], pose2d[:, 2].mean().unsqueeze(0)], dim=0)

            ########### Affine tranfsorm the pose2d and bbox to the Monst3r input image size
            # Transform pose2d
            pose2d_homogeneous = pose2d.T
            pose2d_transformed = torch.matmul(affine_transform, pose2d_homogeneous)
            pose2d_transformed = pose2d_transformed.T
            
            # Preserve original confidence values
            pose2d_confs = pose2d[:, 2].clone() # torch.tensor(pose2d[:, 2], device=device, dtype=torch.float32)
            
            # Get the occlusion data by checking if the pose2d falls inside the mask
            occlusion_mask = torch.ones_like(pose2d_confs, device=device)
            mask = torch.tensor(mask_params_dict[frame_idx], device=device)
            mask_h, mask_w = mask.shape
            mask = mask.reshape(1, 1, mask_h, mask_w)
            # sample the mask at the pose2d location
            mask_sampled = bilinear_interpolation(mask.float(), pose2d[:, :2].unsqueeze(0), device=device, mode='nearest')
            mask_sampled = mask_sampled.squeeze().bool()
            # set the confidence to 0 if the pose2d falls inside the mask
            occlusion_mask[mask_sampled] = 0.0 # 1: yes occlusion; 0: no occlusion


            # pose2d_transformed: (N, 3); x, y, conf
            pose2d_transformed = torch.cat([pose2d_transformed[:, :2], pose2d_confs.unsqueeze(1)], dim=1)   

            # Transform bbox
            bbox_reshaped = torch.tensor([[bbox[0], bbox[1], 1], [bbox[2], bbox[3], 1]], device=device, dtype=torch.float32)
            bbox_transformed = torch.matmul(affine_transform, bbox_reshaped.T)
            bbox_transformed = bbox_transformed.T
            bbox[:4] = bbox_transformed[:, :2].reshape(-1)

            # add pose2d, bbox, and smplx_params to the human_data_for_optimization   
            human_init_params_per_person_transformed[person_id] = {
                'pose2d': pose2d_transformed, # (133, 3)
                'bbox': bbox, # (4, )
                'smplx_params': smplx_params_tensor, # dict
            }
        
            # Sample the 3D points
            pts3d_tensor = torch.tensor(pts3d_dict[frame_name], device=device, dtype=torch.float32) # (H, W, 3)
            H, W, _ = pts3d_tensor.shape
            # reshape pts3d to (1, 3, H, W)
            pts3d_reshaped = pts3d_tensor.permute(2, 0, 1).reshape(1, 3, H, W) # (H, W, 3) -> (3, H, W) -> (1, 3, H, W)
            # Sample main 23 joints; until right heel
            pose2d_reshaped = pose2d_transformed[coco_main_body_joint_idx, :3].reshape(1, -1, 3) # (133, 3) -> (1, 23, 3)

            # sampled_pts3d: (1,3,133,1)
            # pts3d_reshaped = bilateral_filter(pts3d_reshaped, ksize=3, sigma_space=1.0, sigma_density=1.0, device=device)
            pts3d_reshaped = gaussian_filter(pts3d_reshaped, ksize=3, sigma=1.0, device=device)
            sampled_joints3d_world = bilinear_interpolation(pts3d_reshaped, pose2d_reshaped[:, :, :2], device=device)
            sampled_joints3d_world = sampled_joints3d_world.squeeze().transpose(0, 1) # (23, 3)

            # adjust the confidence based on the point gradient
            depths = torch.tensor(monst3r_ga_output[frame_name]['depths'], device=device, dtype=torch.float32)
            dy, dx = torch.gradient(depths)
            gradient_magnitude = torch.sqrt(dx**2 + dy**2)
        
            # create gradient mask (adjust gradient_thr as needed)
            # gradient_mask = gradient_magnitude < gradient_thr
            # Sample the gradient maginitude for the joints
            gradient_magnitude_reshaped = gradient_magnitude.reshape(1, 1, H, W) # (H, W) -> (1, 1, H, W)
            gradient_magnitude_reshaped = bilateral_filter(gradient_magnitude_reshaped, ksize=3, sigma_space=1.0, sigma_density=1.0, device=device)
            sampled_joints_gradient_magnitude = bilinear_interpolation(gradient_magnitude_reshaped, pose2d_reshaped[:, :, :2], device=device) # (1, 1, 23, 1)
            sampled_gradient_magnitude = sampled_joints_gradient_magnitude.squeeze()

            # for outlier filtering
            gradient_filter_passed_mask = (sampled_gradient_magnitude <= gradient_thr).detach().cpu().numpy()

            # Set the gradient magnitude to 1.0 if it is greater than the threshold, which at the edge of the object
            sampled_gradient_magnitude[sampled_gradient_magnitude > gradient_thr] = 1.0

            sampled_joints_conf = (1 - sampled_gradient_magnitude).unsqueeze(1) * pose2d_reshaped[0, :, 2].unsqueeze(1)
                        
            ## Outlier Filtering Mask ##
            points = sampled_joints3d_world.detach().cpu().numpy()
            tree = KDTree(points)
            distances, _ = tree.query(points, k=6) 
            mean_distances = distances[:, 1:].mean(axis=1)
            # threshold = mean_distances.mean() + 1.0 * mean_distances.std()
            threshold = mean_distances[gradient_filter_passed_mask].mean() + 0.5 * mean_distances[gradient_filter_passed_mask].std()

            sampled_joints3d_world_inlier_mask = mean_distances < threshold
            sampled_joints3d_world_inlier_mask = torch.tensor(sampled_joints3d_world_inlier_mask, device=device, dtype=torch.bool)

            sampled_joints_conf = sampled_joints_conf * sampled_joints3d_world_inlier_mask.unsqueeze(1)

            # Apply occlusion mask
            sampled_joints_conf = sampled_joints_conf * (1 - occlusion_mask[coco_main_body_joint_idx].unsqueeze(1))
            
            sampled_joints3d_world = torch.cat([sampled_joints3d_world, sampled_joints_conf], dim=1) # (23, 4)

            human_init_params_per_person_transformed[person_id]['pose3d_world'] = sampled_joints3d_world

            if vis:
                vis_output_path = osp.join(out_dir, f'vis_output_{video_name}')
                os.makedirs(vis_output_path, exist_ok=True)
                # Draw the 2D keypoints and bbox for visualization
                vis_img_path = osp.join(vis_output_path, f'target_{video_name}_{frame_idx}_2d_keypoints_bbox.png')
                if osp.exists(vis_img_path):
                    img = cv2.imread(vis_img_path)
                else:
                    img = (monst3r_ga_output[frame_name]['rgbimg'][:, :, ::-1]).astype(np.uint8) # rgb -> bgr
                # Convert back to numpy for visualization
                pose2d_np = pose2d_transformed.cpu().numpy()
                bbox_np = bbox.cpu().numpy()
                img = draw_2d_keypoints(img, pose2d_np)
                img = cv2.rectangle(img, 
                                    (int(bbox_np[0]), int(bbox_np[1])), 
                                    (int(bbox_np[2]), int(bbox_np[3])), 
                                    (0, 255, 0), 2)

                img = cv2.putText(img, str(person_id), (int(bbox_np[0]), int(bbox_np[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                cv2.imwrite(osp.join(vis_output_path, 
                            f'target_{video_name}_{frame_idx}_2d_keypoints_bbox.png'), 
                            img)
                
        human_init_params_per_frame_per_person_transformed[frame_idx] = human_init_params_per_person_transformed

    # Estimate initial root translation using Vickie's method
    # convert the global orientation of each frame each person to the world coordinate system
    # Load SMPL model
    if use_g1_shape:
        # smpl_model = smplx.create(model_path = './body_models', model_type = 'smpl', gender = 'male', num_betas = 10, batch_size = 1).to(device)
        smplx_model = smplx.create(model_path = './assets/body_models', model_type = 'smplx', gender = 'male', num_betas = 10, batch_size = 1, use_pca=False).to(device)
    else:
        # smpl_model = smplx.create(model_path = './body_models', model_type = 'smpl', gender = 'male', num_betas = 10, batch_size = 1).to(device)
        smplx_model = smplx.create(model_path = './assets/body_models', model_type = 'smplx', gender = 'male', num_betas = 10, batch_size = 1, use_pca=False).to(device)

    for frame_idx, frame_name in zip(frame_list, frame_names):
        human_init_params_per_person_transformed = {}
        human_init_params_per_person = human_init_params_per_frame_per_person[frame_idx]
        for person_id, person_info in human_init_params_per_person.items():
            # Get the initial root translation using Vickie's method with camera coordinate joints
            smplx_params = smplx_params_dict[frame_idx][person_id]['smplx_params']
            # print(f"smpl params: {smplx_params.keys()}")

            with torch.no_grad():
                smplx_output = get_smplx_output(smplx_params, device, smplx_model)
                
                # smplx_output = smplx_model(body_pose=body_pose, betas=betas, global_orient=global_orient, pose2rot=True)

                smplx_root_joint = smplx_output.joints[0, 0]
                smplx_joints = smplx_output.joints[0] - smplx_root_joint[None, :3]

            vitpose_2d_keypoints = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['pose2d'] # (J, 3)
            focal_length = im_K_dict[frame_name][0, 0]
            princpt = im_K_dict[frame_name][:2, 2]
            right_hip_idx = coco_main_body_joint_names.index('right_hip')
            left_hip_idx = coco_main_body_joint_names.index('left_hip')
            init_root_trans = estimate_initial_trans(smplx_joints[smplx_main_body_joint_idx], vitpose_2d_keypoints[coco_main_body_joint_idx], focal_length, princpt, coco_main_body_skeleton, right_hip_idx, left_hip_idx)

            # transform the init_root_trans to be in the world coordinate system
            cam2world = im_poses_dict[frame_name]
            init_root_trans_world = cam2world[:3, :3] @ init_root_trans + cam2world[:3, 3]
            smplx_params_dict[frame_idx][person_id]['smplx_params']['init_root_trans'] = init_root_trans_world # (3,)

            # transform the global orient to be in the world coordinate system
            global_orient_cam_rotmat = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['global_orient']

            global_orient_world_rotmat = cam2world[:3, :3] @ global_orient_cam_rotmat[0]

            human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['global_orient'] = global_orient_world_rotmat[None, :, :]

    # Visualize the sampled 3D points with the pointcloud from Monst3r
    if False and vis:
        world_env = monst3r_ga_output
        smpl_joints_3d_in_world = {}
        for frame_name in frame_names:
            frame_idx = int(frame_name.split('_')[-1])
            smpl_joints_3d_in_world[frame_name] = {}
            for person_id in human_init_params_per_frame_per_person_transformed[frame_idx].keys():
                per_frame_per_person_smpl_joints_3d_in_world = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['pose3d_world'][:, :4].cpu().numpy()
                # Only visualize the joints with confidence > 0
                # per_frame_per_person_smpl_joints_3d_in_world = per_frame_per_person_smpl_joints_3d_in_world[per_frame_per_person_smpl_joints_3d_in_world[:, 3] > 0, :3]
                smpl_joints_3d_in_world[frame_name][person_id] = per_frame_per_person_smpl_joints_3d_in_world

        try:
            try:
                show_env_dynamic_human_in_viser(world_env=world_env, world_scale_factor=5., smpl_joints_3d_in_world=smpl_joints_3d_in_world, init_conf_thr_for_joints=joint3d_conf_threshold)
            except Exception as e:
                print(f"Error in show_env_dynamic_human_in_viser: {e}")
                import pdb; pdb.set_trace()
        except KeyboardInterrupt:
            print("KeyboardInterrupt, continuing...")

    """ Initialize the Human and Scene parameters """    
    # Extract SMPL and SAM data in a format suitable for optimization
    num_persons = len(person_ids)
    num_frames = len(frame_list)
    num_joints = len(coco_main_body_joint_idx)
    
    # mod num_frames to be 100
    padded_num_frames = ((num_frames - 1)// 100 + 1) * 100
    num_frames = padded_num_frames

    smplx_joints_np = np.zeros((num_persons, num_frames, num_joints, 3))
    megasam_joints_np = np.zeros((num_persons, num_frames, num_joints, 3))
    joint_confidences_np = np.zeros((num_persons, num_frames, num_joints))
    person_frame_mask_np = np.zeros((num_persons, num_frames))
    init_global_orient_np = np.zeros((num_persons, num_frames, 3, 3))
    init_root_trans_np = np.zeros((num_persons, num_frames, 3))
    smplx_betas_np = np.zeros((num_persons, num_frames, 10))
    smplx_body_pose_np = np.zeros((num_persons, num_frames, 54, 3, 3))

    # for projection loss
    camera_extrinsics_np = np.eye(4)[None, :, :].repeat(num_frames, axis=0) #np.zeros((num_frames, 4, 4))
    camera_intrinsics_np = np.eye(3)[None, :, :].repeat(num_frames, axis=0) #np.zeros((num_frames, 3, 3))
    whole_body_num_joints = len(smplx_whole_body_joint_idx) # joints including the feet

    smplx_wholebody_joints_np = np.zeros((num_persons, num_frames, whole_body_num_joints, 3))
    vitpose_joints_np = np.zeros((num_persons, num_frames, whole_body_num_joints, 2))
    vitpose_confidences_np = np.zeros((num_persons, num_frames, whole_body_num_joints))

    if use_g1_shape:
        known_betas_path = osp.join('./robot_asset/g1', 'known_betas.json')
        print("Loading G1 shape from ", known_betas_path)
    else:
        known_betas_path = osp.join(smplx_dir, 'known_betas.json')
        print("Loading shape from ", known_betas_path)
    if osp.exists(known_betas_path):
        with open(known_betas_path, 'r') as f:
            known_betas = json.load(f)
            known_betas = np.array(known_betas['optimized_shape'], dtype=np.float32) # (1, 10)
        print(f"Loaded known betas from {known_betas_path}")
    else:
        known_betas = None

    # Fill in data arrays
    for p_idx, person_id in enumerate(person_ids):
        for f_idx, frame_idx in enumerate(frame_list):
            # Get 2d poses
            frame_name = frame_names[frame_list.index(frame_idx)]
            camera_extrinsics_np[f_idx] = im_poses_dict[frame_name].cpu().numpy()
            camera_intrinsics_np[f_idx] = im_K_dict[frame_name].cpu().numpy()

            if (frame_idx in smplx_params_dict and 
                person_id in smplx_params_dict[frame_idx] and
                frame_idx in human_init_params_per_frame_per_person_transformed and
                person_id in human_init_params_per_frame_per_person_transformed[frame_idx]):
                
                # Get SMPL joints
                smplx_params = smplx_params_dict[frame_idx][person_id]['smplx_params']

                with torch.no_grad():
                    # body_pose = torch.from_numpy(smplx_params['body_pose']).to(device)[None, :21, :, :] # (1, 23, 3, 3)
                    # global_orient = torch.from_numpy(smplx_params['global_orient']).to(device)[None, :, :] # (1, 1, 3, 3)
                    if known_betas is not None:
                        smplx_params['betas'] = known_betas[0]

                    # betas = torch.from_numpy(smplx_params['betas']).to(device)[None, :] # (1, 10)
                
                    smplx_output = get_smplx_output(smplx_params, device, smplx_model)

                    smplx_root_joint = smplx_output.joints[0, 0].cpu().numpy()
                    smplx_joints = smplx_output.joints[0].cpu().numpy()
                    # root joint alignment
                    smplx_joints[:, :3] -= smplx_root_joint[None, :3]
                
                pose2d_vitpose_joints = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['pose2d'][coco_whole_body_joint_idx, :2].cpu().numpy()
                pose2d_vitpose_confidences = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['pose2d'][coco_whole_body_joint_idx, 2].cpu().numpy()
                bbox_np = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['bbox'].cpu().numpy() # xyxy
                bbox_area = (bbox_np[2] - bbox_np[0]) * (bbox_np[3] - bbox_np[1])

                valid_pose2d_confidence = pose2d_vitpose_confidences > joint2d_conf_threshold
                if np.any(valid_pose2d_confidence):
                    vitpose_joints_np[p_idx, f_idx] = pose2d_vitpose_joints
                    pose2d_vitpose_confidences[pose2d_vitpose_confidences <= joint2d_conf_threshold] = 0.0
                    vitpose_confidences_np[p_idx, f_idx] = pose2d_vitpose_confidences / bbox_area # weight by bbox area
                    # person_frame_mask_np[p_idx, f_idx] = 1.0
                    smplx_wholebody_joints_np[p_idx, f_idx] = smplx_joints[smplx_whole_body_joint_idx].copy()
                    init_root_trans_np[p_idx, f_idx] = smplx_params_dict[frame_idx][person_id]['smplx_params']['init_root_trans'].cpu().numpy()

                # Get SAM joints and confidence
                human_data = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]
                pose3d_world = human_data['pose3d_world'].cpu().numpy()
                megasam_joints = pose3d_world[:, :3]
                confidence = pose3d_world[:, 3]
                
                # Filter by confidence threshold
                valid_confidence = confidence > joint3d_conf_threshold
                
                # Only include frame if at least some joints are valid
                if np.any(valid_confidence):
                    smplx_joints_np[p_idx, f_idx] = smplx_joints[smplx_main_body_joint_idx].copy()
                    megasam_joints_np[p_idx, f_idx] = megasam_joints
                    joint_confidences_np[p_idx, f_idx] = confidence
                    person_frame_mask_np[p_idx, f_idx] = 1.0 #person_frame_mask_np[p_idx, f_idx] + 1.0
                    # init_global_orient_np[p_idx, f_idx] = global_orient.squeeze(0).detach().cpu().numpy()
                    init_global_orient_np[p_idx, f_idx] = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['global_orient'].squeeze(0).cpu().numpy()

                    smplx_betas_np[p_idx, f_idx] = smplx_params['betas']
                    # Fill body (0-20) rotations
                    smplx_body_pose_np[p_idx, f_idx][:21, :, :] = smplx_params['body_pose'][:21, :, :]

                    # Jaw and eyes (21-23)
                    if 'jaw_pose' in smplx_params and smplx_params['jaw_pose'].shape[0] >= 3:
                        smplx_body_pose_np[p_idx, f_idx][21:24, :, :] = smplx_params['jaw_pose'][:3, :, :]

                    # Left hand (24-38)
                    if 'left_hand_pose' in smplx_params and smplx_params['left_hand_pose'].shape[0] >= 15:
                        smplx_body_pose_np[p_idx, f_idx][24:39, :, :] = smplx_params['left_hand_pose'][:15, :, :]

                    # Right hand (39-53)
                    if 'right_hand_pose' in smplx_params and smplx_params['right_hand_pose'].shape[0] >= 15:
                        smplx_body_pose_np[p_idx, f_idx][39:54, :, :] = smplx_params['right_hand_pose'][:15, :, :]

    # After the loops that populate smpl_joints_np, megasam_joints_np, joint_confidences_np, init_global_orient_np
    valid_mask = person_frame_mask_np.astype(np.float32)  # Create a mask of valid frames

    # Call the interpolation function
    valid_mask, smplx_joints_np, megasam_joints_np, joint_confidences_np, init_global_orient_np, init_root_trans_np, smplx_betas_np, smplx_body_pose_np, vitpose_joints_np, vitpose_confidences_np, smplx_wholebody_joints_np = interpolate_frames(
        valid_mask,
        smplx_joints_np,
        megasam_joints_np,
        joint_confidences_np,
        init_global_orient_np,
        init_root_trans_np,
        smplx_betas_np,
        smplx_body_pose_np,
        # for projection loss
        vitpose_joints_np,
        vitpose_confidences_np,
        smplx_wholebody_joints_np,
        # for projection loss
        threshold=frame_missing_thr,
        get_one_motion=get_one_motion  # Set your desired threshold here
    )
    person_frame_mask_np = valid_mask.astype(np.float32)
    

    # sample_idx = 100
    # vitpose_sample = vitpose_joints_np[0, sample_idx]
    # megasam_joints_sample = megasam_joints_np[0, sample_idx]
    # extrinsics_sample = camera_extrinsics_np[sample_idx]
    # intrinsics_sample = camera_intrinsics_np[sample_idx]
    # world2cam_sample = np.linalg.inv(extrinsics_sample)
    # cam_joints_sample = world2cam_sample @ np.concatenate([megasam_joints_sample, np.ones_like(megasam_joints_sample)[:, :1]], axis=-1).T
    # cam_joints_sample = cam_joints_sample[:3, :].T
    # # projection
    # cam_joints_sample_proj = intrinsics_sample @ cam_joints_sample.T
    # cam_joints_sample_proj = cam_joints_sample_proj[:2, :] / cam_joints_sample_proj[2, :]
    # cam_joints_sample_proj = cam_joints_sample_proj.T
    
    

    print("Parsed the data...")
    print("Number of frames: ", num_frames)
    print("Number of persons: ", num_persons)
    print("Number of joints: ", num_joints)
    print("Number of wholebody joints: ", whole_body_num_joints)
    print("Start the optimization...")
    # Run the optimization
    person_frame_mask = jnp.array(person_frame_mask_np)
    smplx_joints = jnp.array(smplx_joints_np)
    megasam_joints = jnp.array(megasam_joints_np)
    joint_confidences = jnp.array(joint_confidences_np)
    init_global_orient = jnp.array(init_global_orient_np)
    init_root_trans = jnp.array(init_root_trans_np)
    smplx_body_pose = jnp.array(smplx_body_pose_np) 

    # for projection loss
    vitpose_joints = jnp.array(vitpose_joints_np)
    vitpose_confidences = jnp.array(vitpose_confidences_np)
    extrinsics = jnp.array(camera_extrinsics_np)
    intrinsics = jnp.array(camera_intrinsics_np)
    smplx_wholebody_joints = jnp.array(smplx_wholebody_joints_np)

    # Load SMPL jax model
    smplx_model_jax = SmplxModel.load(Path(smplx_model_path))
    smplx_models_with_shape_jax = {}
    smplx_models_beta_mean = {}
    for p_idx, person_id in enumerate(person_ids):
        smplx_model_beta_mean = np.mean(smplx_betas_np[p_idx], axis=0)
        smplx_models_with_shape_jax[person_id] = smplx_model_jax.with_shape(smplx_model_beta_mean)
        smplx_models_beta_mean[person_id] = smplx_model_beta_mean
    smplx_models_with_shape_jax_tuple = tuple(smplx_models_with_shape_jax.values())

    # --- Debug prints before optimization ---
    valid_frame_idx = -1
    for f_idx in range(num_frames):
        if person_frame_mask_np[0, f_idx]:
            valid_frame_idx = f_idx
            break
    
    if valid_frame_idx != -1:
        print("\n--- BEFORE OPTIMIZATION ---")
        print(f"Frame {valid_frame_idx}, Person 0")
        print(f"Initial scale: {init_scale}")
        
        # Root translation
        rt_before = init_root_trans_np[0, valid_frame_idx]
        print(f"Initial root translation: {rt_before}")

        # global orient
        go_mat_before = init_global_orient_np[0, valid_frame_idx]
        go_aa_before = rotation_matrix_to_axis_angle_torch(torch.from_numpy(go_mat_before).unsqueeze(0))
        go_angle_before = torch.norm(go_aa_before) * 180 / np.pi
        print(f"Global orient angle: {go_angle_before.item():.2f} degrees")

        # body pose
        bp_mat_before = smplx_body_pose_np[0, valid_frame_idx]
        bp_aa_before = rotation_matrix_to_axis_angle_torch(torch.from_numpy(bp_mat_before))
        bp_angles_before = torch.norm(bp_aa_before, dim=-1) * 180 / np.pi
        print(f"Body pose angles (degrees, max/mean): {torch.max(bp_angles_before).item():.2f} / {torch.mean(bp_angles_before).item():.2f}\n")
    else:
        print("No valid frames found for person 0 to debug.")
    # --- End of debug prints ---

    # optimize_scale: float scalar
    # optimized_root_residual_translations: (num_persons, num_frames, 3) # xyz in world frame
    # optimized_root_residual_rotations: (num_persons, num_frames, 3, 3)
    # optimized_local_poses: (num_persons, num_frames, 23, 3, 3)
    optimized_scale, optimized_root_residual_translations, optimized_root_residual_rotations, optimized_local_poses, optimized_jaw_poses, optimized_left_hand_poses, optimized_right_hand_poses = optimize_world_and_humans(
        smplx_models_with_shape_jax_tuple,
        smplx_joints,
        megasam_joints,
        joint_confidences,
        init_global_orient,
        init_root_trans,
        smplx_body_pose,
        # for projection loss
        camera_extrinsics=extrinsics,
        camera_intrinsics=intrinsics,
        vitpose_joints=vitpose_joints,
        vitpose_confidences=vitpose_confidences,
        smplx_wholebody_joints=smplx_wholebody_joints,
        # for projection loss
        person_frame_mask=person_frame_mask,
        num_iterations=num_iterations,
        root_3d_trans_alignment_weight=root_3d_trans_alignment_weight,
        pose2d_alignment_weight=pose2d_alignment_weight,
        smoothness_weight=smoothness_weight,
        rot_reg_weight=rot_reg_weight,
        local_pose_alignment_weight=local_pose_alignment_weight,
        hand_alignment_weight=hand_alignment_weight,  # Add hand alignment weight
        res_rot_smooth_weight=res_rot_smooth_weight,
        local_pose_smooth_weight=local_pose_smooth_weight,
        hand_pose_smooth_weight=hand_pose_smooth_weight,  # Add hand pose smoothness weight
        init_scale=init_scale,
        use_residual_root_rotation=optimize_root_rotation,
        use_local_pose_alignment=optimize_local_pose,
        use_hand_pose_alignment=optimize_hand_pose,  # Enable hand pose alignment
    )

    # optimized_scale: scala
    # optimized_root_residual_translations: (num_persons, num_frames, 3)
    # convert to numpy array from jax.Array
    optimized_scale = optimized_scale.item() # to float
    print(f"Optimized scale: {optimized_scale}")

    optimized_root_residual_translations = np.array(optimized_root_residual_translations)
    optimized_root_residual_translations = optimized_root_residual_translations + init_root_trans_np

    optimized_root_rotations = None
    if optimized_root_residual_rotations is not None:
        # convert from quaternion to rotation matrix
        optimized_root_rotations = jaxlie.SO3(optimized_root_residual_rotations) @ jaxlie.SO3.from_matrix(init_global_orient)
        optimized_root_rotations = optimized_root_rotations.as_matrix() # (1, num_frames, 3 , 3)
        optimized_root_rotations = np.array(optimized_root_rotations)
    
    pose_shape = smplx_body_pose.shape
    batch_shape = pose_shape[:-3]  # (num_persons, num_frames) if present
    def get_identity_quat(n):
        return np.tile(np.array([[1., 0., 0., 0.]], dtype=np.float32), (n, 1))
    
    # Get fallback quats for each part
    if optimized_local_poses is not None:
        body_quats = jaxlie.SO3(optimized_local_poses) @ jaxlie.SO3.from_matrix(smplx_body_pose[..., :21, :, :])
        body_rotmats = body_quats.as_matrix()
    else:
        body_quats_np = get_identity_quat(21)
        body_rotmats = quat_to_rotmat_np(body_quats_np)
        if batch_shape:
            body_rotmats = np.broadcast_to(body_rotmats, batch_shape + body_rotmats.shape)
    if optimized_jaw_poses is not None:
        jaw_quats = jaxlie.SO3(optimized_jaw_poses) @ jaxlie.SO3.from_matrix(smplx_body_pose[..., 21:24, :, :])
        jaw_rotmats = jaw_quats.as_matrix()
    else:
        jaw_quats_np = get_identity_quat(3)
        jaw_rotmats = quat_to_rotmat_np(jaw_quats_np)
        if batch_shape:
            jaw_rotmats = np.broadcast_to(jaw_rotmats, batch_shape + jaw_rotmats.shape)
    if optimized_left_hand_poses is not None:
        left_hand_quats = jaxlie.SO3(optimized_left_hand_poses) @ jaxlie.SO3.from_matrix(smplx_body_pose[..., 24:39, :, :])
        left_hand_rotmats = left_hand_quats.as_matrix()
    else:
        left_hand_quats_np = get_identity_quat(15)
        left_hand_rotmats = quat_to_rotmat_np(left_hand_quats_np)
        if batch_shape:
            left_hand_rotmats = np.broadcast_to(left_hand_rotmats, batch_shape + left_hand_rotmats.shape)
    if optimized_right_hand_poses is not None:
        right_hand_quats = jaxlie.SO3(optimized_right_hand_poses) @ jaxlie.SO3.from_matrix(smplx_body_pose[..., 39:54, :, :])
        right_hand_rotmats = right_hand_quats.as_matrix()
    else:
        right_hand_quats_np = get_identity_quat(15)
        right_hand_rotmats = quat_to_rotmat_np(right_hand_quats_np)
        if batch_shape:
            right_hand_rotmats = np.broadcast_to(right_hand_rotmats, batch_shape + right_hand_rotmats.shape)
    optimized_body_pose = np.concatenate([
        body_rotmats,
        jaw_rotmats,
        left_hand_rotmats,
        right_hand_rotmats
    ], axis=-3)
    
    # print(f"optimized_body_pose.shape: {optimized_body_pose.shape}")

    # --- Debug prints after optimization ---
    if valid_frame_idx != -1:
        print("\n--- AFTER OPTIMIZATION ---")
        print(f"Frame {valid_frame_idx}, Person 0")
        print(f"Optimized scale: {optimized_scale}")
        
        # Root translation
        rt_after = optimized_root_residual_translations[0, valid_frame_idx]
        print(f"Optimized root translation: {rt_after}")
        
        # global orient
        if optimized_root_rotations is not None:
            go_mat_after = optimized_root_rotations[0, valid_frame_idx]
            go_aa_after = rotation_matrix_to_axis_angle_torch(torch.from_numpy(go_mat_after).unsqueeze(0))
            go_angle_after = torch.norm(go_aa_after) * 180 / np.pi
            print(f"Global orient angle: {go_angle_after.item():.2f} degrees")

        # body pose
        if optimized_body_pose is not None:
            bp_mat_after = optimized_body_pose[0, valid_frame_idx]
            bp_aa_after = rotation_matrix_to_axis_angle_torch(torch.from_numpy(bp_mat_after))
            bp_angles_after = torch.norm(bp_aa_after, dim=-1) * 180 / np.pi
            print(f"Body pose angles (degrees, max/mean): {torch.max(bp_angles_after).item():.2f} / {torch.mean(bp_angles_after).item():.2f}\n")
    # --- End of debug prints ---

    # Apply optimized scale and translations
    # Scale environment
    for frame_name in frame_names:
        pts3d_dict[frame_name] *= optimized_scale
        im_poses_dict[frame_name][:3, 3] *= optimized_scale

    # # TEMP
    # sample_idx = 100
    # vitpose_sample = vitpose_joints_np[0, sample_idx]
    # smpl_joints_sample = smpl_joints_np[0, sample_idx] + optimized_root_residual_translations[0, sample_idx, None]
    # extrinsics_sample = camera_extrinsics_np[sample_idx]
    # extrinsics_sample[:3, 3] *= optimized_scale
    # intrinsics_sample = camera_intrinsics_np[sample_idx]
    # world2cam_sample = np.linalg.inv(extrinsics_sample)
    # cam_joints_sample = world2cam_sample @ np.concatenate([smpl_joints_sample, np.ones_like(smpl_joints_sample)[:, :1]], axis=-1).T
    # cam_joints_sample = cam_joints_sample[:3, :].T
    # # projection
    # cam_joints_sample_proj = intrinsics_sample @ cam_joints_sample.T
    # cam_joints_sample_proj = cam_joints_sample_proj[:2, :] / cam_joints_sample_proj[2, :]
    # cam_joints_sample_proj = cam_joints_sample_proj.T
    # import pdb; pdb.set_trace()

    
    # Update human parameters with optimized translations
    for p_idx, person_id in enumerate(person_ids):
        smplx_model_beta_mean = smplx_models_beta_mean[person_id]
        for f_idx, frame_idx in enumerate(frame_list):
            if person_frame_mask_np[p_idx, f_idx]:
                if frame_idx in human_init_params_per_frame_per_person_transformed and \
                   person_id in human_init_params_per_frame_per_person_transformed[frame_idx]:
                    # Update root translation
                    human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['root_transl'] = \
                        torch.tensor(optimized_root_residual_translations[p_idx, f_idx], device='cuda').unsqueeze(0).float() # (1, 3)
                    
                    # Update beta with mean beta
                    human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['betas'] = \
                        torch.tensor(smplx_model_beta_mean, device='cuda').float() # (10)
                    

                    if optimized_root_residual_rotations is not None:
                        # Save the optimized residual root rotation
                        new_root_rot = optimized_root_rotations[p_idx, f_idx] # (3, 3)
                        human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['global_orient'] = \
                            torch.tensor(new_root_rot, device='cuda').unsqueeze(0).float() # (1, 3, 3)

                    if optimized_body_pose is not None:
                        # Save the optimized local pose
                        new_body_pose = optimized_body_pose[p_idx, f_idx, :21, :, :] # (21, 3, 3)
                        human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['body_pose'] = \
                            torch.tensor(new_body_pose, device='cuda').float()

                        # Save jaw, left hand, and right hand poses from the full optimized pose
                        new_jaw_pose = optimized_body_pose[p_idx, f_idx, 21:24, :, :]
                        human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['jaw_pose'] = \
                            torch.tensor(new_jaw_pose, device='cuda').float()

                        new_left_hand_pose = optimized_body_pose[p_idx, f_idx, 24:39, :, :]
                        human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['left_hand_pose'] = \
                            torch.tensor(new_left_hand_pose, device='cuda').float()
                        
                        new_right_hand_pose = optimized_body_pose[p_idx, f_idx, 39:54, :, :]
                        human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['right_hand_pose'] = \
                            torch.tensor(new_right_hand_pose, device='cuda').float()

    # Naive One Euro Filter; TODO: Use SLERP for rotations
    # Caution; assumes all human frames are present or at least consecutive
    # Temporal smoothing
    freq = 30 / frame_sample_ratio

    if post_temporal_smoothing:
        from utilities.one_euro_filter import OneEuroFilter

        for p_idx, person_id in enumerate(person_ids):
            # PROBABLY NEED TO ADD JAW, LEFT AND RIGHT HAND POSE TO THE PARAM NAMES to do temporal smoothing for them here
            for param_name in ['body_pose', 'global_orient', 'root_transl', 'jaw_pose', 'left_hand_pose', 'right_hand_pose']:
                forward_one_euro_filter = OneEuroFilter(freq=freq, mincutoff=1.5, beta=0.1, dcutoff=1.0)
                prev_param = None
                forward_param_dict = {}

                for f_idx, frame_idx in enumerate(frame_list):
                    if person_frame_mask_np[p_idx, f_idx]:
                        if frame_idx in human_init_params_per_frame_per_person_transformed and \
                        person_id in human_init_params_per_frame_per_person_transformed[frame_idx]:
                            param = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params'][param_name]

                            if param_name in ['body_pose', 'global_orient', 'jaw_pose', 'left_hand_pose', 'right_hand_pose']:
                                if param.ndim == 3 and param.shape[-2:] == (3, 3):
                                    # Already a rotation matrix
                                    param_6d = matrix_to_rotation_6d(param[None, ...])[0]
                                elif param.ndim == 2 and param.shape[-1] == 4:
                                    # Quaternion, convert to rotation matrix
                                    param_rotmat = quat_to_rotmat_torch(param)  # (N, 3, 3)
                                    param_6d = matrix_to_rotation_6d(param_rotmat[None, ...])[0]
                                else:
                                    raise ValueError(f"Unexpected param shape for {param_name}: {param.shape}")
                                param = param_6d

                            if prev_param is None:
                                prev_param = param
                            else:
                                param = forward_one_euro_filter(param)
                                prev_param = param
                            forward_param_dict[frame_idx] = param
                
                backward_one_euro_filter = OneEuroFilter(freq=freq, mincutoff=1.5, beta=0.1, dcutoff=1.0)
                prev_param = None
                backward_param_dict = {}
                for rev_f_idx, frame_idx in enumerate(reversed(frame_list)):
                    if person_frame_mask_np[p_idx, len(frame_list) - 1 - rev_f_idx]:
                        if frame_idx in human_init_params_per_frame_per_person_transformed and \
                        person_id in human_init_params_per_frame_per_person_transformed[frame_idx]:
                            param = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params'][param_name]

                            if param_name in ['body_pose', 'global_orient', 'jaw_pose', 'left_hand_pose', 'right_hand_pose']:
                                if param.ndim == 3 and param.shape[-2:] == (3, 3):
                                    # Already a rotation matrix
                                    param_6d = matrix_to_rotation_6d(param[None, ...])[0]
                                elif param.ndim == 2 and param.shape[-1] == 4:
                                    # Quaternion, convert to rotation matrix
                                    param_rotmat = quat_to_rotmat_torch(param)  # (N, 3, 3)
                                    param_6d = matrix_to_rotation_6d(param_rotmat[None, ...])[0]
                                else:
                                    raise ValueError(f"Unexpected param shape for {param_name}: {param.shape}")
                                param = param_6d

                            if prev_param is None:
                                prev_param = param
                            else:
                                param = backward_one_euro_filter(param)
                                prev_param = param
                            backward_param_dict[frame_idx] = param

                # udpate the parameters by averaging the forward and backward parameters
                for frame_idx in forward_param_dict.keys():
                    mean_param = (forward_param_dict[frame_idx] + backward_param_dict[frame_idx]) / 2.

                    if param_name in ['body_pose', 'global_orient', 'jaw_pose', 'left_hand_pose', 'right_hand_pose']:
                        # convert back to rotation matrix
                        mean_param = rotation_6d_to_matrix(mean_param[None, ...])[0]

                    human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params'][param_name] = mean_param

    # Update world_env with scaled points and poses
    for frame_name in frame_names:
        monst3r_ga_output[frame_name]['pts3d'] = pts3d_dict[frame_name].cpu().numpy()
        monst3r_ga_output[frame_name]['cam2world'] = im_poses_dict[frame_name].cpu().numpy()
    
    
    # Visualize the sampled 3D points with the pointcloud from Monst3r
    if vis:
        
        world_env = monst3r_ga_output
        smpl_verts_in_world = defaultdict(dict)
        for p_idx, person_id in enumerate(person_ids):
            for f_idx, frame_idx in enumerate(frame_list):
                if person_frame_mask_np[p_idx, f_idx]:
                    if frame_idx in human_init_params_per_frame_per_person_transformed and \
                    person_id in human_init_params_per_frame_per_person_transformed[frame_idx]:
                    
                        root_rot = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['global_orient'][None, ...]
                        body_pose = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['body_pose'][None, ...]
                        betas = human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['betas'][None, ...]

                        # Use the rotation in the visualization
                        smplx_output = smplx_model(
                            body_pose=body_pose,
                            betas=betas,
                            global_orient=root_rot,  # Use the optimized root rotation
                            pose2rot=False
                        )
                        smplx_root_joint = smplx_output.joints[0, 0:1, :]
                        

                        try:
                            smplx_verts = smplx_output.vertices - smplx_root_joint + human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']['root_transl']
                            frame_name = frame_names[frame_list.index(frame_idx)]
                            smpl_verts_in_world[frame_name][person_id] = smplx_verts.squeeze(0).detach().cpu().numpy()
                        except:
                            import pdb; pdb.set_trace()


        try:
            show_env_dynamic_human_in_viser(world_env=world_env, world_scale_factor=1.0, smplx_vertices_dict=smpl_verts_in_world, smplx_faces=smplx_model.faces)
        except Exception as e:
            print(f"Error in show_env_dynamic_human_in_viser: {e}")
            import pdb; pdb.set_trace()


    # Save optimized human parameters
    def convert_to_numpy(d):
        for key, value in d.items():
            if isinstance(value, dict):
                convert_to_numpy(value)
            elif isinstance(value, torch.Tensor):
                d[key] = value.detach().cpu().numpy()
    convert_to_numpy(human_init_params_per_frame_per_person_transformed)

    total_output = {}
    total_output['our_pred_world_cameras_and_structure'] = monst3r_ga_output

    num_persons, num_frames = person_frame_mask_np.shape
    
    # Parse the data so that each person has a list of parameters for each frame
    human_params_in_world = defaultdict(lambda: defaultdict(list))
    for p_idx, person_id in enumerate(person_ids):
        valid_frames = []
        for f_idx, frame_idx in enumerate(frame_list):
            if person_frame_mask_np[p_idx, f_idx]:
                if frame_idx in human_init_params_per_frame_per_person_transformed and \
                person_id in human_init_params_per_frame_per_person_transformed[frame_idx]:
                    valid_frames.append(frame_idx)
                
        param_keys = ['body_pose', 'global_orient', 'root_transl', 'betas', 'expression', 'jaw_pose', 'left_hand_pose', 'right_hand_pose']
        for frame_idx in valid_frames:
            for param_key in param_keys:
                if param_key in human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params']:
                    human_params_in_world[person_id][param_key].append(
                        human_init_params_per_frame_per_person_transformed[frame_idx][person_id]['smplx_params'][param_key])
                
        print(f"person_frame_mask_np for person {person_id}: {person_frame_mask_np[p_idx]}")
        print(f"valid_frames for person {person_id}: {valid_frames}")
            
        # convert list of parameters to numpy array
        for param_key in param_keys:
            human_params_in_world[person_id][param_key] = np.array(human_params_in_world[person_id][param_key])

    

    

    # -----------------
    # Print the data before saving to ensure it is not 0-dim
    print("\n=== Data to be saved in 'our_pred_humans_smplx_params' ===")
    for person_id, params in human_params_in_world.items():
        print(f"Person ID: {person_id}")
        for param_key, arr in params.items():
            print(f"  {param_key}: shape {arr.shape}")
            if hasattr(arr, 'shape') and arr.size > 0:
                print(f"    sample: {arr[0] if arr.ndim > 1 else arr}")
            else:
                print(f"    WARNING: array is empty or has no shape!")
    print("=== End of data printout ===\n")
    
    total_output['our_pred_humans_smplx_params'] = human_params_in_world

    # Parse the person_frame_info_list 
    person_frame_info_list = defaultdict(list)
    for p_idx, person_id in enumerate(person_ids):
        for f_idx, frame_idx in enumerate(frame_list):
            if person_frame_mask_np[p_idx, f_idx]:
                if frame_idx in human_init_params_per_frame_per_person_transformed and \
                person_id in human_init_params_per_frame_per_person_transformed[frame_idx]:
                    frame_name = frame_names[frame_list.index(frame_idx)]
                    person_frame_info_list[person_id].append((frame_name,))
    total_output['person_frame_info_list'] = person_frame_info_list

    # split the extension of the world_env_path 
    output_name = f'megahunter_{video_name}.h5'
    
    # Save results
    output_file = os.path.join(out_dir, f"{output_name}")
    
    # Save updated environment
    with h5py.File(output_file, "w") as h5file:
        save_dict_to_hdf5(h5file, total_output)

    print(f"Results saved to {output_file}")

def main(    
        world_env_path: str = '', 
        sfm_method: str = 'megasam', # megasam, align3r
        data_dir_postfix: str = '',
        bbox_dir: str='./demo_data/input_masks/arthur_tyler_pass_by_nov20/cam01/json_data', 
        pose2d_dir: str='./demo_data/input_2d_poses/arthur_tyler_pass_by_nov20/cam01', 
        smplx_dir: str='./demo_data/input_3d_meshes/arthur_tyler_pass_by_nov20/cam01',
        out_dir: str = './demo_data/optim_video_output',
        use_g1_shape: bool = False,
        get_one_motion: bool = False,
        optimize_root_rotation: bool = True,
        optimize_hand_pose: bool = True,  # Enable hand pose optimization
        post_temporal_smoothing: bool = True,
        gradient_thr: float = 0.15,
        pattern: str = '',
        start_idx: int = 0,
        end_idx: int = -1,
        vis: bool = False):
    """
    world_env_path: path to the world environment file, which is the output of MegaSam or Align3r
    sfm_method: a SfM method name used to generate the world_env_path
    data_dir_postfix: postfix for the input mask, pose2d, and smpl directories that Hunt3r is using
    bbox_dir: path to the bounding box directory
    pose2d_dir: path to the pose2d directory
    smplx_dir: path to the smplx directory
    out_dir: path to the output directory
    use_g1_shape: whether to use the SMPL shape parameter that is fitted to G1 
    get_one_motion: whether to get one motion
    optimize_root_rotation: whether to optimize the root rotation; recommend to be True when the human is very close to the camera (e.g., human is occupying half area of the image)
    post_temporal_smoothing: whether to post temporal smoothing for the human motion; it's simple one euro filter. 
    gradient_thr: gradient threshold for the optimization; higher less filtering for the human pointcloud; recommend to be 0.01 when the human pointcloud is noisy, otherwise 0.1 - Hongsuk  
    pattern: (when processing multiple videos) pattern of the video name; ex) IMG_67. This is used when processing multiple videos with one command so that you don't jax compile everytime
    start_idx: (when processing multiple videos) start index of the video to process
    end_idx: (when processing multiple videos) end index of the video to process
    vis: whether to visualize the results
    """
    
    if pattern == '': # single video 
        run_jax_alignment(
            world_env_path=world_env_path,
            bbox_dir=bbox_dir,
            pose2d_dir=pose2d_dir,
            smplx_dir=smplx_dir,
            out_dir=out_dir,
            get_one_motion=get_one_motion,
            use_g1_shape=use_g1_shape,
            optimize_root_rotation=optimize_root_rotation,
            optimize_hand_pose=optimize_hand_pose,
            gradient_thr=gradient_thr,
            post_temporal_smoothing=post_temporal_smoothing,
            vis=vis
        )
    else: # one jitting
        assert world_env_path == '', "world_env_path should be empty when pattern is provided"

        if sfm_method == 'megasam':
            world_env_path_list = sorted(glob.glob(osp.join(f"./demo_data/input_megasam{data_dir_postfix}/", f"*_{pattern}*.h5")))
        elif sfm_method == 'align3r':
            world_env_path_list = sorted(glob.glob(osp.join(f"./demo_data/input_align3r{data_dir_postfix}/", f"*_{pattern}*.h5")))
            world_env_path_list += sorted(glob.glob(osp.join(f"./demo_data/input_align3r{data_dir_postfix}/", f"*_{pattern}*.pkl")))
        else:
            raise ValueError(f"Invalid sfm_method: {sfm_method}")

        if end_idx == -1:
            end_idx = len(world_env_path_list)
        world_env_path_list = world_env_path_list[start_idx:end_idx]

        print(f"Processing {len(world_env_path_list)} videos")
        for world_env_path in tqdm(world_env_path_list):
            video_dir_basename = world_env_path.split(f'{sfm_method}_reconstruction_results_')[1].split('_cam')[0]
            print("\033[92mProcessing " + video_dir_basename + "\033[0m")
            cam_name = 'cam' + world_env_path.split(f'{sfm_method}_reconstruction_results_')[1].split('_cam')[1].split('_frame')[0]
            bbox_dir = osp.join(f"./demo_data/input_masks{data_dir_postfix}", video_dir_basename, cam_name, "json_data")
            pose2d_dir = osp.join(f"./demo_data/input_2d_poses{data_dir_postfix}", video_dir_basename, cam_name)
            smplx_dir = osp.join(f"./demo_data/input_smplx{data_dir_postfix}", video_dir_basename, cam_name)
        
            # # Check if the output file already exists
            # video_name = osp.basename(world_env_path).split('.h5')[0]
            # print(f"Video name: {video_name}")
            # output_name = f'megahunter_{video_name}.h5'
            # output_file = os.path.join(out_dir, f"{output_name}")
            # if os.path.exists(output_file):
            #     print(f"Skipping {world_env_path} because output file already exists")
            #     continue

            try:
                run_jax_alignment(
                    world_env_path=world_env_path,
                    bbox_dir=bbox_dir,
                    pose2d_dir=pose2d_dir,
                    smplx_dir=smplx_dir,
                    out_dir=out_dir,
                    get_one_motion=get_one_motion,
                    use_g1_shape=use_g1_shape,
                    optimize_root_rotation=optimize_root_rotation,
                    optimize_hand_pose=optimize_hand_pose,
                    gradient_thr=gradient_thr,
                    post_temporal_smoothing=post_temporal_smoothing,
                    vis=vis
                )
            except KeyboardInterrupt:
                print(f"KeyboardInterrupt for {world_env_path}")
                continue
            except Exception as e:
                print(f"Error in run_jax_alignment for {world_env_path}: {e}")
                import pdb; pdb.set_trace()
                print("--------------------------------")
            

if __name__ == "__main__":
    tyro.cli(main) 