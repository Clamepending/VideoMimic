import os
import os.path as osp
import glob
import numpy as np
import cv2
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as tvf
import json
import pickle
import PIL
import tyro
import smplx
import copy
import time
import tqdm
import h5py

from pathlib import Path
from scipy.spatial import KDTree
from collections import defaultdict
from scipy.spatial.transform import Rotation as R
from typing import List
from datetime import datetime


from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.optim_factory import adjust_learning_rate_by_lr
from dust3r.utils.device import to_numpy
from dust3r.cloud_opt.commons import cosine_schedule, linear_schedule

from visualization.vis_temporal_env_SMPLX_human_mar5 import show_env_dynamic_human_in_viser

from utilities.joint_names import COCO_WHOLEBODY_KEYPOINTS, ORIGINAL_SMPLX_JOINT_NAMES, COCO_MAIN_BODY_SKELETON, SMPL_45_KEYPOINTS

coco_main_body_start_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('left_shoulder') # exclude the face joints
coco_main_body_end_joint_idx = COCO_WHOLEBODY_KEYPOINTS.index('right_heel') 
coco_main_body_joint_idx = list(range(coco_main_body_start_joint_idx, coco_main_body_end_joint_idx + 1))
coco_main_body_joint_names = COCO_WHOLEBODY_KEYPOINTS[coco_main_body_start_joint_idx:coco_main_body_end_joint_idx + 1]
smpl_main_body_joint_idx = [SMPL_45_KEYPOINTS.index(joint_name) for joint_name in coco_main_body_joint_names]

coco_foot_joint_idx = [COCO_WHOLEBODY_KEYPOINTS.index('right_heel'), COCO_WHOLEBODY_KEYPOINTS.index('left_heel'), COCO_WHOLEBODY_KEYPOINTS.index('right_big_toe'), COCO_WHOLEBODY_KEYPOINTS.index('left_big_toe'), COCO_WHOLEBODY_KEYPOINTS.index('right_small_toe'), COCO_WHOLEBODY_KEYPOINTS.index('left_small_toe')]



def load_dict_from_hdf5(h5file, path="/"):
    """
    Recursively load a nested dictionary from an HDF5 file.
    
    Args:
        h5file: An open h5py.File object.
        path: The current path in the HDF5 file.
    
    Returns:
        A nested dictionary with the data.
    """
    result = {}
    for key in h5file[path].keys():
        key_path = f"{path}{key}"
        if isinstance(h5file[key_path], h5py.Group):
            result[key] = load_dict_from_hdf5(h5file, key_path + "/")
        else:
            result[key] = h5file[key_path][:]
    
    # Load attributes (scalars stored as attributes)
    for attr_key, attr_value in h5file.attrs.items():
        if attr_key.startswith(path):
            result[attr_key[len(path):]] = attr_value

    return result

def save_dict_to_hdf5(h5file, dictionary, path="/"):
    """
    Recursively save a nested dictionary to an HDF5 file.
    
    Args:
        h5file: An open h5py.File object.
        dictionary: The nested dictionary to save.
        path: The current path in the HDF5 file.
    """
    for key, value in dictionary.items():
        key_path = f"{path}{key}"
        if value is None:
            continue
        if isinstance(value, dict):
            # If value is a dictionary, create a group and recurse
            group = h5file.create_group(key_path)
            save_dict_to_hdf5(h5file, value, key_path + "/")
        elif isinstance(value, np.ndarray):
            h5file.create_dataset(key_path, data=value)
        elif isinstance(value, str):
            # Convert Unicode strings to ASCII strings for HDF5 compatibility
            h5file.attrs[key_path] = value.encode('ascii', 'ignore').decode('ascii')
        elif isinstance(value, (int, float, bytes, list, tuple)):
            h5file.attrs[key_path] = value  # Store scalars as attributes
        else:
            raise TypeError(f"Unsupported data type: {type(value)} for key {key_path}")
        

def gaussian_weight(ksize, sigma=None, device='cuda'):
    if sigma is None:
        sigma = 0.3 * ((ksize-1) * 0.5 - 1) + 0.8
    
    center = ksize // 2
    x = (np.arange(ksize, dtype=np.float32) - center)
    kernel_1d = np.exp(-(x**2) / (2*sigma**2))
    kernel = kernel_1d[..., None] @ kernel_1d[None, ...]
    kernel = torch.from_numpy(kernel).to(device)
    kernel = kernel / kernel.sum() # Normalization
    return kernel

def gaussian_filter(img, ksize, sigma=None, device='cuda'):
    kernel = gaussian_weight(ksize, sigma, device)
    kernel = kernel.view(1, 1, ksize, ksize).repeat(img.shape[1], 1, 1, 1)
    pad = (ksize-1)//2
    img = F.conv2d(img, weight=kernel, stride=1, padding=pad, groups=img.shape[1])
    return img

def bilateral_filter(img, ksize, sigma_space=None, sigma_density=None, device='cuda'):
    if sigma_space is None:
        sigma_space = 0.3 * ((ksize-1) * 0.5 - 1) + 0.8
    if sigma_density is None:
        sigma_density = sigma_space

    pad = (ksize-1) // 2
    pad_img = F.pad(img, pad=[pad, pad, pad, pad], mode='reflect')
    pad_img_patches = pad_img.unfold(2, ksize, 1).unfold(3, ksize, 1)
    patch_dim = pad_img_patches.dim()

    diff_density = pad_img_patches - img.unsqueeze(-1).unsqueeze(-1)
    weight_density = torch.exp(-(diff_density ** 2) / (2 * sigma_density ** 2))
    weight_density /= weight_density.sum(dim=(-1, -2), keepdim=True)

    weight_space = gaussian_weight(ksize, sigma_space).to(device=device)
    weight_space_dim = (patch_dim - 2) * (1, ) + (ksize, ksize)
    weight_space = weight_space.view(*weight_space_dim).expand_as(weight_density)

    weight = weight_density * weight_space
    weight_sum = weight.sum(dim=(-1, -2))
    img = (weight * pad_img_patches).sum(dim=(-1, -2)) / weight_sum
    return img



def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """
    Converts 6D rotation representation by Zhou et al. [1] to rotation matrix
    using Gram--Schmidt orthogonalization per Section B of [1].
    Args:
        d6: 6D rotation representation, of size (*, 6)

    Returns:
        batch of rotation matrices of size (*, 3, 3)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)

def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """
    Converts rotation matrices to 6D rotation representation by Zhou et al. [1]
    by dropping the last row. Note that 6D representation is not unique.
    Args:
        matrix: batch of rotation matrices of size (*, 3, 3)

    Returns:
        6D rotation representation, of size (*, 6)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """
    batch_dim = matrix.size()[:-2]
    return matrix[..., :2, :].clone().reshape(batch_dim + (6,))

class Timer:
    def __init__(self):
        self.times = []
        self.start_time = None

    def tic(self):
        self.start_time = time.time()

    def toc(self):
        if self.start_time is None:
            raise RuntimeError("Timer.tic() must be called before Timer.toc()")
        self.times.append(time.time() - self.start_time)
        self.start_time = None

    @property
    def average_time(self):
        if not self.times:
            return 0.0
        return sum(self.times) / len(self.times)
    
    @property
    def total_time(self):
        return sum(self.times)

def draw_2d_keypoints(img, keypoints, keypoints_name=None, color=(0, 255, 0), radius=1):
    for i, keypoint in enumerate(keypoints):
        img = cv2.circle(img, (int(keypoint[0]), int(keypoint[1])), radius, color, -1)
    return img

def get_megasam_init_data(results, device='cuda'):
    # Initialize dictionaries to store data for each frame
    pts3d_dict = {}
    depths_dict = {}
    im_K_dict = {}
    im_poses_dict = {}
    dynamic_masks_dict = {}

    frame_names = sorted(list(results.keys()))
    for frame_name in frame_names:
        pts3d_dict[frame_name] = torch.from_numpy(results[frame_name]['pts3d']).to(device)
        depths_dict[frame_name] = torch.from_numpy(results[frame_name]['depths']).to(device)
        im_K_dict[frame_name] = torch.from_numpy(results[frame_name]['intrinsic']).to(device)
        im_poses_dict[frame_name] = torch.from_numpy(results[frame_name]['cam2world']).to(device)
        dynamic_masks_dict[frame_name] = torch.from_numpy(results[frame_name]['dynamic_msk']).to(device)


    return frame_names, pts3d_dict, depths_dict, im_K_dict, im_poses_dict, dynamic_masks_dict

def get_smpl_init_data(data_path, frame_list):
    """
    get the smpl params from the data_path, which is the directory path to the smpl_params_xxxxx.pkl
    """

    smpl_params_dict = {}
    for frame_idx in frame_list:
        # smpl data path is like this: smpl_params_00060.pkl
        smpl_data_path = osp.join(data_path, f'smpl_params_{frame_idx:05d}.pkl')
        if not osp.exists(smpl_data_path):
            continue
        with open(smpl_data_path, 'rb') as f:
            smpl_param = pickle.load(f)
            # keys are person_ids and values are 'smpl_params': {'global_orient': (1, 3, 3), 'body_pose': (23, 3, 3), 'betas': (10)}

            smpl_params_dict[frame_idx] = smpl_param

    return smpl_params_dict

def get_smplx_init_data(data_path, frame_list):
    """
    get the smplx params from the data_path, which is the directory path to the smplx_combined_xxxxx.pkl
    """

    smplx_params_dict = {}
    for frame_idx in frame_list:
        # Try the alternative naming pattern first
        smpl_data_path = osp.join(data_path, f'smplx_combined_{frame_idx:05d}.pkl')
        if not osp.exists(smpl_data_path):
            # Try the original naming pattern
            smpl_data_path = osp.join(data_path, f'smpl_params_{frame_idx:05d}.pkl')
        
        if not osp.exists(smpl_data_path):
            continue
        with open(smpl_data_path, 'rb') as f:
            smplx_param = pickle.load(f)
            # keys are person_ids and values are 'smpl_params': {'global_orient': (1, 3, 3), 'body_pose': (53, 3, 3), 'betas': (10)} idk about this yet might not be accurate

            smplx_params_dict[frame_idx] = smplx_param

    return smplx_params_dict

def get_pose2d_init_data(data_path, frame_list):
    """
    get the pose2d params from the data_path, which is the directory path to the pose2d_xxxxx.pkl
    """
    pose2d_params_dict = {}

    for frame_idx in frame_list:
        pose2d_data_path = osp.join(data_path, f'pose_{frame_idx:05d}.json')
        if not osp.exists(pose2d_data_path):
            continue
        with open(pose2d_data_path, 'r') as f:
            pose2d_params = json.load(f)
            # keys are person_ids and values are 'keypoints', 'bbox'
            # change person id string to int
            pose2d_params_dict[frame_idx] = {int(person_id): pose2d_params[person_id] for person_id in pose2d_params}

    return pose2d_params_dict

def get_bbox_init_data(data_path, frame_list):
    """
    get the bbox params from the data_path, which is the directory path to the mask_xxxxx.json
    """
    bbox_params_dict = {}
    for frame_idx in frame_list:
        bbox_data_path = osp.join(data_path, f'mask_{frame_idx:05d}.json')
        if not osp.exists(bbox_data_path):
            continue
        with open(bbox_data_path, 'r') as f:
            bbox_params = json.load(f)
            # {"mask_name": "mask_00215.npy", "mask_height": 1280, "mask_width": 720, "promote_type": "mask", "labels": {"2": {"instance_id": 2, "class_name": "person", "x1": 0, "y1": 0, "x2": 0, "y2": 0, "logit": 0.0}, "1": {"instance_id": 1, "class_name": "person", "x1": 0, "y1": 0, "x2": 0, "y2": 0, "logit": 0.0}}}
        # keys should be person_ids
        new_bbox_params = {}
        for person_id, person_info in bbox_params['labels'].items():
            bbox_xyxy = np.array([person_info['x1'], person_info['y1'], person_info['x2'], person_info['y2']])
            # sanity check
            if sum(bbox_xyxy) == 0:
                continue

            new_bbox_params[int(person_id)] = bbox_xyxy

        bbox_params_dict[frame_idx] = new_bbox_params

    return bbox_params_dict

def get_mask_init_data(data_path, frame_list):
    """
    get the mask params from the data_path, which is the directory path to the mask_xxxxx.npz
    """
    mask_params_dict = {}   
    for frame_idx in frame_list:
        mask_data_path = osp.join(data_path, f'mask_{frame_idx:05d}.npz')
        if not osp.exists(mask_data_path):
            continue
        binary_mask = np.load(mask_data_path)['mask']
        mask_params_dict[frame_idx] = binary_mask

    return mask_params_dict

def adjust_lr(cur_iter, niter, lr_base, lr_min, optimizer, schedule):
    t = cur_iter / niter
    if schedule == 'cosine':
        lr = cosine_schedule(t, lr_base, lr_min)
    elif schedule == 'linear':
        lr = linear_schedule(t, lr_base, lr_min)
    else:
        raise ValueError(f'bad lr {schedule=}')
    adjust_learning_rate_by_lr(optimizer, lr)
    return lr
    
def parse_to_save_data(scene, cam_names, main_cam_idx=None):
    # Get optimized values from scene
    pts3d = scene.get_pts3d()
    depths = scene.get_depthmaps()
    msk = scene.get_masks()
    confs = [c for c in scene.im_conf]
    intrinsics = scene.get_intrinsics()
    cams2world = scene.get_im_poses()

    # Convert to numpy arrays
    intrinsics = to_numpy(intrinsics)
    cams2world = to_numpy(cams2world)
    pts3d = to_numpy(pts3d)
    depths = to_numpy(depths)
    msk = to_numpy(msk)
    confs = to_numpy(confs)
    
    rgbimg = scene.imgs

    if main_cam_idx is not None:
        main_cam_cam2world = cams2world[main_cam_idx]
        # transform all the cameras and pts3d with the transformation matrix, which is the inverse of the main cam extrinsic matrix
        main_cam_world2cam = np.linalg.inv(main_cam_cam2world)
        for i, cam_name in enumerate(cam_names):
            cams2world[i] = main_cam_world2cam @ cams2world[i]
            pts3d[i] =  pts3d[i] @ main_cam_world2cam[:3, :3].T + main_cam_world2cam[:3, 3:].T

    # Save the results as a pickle file
    results = {}
    for i, cam_name in enumerate(cam_names):
        results[cam_name] = {
            'rgbimg': rgbimg[i],
            'intrinsic': intrinsics[i],
            'cam2world': cams2world[i],
            'pts3d': pts3d[i],
            'depths': depths[i],
            'msk': msk[i],
            'conf': confs[i],
        }

    return results


def bilinear_interpolation(map_to_be_sampled, pixels, device):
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
    sampled_values = F.grid_sample(map_to_be_sampled, pixels_normalized, mode='bilinear', align_corners=True)
    
    # Reshape output to (N,C,P,1)
    return sampled_values


def estimate_initial_trans(joints3d, joints2d, focal, princpt, skeleton, device='cuda'):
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
    # joints are coco 23 joints ordered by COCO_WHOLEBODY_KEYPOINTS
    coco_left_hip_idx = COCO_WHOLEBODY_KEYPOINTS.index('left_hip')
    coco_right_hip_idx = COCO_WHOLEBODY_KEYPOINTS.index('right_hip')
    pelvis_2d = (joints2d[coco_left_hip_idx, :2] + joints2d[coco_right_hip_idx, :2]) / 2

    # Back-project 2D pelvis position to 3D using estimated z
    x = (pelvis_2d[0] - princpt[0]) * z / focal
    y = (pelvis_2d[1] - princpt[1]) * z / focal

    init_trans = torch.stack([x, y, z])
    return init_trans
    

def init_human_params(smpl_layer, human_data_for_optimization, focal_length, princpt, one_euro_filter=None, device='cuda'):
    # human_data_for_optimization: Dict[cam_name -> 'pose2d', 'bbox', Dict['smplx_params']]
    # focal_length: scalar, princpt: (2,), device: str

    # Initialize Stage 1: Get the 3D root translation of all humans from all cameras
    # Decode the smplx mesh and get the 3D bone lengths / compare them with the bone lengths from the vitpose 2D bone lengths
    frame_idx_list = sorted(list(human_data_for_optimization.keys()))

    for frame_idx in frame_idx_list:
        for person_id in human_data_for_optimization[frame_idx].keys():
            params = human_data_for_optimization[frame_idx][person_id]['smpl_params']
            body_pose = params['body_pose'][None, :, :, :]
            global_orient = params['global_orient'][None, :, :]
            betas = params['betas'][None, :]
            # left_hand_pose = params['left_hand_pose'] #.reshape(1, -1).to(device)
            # right_hand_pose = params['right_hand_pose'] #.reshape(1, -1).to(device)
            # transl = params['transl'] #.reshape(1, -1).to(device)
            # smplx_output = smplx_layer(body_pose=body_pose, betas=betas, global_orient=global_orient)#, left_hand_pose=left_hand_pose, right_hand_pose=right_hand_pose)
            smpl_output = smpl_layer(body_pose=body_pose, betas=betas, global_orient=global_orient, pose2rot=False)

            # Extract main body joints and visualize 3D skeleton from SMPL-X
            smpl_joints = smpl_output['joints']
            # Save the root joint (pelvis) translation for later compensation
            params['org_cam_root_transl'] = smpl_joints[0:1, 0,:3] #.to(device)

            smpl_coco_main_body_joints = smpl_joints[0, smpl_main_body_joint_idx, :] #.to(device)
            vitpose_2d_keypoints = human_data_for_optimization[frame_idx][person_id]['pose2d'][coco_main_body_joint_idx] # .cpu().numpy() # (J, 2+1)
            init_root_trans = estimate_initial_trans(smpl_coco_main_body_joints, vitpose_2d_keypoints, focal_length, princpt, COCO_MAIN_BODY_SKELETON)
            # How to use init_root_trans?
            # vertices = vertices - joints[0:1] + init_trans # !ALWAYS! Fuck the params['transl']

            if one_euro_filter is not None:
                filtered_root_transl = one_euro_filter(init_root_trans.reshape(1, -1).to(device))
                params['root_transl'] = filtered_root_transl
            else:
                params['root_transl'] = init_root_trans.reshape(1, -1).to(device)
        

def get_human_loss(smpl_batch_layer_dict, human_params_in_world, target_human_data_for_optimization, person_frame_info_list,
                               frames_world2cam, frames_intrinsics, pts3d, depth_maps, conf, device):
    """
    Compute human loss by comparing projected SMPL-X joints against target 2D poses
    and 3D points in world coordinates

    Args:
        smpl_batch_layer_dict: Dict containing SMPL model layer for batch processing
            - Input Keys: ['global_orient', 'root_transl', 'body_pose', 'left_hand_pose', 'right_hand_pose', 'betas']
            - Output Keys: ['joints', 'verts']
        human_params_in_world: Dict containing SMPL-X parameters in world coordinates
            - Keys: ['global_orient', 'root_transl', 'body_pose', 'left_hand_pose', 'right_hand_pose', 'betas']
            - Values: Torch tensors of (num_frames, *)
        target_human_data_for_optimization: Dict containing target 2D poses and other optimization data
            - Keys: ['pose2d', 'bboxes']
            - Values: Torch tensors of (num_frames, 133, 3) and (num_frames, 5)
        person_frame_info_list: Dictionary containing List of tuples (file_idx, frame_name)
        frames_world2cam: World-to-camera transformation matrices (N, 4, 4)
        frames_intrinsics: Camera intrinsic matrices (N, 3, 3) 
        pts3d: 3D point maps in world coordinates (N, H, W, 3)
        depth_maps: Depth maps in world coordinates (N, H, W)
        conf: Confidence scores for points (N, H, W)
        device: PyTorch device to use
    """

    per_person_file_idx_list = {}
    for person_id in human_params_in_world.keys():
        per_person_file_idx_list[person_id] = [x[0] for x in person_frame_info_list[person_id]]

    pose2d_loss_dict, pose3d_loss_dict, depth_loss_dict, smpl_j3d_coco_dict, smpl_j2d_coco_dict = {}, {}, {}, {}, {}
    for person_id in human_params_in_world.keys():
        # Sample the pts3d, conf, and depth_maps by the file_idx
        per_person_frames_world2cam = frames_world2cam[per_person_file_idx_list[person_id]]
        per_person_frames_intrinsics = frames_intrinsics[per_person_file_idx_list[person_id]]
        per_person_pts3d = pts3d[per_person_file_idx_list[person_id]]
        per_person_conf = conf[per_person_file_idx_list[person_id]]
        per_person_depth_maps = depth_maps[per_person_file_idx_list[person_id]]

        # decode smplx mesh and get the 3D joints in the world coordinate
        num_frames = human_params_in_world[person_id]['body_pose'].shape[0]
        # Repeat the beta for all frames
        smpl_beta = human_params_in_world[person_id]['betas'][0:1]
        smpl_betas = smpl_beta.repeat(num_frames, 1)

        # change 6d rotation to rotation matrix
        per_person_global_orient = rotation_6d_to_matrix(human_params_in_world[person_id]['global_orient'])
        per_person_body_pose = rotation_6d_to_matrix(human_params_in_world[person_id]['body_pose'])

        smpl_output = smpl_batch_layer_dict[person_id](body_pose=per_person_body_pose, betas=smpl_betas, global_orient=per_person_global_orient, pose2rot=False) #, left_hand_pose=human_params_in_world['left_hand_pose'], right_hand_pose=human_params_in_world['right_hand_pose'])
        smpl_j3d = smpl_output['joints'] # (N, 144, 3)
        smpl_j3d = smpl_j3d - smpl_j3d[:, 0:1, :] + human_params_in_world[person_id]['root_transl'] # (N, 45, 3)

        smpl_j3d_coco = smpl_j3d[:, smpl_main_body_joint_idx, :] # (N, 23, 3)

        # project the 3D joints to the camera views
        # transform the 3D joints to camera coordinate
        points_homo = torch.cat((smpl_j3d_coco, torch.ones((num_frames, smpl_j3d_coco.shape[1], 1), device=device)), dim=-1) # (N, 23, 4)
        points_cam = per_person_frames_world2cam @ points_homo.transpose(1, 2) # (N, 4, 23)
        points_img = per_person_frames_intrinsics @ points_cam[:, :3, :] # (N, 3, 23)
        points_img = points_img[:, :2, :] / points_img[:, 2:3, :]  # (N, 2, 23)
        smpl_j2d_coco = points_img.transpose(1, 2)  # (N, 23, 2)

        # target 2D joints
        target_pose2d = target_human_data_for_optimization[person_id]['pose2d'] # (N, 133, 3)
        target_pose2d_coco = target_pose2d[:, coco_main_body_joint_idx, :2] # (N, 23, 2)

        # compute the loss
        # pose2d_loss = F.mse_loss(smpl_j2d_coco, target_pose2d_coco, reduction='none').mean(dim=[2]) # (N, 23)
        pose2d_loss = F.huber_loss(smpl_j2d_coco, target_pose2d_coco, reduction='none').mean(dim=[2]) # (N, 23)

        # Compute the pose2d weights from bounding box area, bounding box conf, and target pose2d conf
        bbox_areas = target_human_data_for_optimization[person_id]['bboxes'][:, 2] * target_human_data_for_optimization[person_id]['bboxes'][:, 3] # (N, )
        bbox_confs = target_human_data_for_optimization[person_id]['bboxes'][:, 4] # (N, )
        target_pose2d_confs = target_pose2d[:, coco_main_body_joint_idx, 2].clone() # (N, 23)
        pose2d_weights = torch.sqrt(1 / bbox_areas[:, None]) * bbox_confs[:, None] * target_pose2d_confs # (N, 23)
        # weight the foot joints more
        pose2d_weights[:, coco_foot_joint_idx] = 10 * pose2d_weights[:, coco_foot_joint_idx]

        # compute the loss
        pose2d_loss = pose2d_weights * pose2d_loss * 10 # TEMP
        pose2d_loss = pose2d_loss.mean()

        # Bilinear interpolation of pointmaps
        pts3d_reshaped = per_person_pts3d.permute(0, 3, 1, 2) # (N, 3, H, W)
        conf_reshaped = per_person_conf.unsqueeze(1) # (N, 1, H, W)
        depth_maps_reshaped = per_person_depth_maps.unsqueeze(1) # (N, 1, H, W)

        pts3d_interp = bilinear_interpolation(pts3d_reshaped, smpl_j2d_coco, device) # (N, 3, 23, 1)
        conf_interp = bilinear_interpolation(conf_reshaped, smpl_j2d_coco, device) # (N, 1, 23, 1)
        depth_maps_interp = bilinear_interpolation(depth_maps_reshaped, smpl_j2d_coco, device) # (N, 1, 23, 1)
        pts3d_interp = pts3d_interp.squeeze(-1).transpose(1, 2) # (N, 23, 3)
        conf_interp = conf_interp.squeeze(-1).squeeze(1) # (N, 23)
        depth_maps_interp = depth_maps_interp.squeeze(-1).squeeze(1) # (N, 23)

        pose3d_weights = target_human_data_for_optimization[person_id]['pose3d_world'][:, :, 3].clone() # (N, 23)
        # weight the foot joints more
        pose3d_weights[:, coco_foot_joint_idx] = 10 * pose3d_weights[:, coco_foot_joint_idx]

        # filterout low conf points
        conf_interp = conf_interp * (conf_interp > 3.5)
        pose3d_loss = F.huber_loss(smpl_j3d_coco, pts3d_interp, reduction='none').mean(dim=2) # (N, 23)
        # pose3d_weights = conf_interp * bbox_confs[:, None] * target_pose2d_confs # (N, 23)

        pose3d_loss = pose3d_weights * pose3d_loss
        pose3d_loss = pose3d_loss.mean()

        # Get depth loss
        smpl_j3d_coco_cam = points_cam[:, :3, :] # (N, 3, 23)
        smpl_j3d_depth_cam = smpl_j3d_coco_cam[:, 2, :] # (N, 23)
        depth_maps_interp = depth_maps_interp.squeeze(-1).squeeze(1) # (N, 23)
        depth_loss = F.huber_loss(smpl_j3d_depth_cam, depth_maps_interp, reduction='none') # (N, 23)
        depth_loss = pose3d_weights * depth_loss
        depth_loss = depth_loss.mean()

        pose2d_loss_dict[person_id] = pose2d_loss
        pose3d_loss_dict[person_id] = pose3d_loss
        depth_loss_dict[person_id] = depth_loss
        smpl_j3d_coco_dict[person_id] = smpl_j3d_coco
        smpl_j2d_coco_dict[person_id] = smpl_j2d_coco

    return pose2d_loss_dict, pose3d_loss_dict, depth_loss_dict, smpl_j3d_coco_dict, smpl_j2d_coco_dict

def get_stage_optimizer(human_params, scene_params, learnable_scene_scale, stage: int, lr: float = 0.01):
    if stage == 1: # 1st
        optimizing_param_names = ['root_transl', 'betas'] # , 'global_orient'

        human_params_to_optimize = []
        human_params_names_to_optimize = []
        for person_id in human_params.keys():
            for param_name in human_params[person_id].keys():
                if param_name in optimizing_param_names:
                    human_params[person_id][param_name].requires_grad = True    
                    human_params_to_optimize.append(human_params[person_id][param_name])
                    human_params_names_to_optimize.append((person_id, param_name))
                else:
                    human_params[person_id][param_name].requires_grad = False

        optimizing_params = human_params_to_optimize + [learnable_scene_scale]
        optimizing_param_names += ['scene_scale']
        # optimizing_params = scene_params + human_params_to_optimize 

    elif stage == 2: # 2nd
        optimizing_param_names = ['root_transl', 'global_orient', 'betas']

        human_params_to_optimize = []
        human_params_names_to_optimize = []
        for person_id in human_params.keys():
            for param_name in human_params[person_id].keys():
                if param_name in optimizing_param_names:
                    human_params[person_id][param_name].requires_grad = True    
                    human_params_to_optimize.append(human_params[person_id][param_name])
                    human_params_names_to_optimize.append((person_id, param_name))
                else:
                    human_params[person_id][param_name].requires_grad = False

        # optimizing_params = scene_params + human_params_to_optimize  
        optimizing_params = human_params_to_optimize

    elif stage == 3: # 3rd
        optimizing_param_names = ['root_transl', 'global_orient', 'body_pose'] #, 'left_hand_pose', 'right_hand_pose'] # 'betas'

        human_params_to_optimize = []
        human_params_names_to_optimize = []
        for person_id in human_params.keys():
            for param_name in human_params[person_id].keys():
                if param_name in optimizing_param_names:
                    human_params[person_id][param_name].requires_grad = True    
                    human_params_to_optimize.append(human_params[person_id][param_name])
                    human_params_names_to_optimize.append((person_id, param_name))
                else:
                    human_params[person_id][param_name].requires_grad = False

        # optimizing_params = scene_params + human_params_to_optimize
        optimizing_params = human_params_to_optimize

    # Print optimization parameters
    print(f"Stage {stage}: Optimizing {len(optimizing_params)} parameters:")
    print(f"- Human parameters: {optimizing_param_names}")
    optimizer = torch.optim.Adam(optimizing_params, lr=lr, betas=(0.9, 0.9))
    return optimizer


def show_optimization_results(world_env, human_params_in_world, smpl_batch_layer_dict, person_frame_info_list, person_ids):

    human_verts_in_world_dict = {}
    for person_id in human_params_in_world.keys():
        num_frames = human_params_in_world[person_id]['body_pose'].shape[0]
        smpl_betas = human_params_in_world[person_id]['betas']
        smpl_betas = smpl_betas.repeat(num_frames, 1)
    
        smpl_output_batch = smpl_batch_layer_dict[person_id](body_pose=human_params_in_world[person_id]['body_pose'], betas=smpl_betas, global_orient=human_params_in_world[person_id]['global_orient'], pose2rot=False) #, left_hand_pose=human_params_in_world['left_hand_pose'], right_hand_pose=human_params_in_world['right_hand_pose'])
        smpl_joints = smpl_output_batch['joints']
        smpl_root_joint = smpl_joints[:, 0:1, :] # (len(frame_names), 1, 3)
        smpl_verts = smpl_output_batch['vertices'] - smpl_root_joint + human_params_in_world[person_id]['root_transl']
        
        human_verts_in_world = smpl_verts.detach().cpu().numpy()
        human_verts_in_world_dict[person_id] = human_verts_in_world
    
    human_verts_in_world_dict_transformed = defaultdict(dict)
    for person_id in person_ids:
        for idx, (_, frame_name) in enumerate(person_frame_info_list[person_id]):
            human_verts_in_world_dict_transformed[frame_name][person_id] = human_verts_in_world_dict[person_id][idx]
    
    try:
        show_env_dynamic_human_in_viser(world_env=world_env, world_scale_factor=1., smplx_vertices_dict=human_verts_in_world_dict_transformed, smplx_faces=smpl_batch_layer_dict[person_id].faces)
    except Exception as e:
        import pdb; pdb.set_trace()
        print(f"Error in show_env_dynamic_human_in_viser: {e}")
    

    # smplx_vertices_dict = {}
    # for person_id in human_params.keys():
    #     body_pose = human_params[person_id]['body_pose'] #.reshape(-1, 63)
    #     betas = human_params[person_id]['betas'].expand(body_pose.shape[0], -1)
    #     # betas = human_params['betas'].reshape(-1, 10).repeat(body_pose.shape[0], 1)
    #     global_orient = human_params[person_id]['global_orient'] #.reshape(-1, 3)
    #     # left_hand_pose = human_params['left_hand_pose'].reshape(-1, 15)
    #     # right_hand_pose = human_params['right_hand_pose'].reshape(-1, 15)

    #     # decode the smpl mesh and joints
    #     smplx_output = smpl_batch_layer_dict[person_id](body_pose=body_pose, betas=betas, global_orient=global_orient, pose2rot=False) #, left_hand_pose=left_hand_pose, right_hand_pose=right_hand_pose)

    #     # Add root translation to the joints
    #     root_transl = human_params[person_id]['root_transl'].reshape(-1, 1, 3)
    #     smplx_vertices = smplx_output.vertices
    #     smplx_j3d = smplx_output.joints # (-1, J, 3)
    #     smplx_vertices = smplx_vertices - smplx_j3d[:, 0:1, :] + root_transl
    # for frame_idx, frame_name in enumerate(world_env.keys()):
    #     smplx_vertices_dict[frame_name] = smplx_vertices[frame_idx].detach().cpu().numpy()
    
    # show_env_dynamic_human_in_viser(world_env=world_env, world_scale_factor=1., smplx_vertices_dict=smplx_vertices_dict, smplx_faces=smplx_layer.faces)
    
def convert_human_params_to_numpy(human_params):
    # convert human_params to numpy arrays and save to new dictionary
    human_params_np = {}
    for person_id in human_params.keys():
        human_params_np[person_id] = {}
        for param_name in human_params[person_id].keys():
            if human_params[person_id][param_name].requires_grad:
                human_params_np[person_id][param_name] = human_params[person_id][param_name].detach().cpu().numpy()
            else:
                human_params_np[person_id][param_name] = human_params[person_id][param_name].cpu().numpy()

    return human_params_np

def main(
        world_env_path: str, 
        bbox_dir: str='./demo_data/input_masks/arthur_tyler_pass_by_nov20/cam01/json_data', 
        pose2d_dir: str='./demo_data/input_2d_poses/arthur_tyler_pass_by_nov20/cam01', 
        smpl_dir: str='./demo_data/input_3d_meshes/arthur_tyler_pass_by_nov20/cam01', 
        out_dir: str = './demo_data/optim_video_output', 
        scene_update: bool = False,
        post_temporal_smoothing: bool = False,
        vis: bool = False
    ):
    """
    world_env_path: path to the world environment from Dust3r
    bbox_dir: directory containing the bounding box predictions from Dust3r
    pose2d_dir: directory containing the 2D pose predictions from Dust3r
    smpl_dir: directory containing the SMPL model from Dust3r
    out_dir: directory to save the aligned results after optimization
    vis: whether to visualize the results
    scene_update: whether to update the scene parameters; this is only applied to Dust3r optimizer parameters, and scene scale is always optimized
    """

    # New parameters I am tuning
    gradient_thr = 0.01  # you can adjust this threshold
    joint_conf_threshold = 0.8


    # Parameters I am tuning
    point_conf_threshold = 5.0 # below this threshold, make the confidence 0
    human_loss_weight = 0.5
    temporal_smooth_loss_weight = 1.0
    stage2_start_idx_percentage = 0.5 # 0.5 #0.2
    stage3_start_idx_percentage = 0.7
    min_niter = 50
    max_niter = 300
    niter_factor = 5  # 15# decides the length of optimization # 20 ##10 # niter = int(niter_factor * scene_scale)
    lr = 0.015
    scene_scale = 20.0
    flow_loss = False

    # Dust3r Config for the global alignment
    mode = GlobalAlignerMode.PointCloudOptimizer #if num_of_cams > 2 else GlobalAlignerMode.PairViewer
    device = 'cuda'
    silent = False
    schedule = 'linear'
    lr_base = lr
    lr_min = 0.0001
    init = 'known_params_hongsuk'
    niter_PnP = 10
    min_conf_thr_for_pnp = 3
    norm_pw_scale = False
    shape_prior_weight = 1.0
    freq = 30 

    # Logistics 
    save_2d_pose_vis = 20 
    scene_loss_timer = Timer()
    human_loss_timer = Timer()
    gradient_timer = Timer()

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    vis_output_path = osp.join(out_dir, 'vis')
    Path(vis_output_path).mkdir(parents=True, exist_ok=True)

    """ Load the initial data """
    print('\033[92m' + "Loading initial data..." + '\033[0m' + f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    # load the initial world environment
    # Extract data from world_env dictionary
    with h5py.File(world_env_path, 'r') as f:
        world_env = load_dict_from_hdf5(f)

    monst3r_ga_output = world_env["monst3r_ga_output"]

    frame_names, pts3d_dict, depths_dict, im_focals_dict, im_poses_dict, dynamic_masks_dict = get_megasam_init_data(monst3r_ga_output, device)    
    frame_list = [int(f.split('_')[-1]) for f in frame_names]
    print("Total number of frames:", len(frame_names))

    video_name = osp.basename(world_env_path).split('_frame_')[0]
    cam_name = video_name.split('_')[-1] 
    
    frame_sample_ratio = int(osp.basename(world_env_path).split('_subsample_')[-1].split('.')[0])

    freq = 30 / frame_sample_ratio
    from one_euro_filter import OneEuroFilter
    one_euro_filter = OneEuroFilter(freq=freq, mincutoff=1.0, beta=0.1, dcutoff=1.0)

    # load the initial smpl output estimated 
    smpl_params_dict = get_smpl_init_data(smpl_dir, frame_list)

    # load the 2D pose predictions
    pose2d_params_dict = get_pose2d_init_data(pose2d_dir, frame_list)

    # load the bounding box predictions
    bbox_params_dict = get_bbox_init_data(bbox_dir, frame_list)

    # Retrieve the person ids from the meta data in sam2 output using bbox_dir
    # Load the meta data
    with open(osp.join(bbox_dir, '..', 'meta_data.json'), 'r') as f:
        meta_data = json.load(f)
    # {"most_persistent_id": 1, "largest_area_id": 1, "highest_confidence_id": 1}
    person_id_list = [meta_data["most_persistent_id"], meta_data["largest_area_id"], meta_data["highest_confidence_id"]]
    # Do the majority voting across the three person ids
    from collections import Counter
    person_id_counter = Counter(person_id_list)
    majority_voted_person_id = person_id_counter.most_common(1)[0][0]
    print(f"Majority voted person id: {majority_voted_person_id} using most persistent, largest area, and highest confidence")
    person_ids = [majority_voted_person_id]

    """ Preprocess the data """
    print('\033[92m' + "Preprocess the data..." + '\033[0m' + f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    ########### Sanitize the human data: smpl params, pose2d params, bbox params 
    human_init_params_per_frame_per_person = defaultdict(dict) 

    for frame_idx in frame_list:
        # all the data should be present for the frame
        if frame_idx not in smpl_params_dict.keys() or frame_idx not in pose2d_params_dict.keys() or frame_idx not in bbox_params_dict.keys():
            continue

        smpl_params = smpl_params_dict[frame_idx]
        pose2d_params = pose2d_params_dict[frame_idx]
        bbox_params = bbox_params_dict[frame_idx]
        human_init_params_per_person = {}
        for person_id in person_ids:
            try:
                person_smpl_params = smpl_params[person_id]['smpl_params']
                person_pose2d_params = pose2d_params[person_id]
                person_bbox_params = bbox_params[person_id]
            except:
                continue

            human_init_params_per_person[person_id] = {
                'smpl_params': person_smpl_params,
                'pose2d_params': person_pose2d_params,
                'bbox_params': person_bbox_params,
            }
        
        if human_init_params_per_person:
            human_init_params_per_frame_per_person[frame_idx] = human_init_params_per_person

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
        for person_id, person_info in human_init_params_per_person.items():
            pose2d = torch.tensor(person_info['pose2d_params']['keypoints'], device=device, dtype=torch.float32) # (133, 2+1), COCO_WHOLEBODY_KEYPOINTS order
            bbox = torch.tensor(person_info['bbox_params'], device=device, dtype=torch.float32) # (4, ), np.,ndarray
            smpl_params = person_info['smpl_params']
            smpl_params_tensor = {key: torch.tensor(smpl_params[key], device=device, dtype=torch.float32) for key in smpl_params.keys()}
            # body_pose: (23, 3, 3), torch.tensor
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
            pose2d_confs = torch.tensor(pose2d[:, 2], device=device, dtype=torch.float32)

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
                'smpl_params': smpl_params_tensor, # dict
            }
        
            # Sample the 3D points
            pts3d_tensor = torch.tensor(pts3d_dict[frame_name], device=device, dtype=torch.float32) # (H, W, 3)
            H, W, _ = pts3d_tensor.shape
            # reshape pts3d to (1, 3, H, W)
            pts3d_reshaped = pts3d_tensor.permute(2, 0, 1).reshape(1, 3, H, W) # (H, W, 3) -> (3, H, W) -> (1, 3, H, W)
            # Sample main 23 joints; until right heel
            pose2d_reshaped = pose2d_transformed[coco_main_body_joint_idx, :3].reshape(1, -1, 3) # (133, 3) -> (1, 23, 3)

            # sampled_pts3d: (1,3,133,1)
            # pts3d_reshaped = gaussian_filter(pts3d_reshaped, ksize=3, sigma=1.0, device=device)
            pts3d_reshaped = bilateral_filter(pts3d_reshaped, ksize=3, sigma_space=1.0, sigma_density=1.0, device=device)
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
            threshold = mean_distances[gradient_filter_passed_mask].mean() + 1.0 * mean_distances[gradient_filter_passed_mask].std()
            # if frame_name == 'frame_00067':
            #     import pdb; pdb.set_trace()
            # import pdb; pdb.set_trace()
            sampled_joints3d_world_inlier_mask = mean_distances < threshold
            sampled_joints3d_world_inlier_mask = torch.tensor(sampled_joints3d_world_inlier_mask, device=device, dtype=torch.bool)

            sampled_joints_conf = sampled_joints_conf * sampled_joints3d_world_inlier_mask.unsqueeze(1)
            
            sampled_joints3d_world = torch.cat([sampled_joints3d_world, sampled_joints_conf], dim=1) # (23, 4)

            human_init_params_per_person_transformed[person_id]['pose3d_world'] = sampled_joints3d_world

            if vis:
                # Draw the 2D keypoints and bbox for visualization
                vis_img_path = osp.join(vis_output_path, f'target_{video_name}_{frame_idx}_{cam_name}_2d_keypoints_bbox.png')
                if osp.exists(vis_img_path):
                    img = cv2.imread(vis_img_path)
                else:
                    img = (monst3r_ga_output[frame_name]['rgbimg'] * 255).astype(np.uint8)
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
                            f'target_{video_name}_{frame_idx}_{cam_name}_2d_keypoints_bbox.png'), 
                            img[..., ::-1])
                
        human_init_params_per_frame_per_person_transformed[frame_idx] = human_init_params_per_person_transformed

    # Visualize the sampled 3D points with the pointcloud from Monst3r
    if vis:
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
            show_env_dynamic_human_in_viser(world_env=world_env, world_scale_factor=5., smpl_joints_3d_in_world=smpl_joints_3d_in_world, init_conf_thr_for_joints=joint_conf_threshold)
        except Exception as e:
            print(f"Error in show_env_dynamic_human_in_viser: {e}")
            import pdb; pdb.set_trace()

    import pdb; pdb.set_trace()
    """ Initialize the Human and Scene parameters """
    print('\033[92m' + "Initialize the Human and Scene parameters..." + '\033[0m' + f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")



if __name__ == "__main__":
    tyro.cli(main)