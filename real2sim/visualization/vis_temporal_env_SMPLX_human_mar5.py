import os
import os.path as osp
import pickle
import numpy as np
import tyro
import viser
import time
import cv2
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utilities.fncsmpl_jax_hongsuk import SmplxModel, rotation_matrix_to_quaternion_batch
import torch
import h5py
import json
import trimesh
from collections import defaultdict
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import jax
import jaxlie
import jax.numpy as jnp
import re
from typing import Optional
import threading


# Read colors from colors.txt file
colors_path = osp.join(osp.dirname(__file__), 'colors.txt')
colors = []
with open(colors_path, 'r') as f:
    for line in f:
        # Convert each line of RGB values to a list of integers
        rgb = list(map(int, line.strip().split()))
        colors.append(rgb)
COLORS = np.array(colors)

def get_color(idx):
    if type(idx) == str:
        idx = int(idx)
    return COLORS[idx % len(COLORS)]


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

def show_env_dynamic_human_in_viser(world_env: dict, world_scale_factor: float = 1., init_gradient_thr: float = 0.05, init_conf_thr_for_joints: float = 0.2, smplx_joints_3d_in_world: dict = None, smplx_vertices_dict: dict = None, smplx_faces: np.ndarray = None, bg_pc_downsample_factor: int = 4, contact_estimation: dict = None, server: viser.ViserServer = None):

    
    for img_name in world_env.keys():
        world_env[img_name]['pts3d'] *= world_scale_factor
        world_env[img_name]['cam2world'][:3, 3] *= world_scale_factor


    # set viser
    if server is None:
        server = viser.ViserServer(port=8090)
    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    # get rotation matrix of 180 degrees around x axis
    rot_180 = np.eye(3)
    # temp;
    rot_180[1, 1] = -1
    rot_180[2, 2] = -1

    # Add GUI elements.
    timesteps = len(world_env.keys())


    frame_nodes: list[viser.FrameHandle] = []
    cam_handles = []
    smplx_handles = []
    smplx_joints_handles = []  # Renamed from smpl_joints_handles
    bg_points = []
    bg_colors = []
    bg_points_handle = None
    fg_points_handles = []

    for t, frame_name in enumerate(world_env.keys()):

        # Add base frame.
        frame_nodes.append(server.scene.add_frame(f"/t{t}", show_axes=False))

        # Visualize the pointcloud of environment
        pts3d = world_env[frame_name]['pts3d']
        if pts3d.ndim == 3:
            pts3d = pts3d.reshape(-1, 3)

        # no masking
        points = pts3d.copy()
        colors = world_env[frame_name]['rgbimg'].reshape(-1, 3).reshape(-1, 3)

        # Filter out points with confidence < 3.5.
        conf_mask = world_env[frame_name]['conf'].flatten() >= 0 

        # gradient threshold
        depths = world_env[frame_name]['depths'].copy()
        dy, dx = np.gradient(depths)
        gradient_magnitude = np.sqrt(dx**2 + dy**2)
        gradient_mask = gradient_magnitude < init_gradient_thr
        gradient_mask = gradient_mask.flatten()


        if world_env[frame_name].get('dynamic_msk', None) is not None:
            # non_human_motion_mask = world_env[frame_name]['non_human_motion_mask'].flatten()

            dynamic_msk = world_env[frame_name]['dynamic_msk'].astype(np.uint8)
            kernel_size = 3 #20
            kernel = np.ones((kernel_size, kernel_size),np.uint8)
            dynamic_msk = cv2.dilate(dynamic_msk, kernel, iterations=1).flatten() > 0

            # # TEMP
            # non_human_motion_points.append(points[non_human_motion_mask])
            # non_human_motion_colors.append(colors[non_human_motion_mask])

            fg_mask = dynamic_msk & conf_mask & gradient_mask #& ~non_human_motion_mask
            bg_mask = ~dynamic_msk & conf_mask & gradient_mask #& ~non_human_motion_mask
            bg_points.append(points[bg_mask][::bg_pc_downsample_factor])
            bg_colors.append(colors[bg_mask][::bg_pc_downsample_factor])
            points = points[fg_mask]
            colors = colors[fg_mask]

        # Always create the handle, but set initial visibility based on the checkbox
        points = points @ rot_180
        fg_points_handles.append(server.scene.add_point_cloud(
            f"/t{t}/pts3d",
            points=points,
            colors=colors,
            point_size=0.01,
            visible=True, # Set initial visibility
        ))
        # TEMP
        # fg_points_handles[t].visible = False    

        # Visualize the camera
        camera = world_env[frame_name]['cam2world']
        camera[:3, :3] = rot_180 @ camera[:3, :3] 
        camera[:3, 3] = camera[:3, 3] @ rot_180
        
        # rotation matrix to quaternion
        quat = R.from_matrix(camera[:3, :3]).as_quat()
        # xyzw to wxyz
        quat = np.concatenate([quat[3:], quat[:3]])
        # translation vector
        trans = camera[:3, 3]

        # add camera
        cam_handle = server.scene.add_frame(
            f"/t{t}/cam",
            wxyz=quat,
            position=trans,
            show_axes=True,
            axes_length=0.1,
            axes_radius=0.01,
        )
        cam_handles.append(cam_handle)
        # TEMP
        # cam_handle.visible = False

        # add human
        if smplx_vertices_dict is not None:
            if frame_name not in smplx_vertices_dict:
                print(f"[DEBUG] No SMPLX data for frame: {frame_name}")
            else:
                for person_id in smplx_vertices_dict[frame_name].keys():
                    vertices = smplx_vertices_dict[frame_name][person_id] * world_scale_factor
                    vertices = vertices @ rot_180       

                    if contact_estimation is not None and frame_name in contact_estimation.keys() and person_id in contact_estimation[frame_name].keys():
                        frame_contact_dict = contact_estimation[frame_name][person_id]
                        frame_left_foot_contact = frame_contact_dict['left_foot_contact']
                        frame_right_foot_contact = frame_contact_dict['right_foot_contact']
                        left_foot_vert_ids = frame_contact_dict['left_foot_vert_ids']
                        right_foot_vert_ids = frame_contact_dict['right_foot_vert_ids']
                        vertices_color = np.zeros_like(vertices)
                        vertices_color[:] = get_color(person_id)

                        # if frame_left_foot_contact:
                        #     vertices_color[left_foot_vert_ids] = np.array([0., 255., 0.])
                        # if frame_right_foot_contact:
                        #     vertices_color[right_foot_vert_ids] = np.array([0., 255., 0.])

                        pred_mesh = trimesh.Trimesh(vertices=vertices, faces=smplx_faces, process=False)
                        pred_mesh.visual.vertex_colors = vertices_color.astype(np.uint8)
                        smplx_handle = server.scene.add_mesh_trimesh(
                            f"/t{t}/smplx_mesh_{person_id}",
                            mesh=pred_mesh,
                        )
                        smplx_handles.append(smplx_handle)
                    else:
                        smplx_handle = server.scene.add_mesh_simple(
                            f"/t{t}/smplx_mesh_{person_id}",
                            vertices=vertices,
                            faces=smplx_faces,
                            flat_shading=False,
                            wireframe=False,
                            color=get_color(person_id),
                        )
                        smplx_handles.append(smplx_handle)


        if smplx_joints_3d_in_world is not None:  # Changed from smpl_joints_3d_in_world
            for person_id in smplx_joints_3d_in_world[frame_name].keys():
                joints3d_with_conf = smplx_joints_3d_in_world[frame_name][person_id] # (J, 4)
                if joints3d_with_conf.shape[0] > 0:
                    joints3d = joints3d_with_conf[:, :3] @ rot_180

                    # only visualize the joints with conf_thr_for_joints
                    joints3d = joints3d[joints3d_with_conf[:, 3] >= init_conf_thr_for_joints].copy()
                    if joints3d.shape[0] > 0:
                        smplx_joints_handles.append(server.scene.add_point_cloud(
                            f"/t{t}/joints3d_{person_id}",
                            points=joints3d * world_scale_factor,
                            colors=np.array([[255., 0, 0]] * joints3d.shape[0]),
                            point_size=0.05,
                            point_shape='circle'
                        ))

                    else:
                        smplx_joints_handles.append(server.scene.add_point_cloud(
                            f"/t{t}/joints3d_{person_id}",
                            points=np.zeros((1, 3)) * world_scale_factor,
                            colors=np.array([[255., 0, 0]] * 1),
                            point_size=0.05,
                            point_shape='circle'
                        ))
                    

    if len(bg_points) > 0:
        bg_points = np.concatenate(bg_points)
        bg_colors = np.concatenate(bg_colors)
        bg_points = bg_points @ rot_180
        bg_points_handle = server.scene.add_point_cloud(
            f"/bg/pts3d",
            points=bg_points,
            colors=bg_colors,
            point_size=0.005,
        )   
    

    # Add playback UI.
    with server.gui.add_folder("Playback"):
        gui_timestep = server.gui.add_slider(
            "Timestep",
            min=0,
            max=timesteps - 1,
            step=1,
            initial_value=0,
            disabled=True,
        )
        gui_next_frame = server.gui.add_button("Next Frame", disabled=True)
        gui_prev_frame = server.gui.add_button("Prev Frame", disabled=True)
        gui_playing = server.gui.add_checkbox("Playing", True)
        gui_framerate = server.gui.add_slider(
            "FPS", min=1, max=60, step=0.1, initial_value=60
        )
        gui_framerate_options = server.gui.add_button_group(
            "FPS options", ("10", "20", "30", "60")
        )
        gui_record = server.gui.add_button("Record 3D Video (.viser)")

    # Add confidence threshold slider
    gui_gradient_threshold_for_points = server.gui.add_number(
        "Gradient Thr for points <=", initial_value=init_gradient_thr, min=0.0, max=0.5, step=0.002
    )
    gui_confidence_threshold_for_joints = server.gui.add_number(
        "Confidence Thr for joints <=", initial_value=init_conf_thr_for_joints, min=init_conf_thr_for_joints, max=1.0, step=0.05
    )
    gui_show_fg_points = server.gui.add_checkbox("Show FG Points", initial_value=True)


    def update_visualization(_) -> None:
        bg_points = []
        bg_colors = []
        
        for t, frame_name in enumerate(world_env.keys()):
            # Visualize the pointcloud of environment
            pts3d = world_env[frame_name]['pts3d']
            if pts3d.ndim == 3:
                pts3d = pts3d.reshape(-1, 3)

            # no masking
            points = pts3d.copy()
            colors = world_env[frame_name]['rgbimg'].reshape(-1, 3).copy()

            # confidence threshold
            conf_mask = world_env[frame_name]['conf'].flatten() >= 0

            # gradient threshold
            depths = world_env[frame_name]['depths']
            dy, dx = np.gradient(depths)
            gradient_magnitude = np.sqrt(dx**2 + dy**2)
            gradient_mask = gradient_magnitude < gui_gradient_threshold_for_points.value
            gradient_mask = gradient_mask.flatten()

            if world_env[frame_name].get('dynamic_msk', None) is not None:
                # non_human_motion_mask = world_env[frame_name]['non_human_motion_mask'].flatten()

                dynamic_msk = world_env[frame_name]['dynamic_msk'].astype(np.uint8)
                kernel_size = 20
                kernel = np.ones((kernel_size, kernel_size),np.uint8)
                dynamic_msk = cv2.dilate(dynamic_msk, kernel, iterations=1).flatten() > 0
                fg_mask = dynamic_msk & conf_mask & gradient_mask #& ~non_human_motion_mask
                bg_mask = ~dynamic_msk & conf_mask & gradient_mask #& ~non_human_motion_mask
                bg_points.append(points[bg_mask])
                bg_colors.append(colors[bg_mask])
                points = points[fg_mask]
                colors = colors[fg_mask]

            # Always update points and colors. Visibility is handled by the checkbox callback.
            points = points @ rot_180
            fg_points_handles[t].points = points
            fg_points_handles[t].colors = colors
            

            if smplx_joints_3d_in_world is not None:
                for person_id in smplx_joints_3d_in_world[frame_name].keys():
                    joints3d_with_conf = smplx_joints_3d_in_world[frame_name][person_id] # (J, 4)
                    if joints3d_with_conf.shape[0] > 0:
                        joints3d = joints3d_with_conf[:, :3] @ rot_180

                        # only visualize the joints with conf_thr_for_joints
                        joints3d = joints3d[joints3d_with_conf[:, 3] >= gui_confidence_threshold_for_joints.value].copy()
                        
                        if joints3d.shape[0] > 0:
                            smplx_joints_handles[t].points = joints3d * world_scale_factor
                            smplx_joints_handles[t].colors = np.array([[255., 0, 0]] * joints3d.shape[0])
                            smplx_joints_handles[t].point_size = 0.1
                        else:
                            smplx_joints_handles[t].points = np.zeros((1, 3)) * world_scale_factor
                            smplx_joints_handles[t].colors = np.array([[255., 0, 0]] * 1)
                            smplx_joints_handles[t].point_size = 0.1

                        # server.scene.add_point_cloud(
                        #     f"/t{t}/joints3d_{person_id}",
                        #     points=joints3d,
                        #     colors=np.array([[255., 0, 0]] * joints3d.shape[0]),
                        #     point_size=0.1,
                        # )


        if len(bg_points) > 0:
            bg_points = np.concatenate(bg_points)
            bg_colors = np.concatenate(bg_colors)
            bg_points = bg_points @ rot_180
            bg_points_handle.points = bg_points
            bg_points_handle.colors = bg_colors
            bg_points_handle.point_size = 0.005

        print(f"update: gradient_thr_for_points={gui_gradient_threshold_for_points.value}, confidence_thr_for_joints={gui_confidence_threshold_for_joints.value}")
    
    # Register the update function for both GUI elements
    gui_gradient_threshold_for_points.on_update(update_visualization)
    gui_confidence_threshold_for_joints.on_update(update_visualization)

    # Callback to toggle FG points visibility
    @gui_show_fg_points.on_update
    def _(_) -> None:
        with server.atomic():
            for handle in fg_points_handles:
                handle.visible = gui_show_fg_points.value
        server.flush()

    # Frame step buttons.
    @gui_next_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value + 1) % timesteps

    @gui_prev_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value - 1) % timesteps

    # Disable frame controls when we're playing.
    @gui_playing.on_update
    def _(_) -> None:
        gui_timestep.disabled = gui_playing.value
        gui_next_frame.disabled = gui_playing.value
        gui_prev_frame.disabled = gui_playing.value

    # Set the framerate when we click one of the options.
    @gui_framerate_options.on_click
    def _(_) -> None:
        gui_framerate.value = int(gui_framerate_options.value)

    prev_timestep = gui_timestep.value

    # Toggle frame visibility when the timestep slider changes.
    @gui_timestep.on_update
    def _(_) -> None:
        nonlocal prev_timestep
        nonlocal gui_play_camera_to_follow
        current_timestep = gui_timestep.value
        with server.atomic():
            frame_nodes[current_timestep].visible = True
            frame_nodes[prev_timestep].visible = False
        

        if gui_play_camera_to_follow is not None and gui_play_camera_to_follow.value:
            cam_handles[current_timestep].visible = False
            cam_handles[prev_timestep].visible = False
        else:
            cam_handles[current_timestep].visible = True
            cam_handles[prev_timestep].visible = True
            
        prev_timestep = current_timestep
        server.flush()  # Optional!

    # add transform controls, initialize the location with the first two cameras
    control0 = server.scene.add_transform_controls(
        "/controls/0",
        position=cam_handles[0].position,
        scale=0.3,
        visible=False,
    )
    control1 = server.scene.add_transform_controls(
        "/controls/1",
        position=cam_handles[0].position + np.array([0, 0, 1.5]),
        scale=0.3,
        visible=False,
    )
    distance_text = server.gui.add_text("Distance", initial_value="Distance: 0")

    # add button to hide or show control points
    gui_show_controls = server.gui.add_checkbox("Show Controls", initial_value=False)
    @gui_show_controls.on_update
    def _(_) -> None:
        control0.visible = gui_show_controls.value
        control1.visible = gui_show_controls.value

    def update_distance():
        distance = np.linalg.norm(control0.position - control1.position)
        distance_text.value = f"Distance: {distance:.2f}"

        server.scene.add_spline_catmull_rom(
            "/controls/line",
            np.stack([control0.position, control1.position], axis=0),
            color=(255, 0, 0),
        )

    control0.on_update(lambda _: update_distance())
    control1.on_update(lambda _: update_distance())

    # import pdb; pdb.set_trace()


    # if len(smplx_handles) > 0 or len(smplx_joints_handles) > 0:
    #     try:
    #         if len(smplx_handles) > 0:
    #             target_positions = np.array([smplx_handles[i].vertices.mean(axis=0) for i in range(timesteps)])
    #         else:
    #             target_positions = np.array([smplx_joints_handles[i].points.mean(axis=0) for i in range(timesteps)])

    #         import viser_camera_util
    #         # Set up camera to follow the target position
    #         stop_camera_follow, resume_camera_follow = viser_camera_util.setup_camera_follow(
    #             server=server,
    #             slider=gui_timestep,
    #             target_positions=target_positions,
    #             camera_positions=np.array([cam_handles[i].position for i in range(timesteps)]),
    #             camera_distance=3.0,  # Adjust based on your scene scale
    #             camera_height=2.0,    # Adjust based on your scene scale
    #             camera_angle=-30.0,   # Look down at 30 degrees
    #             up_direction=(0.0, 1.0, 0.0),
    #             fov=45.0
    #         )
    #     except Exception as e:
    #         print(f"Error setting up camera follow: {e}, but ok. just no camera follow.")
    #         stop_camera_follow = None
    #         resume_camera_follow = None
    # else:
    stop_camera_follow = None
    resume_camera_follow = None

    # add button to stop or resume camera following
    if stop_camera_follow is not None and resume_camera_follow is not None:
        gui_play_camera_to_follow = server.gui.add_checkbox("Play Camera to Follow", initial_value=True)
        @gui_play_camera_to_follow.on_update
        def _(_) -> None:
            if gui_play_camera_to_follow.value:
                resume_camera_follow()
            else:
                stop_camera_follow()
    else:
        gui_play_camera_to_follow = None

    def record_scene():
        print("[Record] Starting 3D scene recording...")
        serializer = server.get_scene_serializer()
        # Save current playback state
        prev_playing = gui_playing.value
        gui_playing.value = False
        prev_timestep = gui_timestep.value
        try:
            for t in range(timesteps):
                gui_timestep.value = t
                # Wait for the UI to update the scene
                time.sleep(0.05)  # Give time for scene update (tune if needed)
                serializer.insert_sleep(1.0 / gui_framerate.value)
            data = serializer.serialize()
            Path("recording.viser").write_bytes(data)
            print("[Record] 3D scene recording saved to recording.viser")
        except Exception as e:
            print(f"Error writing recording: {e}")
        finally:
            gui_timestep.value = prev_timestep
            gui_playing.value = prev_playing

    @gui_record.on_click
    def _(_) -> None:
        record_scene()  # No threading

    # Playback update loop.
    prev_timestep = gui_timestep.value
    while True:
        if gui_playing.value:
            gui_timestep.value = (gui_timestep.value + 1) % timesteps

        time.sleep(1.0 / gui_framerate.value)

def axis_angle_to_quaternion_batch(axis_angles: np.ndarray) -> np.ndarray:
    """Convert a batch of axis-angle rotations to quaternions (w, x, y, z).

    Args:
        axis_angles: Array of shape (..., 3) containing axis-angle vectors.
    Returns:
        Array with shape (..., 4) containing quaternions in wxyz order.
    """
    axis_angles = np.asarray(axis_angles)
    if axis_angles.size == 0:
        return np.zeros((*axis_angles.shape[:-1], 4), dtype=axis_angles.dtype)
    rot = R.from_rotvec(axis_angles.reshape(-1, 3))  # xyzw order
    quat_xyzw = rot.as_quat().reshape(*axis_angles.shape[:-1], 4)  # (..., 4)
    # Re-order to wxyz expected by SMPL-X implementation
    quat_wxyz = np.concatenate([quat_xyzw[..., 3:4], quat_xyzw[..., :3]], axis=-1)
    return quat_wxyz


def conv_mano_to_smplx_hand_pose(hand_pose_aa: np.ndarray) -> np.ndarray:
    """Convert MANO hand pose (axis-angle) to SMPL-X axis-angle.

    Currently this function performs an identity mapping but is kept
    for future adjustments (e.g. left-hand mirroring). The signature
    mirrors helper utilities found in other scripts in the repository.
    """
    return hand_pose_aa
    

def main(
        world_env_path: str, 
        gender: str = 'male', 
        bg_pc_downsample_factor: int = 4,
        data_dir_postfix: str = '',
        mano_input: Optional[str] = None,
):
    with h5py.File(world_env_path, 'r') as f:
        world_env_and_human = load_dict_from_hdf5(f)
        
    # print(f" world_env_and_human: {world_env_and_human['person_frame_info_list']['1']}")

    world_env = world_env_and_human['our_pred_world_cameras_and_structure']
    human_params_in_world = world_env_and_human['our_pred_humans_smplx_params']
    person_frame_info_list = world_env_and_human['person_frame_info_list']

    # Load JAX SMPL-X models
    smplx_batch_layer_dict = {}
    for person_id in human_params_in_world.keys():
        smplx_batch_layer_dict[person_id] = SmplxModel.load(Path('./assets/body_models/smplx/SMPLX_MALE.pkl'))

    human_verts_in_world_dict = {}
    human_joints_in_world_dict = {}
    
    use_mano = mano_input is not None and osp.exists(mano_input)

    for person_id in human_params_in_world.keys():
        params = human_params_in_world[person_id]
        num_frames = params['body_pose'].shape[0]

        # Convert numpy arrays to JAX arrays
        smplx_betas = jnp.array(params['betas'])
        if smplx_betas.ndim == 1:
            smplx_betas = jnp.tile(smplx_betas, (num_frames, 1))

        # Expression
        expression = None
        if 'expression' in params:
            expression = jnp.array(params['expression'])
            if expression.ndim == 1:
                expression = jnp.tile(expression, (num_frames, 1))

        # Convert pose parameters to JAX arrays
        body_pose = jnp.array(params['body_pose'])
        global_orient = jnp.array(params['global_orient'])
        root_transl = jnp.array(params['root_transl'])
        if root_transl.ndim == 3 and root_transl.shape[1] == 1: # handle the case when root_transl is (num_frames, 1, 3) so we don't get a concatination error below
            root_transl = root_transl.squeeze(1)

        # Convert body_pose to quaternion (expects (..., 21, 3, 3) -> (..., 21, 4))
        if body_pose.shape[-2:] == (3, 3):
            if body_pose.shape[1] == 23:
                # SMPL input, cut to 21 for SMPL-X
                body_pose = body_pose[:, :21, :, :]
            body_pose_quats = rotation_matrix_to_quaternion_batch(body_pose)  # (num_frames, 21, 4)
        else:
            raise ValueError(f"Unexpected body_pose shape: {body_pose.shape}")

        # Convert global_orient to quaternion (expects (..., 3, 3) -> (..., 4))
        if global_orient.shape[-2:] == (3, 3):
            global_orient_quats = rotation_matrix_to_quaternion_batch(global_orient.reshape(num_frames, 3, 3))
        else:
            raise ValueError(f"Unexpected global_orient shape: {global_orient.shape}")

        # Hand poses (if available, else use identity)
        left_hand_pose_quats = None
        right_hand_pose_quats = None
        jaw_pose_quats = None
        if 'left_hand_pose' in params:
            print("detected left_hand_pose")
            lhp = jnp.array(params['left_hand_pose'])
            if lhp.shape[-2:] == (3, 3):
                left_hand_pose_quats = rotation_matrix_to_quaternion_batch(lhp)
        if 'right_hand_pose' in params:
            print("detected right_hand_pose")
            rhp = jnp.array(params['right_hand_pose'])
            if rhp.shape[-2:] == (3, 3):
                right_hand_pose_quats = rotation_matrix_to_quaternion_batch(rhp)
        if 'jaw_pose' in params:
            print("detected jaw_pose")
            jp = jnp.array(params['jaw_pose'])
            if jp.shape[-2:] == (3, 3):
                jaw_pose_quats = rotation_matrix_to_quaternion_batch(jp)

        # Initialize with identity if still None
        identity_quat = np.array([1.0, 0.0, 0.0, 0.0])
        if right_hand_pose_quats is None:
            right_hand_pose_quats = np.tile(identity_quat, (num_frames, 15, 1))
        else:
            right_hand_pose_quats = np.array(right_hand_pose_quats)
        if left_hand_pose_quats is None:
            left_hand_pose_quats = np.tile(identity_quat, (num_frames, 15, 1))
        else:
            left_hand_pose_quats = np.array(left_hand_pose_quats)
        if jaw_pose_quats is None:
            jaw_pose_quats = np.tile(identity_quat, (num_frames, 3, 1))
        else:
            jaw_pose_quats = np.array(jaw_pose_quats)

        # If MANO data is provided, override hand poses per frame
        if use_mano:
            for idx, frame_name in enumerate(person_frame_info_list[person_id]):
                frame_str = frame_name.item() if hasattr(frame_name, 'item') else str(frame_name)
                digits = re.findall(r'\d+', frame_str)
                if len(digits) == 0:
                    continue
                frame_idx_int = int(digits[-1])
                mano_file_path = osp.join(mano_input, f"mano_{frame_idx_int:05d}.pkl")
                if not osp.exists(mano_file_path):
                    continue
                try:
                    with open(mano_file_path, 'rb') as f:
                        mano_data = pickle.load(f)
                except Exception as e:
                    print(f"Failed to load {mano_file_path}: {e}")
                    continue

                # person_id can be str or int inside the pickle
                if person_id in mano_data:
                    mano_person_data = mano_data[person_id]
                elif str(person_id) in mano_data:
                    mano_person_data = mano_data[str(person_id)]
                elif int(person_id) in mano_data:
                    mano_person_data = mano_data[int(person_id)]
                else:
                    continue

                # Right hand
                if mano_person_data.get('right_hand') is not None and mano_person_data['right_hand'] is not None:
                    rh_aa = mano_person_data['right_hand']['hand_pose']  # (15,3)
                    rh_aa = conv_mano_to_smplx_hand_pose(rh_aa)
                    rh_quat = axis_angle_to_quaternion_batch(rh_aa)
                    right_hand_pose_quats[idx] = rh_quat

                # Left hand
                if mano_person_data.get('left_hand') is not None and mano_person_data['left_hand'] is not None:
                    lh_aa = mano_person_data['left_hand']['hand_pose']  # (15,3)
                    lh_aa = conv_mano_to_smplx_hand_pose(lh_aa)
                    lh_quat = axis_angle_to_quaternion_batch(lh_aa)
                    left_hand_pose_quats[idx] = lh_quat

        # Compose root transforms: [qw, qx, qy, qz, tx, ty, tz]
        T_world_root_batch = jnp.concatenate([
            global_orient_quats,  # (num_frames, 4)
            root_transl           # (num_frames, 3)
        ], axis=-1)  # (num_frames, 7)

        # Apply shape and expression
        shaped_model = smplx_batch_layer_dict[person_id].with_shape(
            betas=smplx_betas,
            expression=expression if expression is not None else None
        )

        # Process all frames
        frame_verts = []
        frame_joints = []
        for frame_idx in range(num_frames):
            posed_model = shaped_model.with_pose_full(
                T_world_root=T_world_root_batch[frame_idx],
                body_pose=body_pose_quats[frame_idx],
                left_hand_pose=left_hand_pose_quats[frame_idx] if left_hand_pose_quats is not None else None,
                right_hand_pose=right_hand_pose_quats[frame_idx] if right_hand_pose_quats is not None else None,
                jaw_pose=jaw_pose_quats[frame_idx] if jaw_pose_quats is not None else None,
            )
            mesh = posed_model.lbs()
            frame_verts.append(np.array(mesh.verts))
            # Use the first 21 joints (body) for visualization if needed
            frame_joints.append(np.array(posed_model.Ts_world_joint[..., 4:7]))

        human_verts_in_world_dict[person_id] = np.stack(frame_verts, axis=0)
        human_joints_in_world_dict[person_id] = np.stack(frame_joints, axis=0)

    # Transform to frame-based dictionary
    human_verts_in_world_dict_transformed = defaultdict(dict)
    human_joints_in_world_dict_transformed = defaultdict(dict)
    for person_id in human_params_in_world.keys():
        # print(f" person frame info list: {person_frame_info_list[person_id]}")
        for idx, frame_name in enumerate(person_frame_info_list[person_id]):
            frame_name = frame_name.item() if hasattr(frame_name, 'item') else frame_name
            human_verts_in_world_dict_transformed[frame_name][person_id] = human_verts_in_world_dict[person_id][idx]
            human_joints_in_world_dict_transformed[frame_name][person_id] = human_joints_in_world_dict[person_id][idx]

    # Contact estimation loading (unchanged)
    video_name = osp.basename(world_env_path).split('_cam')[0].split('_results_')[1]
    contact_dir = osp.join(osp.dirname(world_env_path), '..', f'input_contacts{data_dir_postfix}', video_name, 'cam01')

    if osp.exists(contact_dir):
        contact_estimation = {}
        for frame_name in world_env.keys():
            if osp.exists(osp.join(contact_dir, f'{frame_name}.pkl')):
                with open(osp.join(contact_dir, f'{frame_name}.pkl'), 'rb') as f:
                    contact_estimation[frame_name] = pickle.load(f)

        if len(contact_estimation) == 0:
            pred_contact_dict = None
        else:
            pred_contact_dict = defaultdict(dict)
            smpl_vert_seg_path = "./assets/body_models/smpl/smpl_vert_segmentation.json"
            with open(smpl_vert_seg_path, 'r') as f:
                smpl_vert_seg = json.load(f)
            left_foot_vert_ids = np.array(smpl_vert_seg['leftFoot'], dtype=np.int32)
            right_foot_vert_ids = np.array(smpl_vert_seg['rightFoot'], dtype=np.int32)
            
            for i, img_name in enumerate(sorted(contact_estimation.keys())):
                frame_contact_dict = contact_estimation[img_name]
                for person_id in human_params_in_world.keys():
                    if int(person_id) not in frame_contact_dict.keys():
                        continue
                    frame_contact_dict[int(person_id)]['left_foot_vert_ids'] = left_foot_vert_ids    
                    frame_contact_dict[int(person_id)]['right_foot_vert_ids'] = right_foot_vert_ids
                    pred_contact_dict[img_name][person_id] = frame_contact_dict[int(person_id)]
    else:
        pred_contact_dict = None

    # Visualization
    show_env_dynamic_human_in_viser(
        world_env=world_env, 
        world_scale_factor=1., 
        smplx_joints_3d_in_world=None, 
        smplx_vertices_dict=human_verts_in_world_dict_transformed, 
        smplx_faces=np.array(smplx_batch_layer_dict[person_id].faces),  # Convert to numpy for visualization
        bg_pc_downsample_factor=bg_pc_downsample_factor, 
        contact_estimation=pred_contact_dict
    )

if __name__ == '__main__':
    tyro.cli(main)
