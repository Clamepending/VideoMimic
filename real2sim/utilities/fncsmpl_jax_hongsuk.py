"""SMPL model, implemented in JAX.

Very little of it is specific to SMPL. This could very easily be adapted for other models in SMPL family.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence, cast, Optional

import jax
import jax_dataclasses as jdc
import jaxlie
import numpy as onp
from einops import einsum
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

class Struct(object):
    def __init__(self, **kwargs):
        for key, val in kwargs.items():
            setattr(self, key, val)

@jdc.pytree_dataclass
class SmplModel:
    """The SMPL human body model."""

    faces: Int[Array, "faces 3"]
    """Vertex indices for mesh faces."""
    J_regressor: Float[Array, "joints+1 verts"]
    """Linear map from vertex to joint positions.
    23+1 body joints """
    parent_indices: Int[Array, "joints"]
    """Defines kinematic tree. Index of -1 signifies that a joint is defined
    relative to the root."""
    weights: Float[Array, "verts joints+1"]
    """LBS weights."""
    posedirs: Float[Array, "verts 3 joints*9"]
    """Pose blend shape bases."""
    v_template: Float[Array, "verts 3"]
    """Canonical mesh verts."""
    shapedirs: Float[Array, "verts 3 n_betas"]
    """Shape bases."""

    @staticmethod
    def load(pickle_path: Path) -> SmplModel:
        # smpl_params: dict[str, onp.ndarray] = onp.load(npz_path, allow_pickle=True)

        with open(pickle_path, 'rb') as smpl_file:
            # smpl_params = Struct(**pickle.load(smpl_file, encoding='latin1'))
            smpl_params = pickle.load(smpl_file, encoding='latin1')

        # assert smpl_params["bs_style"].item() == b"lbs"
        # assert smpl_params["bs_type"].item() == b"lrotmin"
        valid_keys = ["f", "J_regressor", "kintree_table", "weights", "posedirs", "v_template", "shapedirs"]
        smpl_params["shapedirs"] = onp.array(smpl_params["shapedirs"], dtype=onp.float32)
        smpl_params["J_regressor"] = onp.array(smpl_params["J_regressor"].toarray(), dtype=onp.float32)
        
        smpl_params = {k: _normalize_dtype(v) for k, v in smpl_params.items() if k in valid_keys}

        return SmplModel(
            faces=jnp.array(smpl_params["f"]),
            J_regressor=jnp.array(smpl_params["J_regressor"]),
            parent_indices=jnp.array(smpl_params["kintree_table"][0][1:] - 1),
            weights=jnp.array(smpl_params["weights"]),
            posedirs=jnp.array(smpl_params["posedirs"]),
            v_template=jnp.array(smpl_params["v_template"]),
            shapedirs=jnp.array(smpl_params["shapedirs"]),
        )

    def with_shape(
        self, betas: Float[Array | onp.ndarray, "... n_betas"]
    ) -> SmplShaped:
        """Compute a new body model, with betas applied. betas vector should
        have shape up to (10,)."""
        num_betas = betas.shape[-1]
        assert num_betas <= 10
        verts_with_shape = self.v_template + einsum(
            self.shapedirs[:, :, :num_betas],
            betas,
            "verts xyz beta, ... beta -> ... verts xyz",
        )
        root_and_joints_pred = einsum(
            self.J_regressor,
            verts_with_shape,
            "joints verts, ... verts xyz -> ... joints xyz",
        )
        root_offset = root_and_joints_pred[..., 0:1, :]
        return SmplShaped(
            body_model=self,
            verts_zero=verts_with_shape - root_offset,
            joints_zero=root_and_joints_pred[..., 1:, :] - root_offset,
            t_parent_joint=root_and_joints_pred[..., 1:, :]
            - root_and_joints_pred[..., self.parent_indices + 1, :],
        )


@jdc.pytree_dataclass
class SmplShaped:
    """The SMPL body model with a body shape applied."""

    body_model: SmplModel
    verts_zero: Float[Array, "verts 3"]
    """Vertices of shaped body _relative to the root joint_ at the zero
    configuration."""
    joints_zero: Float[Array, "joints 3"]
    """Joints of shaped body _relative to the root joint_ at the zero
    configuration."""
    t_parent_joint: Float[Array, "joints 3"]
    """Position of each shaped body joint relative to its parent. Does not
    include root."""

    def with_pose_decomposed(
        self,
        T_world_root: Float[Array | onp.ndarray, "7"],
        body_quats: Float[Array | onp.ndarray, "23 4"],
    ) -> SmplShapedAndPosed:
        """Pose our SMPL body model. Returns a set of joint and vertex outputs."""

        local_quats = broadcasting_cat(
            cast(list[jax.Array], [body_quats]),
            axis=0,
        )
        assert local_quats.shape[-2:] == (23, 4)
        return self.with_pose(T_world_root, local_quats)

    def with_pose(
        self,
        T_world_root: Float[Array | onp.ndarray, "... 7"],
        local_quats: Float[Array | onp.ndarray, "... num_joints 4"],
    ) -> SmplShapedAndPosed:
        """Pose our SMPL body model. Returns a set of joint and vertex outputs."""

        # Forward kinematics.
        # assert local_quats.shape == (23, 4), local_quats.shape
        parent_indices = self.body_model.parent_indices
        (num_joints,) = parent_indices.shape[-1:]
        num_active_joints, _ = local_quats.shape[-2:]
        assert local_quats.shape[-1] == 4
        assert num_active_joints <= num_joints
        assert self.t_parent_joint.shape[-2:] == (num_joints, 3)

        # Get relative transforms.
        Ts_parent_child = broadcasting_cat(
            [local_quats, self.t_parent_joint[..., :num_active_joints, :]], axis=-1
        )
        assert Ts_parent_child.shape[-2:] == (num_active_joints, 7)

        # Compute one joint at a time.
        def compute_joint(i: int, Ts_world_joint: Array) -> Array:
            T_world_parent = jnp.where(
                parent_indices[i] == -1,
                T_world_root,
                Ts_world_joint[..., parent_indices[i], :],
            )
            return Ts_world_joint.at[..., i, :].set(
                (
                    jaxlie.SE3(T_world_parent) @ jaxlie.SE3(Ts_parent_child[..., i, :])
                ).wxyz_xyz
            )

        Ts_world_joint = jax.lax.fori_loop(
            lower=0,
            upper=num_joints,
            body_fun=compute_joint,
            init_val=jnp.zeros_like(Ts_parent_child),
        )
        assert Ts_world_joint.shape[-2:] == (num_active_joints, 7)

        return SmplShapedAndPosed(
            shaped_model=self,
            T_world_root=T_world_root,  # type: ignore
            local_quats=local_quats,  # type: ignore
            Ts_world_joint=Ts_world_joint,
        )

    def get_T_head_cpf(self) -> Float[Array, "7"]:
        """Get the central pupil frame with respect to the head (joint 14). This
        assumes that we're using the SMPL model."""

        assert self.verts_zero.shape[-2:] == (6890, 3), "Not using SMPL model!"
        right_eye = (
            self.verts_zero[..., 6260, :] + self.verts_zero[..., 6262, :]
        ) / 2.0
        left_eye = (self.verts_zero[..., 2800, :] + self.verts_zero[..., 2802, :]) / 2.0

        # CPF is between the two eyes.
        cpf_pos_wrt_head = (right_eye + left_eye) / 2.0 - self.joints_zero[..., 14, :]

        return broadcasting_cat([jaxlie.SO3.identity().wxyz, cpf_pos_wrt_head], axis=-1)


@jdc.pytree_dataclass
class SmplShapedAndPosed:
    shaped_model: SmplShaped
    """Underlying shaped body model."""

    T_world_root: Float[Array, "*#batch 7"]
    """Root coordinate frame."""

    local_quats: Float[Array, "*#batch joints 4"]
    """Local joint orientations."""

    Ts_world_joint: Float[Array, "joints 7"]
    """Absolute transform for each joint. Does not include the root."""

    def with_new_T_world_root(
        self, T_world_root: Float[Array, "*#batch 7"]
    ) -> SmplShapedAndPosed:
        return SmplShapedAndPosed(
            shaped_model=self.shaped_model,
            T_world_root=T_world_root,
            local_quats=self.local_quats,
            Ts_world_joint=(
                jaxlie.SE3(T_world_root[..., None, :])
                @ jaxlie.SE3(self.T_world_root[..., None, :]).inverse()
                @ jaxlie.SE3(self.Ts_world_joint)
            ).parameters(),
        )

    def lbs(self) -> SmplMesh:
        assert (
            self.local_quats.shape[0]
            == self.shaped_model.body_model.parent_indices.shape[0]
        ), "It looks like only a partial set of joint rotations was passed into `with_pose()`. We need all of them for LBS."

        # Linear blend skinning with a pose blend shape.
        verts_with_blend = self.shaped_model.verts_zero + einsum(
            self.shaped_model.body_model.posedirs,
            (jaxlie.SO3(self.local_quats).as_matrix() - jnp.eye(3)).flatten(),
            "verts j joints_times_9, ... joints_times_9 -> ... verts j",
        )
        # Build joints array with root prepend and broadcast batch dims
        root = jnp.zeros(self.shaped_model.joints_zero.shape[:-2] + (1, 3), dtype=self.shaped_model.joints_zero.dtype)
        joints = jnp.concatenate([root, self.shaped_model.joints_zero], axis=-2)  # (..., joints_p1, 3)

        # Vertex offsets w.r.t. each joint (homogeneous coordinates later)
        verts_minus_joints = verts_with_blend[..., :, None, :] - joints[..., None, :, :]  # (..., verts, joints_p1, 3)
        # Pad a 1 to make homogeneous coord dimension = 4
        pad_width = ((0, 0),) * (verts_minus_joints.ndim - 1) + ((0, 1),)
        verts_homo = jnp.pad(verts_minus_joints, pad_width, constant_values=1.0)

        verts_transformed = einsum(
            broadcasting_cat(
                [
                    jaxlie.SE3(self.T_world_root).as_matrix()[..., None, :3, :],  # (..., 1, 3, 4)
                    jaxlie.SE3(self.Ts_world_joint).as_matrix()[..., :3, :],       # (..., joints, 3, 4)
                ],
                axis=-3,  # concatenate along the joints axis
            ),
            self.shaped_model.body_model.weights,
            verts_homo,
            "... joints_p1 i j, ... verts joints_p1, ... verts joints_p1 j -> ... verts i",
        )

        return SmplMesh(
            posed_model=self,
            verts=verts_transformed,
            faces=self.shaped_model.body_model.faces,
        )


@jdc.pytree_dataclass
class SmplMesh:
    posed_model: SmplShapedAndPosed

    verts: Float[Array, "verts 3"]
    """Vertices for mesh."""

    faces: Int[Array, "13776 3"]
    """Faces for mesh."""


def broadcasting_cat(arrays: Sequence[jax.Array | onp.ndarray], axis: int) -> jax.Array:
    """Like jnp.concatenate, but broadcasts leading axes."""
    assert len(arrays) > 0
    output_dims = max(map(lambda t: len(t.shape), arrays))
    arrays = [t.reshape((1,) * (output_dims - len(t.shape)) + t.shape) for t in arrays]
    max_sizes = [max(t.shape[i] for t in arrays) for i in range(output_dims)]
    expanded_arrays = [
        jnp.broadcast_to(
            array,
            tuple(
                array.shape[i] if i == axis % len(array.shape) else max_size
                for i, max_size in enumerate(max_sizes)
            ),
        )
        for array in arrays
    ]
    return jnp.concatenate(expanded_arrays, axis=axis)


def _normalize_dtype(v: onp.ndarray) -> onp.ndarray:
    """Normalize datatypes; all arrays should be either int32 or float32."""
    if "int" in str(v.dtype):
        return v.astype(onp.int32)
    elif "float" in str(v.dtype):
        return v.astype(onp.float32)
    else:
        return v


"""SMPL-X model extension, implemented in JAX.

Extends the SMPL implementation to support hands and facial expressions.
"""

@jdc.pytree_dataclass
class SmplxModel:
    """SMPL-X human body model with hands and facial expressions."""
    
    # Core mesh and kinematic structure
    faces: Int[Array, "faces 3"]
    """Vertex indices for mesh faces."""
    
    J_regressor: Float[Array, "joints+1 verts"]
    """Linear map from vertex to joint positions.
    21+1 body joints """
    
    parent_indices: Int[Array, "joints"]
    """Defines kinematic tree. Index of -1 signifies that a joint is defined
    relative to the root."""
    
    weights: Float[Array, "verts joints+1"]
    """LBS weights."""
    
    # Deformation components
    posedirs: Float[Array, "verts 3 joints*9"]
    """Pose blend shape bases."""
    
    v_template: Float[Array, "verts 3"]
    """Canonical mesh verts."""
    
    shapedirs: Float[Array, "verts 3 n_betas"]
    exprdirs: Optional[Float[Array, "verts 3 n_expressions"]] = None

    @staticmethod
    def load(pickle_path: Path) -> SmplxModel:
        # smpl_params: dict[str, onp.ndarray] = onp.load(npz_path, allow_pickle=True)

        with open(pickle_path, 'rb') as smpl_file:
            # smpl_params = Struct(**pickle.load(smpl_file, encoding='latin1'))
            smpl_params = pickle.load(smpl_file, encoding='latin1')

        # assert smpl_params["bs_style"].item() == b"lbs"
        # assert smpl_params["bs_type"].item() == b"lrotmin"
        valid_keys = ["f", "J_regressor", "kintree_table", "weights", "posedirs", "v_template", "shapedirs"]
        smpl_params["shapedirs"] = onp.array(smpl_params["shapedirs"], dtype=onp.float32)
        smpl_params["J_regressor"] = onp.array(smpl_params["J_regressor"], dtype=onp.float32)
        
        smpl_params = {k: _normalize_dtype(v) for k, v in smpl_params.items() if k in valid_keys}

        exprdirs = smpl_params.get("exprdirs", None)
        if exprdirs is not None:
            exprdirs = onp.array(exprdirs, dtype=onp.float32)
        return SmplxModel(
            faces=jnp.array(smpl_params["f"]),
            J_regressor=jnp.array(smpl_params["J_regressor"]),
            parent_indices=jnp.array(smpl_params["kintree_table"][0][1:] - 1),
            weights=jnp.array(smpl_params["weights"]),
            posedirs=jnp.array(smpl_params["posedirs"]),
            v_template=jnp.array(smpl_params["v_template"]),
            shapedirs=jnp.array(smpl_params["shapedirs"]),
            exprdirs=exprdirs,
        )
        

    def with_shape(
        self, 
        betas: Float[Array, "... n_betas"],
        expression: Optional[Float[Array, "... n_expressions"]] = None
    ) -> SmplxShaped:
        """Apply shape and expression parameters."""
        # Shape deformation
        num_betas = betas.shape[-1]
        assert num_betas <= 10
        verts_with_shape = self.v_template + einsum(
            self.shapedirs[:, :, :num_betas],
            betas,
            "verts xyz beta, ... beta -> ... verts xyz",
        )
        
        # Expression deformation
        verts_shaped = verts_with_shape  # default
        if expression is not None and self.exprdirs is not None:
            num_expressions = expression.shape[-1]
            verts_shaped = verts_with_shape + einsum(
                self.exprdirs[:, :, :num_expressions],
                expression,
                "verts xyz expr, ... expr -> ... verts xyz",
            )
        
        # Compute joint positions on the final shaped vertices
        root_and_joints_pred = einsum(
            self.J_regressor,
            verts_shaped,
            "joints verts, ... verts xyz -> ... joints xyz",
        )
        
        # Extract root and center everything
        root_offset = root_and_joints_pred[..., 0:1, :]
        return SmplxShaped(
            body_model=self,
            verts_zero=verts_shaped - root_offset,
            joints_zero=root_and_joints_pred[..., 1:, :] - root_offset,
            t_parent_joint=root_and_joints_pred[..., 1:, :]
            - root_and_joints_pred[..., self.parent_indices + 1, :],
        )


@jdc.pytree_dataclass
class SmplxShaped:
    """SMPL-X model with shape/expression applied."""
    
    body_model: SmplxModel
    verts_zero: Float[Array, "verts 3"]
    """Vertices of shaped body _relative to the root joint_ at the zero
    configuration."""
    joints_zero: Float[Array, "joints 3"]
    """Joints of shaped body _relative to the root joint_ at the zero
    configuration."""
    t_parent_joint: Float[Array, "joints 3"]
    """Position of each shaped body joint relative to its parent. Does not
    include root."""

    def with_pose_decomposed(
        self,
        T_world_root: Float[Array | onp.ndarray, "7"],
        body_quats: Float[Array | onp.ndarray, "54 4"],
    ) -> SmplxShapedAndPosed:
        """Pose our SMPL body model. Returns a set of joint and vertex outputs."""

        local_quats = broadcasting_cat(
            cast(list[jax.Array], [body_quats]),
            axis=0,
        )
        assert local_quats.shape[-2:] == (54, 4), local_quats.shape
        return self.with_pose(T_world_root, local_quats)
    
    def with_pose(
        self,
        T_world_root: Float[Array, "... 7"],
        local_quats: Float[Array, "... num_joints 4"],
    ) -> SmplxShapedAndPosed:
        """Apply pose with quaternion rotations."""
        
        # Forward kinematics.
        assert local_quats.shape == (54, 4), local_quats.shape
        # print(f"local_quats shape: {local_quats.shape}")
        
        parent_indices = self.body_model.parent_indices
        (num_joints,) = parent_indices.shape[-1:]
        num_active_joints, _ = local_quats.shape[-2:]
        assert local_quats.shape[-1] == 4
        assert num_active_joints <= num_joints
        assert self.t_parent_joint.shape[-2:] == (num_joints, 3)

        # Get relative transforms.
        Ts_parent_child = broadcasting_cat(
            [local_quats, self.t_parent_joint[..., :num_active_joints, :]], axis=-1
        )
        assert Ts_parent_child.shape[-2:] == (num_active_joints, 7)

        # Compute one joint at a time.
        def compute_joint(i: int, Ts_world_joint: Array) -> Array:
            T_world_parent = jnp.where(
                parent_indices[i] == -1,
                T_world_root,
                Ts_world_joint[..., parent_indices[i], :],
            )
            return Ts_world_joint.at[..., i, :].set(
                (
                    jaxlie.SE3(T_world_parent) @ jaxlie.SE3(Ts_parent_child[..., i, :])
                ).wxyz_xyz
            )

        Ts_world_joint = jax.lax.fori_loop(
            lower=0,
            upper=num_joints,
            body_fun=compute_joint,
            init_val=jnp.zeros_like(Ts_parent_child),
        )
        assert Ts_world_joint.shape[-2:] == (num_active_joints, 7)
        
        # print shapes
        # print(f"T_world_root shape: {T_world_root.shape}")
        # print(f"local_quats shape: {local_quats.shape}")
        # print(f"Ts_world_joint shape: {Ts_world_joint.shape}")

        return SmplxShapedAndPosed(
            shaped_model=self,
            T_world_root=T_world_root,  # type: ignore
            local_quats=local_quats,  # type: ignore
            Ts_world_joint=Ts_world_joint,
        )

    def with_pose_full(
        self,
        T_world_root: Float[Array, "... 7"],
        body_pose: Float[Array, "... 21 4"],
        left_hand_pose: Optional[Float[Array, "... 15 4"]] = None,
        right_hand_pose: Optional[Float[Array, "... 15 4"]] = None,
        jaw_pose: Optional[Float[Array, "... 3 4"]] = None,
    ) -> SmplxShapedAndPosed:
        """Apply full SMPL-X pose with optional hand/jaw articulation."""
        # Fast-path: if caller already supplies the *full* 54-joint quaternion stack
        #           (21 body + 3 jaw/eyes + 15 left-hand + 15 right-hand) we simply
        #           forward it directly.
        if body_pose.shape[-2] == 54:
            return self.with_pose(T_world_root, body_pose)

        # Otherwise we expect exactly the 21 body joints and will append the
        # jaw/eye and hand segments (filling missing ones with identity quats).

        batch_shape = body_pose.shape[:-2]
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0])

        def _ensure_or_identity(pose: Optional[jax.Array], num_joints: int):
            if pose is not None:
                return pose
            # Produce an (…, num_joints, 4) array of identity quaternions that
            # matches the current batch shape.
            return jnp.broadcast_to(identity_quat, batch_shape + (num_joints, 4))



        # body_pose: 21 joints
        # 0: Pelvis (root)
        # 1: Left Hip
        # 2: Right Hip
        # 3: Spine1
        # 4: Left Knee
        # 5: Right Knee
        # 6: Spine2
        # 7: Left Ankle
        # 8: Right Ankle
        # 9: Spine3
        # 10: Left Foot
        # 11: Right Foot
        # 12: Neck
        # 13: Left Collar
        # 14: Right Collar
        # 15: Head
        # 16: Left Shoulder
        # 17: Right Shoulder
        # 18: Left Elbow
        # 19: Right Elbow
        # 20: Left Wrist
        # 21: Right Wrist
        
        # jaw_pose: 3 joints
        # 0: Jaw (open/close)
        # 1: left eye rotation
        # 2: right eye rotation
                
        # left_hand_pose: 15 joints
        # 0: Left Index1 (proximal phalanx)
        # 1: Left Index2 (middle phalanx)
        # 2: Left Index3 (distal phalanx)
        # 3: Left Middle1 (proximal phalanx)
        # 4: Left Middle2 (middle phalanx)
        # 5: Left Middle3 (distal phalanx)
        # 6: Left Pinky1 (proximal phalanx)
        # 7: Left Pinky2 (middle phalanx)
        # 8: Left Pinky3 (distal phalanx)
        # 9: Left Ring1 (proximal phalanx)
        # 10: Left Ring2 (middle phalanx)
        # 11: Left Ring3 (distal phalanx)
        # 12: Left Thumb1 (proximal phalanx)
        # 13: Left Thumb2 (middle phalanx)
        # 14: Left Thumb3 (distal phalanx)
        
        # right_hand_pose: 15 joints
        # 0: Right Index1 (proximal phalanx)
        # 1: Right Index2 (middle phalanx)
        # 2: Right Index3 (distal phalanx)
        # 3: Right Middle1 (proximal phalanx)
        # 4: Right Middle2 (middle phalanx)
        # 5: Right Middle3 (distal phalanx)
        # 6: Right Pinky1 (proximal phalanx)
        # 7: Right Pinky2 (middle phalanx)
        # 8: Right Pinky3 (distal phalanx)
        # 9: Right Ring1 (proximal phalanx)
        # 10: Right Ring2 (middle phalanx)
        # 11: Right Ring3 (distal phalanx)
        # 12: Right Thumb1 (proximal phalanx)
        # 13: Right Thumb2 (middle phalanx)
        # 14: Right Thumb3 (distal phalanx)
        
        pose_parts = [body_pose,
                      _ensure_or_identity(jaw_pose, 3),
                      _ensure_or_identity(left_hand_pose, 15),
                      _ensure_or_identity(right_hand_pose, 15)]

        local_quats = jnp.concatenate(pose_parts, axis=-2)
        return self.with_pose(T_world_root, local_quats)


@jdc.pytree_dataclass
class SmplxShapedAndPosed(SmplShapedAndPosed):
    """SMPL-X model with shape and pose applied."""
    
    shaped_model: SmplxShaped
    T_world_root: Float[Array, "*#batch 7"]
    """Root coordinate frame."""

    local_quats: Float[Array, "*#batch joints 4"]
    """Local joint orientations."""

    Ts_world_joint: Float[Array, "joints 7"]
    """Absolute transform for each joint. Does not include the root."""
        
    def lbs(self) -> SmplxMesh:
        assert (
            self.local_quats.shape[0]
            == self.shaped_model.body_model.parent_indices.shape[0]
        ), "It looks like only a partial set of joint rotations was passed into `with_pose()`. We need all of them for LBS."

        # Linear blend skinning with a pose blend shape.
        verts_with_blend = self.shaped_model.verts_zero + einsum(
            self.shaped_model.body_model.posedirs,
            (jaxlie.SO3(self.local_quats).as_matrix() - jnp.eye(3)).flatten(),
            "verts j joints_times_9, ... joints_times_9 -> ... verts j",
        )
        # Build joints array with root prepend and broadcast batch dims
        root = jnp.zeros(self.shaped_model.joints_zero.shape[:-2] + (1, 3), dtype=self.shaped_model.joints_zero.dtype)
        joints = jnp.concatenate([root, self.shaped_model.joints_zero], axis=-2)  # (..., joints_p1, 3)

        # Vertex offsets w.r.t. each joint (homogeneous coordinates later)
        verts_minus_joints = verts_with_blend[..., :, None, :] - joints[..., None, :, :]  # (..., verts, joints_p1, 3)
        # Pad a 1 to make homogeneous coord dimension = 4
        pad_width = ((0, 0),) * (verts_minus_joints.ndim - 1) + ((0, 1),)
        verts_homo = jnp.pad(verts_minus_joints, pad_width, constant_values=1.0)

        verts_transformed = einsum(
            broadcasting_cat(
                [
                    jaxlie.SE3(self.T_world_root).as_matrix()[..., None, :3, :],  # (..., 1, 3, 4)
                    jaxlie.SE3(self.Ts_world_joint).as_matrix()[..., :3, :],       # (..., joints, 3, 4)
                ],
                axis=-3,  # concatenate along the joints axis
            ),
            self.shaped_model.body_model.weights,
            verts_homo,
            "... joints_p1 i j, ... verts joints_p1, ... verts joints_p1 j -> ... verts i",
        )

        return SmplxMesh(
            posed_model=self,
            verts=verts_transformed,
            faces=self.shaped_model.body_model.faces,
        )


@jdc.pytree_dataclass
class SmplxMesh:
    """Final SMPL-X mesh output."""
    
    posed_model: SmplxShapedAndPosed
    verts: Float[Array, "... verts 3"]
    faces: Int[Array, "faces 3"]

import matplotlib.pyplot as plt
import numpy as np

def visualize_with_matplotlib(mesh, show_wireframe=False):
    """
    Basic 3D visualization using matplotlib.
    Limited but doesn't require additional dependencies.
    """
    # Convert JAX arrays to numpy
    vertices = np.array(mesh.verts)
    faces = np.array(mesh.faces)
    
    # Create 3D plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    if show_wireframe:
        # Show wireframe
        for face in faces:
            triangle = vertices[face]
            # Close the triangle by adding first vertex at end
            triangle = np.vstack([triangle, triangle[0]])
            ax.plot(triangle[:, 0], triangle[:, 1], triangle[:, 2], 'b-', alpha=0.6)
    else:
        # Show as scatter plot of vertices
        ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                  c='blue', s=1, alpha=0.6)
    
    # Set equal aspect ratio and labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Set equal aspect ratio
    max_range = np.array([vertices[:, 0].max() - vertices[:, 0].min(),
                         vertices[:, 1].max() - vertices[:, 1].min(),
                         vertices[:, 2].max() - vertices[:, 2].min()]).max() / 2.0
    mid_x = (vertices[:, 0].max() + vertices[:, 0].min()) * 0.5
    mid_y = (vertices[:, 1].max() + vertices[:, 1].min()) * 0.5
    mid_z = (vertices[:, 2].max() + vertices[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.title('SMPL-X Mesh Visualization')
    plt.savefig('smplx_mesh_visualization.png')
    
def visualize_top_and_side(mesh, show_wireframe=False):
    """
    Simple function to show just top-down and side views.
    """
    vertices = np.array(mesh.verts)
    faces = np.array(mesh.faces)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # Calculate ranges
    max_range = np.array([vertices[:, 0].max() - vertices[:, 0].min(),
                         vertices[:, 1].max() - vertices[:, 1].min(),
                         vertices[:, 2].max() - vertices[:, 2].min()]).max() / 2.0
    mid_x = (vertices[:, 0].max() + vertices[:, 0].min()) * 0.5
    mid_y = (vertices[:, 1].max() + vertices[:, 1].min()) * 0.5
    mid_z = (vertices[:, 2].max() + vertices[:, 2].min()) * 0.5
    
    # Top-down view
    if show_wireframe:
        for face in faces:
            triangle = vertices[face]
            triangle = np.vstack([triangle, triangle[0]])
            ax1.plot(triangle[:, 0], triangle[:, 1], 'b-', alpha=0.6, linewidth=0.5)
    else:
        ax1.scatter(vertices[:, 0], vertices[:, 1], c='blue', s=1, alpha=0.6)
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_xlim(mid_x - max_range, mid_x + max_range)
    ax1.set_ylim(mid_y - max_range, mid_y + max_range)
    ax1.set_aspect('equal')
    ax1.set_title('Top-Down View')
    ax1.grid(True, alpha=0.3)
    
    # Side view
    if show_wireframe:
        for face in faces:
            triangle = vertices[face]
            triangle = np.vstack([triangle, triangle[0]])
            ax2.plot(triangle[:, 0], triangle[:, 2], 'b-', alpha=0.6, linewidth=0.5)
    else:
        ax2.scatter(vertices[:, 0], vertices[:, 2], c='blue', s=1, alpha=0.6)
    
    ax2.set_xlabel('X')
    ax2.set_ylabel('Z')
    ax2.set_xlim(mid_x - max_range, mid_x + max_range)
    ax2.set_ylim(mid_z - max_range, mid_z + max_range)
    ax2.set_aspect('equal')
    ax2.set_title('Side View')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('smplx_top_and_side.png', dpi=150, bbox_inches='tight')
    
# Fixed conversion function for rotation matrices to quaternions
def rotation_matrix_to_quaternion_batch(rot_matrices):
    """Convert batch of rotation matrices to quaternions using JAX."""
    # rot_matrices shape: (..., 3, 3)
    # Output shape: (..., 4) in [w, x, y, z] format
    
    def single_matrix_to_quat(R):
        """Convert single 3x3 rotation matrix to quaternion."""
        trace = jnp.trace(R)
        
        def case1():  # trace > 0
            s = jnp.sqrt(trace + 1.0) * 2  # s = 4 * qw
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
            return jnp.array([qw, qx, qy, qz])
        
        def case2():  # R[0,0] > R[1,1] and R[0,0] > R[2,2]
            s = jnp.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2  # s = 4 * qx
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
            return jnp.array([qw, qx, qy, qz])
        
        def case3():  # R[1,1] > R[2,2]
            s = jnp.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2  # s = 4 * qy
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
            return jnp.array([qw, qx, qy, qz])
        
        def case4():  # else
            s = jnp.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2  # s = 4 * qz
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
            return jnp.array([qw, qx, qy, qz])
        
        # Use conditional logic to select the appropriate case
        return jnp.where(
            trace > 0,
            case1(),
            jnp.where(
                (R[0, 0] > R[1, 1]) & (R[0, 0] > R[2, 2]),
                case2(),
                jnp.where(
                    R[1, 1] > R[2, 2],
                    case3(),
                    case4()
                )
            )
        )
    
    # Apply to each matrix in the batch
    return jax.vmap(single_matrix_to_quat)(rot_matrices.reshape(-1, 3, 3)).reshape(*rot_matrices.shape[:-2], 4)


    
if __name__ == "__main__":
    # Load the SMPL-X model
    smplx_model = SmplxModel.load(Path("./body_models/smplx/SMPLX_NEUTRAL.pkl"))
    
    # Create some example parameters
    betas = jnp.zeros(10)  # Shape parameters
    expression = jnp.zeros(10) if smplx_model.exprdirs is not None else None  # Expression parameters
    
    # Apply shape and expression
    shaped_model = smplx_model.with_shape(betas, expression)
    
    # Create pose parameters
    T_world_root = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # Identity transform
    
    # Start with identity rotations for all joints
    body_pose = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (21, 1))  # Identity quaternions
    
    # Body joint indices (same as before)
    LEFT_HIP = 0   
    RIGHT_HIP = 1  
    BELLY = 2
    LEFT_KNEE = 3  
    RIGHT_KNEE = 4 
    RIB_CAGE = 5
    LEFT_HEEL = 6
    RIGHT_HEEL = 7
    CHEST = 8
    LEFT_TOE = 9
    RIGHT_TOE = 10
    NECK = 11
    LEFT_CHEST = 12
    RIGHT_CHEST = 13
    FACE = 14
    LEFT_ARM = 15
    RIGHT_ARM = 16
    LEFT_ELBOW = 17
    RIGHT_ELBOW = 18
    LEFT_WRIST = 19
    RIGHT_WRIST = 20
    
    # Create a rotation for the right arm
    import math
    angle_degrees = 45  # Smaller angle for more natural pose
    angle_radians = math.radians(angle_degrees)
    
    # Convert angle to quaternion (rotation around X-axis)
    cos_half = math.cos(angle_radians / 2)
    sin_half = math.sin(angle_radians / 2)
    arm_rotation = jnp.array([cos_half, 0.0, sin_half, 0.0])  # [w, x, y, z]
    
    # Apply the arm rotation
    body_pose = body_pose.at[RIGHT_ARM].set(arm_rotation)
    
    # ===== NEW: Set up right hand pose with finger movements =====
    # SMPL-X hand has 15 joints per hand (3 joints per finger + thumb)
    # Hand joint structure (per finger):
    # - Thumb: CMC, MCP, IP joints
    # - Index: MCP, PIP, DIP joints  
    # - Middle: MCP, PIP, DIP joints
    # - Ring: MCP, PIP, DIP joints
    # - Pinky: MCP, PIP, DIP joints
    
    # Initialize right hand pose with identity quaternions
    right_hand_pose = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (15, 1))
    
    # Hand joint indices (approximate - may need adjustment based on exact model)
    # Thumb joints
    THUMB_CMC = 0
    THUMB_MCP = 1  
    THUMB_IP = 2
    
    # Index finger joints
    INDEX_MCP = 3
    INDEX_PIP = 4
    INDEX_DIP = 5
    
    # Middle finger joints  
    MIDDLE_MCP = 6
    MIDDLE_PIP = 7
    MIDDLE_DIP = 8
    
    # Ring finger joints
    RING_MCP = 9
    RING_PIP = 10
    RING_DIP = 11
    
    # Pinky joints
    PINKY_MCP = 12
    PINKY_PIP = 13  
    PINKY_DIP = 14
    
    # Create thumb opposition (bring thumb across palm)
    thumb_angle = math.radians(90)
    cos_thumb = math.cos(thumb_angle / 2)
    sin_thumb = math.sin(thumb_angle / 2)
    # Rotation around Y-axis for thumb opposition
    thumb_rotation = jnp.array([cos_thumb, 0.0, sin_thumb, 0.0])
    
    right_hand_pose = right_hand_pose.at[INDEX_MCP].set(thumb_rotation)

    
    # Apply pose with hand articulation
    posed_model = shaped_model.with_pose_full(
        T_world_root, 
        body_pose,
        left_hand_pose=None,
        right_hand_pose=right_hand_pose,
        jaw_pose=None  # Keep jaw neutral
    )
    
    # Generate final mesh
    mesh = posed_model.lbs()
    
    print(f"Generated mesh with {mesh.verts.shape[0]} vertices and {mesh.faces.shape[0]} faces")
    print("Right hand fingers have been articulated!")
    
    # Visualize the result
    visualize_with_matplotlib(mesh)
    visualize_top_and_side(mesh)



# if __name__ == "__main__":
#     smpl_model = SmplModel.load(Path("./body_models/smpl/SMPL_NEUTRAL.pkl"))
#     import pdb; pdb.set_trace()
#     print(smpl_model)
