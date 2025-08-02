"""SMPL-X model, implemented in JAX.

Extends the SMPL implementation to support hands and facial expressions.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence, cast, Optional

import jax
import jax_dataclasses as jdc
import jaxlie
import numpy as onp
import scipy.sparse
from einops import einsum
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

class Struct(object):
    def __init__(self, **kwargs):
        for key, val in kwargs.items():
            setattr(self, key, val)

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
        with open(pickle_path, 'rb') as smpl_file:
            smpl_params = pickle.load(smpl_file, encoding='latin1')

        valid_keys = ["f", "J_regressor", "kintree_table", "weights", "posedirs", "v_template", "shapedirs", "exprdirs"]
        smpl_params["shapedirs"] = onp.array(smpl_params["shapedirs"], dtype=onp.float32)
        
        # Handle J_regressor which might be a sparse matrix
        if scipy.sparse.issparse(smpl_params["J_regressor"]):
            smpl_params["J_regressor"] = smpl_params["J_regressor"].toarray().astype(onp.float32)
        else:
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
        body_quats: Float[Array | onp.ndarray, "21 4"],
    ) -> SmplxShapedAndPosed:
        """Pose our SMPL-X body model. Returns a set of joint and vertex outputs."""

        local_quats = broadcasting_cat(
            cast(list[jax.Array], [body_quats]),
            axis=0,
        )
        assert local_quats.shape[-2:] == (21, 4), local_quats.shape
        return self.with_pose(T_world_root, local_quats)
    
    def with_pose(
        self,
        T_world_root: Float[Array, "... 7"],
        local_quats: Float[Array, "... num_joints 4"],
    ) -> SmplxShapedAndPosed:
        """Apply pose with quaternion rotations."""
        
        # Forward kinematics.
        assert local_quats.shape[-2:] == (21, 4), f"Expected (21, 4), got {local_quats.shape[-2:]}"
        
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
        # For VideoMimic, we only use the 21 body joints
        # The hands and jaw are not used in the optimization
        return self.with_pose(T_world_root, body_pose)


@jdc.pytree_dataclass
class SmplxShapedAndPosed:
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
            self.local_quats.shape[-2] == 21
        ), f"It looks like only a partial set of joint rotations was passed into `with_pose()`. Expected 21, got {self.local_quats.shape[-2]}."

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