#!/usr/bin/env python3
"""
Test script to verify SMPL-X JAX layer works correctly.
"""

import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path
import sys
import os

# Add the project root to the path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from utilities.smplx_jax_layer import SmplxModel

def test_smplx_model_loading():
    """Test that the SMPL-X model can be loaded correctly."""
    print("Testing SMPL-X model loading...")
    
    smplx_model_path = "./assets/body_models/smplx/SMPLX_MALE.pkl"
    if not Path(smplx_model_path).exists():
        print(f"⚠️  SMPL-X model not found at {smplx_model_path}")
        print("Skipping test...")
        return False
    
    try:
        smplx_model = SmplxModel.load(Path(smplx_model_path))
        print("✓ SMPL-X model loaded successfully")
        print(f"  - Faces shape: {smplx_model.faces.shape}")
        print(f"  - J_regressor shape: {smplx_model.J_regressor.shape}")
        print(f"  - Parent indices shape: {smplx_model.parent_indices.shape}")
        print(f"  - Weights shape: {smplx_model.weights.shape}")
        print(f"  - Posedirs shape: {smplx_model.posedirs.shape}")
        print(f"  - V_template shape: {smplx_model.v_template.shape}")
        print(f"  - Shapedirs shape: {smplx_model.shapedirs.shape}")
        if smplx_model.exprdirs is not None:
            print(f"  - Exprdirs shape: {smplx_model.exprdirs.shape}")
        else:
            print("  - No expression directories")
        return True
    except Exception as e:
        print(f"✗ SMPL-X model loading failed: {e}")
        return False

def test_smplx_shape_application():
    """Test that shape parameters can be applied correctly."""
    print("\nTesting SMPL-X shape application...")
    
    smplx_model_path = "./assets/body_models/smplx/SMPLX_MALE.pkl"
    if not Path(smplx_model_path).exists():
        print(f"⚠️  SMPL-X model not found at {smplx_model_path}")
        print("Skipping test...")
        return False
    
    try:
        smplx_model = SmplxModel.load(Path(smplx_model_path))
        
        # Test with zero betas
        betas = jnp.zeros(10)
        expression = None
        
        shaped_model = smplx_model.with_shape(betas, expression)
        print("✓ SMPL-X shape application successful")
        print(f"  - Vertices shape: {shaped_model.verts_zero.shape}")
        print(f"  - Joints shape: {shaped_model.joints_zero.shape}")
        print(f"  - Parent joint shape: {shaped_model.t_parent_joint.shape}")
        return True
    except Exception as e:
        print(f"✗ SMPL-X shape application failed: {e}")
        return False

def test_smplx_pose_application():
    """Test that pose parameters can be applied correctly."""
    print("\nTesting SMPL-X pose application...")
    
    smplx_model_path = "./assets/body_models/smplx/SMPLX_MALE.pkl"
    if not Path(smplx_model_path).exists():
        print(f"⚠️  SMPL-X model not found at {smplx_model_path}")
        print("Skipping test...")
        return False
    
    try:
        smplx_model = SmplxModel.load(Path(smplx_model_path))
        
        # Apply shape
        betas = jnp.zeros(10)
        shaped_model = smplx_model.with_shape(betas)
        
        # Apply pose
        T_world_root = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # Identity transform
        body_pose = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (21, 1))  # Identity quaternions
        
        posed_model = shaped_model.with_pose(T_world_root, body_pose)
        print("✓ SMPL-X pose application successful")
        print(f"  - T_world_root shape: {posed_model.T_world_root.shape}")
        print(f"  - Local quats shape: {posed_model.local_quats.shape}")
        print(f"  - Ts_world_joint shape: {posed_model.Ts_world_joint.shape}")
        return True
    except Exception as e:
        print(f"✗ SMPL-X pose application failed: {e}")
        return False

def test_smplx_mesh_generation():
    """Test that mesh can be generated correctly."""
    print("\nTesting SMPL-X mesh generation...")
    
    smplx_model_path = "./assets/body_models/smplx/SMPLX_MALE.pkl"
    if not Path(smplx_model_path).exists():
        print(f"⚠️  SMPL-X model not found at {smplx_model_path}")
        print("Skipping test...")
        return False
    
    try:
        smplx_model = SmplxModel.load(Path(smplx_model_path))
        
        # Apply shape
        betas = jnp.zeros(10)
        shaped_model = smplx_model.with_shape(betas)
        
        # Apply pose
        T_world_root = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # Identity transform
        body_pose = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (21, 1))  # Identity quaternions
        
        posed_model = shaped_model.with_pose(T_world_root, body_pose)
        
        # Generate mesh
        mesh = posed_model.lbs()
        print("✓ SMPL-X mesh generation successful")
        print(f"  - Vertices shape: {mesh.verts.shape}")
        print(f"  - Faces shape: {mesh.faces.shape}")
        return True
    except Exception as e:
        print(f"✗ SMPL-X mesh generation failed: {e}")
        return False

if __name__ == "__main__":
    print("Testing SMPL-X JAX layer...")
    
    tests = [
        test_smplx_model_loading,
        test_smplx_shape_application,
        test_smplx_pose_application,
        test_smplx_mesh_generation,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n✅ {passed}/{total} tests passed!")
    
    if passed == total:
        print("All tests passed! SMPL-X JAX layer is working correctly.")
    else:
        print("Some tests failed. Please check the errors above.") 