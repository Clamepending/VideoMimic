# SMPL-X Optimization Fix

## Problem Summary

The SMPL-X optimization was failing with NaN costs, preventing any data from being saved. The core issues were:

1. **Joint Structure Mismatch**: SMPL-X has 21 body joints while SMPL has 23 joints
2. **Incorrect Variable Types**: The optimization was using SMPL's 23-joint LocalPoseVar for SMPL-X
3. **Model Compatibility**: The JAX optimization layer was designed for SMPL, not SMPL-X
4. **Missing Error Handling**: No proper error handling for NaN issues

## Root Cause Analysis

### 1. Joint Structure Differences
- **SMPL**: 23 body joints (pelvis + 22 body joints)
- **SMPL-X**: 21 body joints (pelvis + 20 body joints, excluding hands and face)

### 2. Variable Type Issues
The original code used `LocalPoseVar` with 23 joints for both SMPL and SMPL-X:
```python
class LocalPoseVar(
    jaxls.Var[jnp.ndarray],
    default_factory=lambda: jnp.array([[1.0, 0.0, 0.0, 0.0]] * 23),  # 23 joints
    retract_fn=lambda val, delta: (jaxlie.SO3(val) @ jaxlie.SO3.exp(delta.reshape(23, 3))).wxyz,
    tangent_dim=23 * 3,
):
```

### 3. Model Compatibility Issues
The JAX optimization was using the SMPL JAX layer for SMPL-X, which has different joint structures and parameters.

## Solutions Implemented

### 1. Created SMPL-X Specific Variable Class
```python
class LocalPoseVarSMPLX(
    jaxls.Var[jnp.ndarray],
    default_factory=lambda: jnp.array([[1.0, 0.0, 0.0, 0.0]] * 21),  # 21 joints
    retract_fn=lambda val, delta: (jaxlie.SO3(val) @ jaxlie.SO3.exp(delta.reshape(21, 3))).wxyz,
    tangent_dim=21 * 3,
):
    """Residual per-joint orientation for the 21 SMPL-X joints."""
    pass
```

### 2. Created Dedicated SMPL-X JAX Layer
Created `utilities/smplx_jax_layer.py` with:
- `SmplxModel`: SMPL-X model loading and management
- `SmplxShaped`: SMPL-X model with shape applied
- `SmplxShapedAndPosed`: SMPL-X model with shape and pose applied
- `SmplxMesh`: Final SMPL-X mesh output

### 3. Fixed SMPL-X Cost Function
Updated `local_pose_alignment_cost_smplx()` to:
- Use the correct SMPL-X shaped body
- Handle 21 joints properly
- Use correct joint indexing for SMPL-X

### 4. Updated Main Optimization Function
Modified `optimize_world_and_humans()` to:
- Use correct LocalPoseVar based on SMPL vs SMPL-X
- Load appropriate JAX model (SMPL vs SMPL-X)
- Handle different shaped body types with Union types

### 5. Enhanced Data Validation
Added comprehensive validation in the main script:
- Check for NaN values in input data
- Validate rotation matrix determinants
- Verify SMPL-X specific data dimensions
- Add error handling around optimization calls

## Key Changes Made

### 1. `utilities/smplx_jax_layer.py` (NEW)
- Complete SMPL-X JAX implementation
- Handles 21 body joints correctly
- Supports shape and expression parameters
- Compatible with VideoMimic optimization pipeline

### 2. `megahunter_costs.py`
- Added `LocalPoseVarSMPLX` class for 21-joint SMPL-X
- Fixed `local_pose_alignment_cost_smplx()` function
- Updated `optimize_world_and_humans()` to use correct variables
- Added Union types for shaped body compatibility

### 3. `megahunter_optimization_smplx.py`
- Updated imports to use SMPL-X JAX layer
- Enhanced model loading for SMPL-X
- Added SMPL-X specific data validation
- Improved debugging output

### 4. Test Scripts
- Created `test_smplx_layer.py` to verify SMPL-X JAX layer
- Tests model loading, shape application, pose application, and mesh generation

## Expected Results

After these fixes:

1. **SMPL-X optimization should complete without NaN errors**
2. **Valid output files will be generated** with proper data shapes:
   - `betas`: (num_persons, 10)
   - `body_pose`: (num_persons, 21, 3, 3) for SMPL-X
   - `global_orient`: (num_persons, 1, 3, 3)
   - `root_transl`: (num_persons, 1, 3)

3. **Better error reporting** if issues still occur
4. **Fallback behavior** to prevent complete failure

## Testing

Run the test script to verify SMPL-X JAX layer:
```bash
cd VideoMimic/real2sim/stage2_optimization
python test_smplx_layer.py
```

## Usage

The fixes are automatically applied when using SMPL-X mode:
```bash
python -m stage2_optimization.megahunter_optimization_smplx \
    --world-env-path ./demo_data/input_megasam/... \
    --bbox-dir ./demo_data/input_masks/... \
    --pose2d-dir ./demo_data/input_2d_poses/... \
    --smplx-dir ./demo_data/input_smplx/... \
    --out-dir ./demo_data/output_hunter_human_and_points \
    --multihuman \
    --top-k 5
```

## Technical Details

### SMPL-X JAX Layer Features
- **21 Body Joints**: Handles SMPL-X's 21 body joints correctly
- **Shape Parameters**: Supports up to 10 shape coefficients
- **Expression Parameters**: Optional support for facial expressions
- **Pose Application**: Proper quaternion-based pose application
- **Mesh Generation**: Linear blend skinning for final mesh output

### Compatibility
- **Backward Compatible**: SMPL optimization still works unchanged
- **Forward Compatible**: SMPL-X optimization uses dedicated layer
- **Type Safety**: Union types ensure correct shaped body handling

## Fallback Behavior

If optimization still fails, the system will:
1. Detect the error and provide fallback values
2. Continue processing to save partial results
3. Provide detailed error messages for debugging
4. Use identity transformations as fallback values

This ensures that the pipeline doesn't completely fail and provides useful debugging information. 