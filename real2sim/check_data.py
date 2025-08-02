import h5py
import numpy as np

# Check latest fixed SMPL-X output
print("=== Latest Fixed SMPL-X Output ===")
f = h5py.File('./demo_data/output_hunter_human_and_points_fixed2/megahunter_megasam_reconstruction_results_sitting_standing_cam01_frame_0_100_subsample_2.h5', 'r')
data = f['our_pred_humans_smplx_params']
print('Keys:', list(data.keys()))
print('Person 1 keys:', list(data['1'].keys()))
for key in data['1'].keys():
    print(f'{key} shape:', data['1'][key].shape)
f.close()

# Check original SMPL-X output
print("\n=== Original SMPL-X Output ===")
f = h5py.File('./demo_data/output_hunter_human_and_points/megahunter_megasam_reconstruction_results_sitting_standing_cam01_frame_0_100_subsample_2.h5', 'r')
data = f['our_pred_humans_smplx_params']
print('Keys:', list(data.keys()))
print('Person 1 keys:', list(data['1'].keys()))
for key in data['1'].keys():
    print(f'{key} shape:', data['1'][key].shape)
f.close() 