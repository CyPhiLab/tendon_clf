from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ROBOT = 'spirob_horz'

ROBOTS = {
    'spirob_horz': {
        'model_path': str(REPO_ROOT / 'mujoco_models' / 'spirob' / 'spirob_horz_control.xml'),
        # 'current': ideal current sources on the tendons; 'motor': drives with stick-slip and the robot's
        # give (spirob_zmq.drive, docs/drive_model.md), for the simulated plants and replay_hw
        'drive_model': 'current',
        'joint_stiffness': None,
        'init_key': 'init',
        'motor_ids': [10, 1, 2],
        'motor_control_mode': 'qp_current',
        'velocity_reference_source': 'ekf_prior',  # 'qp_rollout' retains the separate future rollout
        # Negative encoder rotation winds in: positive tendon length rate is positive motor speed.
        'velocity_feedback_motors': [
            {'motor_id': 10, 'tendon_name': 'tendon1', 'radius_m': 0.04, 'sign': 1,
             'kt_output_nm_a': 1.27, 'kd_nm_s_rad': 0.45, 'speed_limit_rad_s': 1.5},
            {'motor_id': 1, 'tendon_name': 'tendon2', 'radius_m': 0.04, 'sign': 1,
             'kt_output_nm_a': 1.27, 'kd_nm_s_rad': 0.45, 'speed_limit_rad_s': 1.5},
            {'motor_id': 2, 'tendon_name': 'tendon3', 'radius_m': 0.04, 'sign': 1,
             'kt_output_nm_a': 1.27, 'kd_nm_s_rad': 0.45, 'speed_limit_rad_s': 1.5},
        ],
        'four_point_hold_s': 10.0,
        'vicon_ip': '172.20.57.151',
        'vicon_rate_hz': 100.0,
        'base_height': 0.125,
        'settle_time': 5.0,
        'viewer_azimuth': 0.0,
        'viewer_elevation': -20.0,
        'viewer_pan_right': 0.08,



        # 'target_pos': [-0.05,0.225,0.15],
        # 'target_pos': [0.0,0.25,0.125],
        # 'target_pos': [0.0,0.2,0.175],
        'target_pos': [0.05,0.225,0.15],

        'site_name': 'marker_2_seg_14',  # site tracked by control_node (default 'ee')

        'site_names': [
            'marker_1_seg_2', 'marker_2_seg_2', 'marker_3_seg_2',
            'marker_1_seg_5', 'marker_2_seg_5', 'marker_3_seg_5',
            'marker_1_seg_14', 'marker_2_seg_14', 'marker_3_seg_14',
            ],

        'unpublished_sites': [
                                'marker_1_seg_1', 'marker_2_seg_1', 'marker_3_seg_1',
                              ],
        'task_dim': 3,
        'K': 0.0,
        'e': 0.06,
        'beta': 20.0,
        'task_weight': 1.0,
        'reg_qdd': 2.0,
        'reg_u': 1.5,  
        'reg_dl': 1000.0,
        'pinv_rcond': 1e-2,
        'include_constraint_forces': True,
        'measurement_noise': 4.0e-3,
        'process_dq_std': 1.5,
        'max_current': 1.9,
        'r_spool': 10.0 / 250.0,
    },
}
