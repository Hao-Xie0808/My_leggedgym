# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin
import glob
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
# MOTION_FILES = glob.glob('datasets/cc1_manzou0615/cc1_stand.txt')
# MOTION_FILES = glob.glob('datasets/cc1_manzou0615/*')
MOTION_FILES = glob.glob('datasets/cc1_manzou0629/*')
# MOTION_FILES = glob.glob('datasets/cc1_kuaizou0615/*')

class CC1_Flat_WTW_Cfg( LeggedRobotCfg ):
    class env:
        # change the observation dim
        frame_stack =1#action stack
        c_frame_stack = 3 #critic 网络的堆叠帧数
        num_envs = 4096
        num_single_obs = 45+16 #这个是传感器可以获得到的信息
        num_observations = int(frame_stack * num_single_obs) 
        single_num_privileged_obs = 261+16  #不平衡的观测，包含了特权信息，正常传感器获得不到的信息
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs) # 3帧特权观测
        num_obs_hist=5 #  10帧正常的观测
        num_latent_dims=16
        num_explicit_dims=3

        num_history_obs=num_obs_hist*num_single_obs
        num_actions = 12
        episode_length_s = 20 # episode length in seconds
        env_spacing = 3.  # not used with heightfields/trimeshes 
        send_timeouts=True
        reference_state_initialization = True
        reference_state_initialization_prob = 0.85
        amp_motion_files = MOTION_FILES

        observe_gait_commands = True
    class terrain:
        mesh_type = 'plane' # "heightfield" # none, plane, heightfield or trimesh
        # mesh_type = 'trimesh' # "heightfield" # none, plane, heightfield or trimesh
        horizontal_scale = 0.1 # [m]
        vertical_scale = 0.005 # [m]
        border_size = 25 # [m]
        curriculum = True
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        # rough terrain only:
        measure_heights = True
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False# select a unique terrain type and pass all arguments
        terrain_kwargs = None # Dict of arguments for selected terrain
        max_init_terrain_level = 5 # starting curriculum state
        terrain_length = 8.
        terrain_width = 8.
        num_rows= 10 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.1, 0.1, 0.35, 0.35, 0.1]
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces
    class commands:
        curriculum = False
        max_curriculum = 2.0
        num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10. # time before command are changed[s]
        heading_command = False # if true: compute ang vel command from heading error
        rel_standing_envs = 0.15
        frequency = 1.25
        pacing_offset = False
        class ranges:
            lin_vel_x = [-0.0,0.6] # min max [m/s]
            lin_vel_y = [-0.0,0.0]   # min max [m/s]
            ang_vel_yaw = [-0, 0]    # min max [rad/s]
            heading = [-3.14, 3.14]

    class init_state:
        pos = [0.0, 0.0, 0.42] # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_HipX_joint': 0.0,  # [rad]
            'HL_HipX_joint': 0.0,  # [rad]
            'FR_HipX_joint': 0.0,  # [rad]
            'HR_HipX_joint': 0.0,  # [rad]

            'FL_HipY_joint': -0.5,  # [rad]
            'HL_HipY_joint': -0.5,  # [rad]
            'FR_HipY_joint': -0.5,  # [rad]
            'HR_HipY_joint': -0.5,  # [rad]

            'FL_Knee_joint': 1.,  # [rad]
            'HL_Knee_joint': 1.,  # [rad]
            'FR_Knee_joint': 1.,  # [rad]
            'HR_Knee_joint': 1.  # [rad]
        }

    class control:
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 30.}  # [N*m/rad]
        damping = {'joint': 1.0}     # [N*m*s/rad]
        action_scale = 0.25
        decimation = 4
    class asset:
        # file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/CC1/urdf/CC1.urdf'
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/Lite3_cc1/urdf/Lite3_cc1.urdf'
        name = "cc1"
        foot_name = "FOOT"
        penalize_contacts_on = ["THIGH", "SHANK"]
        terminate_after_contacts_on = ["TORSO"]
        disable_gravity = False
        collapse_fixed_joints = True # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
        fix_base_link = False # fixe the base of the robot
        default_dof_drive_mode = 3 # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 effort)
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
        replace_cylinder_with_capsule = False # replace collision cylinders with capsules, leads to faster/more stable simulation
        flip_visual_attachments = False # Some .obj meshes must be flipped from y-up to z-up
        
        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.
        thickness = 0.01
    class domain_rand:
        randomize_friction = True
        friction_range = [0.2,1.25]
        randomize_restitution = True
        restitution_range = [0.0, 0.5]

        push_robots = True
        push_interval_s = 4
        max_push_vel_xy = 0.4
        max_push_ang_vel = 0.6

        randomize_base_mass = True
        added_base_mass_range = [-1,3]

        randomize_link_mass = True
        multiplied_link_mass_range = [0.9, 1.1]

        randomize_base_com = True
        added_base_com_range = [-0.03, 0.03]

        randomize_pd_gains = True
        stiffness_multiplier_range = [0.9, 1.1]  
        damping_multiplier_range = [0.9, 1.1]    
        torque_multiplier_range=[0.9,1.1]

        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.035, 0.035] # Offset to add to the motor angles

        disturbance = False
        disturbance_range = [-30.0, 30.0]
        disturbance_interval = 8 
        add_cmd_action_latency = True
        randomize_cmd_action_latency = True
        range_cmd_action_latency = [0, 3]
    class safety:
        # safety factors
        pos_limit = 0.9
        vel_limit = 1.0
        torque_limit = 0.9
    class rewards:
        class scales:
            termination = -0.0
            tracking_lin_vel = 1.5 #* 1. / (.005 * 6)
            tracking_ang_vel = 0.75 #* 1. / (.005 * 6)
            lin_vel_z = -2.0 #* 1. / (.005 * 6)
            ang_vel_xy = -0.02
            orientation = -0.2
            base_height=-20.0 #* 1. / (.005 * 6)
            torques = -0.00001 #* 1. / (.005 * 6)#
            dof_acc = -2.5e-7 #* 1. / (.005 * 6)#-7
            # dof_power = -2e-5
            # power_distribution = -10e-6
            collision = -5. #* 1. / (.005 * 6)
            action_rate = -0.015 #* 1. / (.005 * 6)
            # feet_air_time =  1.0
            stand_still=-0.5 #* 1. / (.005 * 6)
            # hip_pos=-0.5
            dof_pos_limits=-2.0 #* 1. / (.005 * 6)
            action_smoothness = -0.02 #* 1. / (.005 * 6)
            stumble = -0.5 #* 1. / (.005 * 6)
            # foot_clearance=-0.5
            feet_slip = -0.5 #* 1. / (.005 * 6)
            feet_contact_forces = -0.0015 #* 1. / (.005 * 6)
            # impact_reduction = -2.5e-2
            # x_command_hip_regular=-1.0

            tracking_contacts_shaped_force = 2.0 #* 1. / (.005 * 6)
            tracking_contacts_shaped_vel = 1.0 #* 1. / (.005 * 6)
            feet_clearance_cmd_linear = -30.0 #* 1. / (.005 * 6)
            # feet_clearance_body_cmd_linear = -3.0
            raibert_heuristic = -10.0 #* 1. / (.005 * 6)
        only_positive_rewards = False # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        foot_clearance_tracking_sigma=0.01
        soft_dof_pos_limit = 0.9 # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 0.38
        max_contact_force = 100. # forces above this value are penalized
        clearance_height_target=-0.32

        # gait_phase  = 0.5        # 步态周期
        # gait_offset = 0.25        # FL, FR, RL, RR 相位偏移（trot）
        # gait_bound  = 0.75
        # gait_duration = [0.75, 0.75, 0.75, 0.75] # [FL, FR, RL, RR]
        # gait_phase  = 0.5
        # gait_offset = 0.75
        # gait_bound  = 0.25
        # gait_duration = [0.75, 0.75, 0.75, 0.75]
        # gait_phase  = 0.5        # 步态周期
        # gait_offset = 0.65        # FL, FR, HL, HR 相位偏移（trot）
        # gait_bound  = 0.0
        # gait_duration = 0.65
        gait_phase  = 0.5
        gait_offset = 0.0
        gait_bound  = 0.5
        # gait_duration = [0.80, 0.80, 0.80, 0.80]
        gait_duration = [0.65, 0.65, 0.65, 0.65]
        # gait_phase  = 0.50  # FR
        # gait_offset = 0.85  # RL
        # gait_bound  = 0.35  # RR
        # gait_duration = [0.70, 0.70, 0.70, 0.70]
        feet_swing_height = 0.07
        # feet_swing_height = 0.05
        kappa_gait_probs = 0.07
        gait_force_sigma = 100.0
        gait_vel_sigma = 10.0
    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        clip_observations = 100.
        clip_actions = 100.

    class noise:
        add_noise = True
        noise_level = 1.0 # scales other values
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1

    # viewer camera:
    class viewer:
        ref_env = 0
        pos = [10, 0, 6]  # [m]
        lookat = [11., 5, 3.]  # [m]

    class sim:
        dt =  0.005
        substeps = 1
        gravity = [0., 0. ,-9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4
            num_velocity_iterations = 0
            contact_offset = 0.01  # [m]
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.5 #0.5 [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23 #2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = 2 # 0: never, 1: last sub-step, 2: all sub-steps (default=2)


class CC1_Flat_WTW_PPO(LeggedRobotCfgPPO):
    seed = 1
    runner_class_name = 'DreamWaQRunner'
    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
    class algorithm:
        # training params
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4 # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 1.e-3 #5.e-4
        schedule = 'adaptive' # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.
        amp_replay_buffer_size = 1000000
    class runner:
        policy_class_name = "ActorCriticDreamWaQ"
        algorithm_class_name = "PPO_DreamWaQ"
        num_steps_per_env = 24 # per iteration
        run_name = ''
        experiment_name = 'cc1_flat_wtw_raw'
        save_interval = 300 
        max_iterations = 20000
        # load and resume
        resume = False
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt
        amp_reward_coef = 0.02
        amp_motion_files = MOTION_FILES
        amp_num_preload_transitions = 2000000
        amp_task_reward_lerp = 0.8
        amp_discr_hidden_dims = [1024, 512]

        min_normalized_std = [0.05, 0.05, 0.05] * 4
