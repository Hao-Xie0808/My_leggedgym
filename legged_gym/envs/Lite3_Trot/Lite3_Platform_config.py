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
MOTION_FILES = glob.glob('datasets/amp_dataset_isaacgym/trot*.txt')
# MOTION_FILES = glob.glob('datasets/lite3_motions/lite3_静止站立.txt')
# MOTION_FILES = ['/home/xiehao/git/robot_lab/source/robot_lab/robot_lab/third_party/amp_utils/motion_files/lite3/trot_stance_lite3.txt']


class Lite3_Platform_Cfg( LeggedRobotCfg ):
    class env:
        # change the observation dim
        frame_stack =1#action stack
        c_frame_stack = 3 #critic 网络的堆叠帧数
        num_envs = 4096
        num_single_obs = 45 #这个是传感器可以获得到的信息
        num_observations = int(frame_stack * num_single_obs) 
        single_num_privileged_obs = 261 + 4 + 47#不平衡的观测，包含了特权信息，正常传感器获得不到的信息
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs) # 3帧特权观测
        num_obs_hist=5 # CENet使用的5帧历史观测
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
    class terrain:
        mesh_type = 'trimesh' # "heightfield" # none, plane, heightfield or trimesh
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
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete, highplantform]
        terrain_proportions = [0.3, 0.3, 0., 0., 0., 0.4]
        # terrain_proportions = [0.1, 0.1, 0.25, 0.25, 0.1, 0.2]
        # 高台相对地形块中心的 X 偏移（米），供地形生成器使用。
        # ±1.5/±2.5m：避开 spawn 中心 ±1m 扰动区，每侧 2 道墙形成密集翻越训练
        wall_x_offsets = [2.0]
        # 宽顶平台沿 X 方向的长度（米）。
        platform_length = 1.0
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces
    class commands:
        curriculum = True
        max_curriculum = 1.5
        num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10. # time before command are changed[s]
        heading_command = True # if true: compute ang vel command from heading error
        rel_standing_envs = 0.15
        rel_rotate_envs = 0.05
        stand_still_command = True
        rotate_command = True

        # Reserve a fixed subset of the ascending-stairs environments for
        # straight, forward-only stair climbing.  This ratio is relative to
        # ascending-stairs envs, not to all envs (0.5 is about 17.5% overall
        # with the current 35% ascending-stairs terrain proportion).
        straight_upstairs_env_ratio = 0.25
        straight_upstairs_x_range = [0.5, 1.5]

        class ranges:
            lin_vel_x = [-1.0,1.0] # min max [m/s]
            lin_vel_y = [-1.0,1.0]   # min max [m/s]
            ang_vel_yaw = [-1.5, 1.5]    # min max [rad/s]
            heading = [-3.14, 3.14]

        class highplatform:
            # 双侧台阶：偶数 env 倒退，奇数 env 前进，方向在重采样时保持。
            lin_vel_x_neg = [-0.75, -0.35] # 反向 min max [m/s]
            lin_vel_x_pos = [0.35, 0.75]    # 正向 min max [m/s]
            lin_vel_y = [0.0, 0.0]   # 仅沿机身 X 轴运动
            heading = [0.0, 0.0]  # 世界 +X 航向，保留 heading 控制器纠偏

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

            'FL_HipY_joint': -0.65,  # [rad]
            'HL_HipY_joint': -0.65,  # [rad]
            'FR_HipY_joint': -0.65,  # [rad]
            'HR_HipY_joint': -0.65,  # [rad]

            'FL_Knee_joint': 1.3,  # [rad]
            'HL_Knee_joint': 1.3,  # [rad]
            'FR_Knee_joint': 1.3,  # [rad]
            'HR_Knee_joint': 1.3  # [rad]
        }
        # default_joint_angles = { # = target angles [rad] when action = 0.0
        #     'FL_HipX_joint': 0.0,  # [rad]
        #     'HL_HipX_joint': 0.0,  # [rad]
        #     'FR_HipX_joint': 0.0,  # [rad]
        #     'HR_HipX_joint': 0.0,  # [rad]

        #     'FL_HipY_joint': -0.8,  # [rad]
        #     'HL_HipY_joint': -0.8,  # [rad]
        #     'FR_HipY_joint': -0.8,  # [rad]
        #     'HR_HipY_joint': -0.8,  # [rad]

        #     'FL_Knee_joint': 1.6,  # [rad]
        #     'HL_Knee_joint': 1.6,  # [rad]
        #     'FR_Knee_joint': 1.6,  # [rad]
        #     'HR_Knee_joint': 1.6  # [rad]
        # }

    class control:
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 30.}  # [N*m/rad]
        damping = {'joint': 1.0}     # [N*m*s/rad]
        action_scale = 0.25
        decimation = 4
    class asset:
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/Lite3/urdf/Lite3.urdf'
        name = "lite3"
        foot_name = "FOOT"
        penalize_contacts_on = ["THIGH", "SHANK", "TORSO"]
        terminate_after_contacts_on = []
        disable_gravity = False
        collapse_fixed_joints = False # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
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
        restitution_range = [0.0, 1.0]

        push_robots = True
        push_interval_s = 4
        max_push_vel_xy = 0.4
        max_push_ang_vel = 0.6

        randomize_base_mass = True
        added_base_mass_range = [-1,3]

        randomize_link_mass = True
        multiplied_link_mass_range = [0.9, 1.1]

        randomize_base_com = True
        added_base_com_range = [-0.05, 0.05]

        randomize_pd_gains = True
        stiffness_multiplier_range = [0.8, 1.2]  
        damping_multiplier_range = [0.8, 1.2]    
        torque_multiplier_range=[0.8,1.2]

        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.035, 0.035] # Offset to add to the motor angles

        disturbance = False
        disturbance_range = [-30.0, 30.0]
        disturbance_interval = 8 
        add_cmd_action_latency = True
        randomize_cmd_action_latency = True
        range_cmd_action_latency = [0, 5]
    class safety:
        # safety factors
        pos_limit = 0.9
        vel_limit = 1.0
        torque_limit = 0.9
    class rewards:
        class scales:
            termination = -0.0
            tracking_lin_vel = 1.5
            tracking_ang_vel = 0.75
            lin_vel_z = -2.0 #在highplantform环境中，将权重降为-0.5，避免爬墙时的向上速度被压制
            ang_vel_xy = 0.0
            ang_vel_xy_platform = -0.02  # 高台只惩罚x轴角速度，其他地形惩罚x/y轴
            orientation = 0.0
            orientation_platform = -0.5  # 高台只惩罚侧倾，其他地形惩罚侧倾和俯仰
            # Align the base z axis with the local least-squares terrain normal.
            # base_terrain_alignment = -10.0
            base_height=-1.0
            torques = -0.00001#
            dof_vel = -0.000015
            dof_acc = -5.e-7#-7
            dof_power = -2.e-5
            # power_distribution = -10e-6
            collision = -5.
            action_rate = -0.02
            # feet_air_time =  1.0
            feet_air_time_lin_xy =  0.5
            feet_air_time_ang_z =  2.0
            feet_contact_forces = -0.00015
            # square_feet_contact_forces = -0.0001
            # impact_reduction = -2.5e-2
            foot_impact_velocity = -0.02
            # stand_still=-1.0
            stand_nice = -0.5
            stuck = -1.0
            # stand_still_yaw = -2.0
            # stand_still_feet_contact = 3.0
            # stand_still_foot_pos = 10.0
            # stand_four_feet = -1.0      # 0 command 时惩罚抬脚，强制4脚着地（joint_pos_target）
            stand_orientation =  -1.0    #-0.5    # 0 command 时惩罚身体倾斜（joint_pos_target） 
            hip_pos = -1.0
            # 对角线步态同步
            # diagonal_sync = -0.15
            # 髋关节左右对称
            # hip_mirror_symmetry = -0.2      # -0.2
            # # 默认姿态线性惩罚
            # default_pos_linear = -0.05      # -0.05
            
            dof_pos_limits=-0.05
            action_smoothness = -0.005
            # stumble = -0.5
            has_contact = 2.0
            foot_slide = -0.2
            # feet_mirror = -0.05
            feet_regulation = -0.1
            # feet_yaw_clearance_terrain = 1.0
            # foot_clearance=-0.5
            # feet_air_time= 1.0
            # x_command_hip_regular=-1.0
            # upward = 0.5

            # 爬高台惩罚
            highplatform_yaw = -2.0
            highplatform_world_vel = -10.0 # 高台世界系线速度>0.75时大惩罚
            highplatform_leg_dof_vel = -1.0 # 高台上腿关节(不含轮子)速度超限的大惩罚
        only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        # tracking_sigma = 0.15 # tracking reward = exp(-error^2/sigma)
        foot_clearance_tracking_sigma=0.01
        soft_dof_pos_limit = 0.9 # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 0.38
        max_contact_force = 100. # forces above this value are penalized
        highplatform_world_speed_limit = 0.75  # 世界坐标系竖直速度阈值 [m/s]
        # 各类关节的奖励转速阈值 [rad/s]，四条腿共用对应类型的值。
        highplatform_leg_dof_vel_limit = {
            "HipX": 16.0,
            "HipY": 16.0,
            "Knee": 16.0,
        }
        foot_impact_speed_threshold = 0.05

        clearance_height_default=-0.30
        clearance_height_target=-0.23
        target_foot_height_yaw=0.1
    class normalization:
        contact_force_range = [0.0, 50.0]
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


class Lite3_Platform_PPO(LeggedRobotCfgPPO):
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

        # Left-right symmetry loss for PPO_DreamWaQ_Sym.
        # Single observation layout (45 dims):
        # [base_ang_vel(3), projected_gravity(3), commands(3),
        #  dof_pos(12), dof_vel(12), last_actions(12)].
        sym_loss = True
        obs_permutation = [
            -0.0001, 1, -2,       # angular velocity: [-wx, wy, -wz]
            3, -4, 5,             # projected gravity: [gx, -gy, gz]
            6, -7, -8,            # commands: [vx, -vy, -yaw_rate]
            -12, 13, 14, -9, 10, 11,
            -18, 19, 20, -15, 16, 17,
            -24, 25, 26, -21, 22, 23,
            -30, 31, 32, -27, 28, 29,
            -36, 37, 38, -33, 34, 35,
            -42, 43, 44, -39, 40, 41,
        ]
        act_permutation = [
            -3, 4, 5, -0.0001, 1, 2,
            -9, 10, 11, -6, 7, 8,
        ]
        # This is the CENet history length, not env.frame_stack.
        frame_stack = 5
        # Start conservatively because PPO also contains AMP losses.
        sym_coef = 1.0
    class runner:
        policy_class_name = "ActorCriticDreamWaQ"
        # algorithm_class_name = "PPO_DreamWaQ"
        algorithm_class_name = "PPO_DreamWaQ_Sym"
        num_steps_per_env = 24 # per iteration
        run_name = ''
        experiment_name = 'lite3_platform_raw'
        save_interval = 500 
        max_iterations = 50000
        # load and resume
        resume = False
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt
        amp_reward_coef = 0.5
        amp_motion_files = MOTION_FILES
        amp_num_preload_transitions = 2000000
        amp_task_reward_lerp = 0.5
        amp_discr_hidden_dims = [1024, 512]

        min_normalized_std = [0.05, 0.05, 0.05] * 4
