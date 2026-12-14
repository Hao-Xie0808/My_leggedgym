from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class CC1_Spring_Jump_Yaw_Cfg( LeggedRobotCfg ):
    class env:
        # change the observation dim
        frame_stack = 10 #action stack
        c_frame_stack = 3 #critic 网络的堆叠帧数
        num_single_obs = 46 #这个是传感器可以获得到的信息
        num_observations = int(frame_stack * num_single_obs) # 10帧正常的观测
        single_num_privileged_obs = 66  #不平衡的观测，包含了特权信息，正常传感器获得不到的信息
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs) # 3帧特权观测
        num_actions = 12
        num_envs = 4096
        # episode_length_s = 10 # episode length in seconds
        # episode_length_s = 12 # episode length in seconds
        episode_length_s = 15 # episode length in seconds
        env_spacing = 3.  # not used with heightfields/trimeshes 
        joint_num = 12
        send_timeouts=True
        reset_height=0.15
        max_tilt_deg=30.0
        test=False
        terminate_on_torque_speed_limit = False
        torque_speed_limit_margin = 1.0


    class terrain:
        mesh_type = 'plane' # "heightfield" # none, plane, heightfield or trimesh
        horizontal_scale = 0.1 # [m]
        vertical_scale = 0.005 # [m]
        border_size = 25 # [m]
        curriculum = False
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        # rough terrain only:
        measure_heights = False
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
        terrain_proportions = [0., 0., 1.0, 0.0, 0.0]
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces
    class commands:
        curriculum = False
        max_curriculum = 0.8
        max_jumps_per_episode = 2
        # recovery_time_between_jumps_s = 2.5
        recovery_time_between_jumps_s = 4.0
        jump_prepare_time_s = 0.3
        # jump_prepare_time_s = 0.5
        landing_buffer_time_s = 0.35
        # landing_buffer_time_s = 0.55
        landing_command_hold_time_s = 2.0
        num_commands = 4 # lin_vel_x, lin_vel_y, ang_vel_yaw, jump_trigger
        resampling_time = 5. # time before command are changed[s]
        heading_command = False # if true: compute ang vel command from heading error

    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.40] # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            # 'FL_HipX_joint': 0.0,  # [rad]
            # 'HL_HipX_joint': 0.0,  # [rad]
            # 'FR_HipX_joint': 0.0,  # [rad]
            # 'HR_HipX_joint': 0.0,  # [rad]

            # 'FL_HipY_joint': -0.7,  # [rad]
            # 'HL_HipY_joint': -0.9,  # [rad]
            # 'FR_HipY_joint': -0.7,  # [rad]
            # 'HR_HipY_joint': -0.9,  # [rad]

            # 'FL_Knee_joint': 1.4,  # [rad]
            # 'HL_Knee_joint': 1.4,  # [rad]
            # 'FR_Knee_joint': 1.4,  # [rad]
            # 'HR_Knee_joint': 1.4  # [rad]

            # 'FL_HipX_joint': 0.0,  # [rad]
            # 'HL_HipX_joint': 0.0,  # [rad]
            # 'FR_HipX_joint': 0.0,  # [rad]
            # 'HR_HipX_joint': 0.0,  # [rad]

            # 'FL_HipY_joint': -0.7,  # [rad]
            # 'HL_HipY_joint': -0.9,  # [rad]
            # 'FR_HipY_joint': -0.7,  # [rad]
            # 'HR_HipY_joint': -0.9,  # [rad]

            # 'FL_Knee_joint': 1.4,  # [rad]
            # 'HL_Knee_joint': 1.4,  # [rad]
            # 'FR_Knee_joint': 1.4,  # [rad]
            # 'HR_Knee_joint': 1.4  # [rad]

            'FL_HipX_joint': 0.0,  # [rad]
            'HL_HipX_joint': 0.0,  # [rad]
            'FR_HipX_joint': 0.0,  # [rad]
            'HR_HipX_joint': 0.0,  # [rad]

            'FL_HipY_joint': -0.7,  # [rad]
            'HL_HipY_joint': -0.7,  # [rad]
            'FR_HipY_joint': -0.7,  # [rad]
            'HR_HipY_joint': -0.7,  # [rad]

            'FL_Knee_joint': 1.4,  # [rad]
            'HL_Knee_joint': 1.4,  # [rad]
            'FR_Knee_joint': 1.4,  # [rad]
            'HR_Knee_joint': 1.4  # [rad]

            # 'FL_HipX_joint': 0.0,  # [rad]
            # 'HL_HipX_joint': 0.0,  # [rad]
            # 'FR_HipX_joint': 0.0,  # [rad]
            # 'HR_HipX_joint': 0.0,  # [rad]

            # 'FL_HipY_joint': -0.65,  # [rad]
            # 'HL_HipY_joint': -0.65,  # [rad]
            # 'FR_HipY_joint': -0.65,  # [rad]
            # 'HR_HipY_joint': -0.65,  # [rad]

            # 'FL_Knee_joint': 1.3,  # [rad]
            # 'HL_Knee_joint': 1.3,  # [rad]
            # 'FR_Knee_joint': 1.3,  # [rad]
            # 'HR_Knee_joint': 1.3  # [rad]
        }
        lie_joint_angles = { # = target angles [rad] when action = 0.0

            # 'FL_HipX_joint': 0.0,  # [rad]
            # 'HL_HipX_joint': 0.0,  # [rad]
            # 'FR_HipX_joint': 0.0,  # [rad]
            # 'HR_HipX_joint': 0.0,  # [rad]

            # 'FL_HipY_joint': -0.7,  # [rad]
            # 'HL_HipY_joint': -0.7,  # [rad]
            # 'FR_HipY_joint': -0.7,  # [rad]
            # 'HR_HipY_joint': -0.7,  # [rad]

            # 'FL_Knee_joint': 1.4,  # [rad]
            # 'HL_Knee_joint': 1.4,  # [rad]
            # 'FR_Knee_joint': 1.4,  # [rad]
            # 'HR_Knee_joint': 1.4  # [rad]

            'FL_HipX_joint': 0.0,  # [rad]
            'HL_HipX_joint': 0.0,  # [rad]
            'FR_HipX_joint': 0.0,  # [rad]
            'HR_HipX_joint': 0.0,  # [rad]

            'FL_HipY_joint': -0.9,  # [rad]
            'HL_HipY_joint': -0.9,  # [rad]
            'FR_HipY_joint': -0.9,  # [rad]
            'HR_HipY_joint': -0.9,  # [rad]

            'FL_Knee_joint': 1.8,  # [rad]
            'HL_Knee_joint': 1.8,  # [rad]
            'FR_Knee_joint': 1.8,  # [rad]
            'HR_Knee_joint': 1.8  # [rad]

            # 'FL_HipX_joint': 0.0,  # [rad]
            # 'HL_HipX_joint': 0.0,  # [rad]
            # 'FR_HipX_joint': 0.0,  # [rad]
            # 'HR_HipX_joint': 0.0,  # [rad]

            # 'FL_HipY_joint': -1.0,  # [rad]
            # 'HL_HipY_joint': -1.0,  # [rad]
            # 'FR_HipY_joint': -1.0,  # [rad]
            # 'HR_HipY_joint': -1.0,  # [rad]

            # 'FL_Knee_joint': 2.0,  # [rad]
            # 'HL_Knee_joint': 2.0,  # [rad]
            # 'FR_Knee_joint': 2.0,  # [rad]
            # 'HR_Knee_joint': 2.0  # [rad]

            # 'FL_HipX_joint': 0.0,  # [rad]
            # 'HL_HipX_joint': 0.0,  # [rad]
            # 'FR_HipX_joint': 0.0,  # [rad]
            # 'HR_HipX_joint': 0.0,  # [rad]

            # 'FL_HipY_joint': -0.7,  # [rad]
            # 'HL_HipY_joint': -1.0,  # [rad]
            # 'FR_HipY_joint': -0.7,  # [rad]
            # 'HR_HipY_joint': -1.0,  # [rad]

            # 'FL_Knee_joint': 1.4,  # [rad]
            # 'HL_Knee_joint': 1.4,  # [rad]
            # 'FR_Knee_joint': 1.4,  # [rad]
            # 'HR_Knee_joint': 1.4  # [rad]
        }
    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        # stiffness = {'joint': 20.}  # [N*m/rad]
        # damping = {'joint': 0.5}     # [N*m*s/rad]
        stiffness = {'joint': 30.}  # [N*m/rad]
        damping = {'joint': 1.}     # [N*m*s/rad]
        # stiffness = {'joint': 25.}  # [N*m/rad]
        # damping = {'joint': 1.0}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4
    class asset:
        # file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/CC1/urdf/CC1.urdf'
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/Lite3_cc1/urdf/Lite3_cc1.urdf'
        name = "cc1"
        foot_name = "FOOT"
        penalize_contacts_on = ["THIGH", "SHANK"] # contact with these body parts are penalized
        # penalize_contacts_on = [ "SHANK"] # contact with these body parts are penalized
        terminate_after_contacts_on = ["TORSO"]
        # self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        disable_gravity = False
        collapse_fixed_joints = False # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
        fix_base_link = False # fixe the base of the robot
        default_dof_drive_mode = 3 # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 effort)
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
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
        friction_range = [0.2,1.5]

        randomize_restitution = True
        restitution_range = [0., 1.0]

        push_robots = True
        push_interval_s = 4
        max_push_vel_xy = 0.4
        max_push_ang_vel = 0.6

        randomize_base_mass = True
        added_base_mass_range = [-2,5]

        randomize_link_mass = True
        multiplied_link_mass_range = [0.8, 1.2]

        randomize_base_com = True
        added_base_com_range = [-0.06, 0.06]

        randomize_pd_gains = True
        stiffness_multiplier_range = [0.8, 1.2]  
        damping_multiplier_range = [0.8, 1.2]    


        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.035, 0.035] # Offset to add to the motor angles

        # 重置时随机改变base的 位置（初始位置 +），默认x,y方向为 [-1, 1]，z方向为 0，若更改则为下面的
        base_init_pos_range = dict(
            x=[-1.0, 1.0],
            y=[-1.0, 1.0],
            z=[0.0, 0.05],
        )
        # 重置时随机设置base的 方向（摔倒恢复模式都设为 [-3.14, 3.14]）
        base_init_rot_range = dict(
            roll=[-0.2, 0.2],
            pitch=[-0.2, 0.2],
            yaw=[-0.0, 0.0],
        )
        # 重置时随机设置base的 线速度、角速度，默认x,y,x,rool,pitch,roll方向为 [-0.5, 0.5]，若更改则为下面的
        base_init_vel_range = dict(
            x=[-0.5, 0.5],
            y=[-0.5, 0.5],
            z=[-0.5, 0.5],
            roll=[-0.5, 0.5],
            pitch=[-0.5, 0.5],
            yaw=[-0.5, 0.5],
        )

        dof_init_pos_ratio_range = [0.6, 1.3]  # 重置时随机改变 关节初始位置（初始关节位置 *），默认为 [0.5, 1.5]

        randomize_dof_vel = True  # 重置时设置 关节初始速度
        dof_init_vel_range = [-0.1, 0.1]  # 默认为 0.0

        add_obs_latency = True # no latency for obs_action
        randomize_obs_motor_latency = True
        randomize_obs_imu_latency = True
        range_obs_motor_latency = [0, 3]
        range_obs_imu_latency = [0, 3]
        
        add_cmd_action_latency = True
        randomize_cmd_action_latency = True
        range_cmd_action_latency = [0, 5]
        push_towards_goal=  True
    class rewards:
        class scales:
            before_setting=5.0
            # before_setting=2.0
            # before_setting=7.5
            # keep_orientation_before_setting=1.0
            before_setting_foot_contact=0.1
            before_jumping=5.0
            # before_jumping_height=3.0
            # crouch_height=5.0
            # before_jumping=10.0
            landing_buffer=5.0
            # landing_buffer_height=3.0
            # landing_crouch_height=5.0
            # after_jumping=1.0
            after_jumping=5.0
            line_z=16.
            # ang_z=1.
            # line_z=12.
            flight=2.
            # hip_knee_angle_ratio=1.0
            # flight_target_dof_pos=20.0
            base_height_flight=3.
            # base_height_flight=6.
            base_height_stance=-10
            over_height=-20.
            orientation=2.0
            # orientation_flight=10.0
            # orientation_neg=-5.0
            # orientation_proj=-5.0
            # orientation=4.
            # stand_pitch=-1.
            # roll_angle = -1.
            dof_pos=-0.05
            dof_hip_pos=-1.0
            # dof_hip_pos=-5.0
            ang_vel_xy=-0.1
            torques=-0.0001
            # torque_speed_envelope=-2.0
            # torque_speed_envelope=-2.0
            # power_distribution=-1.0e-5
            # torques=-0.00015
            dof_pos_limits=-10.
            dof_vel_limits=-1.
            dof_vel=-0.0001
            # dof_vel=-0.0001
            dof_acc = -2.5e-7
            termination=0.0
            collision=-80.
            action_rate=-0.01
            action_smoothness=-0.01
            feet_contact_forces=-0.1
            land_pos=10.0
            land_yaw=10.0
            tracking_lin_vel=5.0
            # tracking_ang_vel=2.5
            line_vel_stance=-3.
            # ang_vel_stance=-3.
            foot_clearance=-3.
            feet_slip = -0.5
            # landing_foot_position = -2.0
            stand_still = -0.5
            # feet_mirror=0.05
        max_contact_force=150
        # max_contact_force=250
        # before_jump_height = 0.28
        before_setting_height = 0.34
        before_jump_height = 0.25
        # before_jump_height = 0.35
        crouch_height_target = 0.24
        crouch_height_sigma = 0.5
        landing_crouch_height_target = 0.24
        landing_crouch_height_sigma = 0.5
        # base_height_flight = 0.4
        base_height_flight = 0.5
        # base_height_flight = 0.57
        # base_height_flight = 0.62
        landing_buffer_height = 0.25
        after_jump_height = 0.34
        # after_jump_height = 0.35
        # over_height_limit = 0.5
        over_height_limit = 0.62
        # over_height_limit = 0.67
        # terminate_height = 0.6
        terminate_height = 0.67
        # terminate_height = 0.72
        feet_in_flight_height = 0.2
        # feet_in_flight_height = 0.35
        flight_target_joint_angles = {
            'FL_HipX_joint': 0.0,
            'HL_HipX_joint': 0.0,
            'FR_HipX_joint': 0.0,
            'HR_HipX_joint': 0.0,

            'FL_HipY_joint': -0.1,
            'HL_HipY_joint': -0.1,
            'FR_HipY_joint': -0.1,
            'HR_HipY_joint': -0.1,

            'FL_Knee_joint': 0.2,
            'HL_Knee_joint': 0.2,
            'FR_Knee_joint': 0.2,
            'HR_Knee_joint': 0.2
        }
        flight_target_dof_pos_sigma = 0.5
        flight_target_min_base_height = 0.5 #只在base高度大于阈值时计算奖励函数
        # feet_in_flight_height = 0.33
        only_positive_rewards=False
        reward_sigma=0.25
        soft_dof_pos_limit=0.9
    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
            quat = 1.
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
            quat = 0.1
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


class CC1_Spring_Jump_Yaw_PPO(LeggedRobotCfgPPO):
    seed = 1
    runner_class_name = 'OnPolicyRunner'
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
        learning_rate = 1.e-5 #5.e-4
        schedule = 'adaptive' # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.
        sym_loss = True
        # 单帧观测: ang_vel(3), euler(3), command(x, y, yaw, jump),
        # dof_pos(12), dof_vel(12), action(12)。左右镜像时 yaw command 取反。
        obs_permutation = [-0.0001, 1, -2,
                           -3, 4, -5, 6, -7, -8, 9,
                       -13,14,15,-10,11,12,-19,20,21,-16,17,18,
                       -25,26,27,-22,23,24,-31,32,33,-28,29,30,
                       -37,38,39,-34,35,36,-43,44,45,-40,41,42
                       ]
        act_permutation = [ -3, 4, 5, -0.0001, 1, 2, -9, 10, 11,-6, 7, 8,]#关节电机的对陈关系
        frame_stack = 10
        sym_coef = 1.0
    class runner:
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24 # per iteration
        max_iterations =10000 # number of policy updates

        # logging
        save_interval = 500 # check for potential saves every this many iterations
        experiment_name = 'cc1_spring_jump_yaw'
        run_name = ''
        # load and resume
        resume = False
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt
        # resume = True
        # load_run = -1 # -1 = last run
        # checkpoint = -1 # -1 = last saved model
        # resume_path = None # updated from load_run and chkpt
