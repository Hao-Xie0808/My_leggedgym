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
import os
import math
import numpy as np

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
from collections import deque

import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float, get_scale_shift
from legged_gym.utils.helpers import class_to_dict
from legged_gym.envs.Lite3_Trot.Lite3_Platform_config import Lite3_Platform_Cfg
from rsl_rl.datasets.motion_loader import AMPLoader


def _bernstein_torch(n, k, t):
    """Bernstein basis B_k^n(t), evaluated on a torch tensor."""
    coeff = float(math.comb(n, k))
    return coeff * (1.0 - t) ** (n - k) * t ** k


def _bezier_curve_torch(control_points, t):
    """Evaluate a 2-D Bezier curve for batched parameters t."""
    n = control_points.shape[0] - 1
    out = torch.zeros(*t.shape, 2, device=t.device, dtype=t.dtype)
    for k in range(n + 1):
        out += _bernstein_torch(n, k, t).unsqueeze(-1) * control_points[k]
    return out


def _bezier_curve_derivative_torch(control_points, t):
    """Evaluate the derivative with respect to t of a 2-D Bezier curve."""
    n = control_points.shape[0] - 1
    delta_ctrl = n * (control_points[1:] - control_points[:-1])
    out = torch.zeros(*t.shape, 2, device=t.device, dtype=t.dtype)
    for k in range(n):
        out += _bernstein_torch(n - 1, k, t).unsqueeze(-1) * delta_ctrl[k]
    return out


class Lite3_Platform_Robot(BaseTask):
    def __init__(self, cfg: Lite3_Platform_Cfg, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)
        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True

        if self.cfg.env.reference_state_initialization: #replay_amp_data
            print("motion_files dir: ")
            print(self.cfg.env.amp_motion_files)
            self.amp_loader = AMPLoader(motion_files=self.cfg.env.amp_motion_files, device=self.device, time_between_frames=self.dt)
    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """

        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        self.render()
        for _ in range(self.cfg.control.decimation):
            action_delayed = self.update_cmd_action_latency_buffer()
            self.torques = self._compute_torques(action_delayed).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        reset_env_ids,terminal_amp_states = self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf,self.obs_hist_buf ,self.vel_buf, self.rew_buf, self.reset_buf, self.extras, reset_env_ids, terminal_amp_states

    def reset(self):
        """ Reset all robots"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs, privileged_obs, obs_history, explicit_labels, _, _, _,_,_ = self.step(torch.zeros(
            self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs, privileged_obs, obs_history, explicit_labels
    def update_cmd_action_latency_buffer(self):
        actions_scaled = self.actions #* self.cfg.control.action_scale
        if self.cfg.domain_rand.add_cmd_action_latency:
            self.cmd_action_latency_buffer[:,:,1:] = self.cmd_action_latency_buffer[:,:,:self.cfg.domain_rand.range_cmd_action_latency[1]].clone()
            self.cmd_action_latency_buffer[:,:,0] = actions_scaled.clone()
            action_delayed = self.cmd_action_latency_buffer[torch.arange(self.num_envs),:,self.cmd_action_latency_simstep.long()]
        else:
            action_delayed = actions_scaled
        
        return action_delayed

    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations 
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.feet_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 7:10]

        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        self.contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        # Isaac Gym has no ContactSensor.compute_first_contact(). Detect the
        # rising edge before last_contacts is overwritten.
        # self.first_contacts = torch.logical_and(contact, torch.logical_not(self.last_contacts))
        self.first_contact = (self.feet_air_time > 0.) * self.contact_filt
        self.feet_air_time += self.dt

        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        terminal_amp_states = self.get_amp_observations()[env_ids]
        self.reset_idx(env_ids)
        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)

        self.feet_air_time *= ~self.contact_filt
        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        return env_ids,terminal_amp_states

    def check_termination(self):
        """ Check if environments need to be reset
        """
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs
        self.reset_buf |= self.time_out_buf

    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
            self.update_command_curriculum(env_ids)
        
        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)

        self.last_last_actions[env_ids] = 0.
        self.actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.first_contacts[env_ids] = False
        self.last_contacts[env_ids] = False
        self.episode_length_buf[env_ids] = 0
        self.last_feet_vel[env_ids] = 0.
        self.reset_buf[env_ids] = 1
        self._reset_latency_buffer(env_ids)
        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.mesh_type == "trimesh":
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
            # 每种地形类型(smooth_slope/rough_slope/stairs_down/stairs_up/obstacles/highplatform)的平均水平
            if not hasattr(self, "_col_terrain_types"):
                # 课程模式下 choice = j/num_cols + 0.001, 按 proportions 累积区间映射地形类型
                props = np.cumsum(self.cfg.terrain.terrain_proportions)
                def _col_type(j):
                    c = j / self.cfg.terrain.num_cols + 0.001
                    if c < props[0]: return "smooth_slope"
                    elif c < props[1]: return "rough_slope"
                    elif c < props[3]: return "stairs_down" if c < props[2] else "stairs_up"
                    elif c < props[4]: return "obstacles"
                    else: return "highplatform"
                self._col_terrain_types = [_col_type(j) for j in range(self.cfg.terrain.num_cols)]
            col_type_t = torch.tensor([{"smooth_slope": 0, "rough_slope": 1, "stairs_down": 2,
                                        "stairs_up": 3, "obstacles": 4, "highplatform": 5}[t]
                                       for t in self._col_terrain_types], device=self.device)
            for tid, tname in enumerate(["smooth_slope", "rough_slope", "stairs_down",
                                         "stairs_up", "obstacles", "highplatform"]):
                env_mask = torch.isin(self.terrain_types, (col_type_t == tid).nonzero(as_tuple=False).flatten())
                if env_mask.any():
                    self.extras["episode"][f"terrain_level_{tname}"] = torch.mean(self.terrain_levels[env_mask].float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
        self.base_quat[env_ids] = self.root_states[env_ids, 3:7]
        self.projected_gravity[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.gravity_vec[env_ids])
        self.base_lin_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 7:10])
        self.base_ang_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 10:13])
        #这里要把全局坐标系下的速度和角速度都转换到局部坐标系下，控制前进是控制向基座坐标系下的前进方向，而不是全局坐标系下的前进方向
        for i in range(self.obs_history.maxlen):
            self.obs_history[i][env_ids] *= 0
        for i in range(self.critic_history.maxlen):
            self.critic_history[i][env_ids] *= 0
        self.obs_hist_buf[env_ids] = 0
    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_observations(self):
        # CENet history ends at the previous observation.  At this point
        # self.obs_buf still contains o_(t-1); o_t is constructed below.
        single_obs_dim = self.cfg.env.num_single_obs
        previous_obs = self.obs_buf[:, -single_obs_dim:].clone()
        previous_obs[:, 6:9] = 0.0  # clear command to avoid VAE reconstructing it from history.
        # reset_idx() has already cleared obs_hist_buf for terminated envs.
        # Do not reinsert their terminal observation into the new episode.
        previous_obs[self.reset_buf.bool()] = 0.0
        self.obs_hist_buf = torch.cat(
            (self.obs_hist_buf[:, single_obs_dim:], previous_obs), dim=-1
        )

        obs_buf = torch.cat((
            self.base_ang_vel * self.obs_scales.ang_vel, 
            self.projected_gravity,                
            self.commands[:, :3] * self.commands_scale, 
            (self.dof_pos - self.default_dof_pos) *
            self.obs_scales.dof_pos,  
            self.dof_vel * self.obs_scales.dof_vel,                        
            self.actions     
        ), dim=-1)
        # print("self.command",self.commands[0, :3])
        self.vel_buf= self.base_lin_vel * self.obs_scales.lin_vel
        if self.add_noise:  
            # print("obs_noise",obs_buf.shape,self.noise_scale_vec.shape)
            obs_now = obs_buf.clone() + (2 * torch.rand_like(obs_buf) -1) * self.noise_scale_vec * self.cfg.noise.noise_level
        else:
            obs_now = obs_buf.clone()

        clip_obs = self.cfg.normalization.clip_observations
        obs_now = torch.clip(obs_now, -clip_obs, clip_obs)

        contact_forces_scale, contact_forces_shift = get_scale_shift(self.cfg.normalization.contact_force_range)

        self.privileged_obs_buf = torch.cat((
            torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements,
            self.base_lin_vel * self.obs_scales.lin_vel,
            self.friction_coeffs,
            self.restitution_coeffs,
            self.p_gains_multiplier ,             # num_actions
            self.d_gains_multiplier,             # num_actions
            # torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) * 1e-3,  # foot contact forces (4,)
            (self.contact_forces.view(self.num_envs, -1) - contact_forces_shift) * contact_forces_scale,
            self.base_ang_vel * self.obs_scales.ang_vel,                   # 3
            self.projected_gravity,                                         # 3
            self.commands[:, :3] * self.commands_scale,                     # 3
            (self.dof_pos - self.default_dof_pos) *self.obs_scales.dof_pos,  # num_dofs
            self.dof_vel * self.obs_scales.dof_vel,                         # num_dofs
            self.actions   
        ), dim=-1)#后面45维是当前无噪声obs，用作VAE重建目标
        # print("!!!!!!!!!!!!!!!!!!!!!11",self.privileged_obs_buf.shape)

        self.obs_history.append(obs_now)
        self.critic_history.append(self.privileged_obs_buf)

        obs_buf_all = torch.stack([self.obs_history[i]
                                   for i in range(self.obs_history.maxlen)], dim=1)  # N,T,K

        self.obs_buf = obs_buf_all.reshape(self.num_envs, -1)  # N, T*K
        self.privileged_obs_buf = torch.cat([self.critic_history[i] for i in range(self.cfg.env.c_frame_stack)], dim=1)

    def get_amp_observations(self):
        return torch.cat((self.dof_pos, self.base_lin_vel, self.base_ang_vel, self.dof_vel,self._get_base_heights().unsqueeze(1)), dim=-1)
    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2  # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain)
        if mesh_type == 'plane':
            self._create_ground_plane()
        elif mesh_type == 'heightfield':
            self._create_heightfield()
        elif mesh_type == 'trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()
    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    #------------- Callbacks --------------
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id==0:
                # prepare friction randomization
                friction_range = self.cfg.domain_rand.friction_range
                self.friction_coeffs = torch_rand_float(friction_range[0], friction_range[1], (self.num_envs, 1), device=self.device)

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        
        if self.cfg.domain_rand.randomize_restitution:
            if env_id==0:
                # prepare friction randomization
                restitution_range = self.cfg.domain_rand.restitution_range
                self.restitution_coeffs = torch_rand_float(restitution_range[0], restitution_range[1], (self.num_envs, 1), device=self.device)

            for s in range(len(props)):
                props[s].restitution = self.restitution_coeffs[env_id]
        return props

    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        if self.cfg.domain_rand.randomize_pd_gains:
            self.p_gains_multiplier[env_id, :] = torch_rand_float(self.cfg.domain_rand.stiffness_multiplier_range[0], self.cfg.domain_rand.stiffness_multiplier_range[1], (1, self.num_actions), device=self.device)
            self.d_gains_multiplier[env_id, :] = torch_rand_float(self.cfg.domain_rand.damping_multiplier_range[0], self.cfg.domain_rand.damping_multiplier_range[1], (1, self.num_actions), device=self.device)   
            self.torques_multiplier[env_id, :] = torch_rand_float(self.cfg.domain_rand.torque_multiplier_range[0], self.cfg.domain_rand.torque_multiplier_range[1], (1, self.num_actions), device=self.device)
        if self.cfg.domain_rand.randomize_motor_zero_offset:
            self.motor_zero_offsets[env_id, :] = torch_rand_float(self.cfg.domain_rand.motor_zero_offset_range[0], self.cfg.domain_rand.motor_zero_offset_range[1], (1,self.num_actions), device=self.device)
        # reset buffers
        return props
    def _process_rigid_body_props(self, props, env_id):
        # randomize base mass
        if self.cfg.domain_rand.randomize_base_mass:
            self.added_base_masses = torch_rand_float(self.cfg.domain_rand.added_base_mass_range[0], self.cfg.domain_rand.added_base_mass_range[1], (1, 1), device=self.device)
            props[0].mass += self.added_base_masses

        # randomize link masses
        if self.cfg.domain_rand.randomize_link_mass:
            self.multiplied_link_masses_ratio = torch_rand_float(self.cfg.domain_rand.multiplied_link_mass_range[0], self.cfg.domain_rand.multiplied_link_mass_range[1], (1, self.num_bodies-1), device=self.device)
    
            for i in range(1, len(props)):
                props[i].mass *= self.multiplied_link_masses_ratio[0,i-1]

        # randomize base com
        if self.cfg.domain_rand.randomize_base_com:
            self.added_base_com = torch_rand_float(self.cfg.domain_rand.added_base_com_range[0], self.cfg.domain_rand.added_base_com_range[1], (1, 3), device=self.device)
            props[0].com += gymapi.Vec3(self.added_base_com[0, 0], self.added_base_com[0, 1],self.added_base_com[0, 2])
        return props

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        #
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            # self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -3., 3.)
            self.commands[:, 2] = torch.clip(1.0*wrap_to_pi(self.commands[:, 3] - heading), -3., 3.)
            # self.commands[:, 2] = torch.clip(1.5*wrap_to_pi(self.commands[:, 3] - heading), -3., 3.)
        # These dedicated envs must keep only a positive x command.  Apply
        # this every control step so the global heading controller cannot
        # reintroduce a yaw command after command resampling.
        if hasattr(self, "straight_upstairs_env_mask"):
            self.commands[self.straight_upstairs_env_mask, 1:3] = 0.0
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
            self.measured_feet_heights = self._get_feet_heights()
        if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()
        if self.cfg.domain_rand.disturbance and (self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
            self._disturbance_robots()
    def _resample_commands(self, env_ids):
        """ Randommly select commands of some environments
        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        if len(env_ids) == 0:
            return
        # max_vel=1.0
        # current_iter = self.common_step_counter // 24
        # if current_iter>15000 and current_iter<20000:
        #     max_vel=1.2
        # if current_iter>20000 and current_iter<30000:
        #     max_vel=1.4
        # if current_iter>30000:
        #     max_vel=1.5
        # self.commands[env_ids, 0] = torch_rand_float(-max_vel, max_vel, (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        # high_vel_env_ids = (env_ids < (self.num_envs * 0.2))
        # high_vel_env_ids = env_ids[high_vel_env_ids.nonzero(as_tuple=True)]

        # self.commands[high_vel_env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(high_vel_env_ids), 1), device=self.device).squeeze(1)

        # # set y commands of high vel envs to zero
        # self.commands[high_vel_env_ids, 1:2] *= (torch.norm(self.commands[high_vel_env_ids, 0:1], dim=1) < 1.0).unsqueeze(1)

        # set small commands to zero
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

        # 随机划分互不重叠的站立环境和原地转向环境。
        command_group = torch.rand(len(env_ids), device=self.device)
        standing_mask = command_group < self.cfg.commands.rel_standing_envs
        rotate_mask = (
            (command_group >= self.cfg.commands.rel_standing_envs)
            & (command_group < self.cfg.commands.rel_standing_envs + self.cfg.commands.rel_rotate_envs)
        )

        # standing envs：前三位 command 全部清零
        if self.cfg.commands.stand_still_command:
            standing_env_ids = env_ids[standing_mask]
            self.commands[standing_env_ids, :3] = 0.0
            if self.cfg.commands.heading_command:
                forward = quat_apply(self.base_quat[standing_env_ids], self.forward_vec[standing_env_ids])
                heading = torch.atan2(forward[:, 1], forward[:, 0])
                self.commands[standing_env_ids, 3] = heading
            else:
                self.commands[standing_env_ids, 3] = 0.0

        # rotate envs：线速度清零，保留已采样的 yaw/heading command
        if self.cfg.commands.rotate_command:
            rotate_env_ids = env_ids[rotate_mask]
            self.commands[rotate_env_ids, :2] = 0.0

        # Override the generic standing/rotating/omnidirectional sampling for
        # the fixed straight-upstairs subset.  Positive x makes the robot move
        # forward from the center platform and climb the surrounding stairs.
        if hasattr(self, "straight_upstairs_env_mask"):
            straight_env_ids = env_ids[self.straight_upstairs_env_mask[env_ids]]
            if len(straight_env_ids) > 0:
                x_min, x_max = self.cfg.commands.straight_upstairs_x_range
                self.commands[straight_env_ids, 0] = torch_rand_float(
                    x_min,
                    x_max,
                    (len(straight_env_ids), 1),
                    device=self.device,
                ).squeeze(1)
                self.commands[straight_env_ids, 1:3] = 0.0
                self.commands[straight_env_ids, 3] = 0.0
            
        # Apply platform commands last so standing/rotating sampling cannot
        # overwrite them. The terrain has steps on both sides of the spawn.
        if self.cfg.terrain.mesh_type not in ["heightfield", "trimesh"]:
            return
        hp_env_ids = env_ids[self.platform_terrain_env_mask[env_ids]]
        if len(hp_env_ids) == 0:
            return
        hp_cfg = self.cfg.commands.highplatform
        # Fixed direction per env, as in M20: even IDs move backwards,
        # odd IDs move forwards. Resampling changes speed, not direction.
        # for direction_mask, speed_range in (
        #     (hp_env_ids % 2 == 0, hp_cfg.lin_vel_x_neg),
        #     (hp_env_ids % 2 != 0, hp_cfg.lin_vel_x_pos),
        # ):
        #     direction_ids = hp_env_ids[direction_mask]
        #     self.commands[direction_ids, 0] = torch_rand_float(
        #         *speed_range, (len(direction_ids), 1), device=self.device
        #     ).squeeze(1)

        self.commands[hp_env_ids, 0] = torch_rand_float(
            *hp_cfg.lin_vel_x_pos, (len(hp_env_ids), 1), device=self.device
        ).squeeze(1)
        self.commands[hp_env_ids, 1] = torch_rand_float(
            *hp_cfg.lin_vel_y, (len(hp_env_ids), 1), device=self.device
        ).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[hp_env_ids, 3] = torch_rand_float(
                *hp_cfg.heading, (len(hp_env_ids), 1), device=self.device
            ).squeeze(1)
        else:
            self.commands[hp_env_ids, 2:4] = 0.0

        # # set small commands to zero
        # self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        # pd controller
        actions_scaled = actions * self.cfg.control.action_scale
        torques = self.p_gains_multiplier * self.p_gains*(actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains_multiplier * self.d_gains*self.dof_vel
        torques*=self.torques_multiplier
        return torch.clip(torques, -self.torque_limits, self.torque_limits)
    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        self.dof_pos[env_ids] = self.default_dof_pos #* torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    def _reset_latency_buffer(self,env_ids):
        if self.cfg.domain_rand.add_cmd_action_latency:   
            self.cmd_action_latency_buffer[env_ids, :, :] = 0.0
            if self.cfg.domain_rand.randomize_cmd_action_latency:
                self.cmd_action_latency_simstep[env_ids] = torch.randint(self.cfg.domain_rand.range_cmd_action_latency[0], 
                                                           self.cfg.domain_rand.range_cmd_action_latency[1]+1,(len(env_ids),),device=self.device) 
            else:
                self.cmd_action_latency_simstep[env_ids] = self.cfg.domain_rand.range_cmd_action_latency[1]
    
    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        max_w = self.cfg.domain_rand.max_push_ang_vel
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device)
        self.root_states[:, 10:12]=torch_rand_float(-max_w, max_w, (self.num_envs, 2), device=self.device)
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _disturbance_robots(self):
        """ Random add disturbance force to the robots.
        """
        disturbance = torch_rand_float(self.cfg.domain_rand.disturbance_range[0], self.cfg.domain_rand.disturbance_range[1], (self.num_envs, 3), device=self.device)
        self.disturbance[:, 0, :] = disturbance
        self.gym.apply_rigid_body_force_tensors(self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance), space=gymapi.CoordinateSpace.LOCAL_SPACE)

    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        # robots that walked far enough progress to harder terains
        move_up = distance > self.terrain.env_length / 2
        # robots that walked less than half of their required distance go to simpler terrains
        move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
        self._update_gait_level_from_terrain_mean(self.terrain_levels)

    def _update_gait_level_from_terrain_mean(self, terrain_level_mean):
        """Update the global gait curriculum scale from mean terrain level."""
        mean_tensor = torch.as_tensor(terrain_level_mean, dtype=torch.float32)
        if mean_tensor.numel() == 0:
            mean_val = 0.0
        else:
            mean_val = float(torch.mean(mean_tensor).item())

        if math.isnan(mean_val) or math.isinf(mean_val):
            mean_val = 0.0

        if mean_val <= 0.0:
            self.gait_level = 0.0
        elif mean_val < 3.0:
            self.gait_level = math.exp(mean_val - 3.0)
        else:
            self.gait_level = 1.0
        return self.gait_level

    def _get_gait_level_tensor(self):
        """Return the global gait level with one value per environment."""
        return torch.full(
            (self.num_envs,), self.gait_level,
            dtype=torch.float32, device=self.device
        )

    def update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        low_vel_env_ids = (env_ids > (self.num_envs * 0.2))
        high_vel_env_ids = (env_ids < (self.num_envs * 0.2))
        low_vel_env_ids = env_ids[low_vel_env_ids.nonzero(as_tuple=True)]
        high_vel_env_ids = env_ids[high_vel_env_ids.nonzero(as_tuple=True)]
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if (torch.mean(self.episode_sums["tracking_lin_vel"][low_vel_env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]) and (torch.mean(self.episode_sums["tracking_lin_vel"][high_vel_env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]):
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.2, -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.2, 0., self.cfg.commands.max_curriculum)

    # def update_command_curriculum(self, env_ids):
    #     """ Implements a curriculum of increasing commands

    #     Args:
    #         env_ids (List[int]): ids of environments being reset
    #     """
    #     # If the tracking reward is above 80% of the maximum, increase the range of commands
    #     if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]:
    #         self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.)
    #         self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.5, 0., self.cfg.commands.max_curriculum)

    def _get_noise_scale_vec(self):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_vec[0: 3] = noise_scales.ang_vel * self.obs_scales.ang_vel   # ang vel
        noise_vec[3:6] = noise_scales.gravity
        noise_vec[6:9] = 0.  # commands
        noise_vec[9: 21] = noise_scales.dof_pos * self.obs_scales.dof_pos
        noise_vec[21: 33] = noise_scales.dof_vel * self.obs_scales.dof_vel
        noise_vec[33: 45] = 0.  # previous actions
        return noise_vec

    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis
        self.feet_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 7:10]
        self.last_feet_vel = torch.zeros(self.num_envs, len(self.feet_indices), 3, dtype=torch.float, device=self.device, requires_grad=False)
        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec()
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self._init_highplatform_dof_vel_limits()
        self.commands = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self._init_straight_upstairs_env_mask()
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)  
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.first_contacts = torch.zeros_like(self.last_contacts)
        self.gait_level = 0.0
        if hasattr(self, "terrain_levels"):
            self._update_gait_level_from_terrain_mean(self.terrain_levels)

        self.platform_terrain_env_mask = self._init_platform_terrain_env_mask()
        
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
            self.base_height_points = self._init_base_height_points()
            self.feet_height_points= self._init_feet_height_points()
        self.measured_heights = self._get_heights()
        self.measured_feet_heights = self._get_feet_heights()

        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            self.default_dof_pos[i] = self.cfg.init_state.default_joint_angles[name]
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        self.obs_history = deque(maxlen=self.cfg.env.frame_stack)
        self.critic_history = deque(maxlen=self.cfg.env.c_frame_stack)
        for _ in range(self.cfg.env.frame_stack):
            self.obs_history.append(torch.zeros(
                self.num_envs, self.cfg.env.num_single_obs, dtype=torch.float, device=self.device))
        for _ in range(self.cfg.env.c_frame_stack):
            self.critic_history.append(torch.zeros(self.num_envs, self.cfg.env.single_num_privileged_obs, dtype=torch.float, device=self.device))
        #通信延迟 cmd延迟，obs延迟 ，imu延迟
        self.cmd_action_latency_buffer = torch.zeros(self.num_envs,self.num_actions,self.cfg.domain_rand.range_cmd_action_latency[1]+1,device=self.device)
        self.cmd_action_latency_simstep = torch.zeros(self.num_envs, dtype=torch.long, device=self.device) 
        self.obs_motor_latency_simstep = torch.zeros(self.num_envs, dtype=torch.long, device=self.device) 
        self.obs_imu_latency_simstep = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  
        self._reset_latency_buffer(torch.arange(self.num_envs, device=self.device))
        self.obs_hist_buf=torch.zeros(self.num_envs, self.cfg.env.num_history_obs,  dtype=torch.float, device=self.device)
        self.vel_buf=torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.disturbance = torch.zeros(self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device, requires_grad=False)

    def _init_straight_upstairs_env_mask(self):
        """Select a fixed, evenly distributed subset of ascending-stairs envs."""
        self.straight_upstairs_env_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        ratio = float(self.cfg.commands.straight_upstairs_env_ratio)
        if ratio <= 0.0 or not self.custom_origins:
            return
        if ratio > 1.0:
            raise ValueError("straight_upstairs_env_ratio must be in [0, 1]")
        if len(self.terrain.proportions) < 3:
            raise ValueError(
                "At least three terrain proportions are required to identify "
                "ascending-stairs environments"
            )

        # Terrain.make_terrain() assigns ascending stairs to the cumulative
        # interval [proportions[1], proportions[2]).  terrain_types is fixed
        # for each env even when its curriculum level changes.
        terrain_choice = (
            self.terrain_types.float() / self.cfg.terrain.num_cols + 0.001
        )
        upstairs_mask = (
            (terrain_choice >= self.terrain.proportions[1])
            & (terrain_choice < self.terrain.proportions[2])
        )
        upstairs_env_ids = upstairs_mask.nonzero(as_tuple=False).flatten()
        num_selected = int(round(ratio * len(upstairs_env_ids)))
        if num_selected == 0:
            return

        # Even spacing avoids consuming RNG state and distributes the selected
        # envs across all ascending-stair terrain columns.
        selection = torch.linspace(
            0,
            len(upstairs_env_ids) - 1,
            steps=num_selected,
            device=self.device,
        ).round().long()
        self.straight_upstairs_env_mask[upstairs_env_ids[selection]] = True
        print(
            "Straight-upstairs command envs: "
            f"{num_selected}/{len(upstairs_env_ids)} ascending-stairs envs"
        )

    def _init_platform_terrain_env_mask(self):
        """Select envs whose fixed terrain column corresponds to high platforms."""
        platform_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        if not self.custom_origins:
            return platform_mask
        if len(self.terrain.proportions) < 6:
            return platform_mask

        # Terrain.make_terrain() assigns high platforms to the cumulative
        # interval [proportions[4], proportions[5]).  terrain_types is fixed
        # for each env even when terrain_levels changes.
        terrain_choice = (
            self.terrain_types.float() / self.cfg.terrain.num_cols + 0.001
        )
        platform_mask = (
            (terrain_choice >= self.terrain.proportions[4])
            & (terrain_choice < self.terrain.proportions[5])
        )
        print(
            "Platform command envs: "
            f"{int(platform_mask.sum().item())}/{self.num_envs} high-platform envs"
        )
        return platform_mask

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, which will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)
    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.terrain.cfg.horizontal_scale
        hf_params.row_scale = self.terrain.cfg.horizontal_scale
        hf_params.vertical_scale = self.terrain.cfg.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows 
        hf_params.transform.p.x = -self.terrain.cfg.border_size 
        hf_params.transform.p.y = -self.terrain.cfg.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        # """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size 
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment, 
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        print(f"body_names: {body_names}")
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        print(f"dof_names: {self.dof_names}")
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])
        self.torques_multiplier = torch.ones(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,requires_grad=False)
        self.motor_zero_offsets = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) 
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains_multiplier = torch.ones(self.num_envs,self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains_multiplier = torch.ones(self.num_envs,self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), (self.num_envs/self.cfg.terrain.num_cols), rounding_mode='floor').to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        else:
            terrain_props = np.cumsum(self.cfg.terrain.terrain_proportions)
            # Column j maps to terrain via choice = j / num_cols + 0.001; highplatform is the last type.
            self.highplatform_col_min = int(np.ceil((terrain_props[-2] - 0.001) * self.cfg.terrain.num_cols))
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)
    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose) 
    def _draw_debug_feet_vis(self):
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 0, 1))
        for i in range(self.num_envs):
            for j in range(len(self.feet_indices)):
                base_pos = (self.feet_pos[i,j,:3]).cpu().numpy()
                heights = self.measured_feet_heights[j][i].cpu().numpy()
                height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.feet_height_points[i]).cpu().numpy()
                for j in range(heights.shape[0]):
                    x = height_points[j, 0] + base_pos[0]
                    y = height_points[j, 1] + base_pos[1]
                    z = heights[j]
                    sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                    gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose) 
    def _init_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _init_base_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_base_height_points, 3)
        """
        y = torch.tensor([-0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15], device=self.device, requires_grad=False)
        x = torch.tensor([-0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_base_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points
    
    def _init_feet_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_base_height_points, 3)
        """
        y = torch.tensor([-0.05,0.0,0.05], device=self.device, requires_grad=False)
        x = torch.tensor([-0.05,0.0,0.05], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_feet_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_feet_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points
    def _get_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    def _get_base_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return self.root_states[:, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_base_height_points), self.base_height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_base_height_points), self.base_height_points) + (self.root_states[:, :3]).unsqueeze(1)


        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)
        # heights = (heights1 + heights2 + heights3) / 3

        base_height =  heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - base_height, dim=1)

        return base_height

    def _get_terrain_normals(self):
        """Estimate the upward terrain normal below the base in world frame.

        A least-squares plane is fitted to the height samples in
        ``base_height_points``.  Compared with using one height-field triangle,
        this gives a useful effective slope on discrete terrain such as stairs.
        """
        if self.cfg.terrain.mesh_type == 'plane':
            normals = torch.zeros(self.num_envs, 3, device=self.device)
            normals[:, 2] = 1.0
            return normals
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't estimate terrain normals with terrain mesh type 'none'")

        points = quat_apply_yaw(
            self.base_quat.repeat(1, self.num_base_height_points),
            self.base_height_points
        ) + self.root_states[:, :3].unsqueeze(1)

        sample_indices = ((points[:, :, :2] + self.terrain.cfg.border_size)
                          / self.terrain.cfg.horizontal_scale).long()
        px = torch.clip(sample_indices[:, :, 0], 0, self.height_samples.shape[0] - 2)
        py = torch.clip(sample_indices[:, :, 1], 0, self.height_samples.shape[1] - 2)
        heights = torch.minimum(
            torch.minimum(self.height_samples[px, py], self.height_samples[px + 1, py]),
            self.height_samples[px, py + 1]
        ).float() * self.terrain.cfg.vertical_scale

        # Fit z = a*x + b*y + c after centering each environment's samples.
        x = points[:, :, 0] - points[:, :, 0].mean(dim=1, keepdim=True)
        y = points[:, :, 1] - points[:, :, 1].mean(dim=1, keepdim=True)
        z = heights - heights.mean(dim=1, keepdim=True)
        xx = torch.sum(x * x, dim=1)
        xy = torch.sum(x * y, dim=1)
        yy = torch.sum(y * y, dim=1)
        xz = torch.sum(x * z, dim=1)
        yz = torch.sum(y * z, dim=1)
        det = torch.clamp(xx * yy - xy * xy, min=1e-8)
        a = (xz * yy - yz * xy) / det
        b = (yz * xx - xz * xy) / det

        normals = torch.stack((-a, -b, torch.ones_like(a)), dim=1)
        return normals / torch.clamp(torch.norm(normals, dim=1, keepdim=True), min=1e-8)
    def _get_feet_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_feet_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")
        feet_height=torch.zeros(len(self.feet_indices),self.num_envs,self.num_feet_points, device=self.device, requires_grad=False)
        for i in range(len(self.feet_indices)):
            if env_ids:
                points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_feet_points), self.feet_height_points[env_ids]) + (self.feet_pos[env_ids,i,:3]).unsqueeze(1)
            else:
                points = quat_apply_yaw(self.base_quat.repeat(1, self.num_feet_points), self.feet_height_points) + (self.feet_pos[:,i,:3]).unsqueeze(1)


            points += self.terrain.cfg.border_size
            points = (points/self.terrain.cfg.horizontal_scale).long()
            px = points[:, :, 0].view(-1)
            py = points[:, :, 1].view(-1)
            px = torch.clip(px, 0, self.height_samples.shape[0]-2)
            py = torch.clip(py, 0, self.height_samples.shape[1]-2)

            heights1 = self.height_samples[px, py]
            heights2 = self.height_samples[px+1, py]
            heights3 = self.height_samples[px, py+1]
            heights = torch.min(heights1, heights2)
            heights = torch.min(heights, heights3)
            feet_height[i]=heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale #num_envs,187(x point * y point)

        return feet_height
    # ------------ reward functions----------------

    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])*torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        # upright_scale = torch.square((-self.projected_gravity[:, 2]).clip(min=0.)) / 2.0 
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_ang_vel_xy_platform(self):
        """Penalize body x angular velocity on platforms, x/y elsewhere."""
        roll_penalty = torch.square(self.base_ang_vel[:, 0])
        pitch_penalty = torch.square(self.base_ang_vel[:, 1])
        penalty = roll_penalty + pitch_penalty * (~self.platform_terrain_env_mask)
        return penalty #* torch.clamp(-self.projected_gravity[:, 2], 0, 1)

    def _reward_orientation(self):
        # Penalize non flat base orientation
        # upright_scale = torch.square((-self.projected_gravity[:, 2]).clip(min=0.)) / 2.0
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1) *torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_orientation_platform(self):
        """Penalize roll on high platforms, and roll/pitch on other terrains."""
        # Gravity y measures roll about body x; gravity x measures pitch about
        # body y. Allow climbing pitch in envs assigned to high-platform terrain.
        roll_penalty = torch.square(self.projected_gravity[:, 1])
        pitch_penalty = torch.square(self.projected_gravity[:, 0])
        penalty = roll_penalty + pitch_penalty * (~self.platform_terrain_env_mask)
        return penalty #* torch.clamp(-self.projected_gravity[:, 2], 0, 1)

    def _reward_base_terrain_alignment(self):
        """Penalize the angle between the base z axis and local terrain normal."""
        terrain_normals = self._get_terrain_normals()
        base_z = torch.zeros(self.num_envs, 3, device=self.device)
        base_z[:, 2] = 1.0
        base_z = quat_apply(self.base_quat, base_z)
        cosine = torch.sum(base_z * terrain_normals, dim=1).clamp(-1.0, 1.0)
        return 1.0 - cosine

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = self._get_base_heights()
        # upright_scale = torch.square((-self.projected_gravity[:, 2]).clip(min=0.)) / 5.0
        return torch.square(base_height - self.cfg.rewards.base_height_target) *torch.clamp(-self.projected_gravity[:,2],0,1)
        # return torch.square(base_height - self.cfg.rewards.base_height_target) * self._get_gait_level_tensor()

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_power(self):
        # Penalize power consumption
        return torch.sum(torch.abs(self.torques * self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_power_distribution(self):
        power = self.torques*self.dof_vel
        return torch.var(torch.abs(power),dim=1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_action_smoothness(self):
        '''Penalize action smoothness'''
        action_smoothness_cost = torch.sum(torch.square(self.actions - 2*self.last_actions + self.last_last_actions), dim=-1)
        return action_smoothness_cost

    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.)  # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_stand_still(self):
        # Penalize motion at zero commands
        upright_scale = torch.square((-self.projected_gravity[:, 2]).clip(min=0.)) / 2.0
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)*(torch.norm(self.commands[:, :3], dim=1) < 0.1) #* upright_scale

    def _reward_stand_nice(self):
        condition = (torch.norm(self.commands[:, :2], dim=1) < 0.2) & (
                            torch.abs(self.commands[:, 2]) < 0.05)  # commands XY方向线速度 > 0.1m/s 或 yaw方向角速度 > 0.05rad/s 时才奖励
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (1 - self.projected_gravity[:,2]) * (torch.norm(self.commands[:, :3], dim=1) < 0.2)
        # return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (1 - self.projected_gravity[:,2]) * condition.float()

    def _reward_stand_still_yaw(self):
        is_stand_still = torch.norm(self.commands[:, :3], dim=1) < 0.2
        return torch.abs(self.base_ang_vel[:, 2]) * is_stand_still.float()

    def _reward_stand_still_feet_contact(self):
        # Penalize if any foot is not in contact while a standstill command is given
        stand_mask = torch.norm(self.commands[:, :3], dim=1) < 0.2
        # feet_in_contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        num_foot_in_contact = torch.sum(self.contact_filt, dim=1).float()
        return num_foot_in_contact * stand_mask / 4

    def _reward_stand_still_foot_pos(self):
        is_stand_still = (torch.norm(self.commands[:, :3], dim=1) < 0.2)

        cur_footpos_translated = self.feet_pos - self.root_states[:, :3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])

        stance_width = 0.32
        stance_length = 0.34
        target_feet_pos = torch.tensor([
            [ stance_length / 2,  stance_width / 2],  # FL
            [ stance_length / 2, -stance_width / 2],  # FR
            [-stance_length / 2,  stance_width / 2],  # RL
            [-stance_length / 2, -stance_width / 2],  # RR
        ], device=self.device).unsqueeze(0).expand(self.num_envs, -1, -1)

        feet_xy_error = footpos_in_body_frame[:, :, :2] - target_feet_pos
        penalty = torch.sum(torch.square(feet_xy_error), dim=(1, 2))
        return penalty * is_stand_still.float()
    
    def _reward_has_contact(self):
        contact_filt = 1.*self.contact_filt
        condition = (torch.norm(self.commands[:, :2], dim=1) < 0.2) & (
                            torch.abs(self.commands[:, 2]) < 0.05)  # commands XY方向线速度 > 0.1m/s 或 yaw方向角速度 > 0.05rad/s 时才奖励
                
        # return condition*torch.sum(contact_filt,dim=-1)/4  * (torch.norm(self.commands[:, :3], dim=1) < 0.2)
        return torch.sum(contact_filt,dim=-1)/4  * (torch.norm(self.commands[:, :3], dim=1) < 0.2)

    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)

    def _reward_square_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum(torch.square((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.)), dim=1)

    def _reward_foot_slide(self):
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        
        cost_slide = torch.sum(self.contact_filt * foot_leteral_vel, dim=1)#*torch.clamp(-self.projected_gravity[:,2],0,1)
        return cost_slide*torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_impact_reduction(self):
        """
        Penalize changes in vertical (z) foot velocity to reduce impact noise (based on Disney's Olaf paper)
        Formula: -Σi∈{feet} min(Δv²i,z , Δv²max)
        The saturation prevents large velocity changes during contact resolution from destabilizing critic learning.
        """
        # Maximum squared velocity change (saturation threshold) - can be tuned
        delta_v_max_squared = 2.0  # m²/s²
        
        # Compute change in vertical velocity for each foot
        delta_v_z = self.feet_vel[:, :, 2] - self.last_feet_vel[:, :, 2]  # [num_envs, num_feet]
        delta_v_z_squared = delta_v_z ** 2
        
        # Apply saturation and sum over all feet
        saturated_delta = torch.minimum(delta_v_z_squared, torch.tensor(delta_v_max_squared, device=self.device))
        total_impact = torch.sum(saturated_delta, dim=1)
        
        # Update last foot velocities for next timestep
        self.last_feet_vel[:] = self.feet_vel
        
        # Return negative (penalty)
        return total_impact

    def _reward_foot_impact_velocity(self):
        """Penalize excessive downward foot speed on the first contact frame.

        This is the Isaac Gym equivalent of Isaac Lab's
        ``ContactSensor.compute_first_contact`` based reward.  ``feet_vel`` is
        already the rigid-body linear velocity in world coordinates.
        """
        downward_speed = torch.clamp(-self.feet_vel[:, :, 2], min=0.0)
        downward_speed = torch.clamp(
            downward_speed - self.cfg.rewards.foot_impact_speed_threshold,
            min=0.0
        )
        penalty = torch.sum(
            self.contact_filt.float() * torch.abs(downward_speed),
            dim=1
        )
        return penalty *torch.clamp(-self.projected_gravity[:,2],0,1)#* self._get_gait_level_tensor()
    
    def _reward_default_pos(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) 
    
    def _reward_stumble(self):
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_feet_air_time_lin_xy(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        # contact_filt = torch.logical_or(contact, self.last_contacts) 
        # self.last_contacts = contact
        # first_contact = (self.feet_air_time > 0.) * self.contact_filt
        # self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * self.first_contact, dim=1) # reward only on first contact with the ground
        # condition = (torch.norm(self.commands[:, :2], dim=1) < 0.2) & (
        #             torch.abs(self.commands[:, 2]) > 0.2)  # commands XY方向线速度 > 0.1m/s 或 yaw方向角速度 > 0.05rad/s 时才奖励
        condition = torch.norm(self.commands[:, :2], dim=1) > 0.2
        rew_airTime *= condition.float()
        # self.feet_air_time *= ~self.contact_filt
        return rew_airTime

    def _reward_feet_air_time_ang_z(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        # contact_filt = torch.logical_or(contact, self.last_contacts) 
        # self.last_contacts = contact
        # first_contact = (self.feet_air_time > 0.) * self.contact_filt
        # self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * self.first_contact, dim=1) # reward only on first contact with the ground
        # condition = (torch.norm(self.commands[:, :2], dim=1) < 0.2) & (
        #             torch.abs(self.commands[:, 2]) > 0.2)  # commands XY方向线速度 > 0.1m/s 或 yaw方向角速度 > 0.05rad/s 时才奖励
        condition = torch.abs(self.commands[:, 2]) > 0.2
        rew_airTime *= condition.float()
        # self.feet_air_time *= ~self.contact_filt
        return rew_airTime
    
    def _reward_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        return torch.sum(height_error * foot_leteral_vel, dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_hip_pos(self):
        """ Reward for the hip joint position close to default position
        """
        hip_joint_indices = [0, 3, 6, 9]
        dof_pos_error = torch.sum(torch.square(
            self.dof_pos[:, hip_joint_indices] - 
            self.default_dof_pos[:, hip_joint_indices]), dim=-1)
        upright_scale = torch.square((-self.projected_gravity[:, 2]).clip(min=0.)) / 2.0 
        return dof_pos_error * (self.commands[:, 2] < 0.2)#* upright_scale
    
    def _reward_x_command_hip_regular(self):
        hip_dof_names = ['FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint']
        hip_dof_indices = [0, 3, 6, 9]
        hip_pos = self.dof_pos[:, hip_dof_indices]
        # x_command_ratio = torch.abs(self.commands[:,0]) / torch.norm(self.commands[:,:3], dim=1)
        rew = torch.abs(hip_pos[:,0]+hip_pos[:,1]) + torch.abs(hip_pos[:,2]+hip_pos[:,3])
        upright_scale = torch.square((-self.projected_gravity[:, 2]).clip(min=0.)) / 2.0 
        return rew *(torch.norm(self.commands[:, :3], dim=1) < 0.1) #* upright_scale

    def _reward_upward(self):
        return 1 - self.projected_gravity[:,2]
    
    def _reward_feet_regulation(self):
        # CTS抬腿正则奖励, 在脚末端速度增大同时, 要求高度尽可能高
        base_height = self._get_base_heights()  # 更新刚体空间位置 (开悟比赛无法修改环境, 只能在奖励中完成计算了)
        feet_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 0:3]
        feet_xy_vel = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 7:9]
        base_pos = self.root_states[:, 0:3].unsqueeze(1)
        delta_feet = feet_pos - base_pos
        feet2base_height = (delta_feet * self.projected_gravity.unsqueeze(1)).sum(-1)  # 脚相对于身体的高度 (N, 4)
        feet_height = torch.clamp(base_height.unsqueeze(1) - feet2base_height, min=0.0)  # 脚相对于地面的高度 (N, 4)
        rew = (feet_xy_vel.pow(2).sum(-1) * torch.exp(-feet_height / (0.025 * self.cfg.rewards.base_height_target))).sum(-1)
        return rew

    def _reward_stuck(self):
        # 惩罚 卡住
        # 判断是否卡住：
        #   base 的 (XY方向线速度 < 0.1 m/s 且 yaw方向角速度 < 0.1 rad/s)
        small_lin_vel = torch.norm(self.base_lin_vel[:, :2], dim=1) < 0.2
        small_ang_vel = torch.abs(self.base_ang_vel[:, 2]) < 0.2
        stuck = small_lin_vel & small_ang_vel
        #   但 commands 的 线速度 > 0.1 m/s 或 角速度 > 0.1 rad/s
        large_lin_commands = torch.norm(self.commands[:, :2], dim=1) > 0.2
        large_ang_commands = torch.abs(self.commands[:, 2]) > 0.2
        large_commands = large_lin_commands | large_ang_commands
        return stuck * large_commands

    def _reward_feet_yaw_clearance_terrain(self):
        # 奖励 (base原地旋转) 时 脚抬起
        condition = (torch.abs(self.commands[:, 2]) > 0.2) & (torch.norm(self.commands[:, :2], dim=1) < 0.2)

        # feet_pos_relative = self.feet_pos - self.root_states[:, :3].unsqueeze(1)
        # feet_pos_body = torch.stack([
        #     quat_rotate_inverse(self.base_quat, feet_pos_relative[:, i, :])
        #     for i in range(len(self.feet_indices))
        # ], dim=1)
        # # 身体坐标系中脚端 z 通常为负；相对正常落脚高度的增量才是抬脚高度。
        # feet_lift_height = torch.clamp(
        #     feet_pos_body[:, :, 2] - self.cfg.rewards.clearance_height_default,
        #     min=0.0,
        # )
        # mean_lift_height = torch.mean(feet_lift_height, dim=1)

        # # 0.15 m 表示期望抬升尺度，而不是身体坐标系高度的零点偏置。
        # height_reward = torch.tanh(mean_lift_height / 0.4)

        base_height = self._get_base_heights()  # 更新刚体空间位置 (开悟比赛无法修改环境, 只能在奖励中完成计算了)
        feet_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 0:3]
        # feet_xy_vel = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 7:9]
        base_pos = self.root_states[:, 0:3].unsqueeze(1)
        delta_feet = feet_pos - base_pos
        feet2base_height = (delta_feet * self.projected_gravity.unsqueeze(1)).sum(-1)  # 脚相对于身体的高度 (N, 4)
        feet_heights = torch.clamp(base_height.unsqueeze(1) - feet2base_height, min=0.0)  # 脚相对于地面的高度 (N, 4)

        feet_heights = torch.clip(feet_heights,min=0,max = self.cfg.rewards.target_foot_height_yaw)
        mean_foot_height = torch.mean(feet_heights, dim=1)

        height_reward = torch.tanh(mean_foot_height + 0.15)
        return condition.float() * height_reward

    # 0 command 时强制4脚着地
    def _reward_stand_four_feet(self):
        # 命令接近零时（线速度+角速度都为零）
        # stand_mask = (torch.norm(self.commands[:, :2], dim=1) < 0.1).float() \
        #         * (torch.abs(self.commands[:, 2]) < 0.1).float()
        stand_mask = torch.norm(self.commands[:, :3], dim=1) < 0.2
        
        # # 高度正在变化时不触发（蹲起过渡期）
        # if self.cfg.commands.num_commands >= 5:
        #     base_height = self._get_base_heights()
        #     height_error = torch.abs(base_height - self.commands[:, 4])
        #     height_stable = (height_error < 0.03).float()  # 3cm以内算稳定
        #     stand_mask = stand_mask * height_stable
        # 检查每只脚是否着地（接触力 > 1N）
        foot_contact = torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) > 1.0  # (num_envs, 4)
        # 没着地的脚数（0=4脚着地, 1=抬了1只...）
        lifted_feet = 4.0 - foot_contact.sum(dim=1).float()
        # 只有 stand_mask=1 时才惩罚
        return lifted_feet * stand_mask

    # 0 command 时惩罚身体倾斜（前倾/后仰/侧倾），保持水平站立
    def _reward_stand_orientation(self):
        # 命令接近零时（线速度+角速度都为零）
        # stand_mask = (torch.norm(self.commands[:, :2], dim=1) < 0.1).float() \
        #         * (torch.abs(self.commands[:, 2]) < 0.1).float()
        stand_mask = torch.norm(self.commands[:, :3], dim=1) < 0.2

        # # 高度正在变化时不触发（蹲起过渡期）
        # if self.cfg.commands.num_commands >= 5:
        #     base_height = self._get_base_heights()
        #     height_error = torch.abs(base_height - self.commands[:, 4])
        #     height_stable = (height_error < 0.03).float()
        #     stand_mask = stand_mask * height_stable
        # projected_gravity: 身体坐标系下的重力向量
        # 完全直立时 = [0, 0, -1]，倾斜时 xy 分量非零
        # 惩罚俯仰(前倾/后仰)和横滚(侧倾)
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1) * stand_mask

    # 对角线步态同步惩罚 — 鼓励 trot 步态（FL+RR 同步, FR+RL 同步）
    def _reward_diagonal_sync(self):
        # 惩罚对角腿接触不同步
        # feet_indices 顺序: [FL, FR, RL, RR] 或类似，根据 isaacgym自己的顺序 确定
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        # 对角线同步误差：对角两只脚接触状态的差异
        # 假设顺序为 FL(0), FR(1), RL(2), RR(3)
        diag1 = torch.abs(contact[:, 0].float() - contact[:, 3].float())  # FL vs RR
        diag2 = torch.abs(contact[:, 1].float() - contact[:, 2].float())  # FR vs RL
        return (diag1 + diag2) * (torch.norm(self.commands[:, :3], dim=1) > 0.2).float()

    # 髋关节镜像对称惩罚 — 鼓励左右对称运动
    def _reward_hip_mirror_symmetry(self):
        # 惩罚左右两侧髋关节角度不对称
        dof_diff = self.dof_pos - self.default_dof_pos
        #       关节顺序: FL_hip(0), FL_thigh(1), FL_calf(2),
        #               FR_hip(3), FR_thigh(4), FR_calf(5),
        #               RL_hip(6), RL_thigh(7), RL_calf(8),
        #               RR_hip(9), RR_thigh(10), RR_calf(11)
        left_hips = dof_diff[:, [0, 6]]    # FL_hip, RL_hip
        right_hips = dof_diff[:, [3, 9]]   # FR_hip, RR_hip
        return torch.sum(torch.abs(left_hips + right_hips), dim=1)

    # 线性默认姿态惩罚 — 温和地保持接近默认关节角度
    def _reward_default_pos_linear(self):
        # 线性惩罚偏离默认关节角度（比二次惩罚更温和）
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_feet_mirror(self):
        # 惩罚 斜对称腿的关节位置偏差
        diff1 = torch.sum(torch.square(self.dof_pos[:, [1, 2]] - self.dof_pos[:, [10, 11]]),dim=-1)
        diff2 = torch.sum(torch.square(self.dof_pos[:, [4, 5]] - self.dof_pos[:, [7, 8]]),dim=-1)
        return 0.5 * (diff1 + diff2) *torch.clamp(-self.projected_gravity[:,2],0,1)#* self._get_gait_level_tensor()


    def _reward_highplatform_yaw(self):
        """Penalize actual yaw deviation from commanded heading on highplatform."""
        if self.cfg.terrain.mesh_type not in ["heightfield", "trimesh"]:
            return torch.zeros(self.num_envs, device=self.device)
        is_hp = self.terrain_types >= self.highplatform_col_min
        forward = quat_apply(self.base_quat, self.forward_vec)
        actual_heading = torch.atan2(forward[:, 1], forward[:, 0])
        commanded_heading = self.commands[:, 3]
        heading_error = wrap_to_pi(commanded_heading - actual_heading)
        return torch.square(heading_error) * is_hp.float()

    def _reward_highplatform_world_vel(self):
        """Penalize excessive world-frame linear speed on highplatform."""
        if self.cfg.terrain.mesh_type not in ["heightfield", "trimesh"]:
            return torch.zeros(self.num_envs, device=self.device)
        is_hp = self.terrain_types >= self.highplatform_col_min
        world_speed = torch.abs(self.root_states[:, 9])
        excess = torch.clamp(world_speed - self.cfg.rewards.highplatform_world_speed_limit, min=0.)
        return torch.square(excess) * is_hp.float()

    def _init_highplatform_dof_vel_limits(self):
        """Map reward thresholds to actual asset joint order by joint name."""
        configured = self.cfg.rewards.highplatform_leg_dof_vel_limit
        limits = []
        for name in self.dof_names:
            if isinstance(configured, dict):
                matches = [kind for kind in configured
                           if name.lower().endswith("_" + kind.lower() + "_joint")]
                if len(matches) != 1:
                    raise ValueError(f"Expected one high-platform velocity threshold for {name}")
                value = configured[matches[0]]
            else:
                value = configured  # Compatibility with older scalar configs.
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Velocity threshold for {name} must be finite and positive")
            limits.append(value)
        self.highplatform_dof_vel_limits = self.dof_vel.new_tensor(limits)

    def _reward_highplatform_leg_dof_vel(self):
        """高台地形上按 HipX、HipY、Knee 各自阈值惩罚关节转速超限。"""
        if self.cfg.terrain.mesh_type not in ["heightfield", "trimesh"]:
            return torch.zeros(self.num_envs, device=self.device)
        is_hp = self.terrain_types >= self.highplatform_col_min
        excess = torch.clamp(torch.abs(self.dof_vel) - self.highplatform_dof_vel_limits, min=0.)
        return torch.sum(torch.square(excess), dim=1) * is_hp.float()
