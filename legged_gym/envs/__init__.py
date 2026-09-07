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

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from .base.legged_robot import LeggedRobot
from legged_gym.envs.GO2_Trot.GO2_Stairs import GO2_Stairs_Robot
from legged_gym.envs.GO2_Trot.GO2_Stairs_config import GO2_Stairs_Cfg_Yu,GO2_Stairs_PPO_Yu

from legged_gym.envs.CC1_Trot.CC1_Stairs import CC1_Stairs_Robot
from legged_gym.envs.CC1_Trot.CC1_flat_config import CC1_Flat_Cfg, CC1_Flat_PPO

from legged_gym.envs.CC1_Trot.CC1_Stairs_wtw import CC1_Stairs_WTW_Robot
from legged_gym.envs.CC1_Trot.CC1_flat_wtw_config import CC1_Flat_WTW_Cfg, CC1_Flat_WTW_PPO
from legged_gym.envs.CC1_Trot.CC1_flat_wtw_run_config import CC1_Flat_RUN_Cfg, CC1_Flat_RUN_PPO

from legged_gym.envs.Lite3_Trot.Lite3_Stairs import Lite3_Stairs_Robot
from legged_gym.envs.Lite3_Trot.test import TEST_Stairs_Robot
from legged_gym.envs.Lite3_Trot.Lite3_Stairs_config import Lite3_Stairs_Cfg, Lite3_Stairs_PPO
from legged_gym.envs.Lite3_Trot.Lite3_flat_config import Lite3_Flat_Cfg, Lite3_Flat_PPO
from legged_gym.envs.Lite3_Trot.Lite3_New_Stairs_config import Lite3_New_Stairs_Cfg, Lite3_New_Stairs_PPO

import os
from legged_gym.utils.task_registry import task_registry

task_registry.register( "go2_amp_vae", GO2_Stairs_Robot, GO2_Stairs_Cfg_Yu(), GO2_Stairs_PPO_Yu())
task_registry.register( "cc1_amp_vae", CC1_Stairs_Robot, CC1_Flat_Cfg(), CC1_Flat_PPO())
task_registry.register( "cc1_amp_wtw_vae", CC1_Stairs_WTW_Robot, CC1_Flat_WTW_Cfg(), CC1_Flat_WTW_PPO())
task_registry.register( "cc1_amp_run_vae", CC1_Stairs_WTW_Robot, CC1_Flat_RUN_Cfg(), CC1_Flat_RUN_PPO())
task_registry.register( "lite3_amp_vae", Lite3_Stairs_Robot, Lite3_Stairs_Cfg(), Lite3_Stairs_PPO())
task_registry.register( "lite3_amp_vae_flat", Lite3_Stairs_Robot, Lite3_Flat_Cfg(), Lite3_Flat_PPO())
task_registry.register( "lite3_amp_vae_test", TEST_Stairs_Robot, Lite3_Stairs_Cfg(), Lite3_Stairs_PPO())
task_registry.register( "lite3_new_amp_vae", Lite3_Stairs_Robot, Lite3_New_Stairs_Cfg(), Lite3_New_Stairs_PPO())
