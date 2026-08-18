from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from legged_gym.envs.Go2_MoB.GO2_JUMP.go2_jump_env import GO2_JUMP_Robot
from legged_gym.envs.Go2_MoB.GO2_JUMP.GO2_JUMP_config import GO2_JUMP_Cfg_Yu,GO2_JUMP_PPO_Yu


from legged_gym.envs.Go2_MoB.GO2_Trot.GO2_Trot import GO2_Trot_Robot
from legged_gym.envs.Go2_MoB.GO2_Trot.GO2_Trot_config import GO2_Trot_Cfg_Yu,GO2_Trot_PPO_Yu

from legged_gym.envs.Go2_MoB.GO2_Trot.GO2_Stairs import GO2_Stairs_Robot
from legged_gym.envs.Go2_MoB.GO2_Trot.GO2_Stairs_config import GO2_Stairs_Cfg_Yu,GO2_Stairs_PPO_Yu

from legged_gym.envs.GO2_Flip.GO2_BackFlip.GO2_BackFlip_env import Go2_BackFlip
from legged_gym.envs.GO2_Flip.GO2_BackFlip.GO2_BackFlip_Config import GO2_BackFlip_Cfg_Yu, GO2_BackFlip_PPO_Yu

from legged_gym.envs.GO2_Flip.GO2_Spring_Jump.GO2_Spring_Jump_env import GO2_Spring_Jump_Robot
from legged_gym.envs.GO2_Flip.GO2_Spring_Jump.GO2_Spring_Jump_Config import GO2_Spring_Jump_Cfg_Yu, GO2_Spring_Jump_PPO_Yu

from legged_gym.envs.GO2_Stand.GO2_Handstand.Go2_handstand import Go2_stand
from legged_gym.envs.GO2_Stand.GO2_Handstand.Go2_handstand_Config import GO2Cfg_Handstand,GO2CfgPPO_Handstand

from legged_gym.envs.GO2_Stand.GO2_Leggedstand.Go2_legstand import Go2_legstand
from legged_gym.envs.GO2_Stand.GO2_Leggedstand.Go2_legstand_Config import GO2Cfg_Leggedstand,GO2CfgPPO_Leggedstand

from legged_gym.envs.CC1_Flip.CC1_Spring_Jump.CC1_Spring_Jump_env import CC1_Spring_Jump_Robot
from legged_gym.envs.CC1_Flip.CC1_Spring_Jump.CC1_Spring_Jump_Config import CC1_Spring_Jump_Cfg_Yu, CC1_Spring_Jump_PPO_Yu

from legged_gym.envs.CC1_Flip.CC1_Spring_Jump_Yaw.CC1_Spring_Jump_Yaw_env import CC1_Spring_Jump_Yaw_Robot
from legged_gym.envs.CC1_Flip.CC1_Spring_Jump_Yaw.CC1_Spring_Jump_Yaw_Config import CC1_Spring_Jump_Yaw_Cfg, CC1_Spring_Jump_Yaw_PPO

from legged_gym.envs.CC1_Stand.CC1_Handstand.CC1_handstand import CC1_stand
from legged_gym.envs.CC1_Stand.CC1_Handstand.CC1_handstand_Config import CC1Cfg_Handstand,CC1CfgPPO_Handstand

from legged_gym.envs.CC1_Stand.CC1_Handstand.CC1_handstand import CC1_stand
from legged_gym.envs.CC1_Stand.CC1_Handstand.CC1_handstand_Config import CC1Cfg_Handstand,CC1CfgPPO_Handstand

from legged_gym.envs.Lite3_Stand.Lite3_Handstand.Lite3_handstand import Lite3_stand
from legged_gym.envs.Lite3_Stand.Lite3_Handstand.Lite3_handstand_Config import Lite3Cfg_Handstand, Lite3CfgPPO_Handstand

from legged_gym.envs.Lite3_Flip.Lite3_Spring_Jump.Lite3_Spring_Jump_env import Lite3_Spring_Jump_Robot
from legged_gym.envs.Lite3_Flip.Lite3_Spring_Jump.Lite3_Spring_Jump_Config import Lite3_Spring_Jump_Cfg, Lite3_Spring_Jump_PPO

from legged_gym.utils.task_registry import task_registry


task_registry.register( "go2_trot", GO2_Trot_Robot, GO2_Trot_Cfg_Yu(), GO2_Trot_PPO_Yu())
task_registry.register( "go2_stairs", GO2_Stairs_Robot, GO2_Stairs_Cfg_Yu(), GO2_Stairs_PPO_Yu())
task_registry.register( "go2_jump", GO2_JUMP_Robot, GO2_JUMP_Cfg_Yu(), GO2_JUMP_PPO_Yu())
task_registry.register( "go2_handstand", Go2_stand, GO2Cfg_Handstand(), GO2CfgPPO_Handstand())
task_registry.register( "go2_leggedstand", Go2_legstand, GO2Cfg_Leggedstand(), GO2CfgPPO_Leggedstand())
task_registry.register( "go2_spring_jump", GO2_Spring_Jump_Robot, GO2_Spring_Jump_Cfg_Yu(), GO2_Spring_Jump_PPO_Yu())
task_registry.register( "go2_backflip", Go2_BackFlip, GO2_BackFlip_Cfg_Yu(), GO2_BackFlip_PPO_Yu())
task_registry.register( "cc1_spring_jump", CC1_Spring_Jump_Robot, CC1_Spring_Jump_Cfg_Yu(), CC1_Spring_Jump_PPO_Yu())
task_registry.register( "cc1_spring_jump_yaw", CC1_Spring_Jump_Yaw_Robot, CC1_Spring_Jump_Yaw_Cfg(), CC1_Spring_Jump_Yaw_PPO())
task_registry.register( "cc1_handstand", CC1_stand, CC1Cfg_Handstand(), CC1CfgPPO_Handstand())
task_registry.register( "lite3_handstand", Lite3_stand, Lite3Cfg_Handstand(), Lite3CfgPPO_Handstand())
task_registry.register( "lite3_spring_jump", Lite3_Spring_Jump_Robot, Lite3_Spring_Jump_Cfg(), Lite3_Spring_Jump_PPO())


print("注册的任务:  ",task_registry.task_classes)
