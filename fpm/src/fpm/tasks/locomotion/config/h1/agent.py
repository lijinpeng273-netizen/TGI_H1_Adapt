from isaaclab.utils import configclass

from ..g1.agents.rsl_rl_ppo_cfg import FpmPPORunnerCfg
from fpm.tasks.locomotion.mdp.symmetry import h1_symmetry_augmentation

@configclass
class H1RunnerCfg(FpmPPORunnerCfg):
    experiment_name = "h1_fpm"

    def __post_init__(self):
        super_init = getattr(super(), "__post_init__", None)
        if super_init:
            super_init()
        self.algorithm.symmetry_cfg.data_augmentation_func = h1_symmetry_augmentation
