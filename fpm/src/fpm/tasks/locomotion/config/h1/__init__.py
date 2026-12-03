"""H1 task IDs use the same curriculum and five entry points as the G1 baseline."""
import gymnasium as gym

for suffix, config in (
    ("", "H1EnvCfg"), ("-Play", "H1PlayCfg"), ("-Validate-Locomotion", "H1LocomotionCfg"),
    ("-Validate-FootPred", "H1FootPredCfg"), ("-Validate-Corridor", "H1CorridorCfg"),
):
    gym.register(id=f"FPM-H1{suffix}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{config}",
                         "rsl_rl_cfg_entry_point": f"{__name__}.agent:H1RunnerCfg"})
