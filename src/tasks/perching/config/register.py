from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import make_perching_env_cfg
from .rl_cfg import perching_ppo_runner_cfg


def register_perching_task() -> None:
    env_cfg = make_perching_env_cfg(flight_enabled=False)
    register_mjlab_task(
        task_id="Bird-Perching-Hold",
        env_cfg=env_cfg,
        play_env_cfg=env_cfg,
        rl_cfg=perching_ppo_runner_cfg(),
    )