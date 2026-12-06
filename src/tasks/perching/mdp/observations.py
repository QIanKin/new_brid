import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse


def toe_tendon_length(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.tendon_len[:, asset_cfg.tendon_ids]


def toe_tendon_velocity(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.tendon_vel[:, asset_cfg.tendon_ids]

def perch_state_b(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"].data
    geom_id = env.sim.mj_model.geom("perch/branch").id

    perch_pos_w = env.sim.data.geom_xpos[:, geom_id]
    perch_axis_w = env.sim.data.geom_xmat[:, geom_id, :, 2]
    body_quat_w = robot.root_link_quat_w

    relative_pos_b = quat_apply_inverse(
        body_quat_w, perch_pos_w - robot.root_link_pos_w
    )
    relative_vel_b = -robot.root_link_lin_vel_b
    perch_axis_b = quat_apply_inverse(body_quat_w, perch_axis_w)
    return torch.cat((relative_pos_b, relative_vel_b, perch_axis_b), dim=-1)

def action_context(env: ManagerBasedRlEnv) -> torch.Tensor:
    flight = env.action_manager.get_term("flight")
    last_action = env.action_manager.action
    enabled = last_action.new_full((env.num_envs, 1), float(flight.cfg.enabled))
    leg_action = last_action[:, :-flight.action_dim]
    flight_action = flight.raw_action.clamp(-1.0, 1.0) * enabled
    return torch.cat((leg_action, flight_action, enabled), dim=-1)