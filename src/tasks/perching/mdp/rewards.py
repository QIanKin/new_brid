import torch
from mjlab.envs import ManagerBasedRlEnv


def branch_support(env: ManagerBasedRlEnv, body_weight: float) -> torch.Tensor:
    force = env.scene["feet_branch"].data.force
    assert force is not None

    upward_support = -force[..., 2].sum(dim=-1)
    return (upward_support / body_weight).clamp(0.0, 1.0)


def body_tilt_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    gravity_b = env.scene["robot"].data.projected_gravity_b
    return gravity_b[:, :2].square().sum(dim=-1)


def body_ang_vel_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    omega_b = env.scene["robot"].data.root_link_ang_vel_b
    return omega_b.square().sum(dim=-1)


def along_branch_offset_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    branch_id = env.sim.mj_model.geom("perch/branch").id
    branch_pos_w = env.sim.data.geom_xpos[:, branch_id]
    branch_axis_w = env.sim.data.geom_xmat[:, branch_id, :, 2]
    body_pos_w = env.scene["robot"].data.root_link_pos_w

    offset = ((body_pos_w - branch_pos_w) * branch_axis_w).sum(dim=-1)
    return (offset / 0.05).square().clamp(max=4.0)


def leg_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    manager = env.action_manager
    flight_dim = manager.get_term("flight").action_dim
    delta = manager.action[:, :-flight_dim] - manager.prev_action[:, :-flight_dim]
    return delta.square().mean(dim=-1)