import mujoco
import torch

from src.assets.robots.brid.brid_constants import (
    ROTOR_DIRECTIONS,
    ROTOR_YAW_COEFFICIENT,
    ROTOR_THRUST_RANGE
)

from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    quat_conjugate,
    quat_mul,
)


def make_rotor_allocation_matrix(
    model: mujoco.MjModel,
    entity_name: str,
    device: str,
) -> torch.Tensor:
    columns = []
    for corner, direction in ROTOR_DIRECTIONS.items():
        site = model.site(f"{entity_name}/rotor_{corner}")
        x, y, _ = site.pos
        columns.append((1.0, float(y), -float(x), direction * ROTOR_YAW_COEFFICIENT))

    return torch.tensor(columns, dtype=torch.float32, device=device).T

def attitude_rate_torque(
    attitude_w: torch.Tensor,
    attitude_target_w: torch.Tensor,
    angular_velocity_b: torch.Tensor,
) -> torch.Tensor:
    error_b = quat_mul(quat_conjugate(attitude_w), attitude_target_w)
    rate_target_b = (4.0 * axis_angle_from_quat(error_b)).clamp(-2.0, 2.0)
    return 0.08 * (rate_target_b - angular_velocity_b)

def allocate_rotor_thrust(
    collective: torch.Tensor,
    torque_b: torch.Tensor,
    allocation_inverse: torch.Tensor,
) -> torch.Tensor:
    low, high = ROTOR_THRUST_RANGE
    mean = (collective / 4.0).clamp(low, high)
    delta = torque_b @ allocation_inverse[:, 1:].T

    up = (high - mean) / delta.amax(dim=-1, keepdim=True).clamp_min(1e-6)
    down = (mean - low) / (-delta).amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.minimum(up, down).clamp(0.0, 1.0)
    return (mean + scale * delta).clamp(low, high)