import torch
from mjlab.envs import ManagerBasedRlEnv


def illegal_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_threshold: float,
) -> torch.Tensor:
    force_history = env.scene[sensor_name].data.force_history
    assert force_history is not None

    force_magnitude = torch.linalg.vector_norm(force_history, dim=-1)
    return (force_magnitude > force_threshold).any(dim=-1).any(dim=-1)