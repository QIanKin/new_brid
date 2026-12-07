from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
import torch


class SliderPositionActionCfg(JointPositionActionCfg):
    """Scale slider actions by the available travel on each side of the reference."""

    def build(self, env: ManagerBasedRlEnv) -> SliderPositionAction:
        return SliderPositionAction(self, env)


class SliderPositionAction(JointPositionAction):
    def __init__(self, cfg: SliderPositionActionCfg, env: ManagerBasedRlEnv):
        if cfg.clip is None:
            raise ValueError("Slider position actions require target limits")
        super().__init__(cfg, env)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions.copy_(actions)
        command = (actions * self._scale).clamp(-1.0, 1.0)
        endpoint = torch.where(command >= 0.0, self._clip[..., 1], self._clip[..., 0])
        target = self._offset + command.abs() * (endpoint - self._offset)
        self._processed_actions.copy_(
            torch.clamp(target, min=self._clip[..., 0], max=self._clip[..., 1])
        )
