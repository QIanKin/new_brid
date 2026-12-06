from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz

from src.assets.robots.brid.brid_constants import ROTOR_DIRECTIONS, ROTOR_THRUST_RANGE
from src.tasks.fly.control import (
    allocate_rotor_thrust,
    attitude_rate_torque,
    make_rotor_allocation_matrix,
)


@dataclass(kw_only=True)
class FlightSetpointActionCfg(ActionTermCfg):
    enabled: bool = False

    def build(self, env: ManagerBasedRlEnv) -> FlightSetpointAction:
        return FlightSetpointAction(self, env)


class FlightSetpointAction(ActionTerm):
    def __init__(self, cfg: FlightSetpointActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        site_names = tuple(f"rotor_{corner}" for corner in ROTOR_DIRECTIONS)
        site_ids, _ = self._entity.find_sites(site_names, preserve_order=True)
        self.site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)
        self.root_body_id = self._entity.indexing.root_body_id

        matrix = make_rotor_allocation_matrix(
            env.sim.mj_model, cfg.entity_name, self.device
        )
        self.allocation_inverse = torch.linalg.inv(matrix)
        self._raw_action = torch.zeros((self.num_envs, 4), device=self.device)
        self.attitude_target_w = torch.zeros_like(self._raw_action)
        self.collective = torch.zeros((self.num_envs, 1), device=self.device)
        self.zero_thrust = torch.zeros_like(self._raw_action)
        self.reset()

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_action

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_action[ids] = 0.0
        self.attitude_target_w[ids] = 0.0
        self.attitude_target_w[ids, 0] = 1.0
        self.collective[ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_action.copy_(actions)
        command = actions.clamp(-1.0, 1.0)
        yaw = self._entity.data.heading_w + 0.5 * command[:, 2]
        self.attitude_target_w[:] = quat_from_euler_xyz(
            0.3 * command[:, 0], 0.3 * command[:, 1], yaw
        )
        max_total_thrust = 4.0 * ROTOR_THRUST_RANGE[1]
        self.collective[:] = 0.5 * (command[:, 3:4] + 1.0) * max_total_thrust

    def apply_actions(self) -> None:
        thrust = self.zero_thrust
        if self.cfg.enabled:
            robot = self._entity.data
            torque_com_b = attitude_rate_torque(
                robot.root_link_quat_w,
                self.attitude_target_w,
                robot.root_link_ang_vel_b,
            )
            com_w = self._env.sim.data.subtree_com[:, self.root_body_id]
            com_offset_b = quat_apply_inverse(
                robot.root_link_quat_w, com_w - robot.root_link_pos_w
            )
            force_b = torch.zeros_like(torque_com_b)
            force_b[:, 2:3] = self.collective
            torque_root_b = torque_com_b + torch.cross(com_offset_b, force_b, dim=-1)

            thrust = allocate_rotor_thrust(
                self.collective, torque_root_b, self.allocation_inverse
            )

        self._entity.set_site_effort_target(thrust, site_ids=self.site_ids)