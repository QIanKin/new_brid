import torch

from mjlab.actuator.actuator import TransmissionType
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_mul


class ResetPerchingState:
    def __init__(
        self,
        cfg: EventTermCfg,
        env: ManagerBasedRlEnv,
    ):
        self.robot = env.scene["robot"]
        controls = cfg.params["controls"]
        activations = cfg.params["activations"]

        # 按robot.actuator_name排列的控制张量
        # 0.1 0.3 .....
        self.ctrl = torch.tensor(
            [controls[name] for name in self.robot.actuator_names],
            dtype=torch.float32,
            device=env.device,
        )

        model = env.sim.mj_model
        act_indices = []
        act_values = []
        # 控制器id顺序 按robot.actuator_name顺序排列的id
        global_ids = self.robot.indexing.ctrl_ids.tolist()

        for name, actuator_id in zip(
            self.robot.actuator_names,
            global_ids,
            strict=True,
        ):
            address = int(model.actuator_actadr[actuator_id])
            count = int(model.actuator_actnum[actuator_id])
            values = activations.get(name, ())

            if len(values) != count:
                raise ValueError(f"{name}: 参考内部状态维度与训练模型不一致")

            if count > 0:
                act_indices.extend(range(address, address + count))
                act_values.extend(values)
        self.act_indices = torch.tensor(
            act_indices,
            dtype=torch.long,
            device=env.device,
        )
        self.act_values = torch.tensor(
            act_values,
            dtype=torch.float32,
            device=env.device,
        )

        # 缓存每组执行器需要恢复的目标缓冲区。
        self.target_buffers = []
        for group in self.robot.actuators:
            if group.transmission_type == TransmissionType.JOINT:
                buffer = self.robot.data.joint_pos_target
            elif group.transmission_type == TransmissionType.TENDON:
                buffer = self.robot.data.tendon_len_target
            elif group.transmission_type == TransmissionType.SITE:
                buffer = self.robot.data.site_effort_target
            else:
                raise ValueError(f"不支持的传动类型: {group.transmission_type}")

            self.target_buffers.append(
                (
                    buffer,
                    group.target_ids,
                    self.ctrl[group.ctrl_ids],
                )
            )

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        **kwargs,
    ):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)

        # 恢复机器人和树枝等实体的默认机械状态。
        reset_scene_to_default(env, env_ids)

        # 恢复执行器内部状态。
        env.sim.data.act[
            env_ids[:, None], self.act_indices
        ] = self.act_values

        # 恢复底层控制指令。
        env.sim.data.ctrl[
            env_ids[:, None], self.robot.indexing.ctrl_ids
        ] = self.ctrl

        # 同步 mjlab 目标，避免控制更新立即覆盖参考指令。
        for buffer, target_ids, values in self.target_buffers:
            buffer[env_ids[:, None], target_ids] = values


def tilt_perched_pose(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    branch_center: tuple[float, float, float],
    branch_axis: tuple[float, float, float],
    angle_range: tuple[float, float],
) -> None:
    """Rotate the already-grasping robot around the branch centerline."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    robot = env.scene["robot"]
    nominal_pose = robot.data.default_root_state[env_ids, :7]
    center = nominal_pose.new_tensor(branch_center)
    axis = nominal_pose.new_tensor(branch_axis).expand(len(env_ids), 3)
    angles = nominal_pose.new_empty(len(env_ids)).uniform_(*angle_range)
    rotation = quat_from_angle_axis(angles, axis)
    position = (
        env.scene.env_origins[env_ids]
        + center
        + quat_apply(rotation, nominal_pose[:, :3] - center)
    )
    orientation = quat_mul(rotation, nominal_pose[:, 3:7])
    robot.write_root_link_pose_to_sim(
        torch.cat((position, orientation), dim=-1), env_ids=env_ids
    )
