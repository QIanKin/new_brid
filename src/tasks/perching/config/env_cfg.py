import math
from mjlab.managers.termination_manager import TerminationTermCfg
import mujoco
import re
import xml.etree.ElementTree as ET
from src.assets.robots.brid.brid_constants import BRID_SCENE_XML, get_spec
from mjlab.entity import EntityCfg
from src.assets.robots.brid.brid_constants import get_brid_robot_cfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, TendonLengthActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from src.tasks.perching.config.sim_cfg import make_perching_sim_cfg as make_perching_sim_cfg
from src.tasks.perching.mdp.actions import SliderPositionActionCfg
from src.tasks.perching.mdp.events import ResetPerchingState, tilt_perched_pose
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.perching.mdp.observations import (
    action_context,
    perch_state_b,
    toe_tendon_length,
    toe_tendon_velocity,
)
from mjlab.managers.reward_manager import RewardTermCfg

from src.tasks.fly.mdp.actions import FlightSetpointActionCfg
from src.tasks.perching.mdp.rewards import (
    along_branch_offset_l2,
    body_ang_vel_l2,
    body_tilt_l2,
    branch_support,
    leg_action_rate_l2,
)
from src.tasks.perching.mdp.terminations import illegal_contact

# 从scene加载关键帧 调用mujoco底层forward 瞬间数据都在data中了
def load_perching_reference() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = get_spec(BRID_SCENE_XML).compile()
    make_perching_sim_cfg(debug=False).mujoco.apply(model)
    data = mujoco.MjData(model)
    key_id = model.key("perched").id
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    return model, data

# 关键帧qpos数据写入entitycfg
def make_perching_robot_cfg() -> EntityCfg:
    model, data = load_perching_reference()     # 拿到关键帧执行后的model和data
    cfg = get_brid_robot_cfg()                  # 拿到entity配置

    # 找到关键帧joint对应的qpos
    root_joint_id = model.joint("base_free").id
    root_qpos_adr = int(model.jnt_qposadr[root_joint_id])
    root_pose = data.qpos[root_qpos_adr:root_qpos_adr + 7]
    joint_pos = {}
    for joint_id in range(model.njnt):
        if joint_id == root_joint_id:
            continue
        name = model.joint(joint_id).name
        qpos_adr = int(model.jnt_qposadr[joint_id])
        joint_pos[name] = float(data.qpos[qpos_adr])
    
    # 初始化关键帧状态
    cfg.init_state = EntityCfg.InitialStateCfg(
        pos=(
            float(root_pose[0]),
            float(root_pose[1]),
            float(root_pose[2]),
        ),
        rot=(
            float(root_pose[3]),
            float(root_pose[4]),
            float(root_pose[5]),
            float(root_pose[6]),
        ),
        lin_vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        joint_pos=joint_pos,
        joint_vel={".*": 0.0},
    )

    return cfg

# 从model中整理执行器控制和响应状态
# act_name -> ctrl
# act_name -> (activation1,activation2...)
def get_perching_actuator_reference(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> tuple[dict[str, float], dict[str, tuple[float, ...]]]:
    controls = {}
    activations = {}

    for actuator_id in range(model.nu):
        name = model.actuator(actuator_id).name
        controls[name] = float(data.ctrl[actuator_id])

        act_adr = int(model.actuator_actadr[actuator_id])
        act_num = int(model.actuator_actnum[actuator_id])

        if act_adr >= 0 and act_num > 0:
            activations[name] = tuple(
                float(value)
                for value in data.act[act_adr:act_adr + act_num]
            )
    return controls, activations

def _load_perch_body() -> ET.Element:
    perch = ET.parse(BRID_SCENE_XML).find("./worldbody/body[@name='perch']")
    if perch is None:
        raise ValueError(f"Missing perch body in {BRID_SCENE_XML}")
    return perch

def get_perch_spec() -> mujoco.MjSpec:
    perch = _load_perch_body()
    perch.set("pos", "0 0 0")

    root = ET.Element("mujoco")
    ET.SubElement(root, "worldbody").append(perch)
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))

# 组装完整的scenecfg包括entity terrain等
def make_perching_scene_cfg(num_envs: int = 1) -> SceneCfg:
    robot_cfg = make_perching_robot_cfg()
    x, y, z = map(float, _load_perch_body().attrib["pos"].split())
    perch_pos = (x, y, z)

    perch_cfg = EntityCfg(
        spec_fn=get_perch_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=perch_pos,
        ),
    )

    return SceneCfg(
        num_envs=num_envs,
        env_spacing=2.0,
        terrain=TerrainEntityCfg(
            terrain_type="plane",
        ),
        entities={
            "robot": robot_cfg,
            "perch": perch_cfg,
        },
        sensors=make_perching_contact_sensors(),
    )

def make_perching_contact_sensors() -> tuple[ContactSensorCfg, ...]:
    # 脚掌及爪子是否接触了树枝
    feet_branch = ContactSensorCfg(
        name="feet_branch",
        primary=ContactMatch(
            mode="subtree",
            pattern=(
                "left_foot_palm_link",
                "right_foot_palm_link",
            ),
            entity="robot",
        ),
        secondary=ContactMatch(
            mode="geom",
            pattern="branch",
            entity="perch",
        ),
        secondary_policy="error",
        fields=("found", "force"),
        reduce="netforce",
        track_air_time=True,
    )

    # 机身任何部分是否接触了地面
    robot_ground = ContactSensorCfg(
        name="robot_ground",
        primary=ContactMatch(
            mode="subtree",
            pattern="base_link",
            entity="robot",
        ),
        secondary=ContactMatch(
            mode="body",
            pattern="terrain",
        ),
        fields=("found", "force"),
        reduce="netforce",
        history_length=10,
    )

    #除脚掌外 是否有别的部分接触了树枝
    nonfoot_branch = ContactSensorCfg(
        name="nonfoot_branch",
        primary=ContactMatch(
            mode="geom",
            pattern=(".*_collision", ".*_shell"),
            entity="robot",
            exclude=("(left|right)_foot_palm_link_shell",),
        ),
        secondary=ContactMatch(
            mode="geom",
            pattern="branch",
            entity="perch",
        ),
        secondary_policy="error",
        fields=("found", "force"),
        reduce="netforce",
        history_length=10,
    )

    return feet_branch, robot_ground, nonfoot_branch

# 事件配置 先组装第一个event
def make_perching_events_cfg(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    flight_enabled: bool,
) -> dict[str, EventTermCfg]:
    controls, activations = get_perching_actuator_reference(model, data)
    events = {
        "reset_perching_state": EventTermCfg(
            func=ResetPerchingState,
            mode="reset",
            params={
                "controls": controls,
                "activations": activations,
            },
        ),
    }
    if not flight_enabled:
        branch_id = model.geom("branch").id
        branch_center = data.geom_xpos[branch_id]
        branch_axis = data.geom_xmat[branch_id].reshape(3, 3)[:, 2]
        tilt = math.radians(2.0)
        events["tilt_perched_pose"] = EventTermCfg(
            func=tilt_perched_pose,
            mode="reset",
            params={
                "branch_center": tuple(map(float, branch_center)),
                "branch_axis": tuple(map(float, branch_axis)),
                "angle_range": (-tilt, tilt),
            },
        )
        events["push_robot"] = EventTermCfg(
            func=env_mdp.apply_body_impulse,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
                "force_range": (-0.4, 0.4),
                "torque_range": (0.0, 0.0),
                "duration_s": (0.10, 0.10),
                "cooldown_s": (4.0, 4.0),
            },
        )
    return events

def make_perching_actions_cfg(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> dict[str, ActionTermCfg]:
    groups = {
        "sliders": (
            "mass_shift_.*_servo",
            TransmissionType.JOINT,
            1.0,  # Fraction of the available travel on each side.
        ),
        "hips": (
            "(left|right)_hip_(roll|pitch)_servo",
            TransmissionType.JOINT,
            0.20,
        ),
        "thighs": (
            "(left|right)_thigh_inner_servo",
            TransmissionType.JOINT,
            0.25,
        ),
        "toes": (
            "(left|right)_toe_.*_rope_servo",
            TransmissionType.TENDON,
            0.010,
        ),
    }

    actions = {}

    for group_name, settings in groups.items():
        pattern, transmission, scale = settings

        targets = []
        offsets = {}
        limits = {}

        for actuator_id in range(model.nu):
            name = model.actuator(actuator_id).name
            if re.fullmatch(pattern, name) is None:
                continue

            target_id = int(model.actuator_trnid[actuator_id, 0])

            if transmission == TransmissionType.JOINT:
                target_name = model.joint(target_id).name
            else:
                target_name = model.tendon(target_id).name

            targets.append(target_name)
            reference = float(data.ctrl[actuator_id])
            offsets[target_name] = reference

            lower, upper = map(float, model.actuator_ctrlrange[actuator_id])
            if transmission == TransmissionType.JOINT:
                if model.jnt_limited[target_id]:
                    joint_lower, joint_upper = map(float, model.jnt_range[target_id])
                    lower = max(lower, joint_lower)
                    upper = min(upper, joint_upper)
                margin = 0.002 if group_name == "sliders" else math.radians(2.0)
                lower += margin
                upper -= margin

            if not lower <= reference <= upper:
                raise ValueError(
                    f"{name}: reference {reference} lies outside target limits "
                    f"[{lower}, {upper}]"
                )
            limits[target_name] = (lower, upper)

        if transmission == TransmissionType.JOINT:
            action_cfg = (
                SliderPositionActionCfg if group_name == "sliders" else JointPositionActionCfg
            )
            actions[group_name] = action_cfg(
                entity_name="robot",
                actuator_names=tuple(targets),
                scale=scale,
                offset=offsets,
                clip=limits,
                use_default_offset=False,
            )
        else:
            actions[group_name] = TendonLengthActionCfg(
                entity_name="robot",
                actuator_names=tuple(targets),
                scale=scale,
                offset=offsets,
                clip=limits,
            )

    return actions


def make_perching_observations_cfg() -> dict[str, ObservationGroupCfg]:
    leg_and_slider_joints = SceneEntityCfg(
        "robot",
        joint_names=(
            r"mass_shift_.*_joint",
            r"(left|right)_hip_(roll|pitch)_joint",
            r"(left|right)_thigh_inner_joint",
        ),
        preserve_order=True,
    )
    toe_tendons = SceneEntityCfg(
        "robot",
        tendon_names=r"(left|right)_toe_0[1-4]_rope",
    )

    terms = {
        "base_ang_vel": ObservationTermCfg(func=env_mdp.base_ang_vel),
        "projected_gravity": ObservationTermCfg(func=env_mdp.projected_gravity),
        "joint_pos": ObservationTermCfg(
            func=env_mdp.joint_pos_rel,
            params={"asset_cfg": leg_and_slider_joints},
        ),
        "joint_vel": ObservationTermCfg(
            func=env_mdp.joint_vel_rel,
            params={"asset_cfg": leg_and_slider_joints},
        ),
        "toe_tendon_length": ObservationTermCfg(
            func=toe_tendon_length,
            params={"asset_cfg": toe_tendons},
        ),
        "toe_tendon_velocity": ObservationTermCfg(
            func=toe_tendon_velocity,
            params={"asset_cfg": toe_tendons},
        ),
        "perch_state_b": ObservationTermCfg(func=perch_state_b),
        "action_context": ObservationTermCfg(func=action_context),
    }

    return {
        group_name: ObservationGroupCfg(
            terms=terms,
            concatenate_terms=True,
            enable_corruption=False,
        )
        for group_name in ("actor", "critic")
    }

def make_perching_env_cfg(num_envs: int = 1, flight_enabled: bool = False) -> ManagerBasedRlEnvCfg:
    model, data = load_perching_reference()

    actions = make_perching_actions_cfg(model, data)
    actions["flight"] = FlightSetpointActionCfg(
        entity_name="robot",
        enabled=flight_enabled,
    )

    base_id = model.body("base_link").id
    body_weight = float(model.body_subtreemass[base_id] * abs(model.opt.gravity[2]))

    rewards = {
        "branch_support": RewardTermCfg(
            func=branch_support,
            weight=2.0,
            params={"body_weight": body_weight},
        ),
        "body_tilt": RewardTermCfg(func=body_tilt_l2, weight=-1.0),
        "body_ang_vel": RewardTermCfg(func=body_ang_vel_l2, weight=-0.04),
        "along_branch_offset": RewardTermCfg(
            func=along_branch_offset_l2,
            weight=-0.15,
        ),
        "leg_action_rate": RewardTermCfg(func=leg_action_rate_l2, weight=-0.05),
        "nonfoot_branch": RewardTermCfg(
            func=illegal_contact,
            weight=-2.0,
            params={"sensor_name": "nonfoot_branch", "force_threshold": 2.0},
        ),
        "failure": RewardTermCfg(func=env_mdp.is_terminated, weight=-20.0),
    }

    terminations = {
        "time_out": TerminationTermCfg(
            func=env_mdp.time_out,
            time_out=True,
        ),
        "fell_over": TerminationTermCfg(
            func=env_mdp.bad_orientation,
            params={"limit_angle": math.radians(45.0)},
        ),
        "hit_ground": TerminationTermCfg(
            func=illegal_contact,
            params={"sensor_name": "robot_ground", "force_threshold": 10.0},
        ),
    }

    return ManagerBasedRlEnvCfg(
        scene=make_perching_scene_cfg(num_envs=num_envs),
        sim=make_perching_sim_cfg(),
        actions=actions,
        events=make_perching_events_cfg(model, data, flight_enabled=flight_enabled),
        observations=make_perching_observations_cfg(),
        decimation=10,
        terminations=terminations,
        rewards=rewards,
        episode_length_s=20.0,
    )
