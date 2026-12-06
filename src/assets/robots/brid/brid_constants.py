"""Bird model construction and the single source of actuator parameters.

XML stores the mechanical model. Native MuJoCo actuators are added here before
compilation, then registered with mjlab through XmlActuatorCfg. Despite its name,
that wrapper also accepts actuators created in an MjSpec by Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

BRID_XML: Path = Path(__file__).resolve().parent / "xmls" / "brid.xml"
BRID_SCENE_XML: Path = BRID_XML.parent / "scene.xml"


@dataclass(frozen=True)
class PositionMotorParams:
    stall_effort: float
    no_load_speed: float
    effort_limit: float
    kp: float
    slew_rate: float
    ctrlrange: tuple[float, float]
    nominal_voltage: float = 12.0
    ki: float = 0.0
    kd: float = 0.0
    integral_limit: float = 0.0
    voltage_limit: float = 12.0

# 滑块电机
SLIDER_MOTOR = PositionMotorParams(
    stall_effort=22.0, 
    no_load_speed=0.025, 
    effort_limit=5.0,
    kp=1300.0, 
    slew_rate=0.025, 
    ctrlrange=(-0.034, 0.034),
)
# 髋关节pitch电机
HIP_MOTOR = PositionMotorParams(
    stall_effort=4.1, 
    no_load_speed=4.82, 
    effort_limit=0.82,
    kp=450.0, 
    slew_rate=1.5,
    ctrlrange=(-0.610865238198015, 0.610865238198015),
)
# roll电机范围
HIP_ROLL_RANGE = (-0.349065850398866, 0.349065850398866)
# 大腿电机
THIGH_MOTOR = PositionMotorParams(
    stall_effort=18.02, 
    no_load_speed=1.57, 
    effort_limit=3.6,
    kp=430.0, 
    slew_rate=1.4,
    ctrlrange=(-0.785398163397448, 0.785398163397448),
)

# 旋翼相关参数
ROTOR_TIME_CONSTANT = 0.035
ROTOR_THRUST_RANGE = (0.0, 16.0)
ROTOR_YAW_COEFFICIENT = 0.015
ROTOR_DIRECTIONS = {"fl": 1, "fr": -1, "rl": -1, "rr": 1}

# 鸟爪相关参数
TOE_TIME_CONSTANT = 0.02
TOE_STIFFNESS = 1000.0
TOE_DAMPING = 5.0
TOE_LENGTH_RANGE = (0.01, 0.10)
TOE_FORCE_RANGE = (-12.0, 0.0)

def add_brid_actuators(
    spec: mujoco.MjSpec,
    *,
    actuator_names: tuple[str, ...] | None = None,
) -> None:
    # 添加旋翼电机
    for corner, direction in ROTOR_DIRECTIONS.items():
        name = f"thrust_{corner}"
        if actuator_names is not None and name not in actuator_names:
            continue
        actuator = spec.add_actuator(name=name, target=f"rotor_{corner}")
        actuator.trntype = mujoco.mjtTrn.mjTRN_SITE
        actuator.gear = [0, 0, 1, 0, 0, direction * ROTOR_YAW_COEFFICIENT]
        actuator.dyntype = mujoco.mjtDyn.mjDYN_FILTEREXACT
        actuator.dynprm[0] = ROTOR_TIME_CONSTANT
        actuator.ctrlrange = ROTOR_THRUST_RANGE
        actuator.forcerange = ROTOR_THRUST_RANGE
        actuator.ctrllimited = True
        actuator.forcelimited = True

    motors = [
        (f"mass_shift_{side}_joint", SLIDER_MOTOR, SLIDER_MOTOR.ctrlrange)
        for side in ("rear", "right", "front", "left")
    ]
    for side in ("left", "right"):
        motors.extend((
            (f"{side}_hip_roll_joint", HIP_MOTOR, HIP_ROLL_RANGE),
            (f"{side}_hip_pitch_joint", HIP_MOTOR, HIP_MOTOR.ctrlrange),
            (f"{side}_thigh_inner_joint", THIGH_MOTOR, THIGH_MOTOR.ctrlrange),
        ))

    # 添加滑块电机 和 大小腿电机
    for joint_name, params, ctrlrange in motors:
        name = joint_name.removesuffix("_joint") + "_servo"
        if actuator_names is not None and name not in actuator_names:
            continue
        actuator = spec.add_actuator(name=name, target=joint_name)
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.set_to_dcmotor(
            motorconst=[0.0, 0.0],
            resistance=0.0,
            nominal=[params.nominal_voltage, params.stall_effort, params.no_load_speed],
            saturation=[params.effort_limit, 0.0, 0.0],
            controller=[
                params.kp, 
                params.ki, 
                params.kd, 
                params.slew_rate,
                params.integral_limit, 
                params.voltage_limit,
            ],
            input_mode=1,  # Native MuJoCo position-input mode.
        )
        actuator.ctrlrange = ctrlrange
        actuator.ctrllimited = True

    # 添加鸟爪绳驱电机
    for side in ("left", "right"):
        for number in range(1, 5):
            tendon = f"{side}_toe_{number:02}_rope"
            name = tendon + "_servo"
            if actuator_names is not None and name not in actuator_names:
                continue
            actuator = spec.add_actuator(name=name, target=tendon)
            actuator.trntype = mujoco.mjtTrn.mjTRN_TENDON
            actuator.dyntype = mujoco.mjtDyn.mjDYN_FILTEREXACT
            actuator.dynprm[0] = TOE_TIME_CONSTANT
            actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            actuator.gainprm[0] = TOE_STIFFNESS
            actuator.biasprm[:3] = [0.0, -TOE_STIFFNESS, -TOE_DAMPING]
            actuator.ctrlrange = TOE_LENGTH_RANGE
            actuator.forcerange = TOE_FORCE_RANGE
            actuator.ctrllimited = True
            actuator.forcelimited = True

# 根据xml生成spec 同时添加执行器
def get_spec(xml_path: Path = BRID_XML) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(xml_path))
    add_brid_actuators(spec)
    return spec

def get_brid_robot_cfg() -> EntityCfg: 
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.actuator.actuator import TransmissionType
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    joint_actuators = XmlActuatorCfg(
        target_names_expr = (
            "mass_shift_.*_joint",
            "(left|right)_hip_(roll|pitch)_joint",
            "(left|right)_thigh_inner_joint",
        ),
        command_field="position",
    )

    toe_actuators = XmlActuatorCfg(
        target_names_expr=("(left|right)_toe_.*_rope",),
        transmission_type=TransmissionType.TENDON,
        command_field="position",
    )

    rotor_actuators = XmlActuatorCfg(
        target_names_expr=("rotor_.*",),
        transmission_type=TransmissionType.SITE,
        command_field="effort",
    )

    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.6),
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                joint_actuators,
                toe_actuators,
                rotor_actuators,
            ),
        ),
    )
