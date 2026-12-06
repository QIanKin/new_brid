from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.nan_guard import NanGuardCfg


def make_perching_sim_cfg(debug: bool = True) -> SimulationCfg:
    return SimulationCfg(
        nconmax=None,
        njmax=1024,
        mujoco=MujocoCfg(
            timestep=0.001,
            integrator="implicitfast",
            cone="elliptic",
            impratio=10.0,
            solver="newton",
            iterations=60,
            tolerance=1e-8,
            ls_iterations=50,
            gravity=(0.0, 0.0, -9.81),
        ),
        nan_guard=NanGuardCfg(enabled=debug),
    )
