import os
import warnings

import numpy as np
from sympy import Symbol, Eq, And, Or

import modulus.sym
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.utils.io import (csv_to_dict, ValidatorPlotter, InferencerPlotter,)
from modulus.sym.solver import Solver
from modulus.sym.domain import Domain
# from modulus.sym.geometry.primitives_2d import Rectangle, Line, Channel2D
from modulus.sym.geometry.primitives_3d import Channel, Box, Plane
from modulus.sym.utils.sympy.functions import parabola
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)

from modulus.sym.domain.validator import PointwiseValidator
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.key import Key
from modulus.sym.node import Node



@modulus.sym.main(config_path="conf", config_name="3DCF_Config")
def run(cfg: ModulusConfig) -> None:
    # make list of nodes to unroll graph on
    ns = NavierStokes(nu=0.01, rho=1.0, dim=3, time=False)
    normal_dot_vel = NormalDotVec(["u", "v", "w"])
    flow_net = instantiate_arch(
        input_keys=[Key("x"), Key("y"), Key("z")],
        output_keys=[Key("u"), Key("v"), Key("w"), Key("p")],
        cfg=cfg.arch.fully_connected,
    )
    nodes = (
        ns.make_nodes()
        + normal_dot_vel.make_nodes()
        + [flow_net.make_node(name="flow_network")]
    )

    # add constraints to solver
    # simulation params
    L = 10
    W = 2
    Cl = 1
    D = (L - 5 * Cl)/4
    inlet_vel = 0.1

    # define sympy variables to parametrize domain curves
    x, y = Symbol("x"), Symbol("y")

    # define geometry
    channel = Channel(
        (0, 0, 0), (L, W, W)
    )

    inlet = Plane(
        (0, 0, 0),
        (0, W, W),
        normal=1,
    )

    outlet = Plane(
        (L, 0, 0),
        (L, W, W),
        normal=1,
    )

    eppsilon = 1e-6
    inlet = Box(
        (),
        (),
        normal=1,
    )

    outlet = Box(
        (),
        (),
        normal=1,
    )



    for i in range(5):
        if i == 0:
            a = (i*(Cl + D), 0, 0)
            b = ((i + 1)*Cl + i*D, W, Cl)
            rects = Box(a, b)
        elif i % 2 == 0 and i != 0:
            a = (i*(Cl + D), 0, 0)
            b = ((i + 1)*Cl + i*D, W, Cl)
            rects += Box(a, b)
        else:
            a = (i*(Cl + D), 0, Cl)
            b = ((i + 1)*Cl + i*D, W, W)
            rects += Box(a, b)

    geo = channel - rects


   
    x_pos = Symbol("x_pos")
    integral_plane = Plane((x_pos, 0, 0), (x_pos, W, W))
    x_pos_range = {
        x_pos: lambda batch_size: np.full(
            (batch_size, 1), np.random.uniform(0, L)
        )
    }

   
    # make domain
    domain = Domain()

    # inlet
    # inlet_parabola = parabola(y, chip_height, channel_width, inlet_vel)
    inlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=inlet,
        outvar={"normal_dot_vel":inlet_vel},
        batch_size=cfg.batch_size.inlet,
    )
    domain.add_constraint(inlet, "inlet")

    # outlet
    outlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=outlet,
        outvar={"p": 0},
        batch_size=cfg.batch_size.outlet,
    )
    domain.add_constraint(outlet, "outlet")

    # no slip
    no_slip = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"u": 0, "v": 0, "w": 0},
        batch_size=cfg.batch_size.no_slip,
    )
    domain.add_constraint(no_slip, "no_slip")

    # # interior lr
    # interior_lr = PointwiseInteriorConstraint(
    #     nodes=nodes,
    #     geometry=geo,
    #     outvar={"continuity": 0, "momentum_x": 0, "momentum_y": 0},
    #     batch_size=cfg.batch_size.interior_lr,
    #     criteria=Or(x < (chip_pos - 0.25), x > (chip_pos + chip_width + 0.25)),
    #     lambda_weighting={
    #         "continuity": 2 * Symbol("sdf"),
    #         "momentum_x": 2 * Symbol("sdf"),
    #         "momentum_y": 2 * Symbol("sdf"),
    #     },
    # )
    # domain.add_constraint(interior_lr, "interior_lr")

    # interior hr
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"continuity": 0, "momentum_x": 0, "momentum_y": 0, "momentum_z": 0},
        batch_size=cfg.batch_size.interior,
        lambda_weighting={
            "continuity": 2 * Symbol("sdf"),
            "momentum_x": 2 * Symbol("sdf"),
            "momentum_y": 2 * Symbol("sdf"),
            "momentum_z": 2 * Symbol("sdf"),
        },
    )
    domain.add_constraint(interior, "interior")

    # integral continuity
    def integral_criteria(invar, params):
        sdf = geo.sdf(invar, params)
        return np.greater(sdf["sdf"], 0)

    integral_continuity = IntegralBoundaryConstraint(
        nodes=nodes,
        geometry=integral_plane,
        outvar={"normal_dot_vel": inlet_vel},
        batch_size=cfg.batch_size.num_integral_continuity,
        integral_batch_size=cfg.batch_size.integral_continuity,
        # lambda_weighting={"normal_dot_vel": 1},
        criteria=integral_criteria,
        parameterization=x_pos_range,
    )
    domain.add_constraint(integral_continuity, "integral_continuity")

    # add validation data
    # file_path = "openfoam/channel_flow_laminar.csv"
    # if os.path.exists(to_absolute_path(file_path)):
    #     mapping = {"Points:0": "x", "Points:1": "y", "Velocity_field,_x_component": "u", "Velocity_field,_y_component": "v", "Pressure": "p"}
    #     openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
    #     openfoam_var["x"] -= 0  # normalize pos
    #     openfoam_var["y"] -= 0
    #     openfoam_invar_numpy = {
    #         key: value for key, value in openfoam_var.items() if key in ["x", "y"]
    #     }
    #     openfoam_outvar_numpy = {
    #         key: value for key, value in openfoam_var.items() if key in ["u", "v", "p"]
    #     }
    #     openfoam_validator = PointwiseValidator(
    #         nodes=nodes,
    #         invar=openfoam_invar_numpy,
    #         true_outvar=openfoam_outvar_numpy,
    #         batch_size=1024,
    #         plotter=ValidatorPlotter(),
    #     )
    #     domain.add_validator(openfoam_validator)

    #     # add inferencer data
    #     grid_inference = PointwiseInferencer(
    #         nodes=nodes,
    #         invar=openfoam_invar_numpy,
    #         output_names=["u", "v", "p"],
    #         batch_size=1024,
    #         plotter=InferencerPlotter(),
    #     )
    #     domain.add_inferencer(grid_inference, "inf_data")
    # else:
    #     warnings.warn(
    #         f"Directory {file_path} does not exist. Will skip adding validators. Please download the additional files from NGC https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/resources/modulus_sym_examples_supplemental_materials"
    #     )

    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()


if __name__ == "__main__":
    run()