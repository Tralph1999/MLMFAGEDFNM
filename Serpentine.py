import os
import warnings

import numpy as np
from sympy import Symbol, Eq, And, Or

import modulus.sym
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.utils.io import (csv_to_dict, ValidatorPlotter, InferencerPlotter,)
from modulus.sym.solver import Solver
from modulus.sym.domain import Domain
from modulus.sym.geometry.primitives_2d import Rectangle, Line, Channel2D, Polygon, Circle
from modulus.sym.utils.sympy.functions import parabola
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.sym.models.fourier_net import FourierNetArch
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)

from modulus.sym.domain.validator import PointwiseValidator
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.key import Key
from modulus.sym.node import Node

@modulus.sym.main(config_path="conf", config_name="config")
def run(cfg: ModulusConfig) -> None:
    # make list of nodes to unroll graph on
    ns = NavierStokes(nu=0.01, rho=1.0, dim=2, time=False)
    normal_dot_vel = NormalDotVec(["u", "v"])
    flow_net = instantiate_arch(
        input_keys=[Key("x"), Key("y")],
        output_keys=[Key("u"), Key("v"), Key("p")],
        cfg=cfg.arch.fully_connected,
    )
    nodes = (
        ns.make_nodes()
        + normal_dot_vel.make_nodes()
        + [flow_net.make_node(name="flow_network")]
    )

    # add constraints to solver
    # simulation params
    inlet_vel = 0.1

    # define sympy variables to parametrize domain curves
    x, y = Symbol("x"), Symbol("y")

    def serpentine():
        
        n = 30
        s = 4
        R = 2
        r = 1
        N = 11
        if N % 2 == 0: N += 1
        t = np.linspace((s - 1)*np.pi/s, (2*s + 1)*np.pi/s, n)
        tT = np.linspace((2*s + 1)*np.pi/s, (s - 1)*np.pi/s, n)
        
        x0 = R*np.cos(t)
        y0 = R*np.sin(t)
        x1 = r*np.cos(t)
        y1 = r*np.sin(t)

        x0T = R*np.cos(tT)
        y0T = R*np.sin(tT)
        x1T = r*np.cos(tT)
        y1T = r*np.sin(tT)
        
        ax, ay = list(), list()
        bx, by = list(), list()
        
        iot = np.linspace(-np.pi/s, np.pi/2, n)
        iotT = np.linspace(np.pi/2, -np.pi/s, n)
        
        ax.append(R*np.cos(iotT) - x0[-1] - x1[-1] + R)
        ay.append(R*np.sin(iotT) + y0[-1] + y1[-1] + R)
        bx.append(r*np.cos(iot) - x0[-1] - x1[-1] + R)
        by.append(r*np.sin(iot) + y0[-1] + y1[-1] + R)
                
        for i in range(N):
            
            if i % 2 == 0:
                ax.append(x1 + i*(x0[-1] + x1[-1]) + R)
                ay.append(y1 + R)
                bx.append(x0T + i*(x0[-1] + x1[-1]) + R)
                by.append(y0T + R)
            else:
                ax.append(x0 + i*(x0[-1] + x1[-1]) + R)
                ay.append(y0[-1] + y1[-1] - y0 + R)
                bx.append(x1T + i*(x0[-1] + x1[-1]) + R)
                by.append(y0[-1] + y1[-1] - y1T + R)
        
        ax.append(N*(x0[-1] + x1[-1]) - R*np.cos(iot) + R)
        ay.append(R*np.sin(iot) + y0[-1] + y1[-1] + R)
        bx.append(N*(x0[-1] + x1[-1]) - r*np.cos(iotT) + R)
        by.append(r*np.sin(iotT) + y0[-1] + y1[-1] + R)
        
        bx.reverse()
        by.reverse()

        inlet = (r*np.sin(iot)[-1] + y0[-1] + y1[-1] + R,
                   R*np.sin(iot)[-1] + y0[-1] + y1[-1] + R
                   )
        outlet = (r*np.sin(iot)[-1] + y0[-1] + y1[-1] + R,
                    R*np.sin(iot)[-1] + y0[-1] + y1[-1] + R
                    )
        channel_width = max(N*(x0[-1] + x1[-1]) - R*np.cos(iot)[-1] + R, N*(x0[-1] + x1[-1]) - r*np.cos(iot)[-1] + R)
        x0 = ax[0][0]

        xy = list()
        for i, j in zip(ax, ay):
            for a, b in zip(i, j):
                xy.append((a, b))
        for i, j in zip(bx, by):
            for a, b in zip(i, j):
                xy.append((a, b))
                
        return xy, channel_width, inlet, outlet, x0
        
    xy, channel_width, inlet, outlet, x0 = serpentine()
    
    print('channel_width = ', channel_width)
    print('inlet = ', inlet)
    print('outlet = ', outlet)

     # define geometry
    channel = Channel2D(
        (x0, -0.5), (channel_width, inlet[1] + 0.5)
    )
    Inlet = Line(
        (x0, inlet[0]),
        (x0, inlet[1]),
        normal=1,
    )
    Outlet = Line(
        (channel_width, outlet[0]),
        (channel_width, outlet[1]),
        normal=1,
    )

    serp = Polygon(xy)

    geo = channel & serp

    #integral_line = Line((2, 0), (2, 1), 1)
    x_pos = Symbol("x_pos")
    integral_line = Line((x_pos, -0.5), (x_pos, inlet[1] + 0.5), 1)
    x_pos_range = {
        x_pos: lambda batch_size: np.full(
            (batch_size, 1), np.random.uniform(0, channel_width)
        )
    }

    # make domain
    domain = Domain()

    # inlet
    #inlet_parabola = parabola(y, chip_height, channel_width, inlet_vel)
    inlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=Inlet,
        outvar={"normal_dot_vel":inlet_vel},
        batch_size=cfg.batch_size.inlet,
    )
    domain.add_constraint(inlet, "inlet")

    # outlet
    outlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=Outlet,
        outvar={"p": 0},
        #lambda_weighting={"p": 10},
        batch_size=cfg.batch_size.outlet,
    )
    domain.add_constraint(outlet, "outlet")

    # no slip
    no_slip = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"u": 0, "v": 0},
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
    interior_hr = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"continuity": 0, "momentum_x": 0, "momentum_y": 0},
        batch_size=cfg.batch_size.interior_hr,
        lambda_weighting={
            "continuity": 2 * Symbol("sdf"),
            "momentum_x": 2 * Symbol("sdf"),
            "momentum_y": 2 * Symbol("sdf"),
        },
    )
    domain.add_constraint(interior_hr, "interior_hr")

    # integral continuity
    def integral_criteria(invar, params):
        sdf = geo.sdf(invar, params)
        return np.greater(sdf["sdf"], 0)

    integral_continuity = IntegralBoundaryConstraint(
        nodes=nodes,
        geometry=integral_line,
        outvar={"normal_dot_vel":inlet_vel},
        batch_size=cfg.batch_size.num_integral_continuity,
        integral_batch_size=cfg.batch_size.integral_continuity,
        lambda_weighting={"normal_dot_vel": 1},
        criteria=integral_criteria,
        parameterization=x_pos_range,
    )
    domain.add_constraint(integral_continuity, "integral_continuity")

    # add validation data
    file_path = "openfoam/channel_flow_laminar.csv"
    if os.path.exists(to_absolute_path(file_path)):
        mapping = {"Points:0": "x", "Points:1": "y", "Velocity_field,_x_component": "u", "Velocity_field,_y_component": "v", "Pressure": "p"}
        openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
        openfoam_var["x"] -= 0  # normalize pos
        openfoam_var["y"] -= 0
        openfoam_invar_numpy = {
            key: value for key, value in openfoam_var.items() if key in ["x", "y"]
        }
        openfoam_outvar_numpy = {
            key: value for key, value in openfoam_var.items() if key in ["u", "v", "p"]
        }
        openfoam_validator = PointwiseValidator(
            nodes=nodes,
            invar=openfoam_invar_numpy,
            true_outvar=openfoam_outvar_numpy,
            batch_size=1024,
            plotter=ValidatorPlotter(),
        )
        domain.add_validator(openfoam_validator)

        # add inferencer data
        grid_inference = PointwiseInferencer(
            nodes=nodes,
            invar=openfoam_invar_numpy,
            output_names=["u", "v", "p"],
            batch_size=1024,
            plotter=InferencerPlotter(),
        )
        domain.add_inferencer(grid_inference, "inf_data")
    else:
        warnings.warn(
            f"Directory {file_path} does not exist. Will skip adding validators. Please download the additional files from NGC https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/resources/modulus_sym_examples_supplemental_materials"
        )

    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()


if __name__ == "__main__":
    run()