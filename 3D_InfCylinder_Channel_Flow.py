import os
import warnings

import numpy as np
from sympy import Symbol, And, pi, sin, cos, sqrt


import modulus.sym
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.utils.io import (csv_to_dict, ValidatorPlotter, InferencerPlotter,)
from modulus.sym.solver import Solver
from modulus.sym.domain import Domain
# from modulus.sym.geometry.primitives_2d import Rectangle, Line, Channel2D
from modulus.sym.geometry.primitives_3d import Cylinder, Sphere, Plane
from modulus.sym.utils.sympy.functions import parabola
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.geometry.geometry import Geometry, csg_curve_naming
from modulus.geometry.helper import _sympy_sdf_to_sdf
from modulus.geometry.curve import SympyCurve, Curve
from modulus.geometry.parameterization import Parameterization, Parameter, Bounds
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)

from modulus.sym.domain.validator import PointwiseValidator
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.key import Key
from modulus.sym.node import Node



@modulus.sym.main(config_path="conf", config_name="3DSCF_Config")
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
    R = 2
    r = 1
    inlet_vel = 0.1

    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')

    class InfiniteCylinder(Geometry):
        """
        3D Infinite Cylinder
        Axis parallel to z-axis, no caps on ends

        Parameters
        ----------
        center : tuple with 3 ints or floats
        center of cylinder
        radius : int or float
        radius of cylinder
        height : int or float
        height of cylinder
        parameterization : Parameterization
        Parameterization of geometry.
        """

        def __init__(self, center, radius, height, parameterization=Parameterization()):
            # make sympy symbols to use
            x, y, z = Symbol("x"), Symbol("y"), Symbol("z")
            h, r = Symbol(csg_curve_naming(0)), Symbol(csg_curve_naming(1))
            theta = Symbol(csg_curve_naming(2))

            # surface of the cylinder
            curve_parameterization = Parameterization(
                {h: (-1, 1), r: (0, 1), theta: (0, 2 * pi)}
            )
            curve_parameterization = Parameterization.combine(
                curve_parameterization, parameterization
            )
            curve_1 = SympyCurve(
                functions={
                    "x": center[0] + radius * cos(theta),
                    "y": center[1] + radius * sin(theta),
                    "z": center[2] + 0.5 * h * height,
                    "normal_x": 1 * cos(theta),
                    "normal_y": 1 * sin(theta),
                    "normal_z": 0,
                },
                parameterization=curve_parameterization,
                area=height * 2 * pi * radius,
            )
            curves = [curve_1]

            # calculate SDF
            r_dist = sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
            sdf = radius - r_dist

            # calculate bounds
            bounds = Bounds(
                {
                    Parameter("x"): (center[0] - radius, center[0] + radius),
                    Parameter("y"): (center[1] - radius, center[1] + radius),
                    Parameter("z"): (center[2] - height / 2, center[2] + height / 2),
                },
                parameterization=parameterization,
            )

            # initialize Infinite Cylinder
            super().__init__(
                curves,
                _sympy_sdf_to_sdf(sdf),
                dims=3,
                bounds=bounds,
                parameterization=parameterization,
            )

    # define geometry
    channel = InfiniteCylinder(
        center = (0, 0, 0),
        radius = R,
        height = L,
    ).rotate(angle=np.pi/2, axis='y')

    # cylinder99 = Cylinder(
    #     center = (0, 0, 0),
    #     radius = 0.99*R,
    #     height = L,
    # ).rotate(angle=np.pi/2, axis='y')

    obstacle = Sphere(
        center = (0, 0, 0),
        radius = r,
    )

    inlet = Plane(
        (-L/2, -R, -R),
        (-L/2, R, R),
        normal=1,
    )

    outlet = Plane(
        (L/2, -R, -R),
        (L/2, R, R),
        normal=1,
    )

    geo = channel - obstacle
    # wall = channel - cylinder99 + obstacle


   
    x_pos = Symbol("x_pos")
    integral_plane = Plane((x_pos, -R, -R), (x_pos, R, R))
    x_pos_range = {
        x_pos: lambda batch_size: np.full(
            (batch_size, 1), np.random.uniform(-L/2, L/2)
        )
    }

   
   
    # make domain
    domain = Domain()

    # inlet
    inlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=inlet,
        outvar={"normal_dot_vel":inlet_vel},
        batch_size=cfg.batch_size.inlet,
        criteria=And(y**2 + z**2 <= R**2, x = -L/2),
    )
    domain.add_constraint(inlet, "inlet")

    # outlet
    outlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=outlet,
        outvar={"p": 0},
        batch_size=cfg.batch_size.outlet,
        criteria=And(y**2 + z**2 <= R**2, x = L/2),
    )
    domain.add_constraint(outlet, "outlet")

    # no slip
    no_slip = PointwiseBoundaryConstraint(
        nodes=nodes,
        # geometry=wall,
        geometry=geo,
        outvar={"u": 0, "v": 0, "w": 0},
        batch_size=cfg.batch_size.no_slip,
    )
    domain.add_constraint(no_slip, "no_slip")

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
        criteria=integral_criteria,
        parameterization=x_pos_range,
    )
    domain.add_constraint(integral_continuity, "integral_continuity")



    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()


if __name__ == "__main__":
    run()