import os
import warnings
import shutil

import numpy as np
from sympy import Symbol, sqrt, Max
import torch

import modulus.sym
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.utils.io import (csv_to_dict, ValidatorPlotter, InferencerPlotter,)
from modulus.sym.solver import Solver
from modulus.sym.domain import Domain
from modulus.sym.geometry.primitives_2d import Rectangle, Line, Channel2D
from modulus.sym.geometry.primitives_3d import Cylinder, Box, Sphere
from modulus.sym.utils.sympy.functions import parabola
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.sym.models.fourier_net import FourierNetArch
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)
from modulus.sym.domain.monitor import PointwiseMonitor

from modulus.sym.domain.validator import PointwiseValidator
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.key import Key
from modulus.sym.node import Node

# Define the output directory path
# output_dir = "outputs/CFI/CFI/CFI_0/"

# Check if the output directory exists and clear it if it does
# if os.path.exists(output_dir):
#     shutil.rmtree(output_dir)
# os.makedirs(output_dir)

@modulus.sym.main(config_path="conf", config_name="CFI_config")
def run(cfg: ModulusConfig) -> None:
    # make list of nodes to unroll graph on
    # ns = NavierStokes(nu=0.001, rho=1000.0, dim=3, time=False)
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
    # config = [
    #         {"R": 0.005, "r": 0.00055, "pitch": 0.002, "n_turns": 12, "inlet_vel": 0.17538},
    #         {"R": 0.008, "r": 0.0007, "pitch": 0.0018, "n_turns": 8, "inlet_vel": 0.10827},
    #         {"R": 0.0058, "r": 0.00025, "pitch": 0.0008, "n_turns": 16, "inlet_vel": 0.84883}
    #         ]
    
    config = [
            {"R": 0.5, "r": 0.055, "pitch": 0.2, "n_turns": 12, "inlet_vel": 17.538},
            {"R": 0.8, "r": 0.07, "pitch": 0.18, "n_turns": 8, "inlet_vel": 10.827},
            {"R": 0.58, "r": 0.025, "pitch": 0.08, "n_turns": 16, "inlet_vel": 84.883}
            ]

    num = 0
    R = config[num].get("R")
    r = config[num].get("r")
    pitch = config[num].get("pitch")
    n_turns = config[num].get("n_turns")
    inlet_vel = config[num].get("inlet_vel")

    # define sympy variables to parametrize domain curves
    x, y, z = Symbol("x"), Symbol("y"), Symbol("z")

    # define geometry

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

    def CFI(R, r, pitch, n_turns):

        n = 50
        epsilon = 0.00001

        theta = np.linspace(0, 2*n_turns*np.pi, n_turns*n)
        height = np.linspace(0, n_turns*pitch, n_turns*n)

        geo = Sphere(center=((r + R)*np.cos(theta[0]), (r + R)*np.sin(theta[0]), height[0]), radius=r)
        for i, j in zip(theta, height):
            geo += Sphere(center=((r + R)*np.cos(i), (r + R)*np.sin(i), j), radius=r)
            
        sample_discs = Cylinder(center=(r + R, 0, 0), radius=r, height=epsilon).rotate(angle=np.pi/2, axis='x', center=(r + R, 0, 0)).translate((0, 0, pitch))
        for k in range(2, n_turns):
            sample_discs += Cylinder(center=(r + R, 0, 0), radius=r, height=epsilon).rotate(angle=np.pi/2, axis='x', center=(r + R, 0, 0)).translate((0, 0, k*pitch))
        for l in range(1, n_turns + 1):
            sample_discs += Cylinder(center=(r + R, 0, 0), radius=r, height=epsilon).rotate(angle=np.pi/2, axis='x', center=(r + R, 0, 0)).translate((-2*(R + r), 0, l*pitch - 0.5*pitch))

        b0 = Box(((r + R)*np.cos(theta[0]) - r, (r + R)*np.sin(theta[0]) - r, height[0] - r), ((r + R)*np.cos(theta[0]) + r, (r + R)*np.sin(theta[0]), height[0] + r))
        b1 = Box(((r + R)*np.cos(i) - r, (r + R)*np.sin(i), j - r), ((r + R)*np.cos(i) + r, (r + R)*np.sin(i) + r, j + r))
        geo -= (b0 + b1)

        outlet = geo & b0.translate((0, epsilon, 0))
        inlet = geo & b1.translate((0, -epsilon, 0))

        infcyl0 = InfiniteCylinder(
            center = (0, 0, 0),
            radius = r,
            height = 3*r
        ).rotate(angle=np.pi/2, axis='y')
        infcyl1 = infcyl0
        infcyl0.translate((R, -3*r/2, 0))
        infcyl1.translate((R, 3*r/2, j))
        geo += infcyl0 + infcyl1

        return inlet, outlet, geo, sample_discs

    inlet, outlet, geo, sample_discs = CFI(R, r, pitch, n_turns)

    sample_plane = Box((-1.1*r, -0.00001, -1.1*r), (1.1*r, 0.00001, n_turns*pitch + 1.1*r)) 
    sample_planes = sample_plane.translate((-(R + r), 0, 0)) + sample_plane.translate((R + r, 0, 0))

    # disc = Cylinder(center=((r + R)*np.cos(0), (r + R)*np.sin(0), 0*pitch), radius=r, height=0.00001).rotate(angle=np.pi/2, axis='x', center=(r + R, 0, 0))

    
    # z_pos = Symbol("z_pos")
    # integral_disc = Cylinder(center=(r + R, 0, 0), radius=r, height=0.00001).rotate(angle=np.pi/2, axis='x', center=(r + R, 0, 0)).translate((0, 0, z_pos))
    
    # z_pos_range = {
    #     z_pos: lambda batch_size: np.full(
    #         # (batch_size, 1), np.random.uniform(0, n_turns*pitch, pitch)
    #         (batch_size, 1), np.random.uniform(0, n_turns*pitch),
    #     )
    # }
    
    # inlet velocity profile
    def circular_parabola(x, y, z, center, normal, radius, max_vel):
        centered_x = x - center[0]
        centered_y = y - center[1]
        centered_z = z - center[2]
        distance = sqrt(centered_x ** 2 + centered_y ** 2 + centered_z ** 2)
        parabola = max_vel * Max((1 - (distance / radius) ** 2), 0)
        return normal[0] * parabola, normal[1] * parabola, normal[2] * parabola
    
    # make domain
    domain = Domain()

    # inlet
    u, v, w = circular_parabola(
        Symbol("x"),
        Symbol("y"),
        Symbol("z"),
        center=(r + R, 0, n_turns*pitch),
        normal=(0, -1, 0),
        radius=r,
        max_vel=inlet_vel,
    )

    inlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=inlet,
        # outvar={"normal_dot_vel":inlet_vel},
        outvar={"u": u, "v": v, "w": w},
        batch_size=cfg.batch_size.inlet,
    )
    domain.add_constraint(inlet, "inlet")

    print("Made Inlet")

    # outlet
    outlet = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=outlet,
        outvar={"p": 0},
        batch_size=cfg.batch_size.outlet,
    )
    domain.add_constraint(outlet, "outlet")

    print("Made Outlet")

    # no slip
    no_slip = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"u": 0, "v": 0, "w": 0},
        batch_size=cfg.batch_size.no_slip,
    )
    domain.add_constraint(no_slip, "no_slip")

    # interior
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"continuity": 0, "momentum_x": 0, "momentum_y": 0, "momentum_z": 0},
        batch_size=cfg.batch_size.interior,
        # criteria=And(x > (chip_pos - 0.25), x < (chip_pos + chip_width + 0.25)),
        lambda_weighting={
            "continuity": 2 * Symbol("sdf"),
            "momentum_x": 2 * Symbol("sdf"),
            "momentum_y": 2 * Symbol("sdf"),
            "momentum_z": 2 * Symbol("sdf")
        },
    )
    domain.add_constraint(interior, "interior")

    print("Made Interior")

    # sample interior
    sample_interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=sample_discs,
        outvar={'continuity': 0, 'momentum_x': 0, 'momentum_y': 0, 'momentum_z': 0},
        lambda_weighting={
            'continuity': 5 * Symbol('sdf'),
            'momentum_x': 2 * Symbol('sdf'),
            'momentum_y': 2 * Symbol('sdf'),
            'momentum_z': 2 * Symbol('sdf'),
        },
        batch_size=cfg.batch_size.interior_sample,
    )
    domain.add_constraint(sample_interior, 'sample_discs')

    print("Made Interior Discs")

    # add monitors
    # global_monitor = PointwiseMonitor(
    #     geo.sample_interior(10000, bounds={x: (-(R + r), R + r), y: (-0.0001, 0.0001), z: (-r, n_turns*pitch)}),
    #     output_names=["u", "v", "w", "p"],
        # metrics={
        #      "mass_imbalance": lambda var: torch.sum(
        #         var["area"] * torch.abs(var["continuity"])
        #     ),
        #     "momentum_imbalance": lambda var: torch.sum(
        #         var["area"]
        #         * (torch.abs(var["momentum_x"]) + torch.abs(var["momentum_y"]))
        #     ),
        # },
    #     metrics={
    #         "u": lambda var: var["u"],
    #         "v": lambda var: var["v"],
    #         "w": lambda var: var["w"],
    #         "p": lambda var: var["p"],
    #     },
    #     nodes=nodes,
    # )
    # domain.add_monitor(global_monitor)

    # Test disc
    def int_cont(n, r, R, pitch, inlet_vel):

        integral_disc = Cylinder(center=(r + R, 0, 0), radius=r, height=0.00001).rotate(angle=np.pi/2, axis='x', center=(r + R, 0, 0)).translate((0, 0, n*pitch))

        integral_continuity = IntegralBoundaryConstraint(
            nodes=nodes,
            geometry=integral_disc,
            outvar={"normal_dot_vel": inlet_vel},
            batch_size=1,
            integral_batch_size=cfg.batch_size.integral_continuity,
            lambda_weighting={"normal_dot_vel": 1},
            # parameterization=z_pos_range,
        )
        domain.add_constraint(integral_continuity, "integral_continuity_" + str(n))

        print("Made Intergral Continuity Disc " + str(n))
    
    for n in range(1, n_turns):
        int_cont(n, r, R, pitch, inlet_vel)
    
    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()


if __name__ == "__main__":
    run()