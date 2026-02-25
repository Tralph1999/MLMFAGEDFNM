import os
import shutil
import warnings

import sys
import torch

import numpy as np
from sympy import Symbol, Eq, And, Or
from typing import Dict

import modulus.sym
from AxisymmetricNavierStokes import AxisymmetricNavierStokes, CurlAxisymmetric
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.utils.io import (csv_to_dict, ValidatorPlotter, InferencerPlotter,)
from modulus.sym.solver import Solver
from modulus.sym.domain import Domain
from modulus.sym.geometry.primitives_2d import Rectangle, Line, Circle
from modulus.sym.geometry import Geometry
from modulus.sym.domain.constraint import (PointwiseBoundaryConstraint, PointwiseInteriorConstraint,)
from modulus.sym.domain.validator import PointwiseValidator
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.key import Key
from modulus.sym.node import Node
from modulus.sym.models.fully_connected import FullyConnectedArch
from modulus.sym.models.fourier_net import FourierNetArch
from modulus.sym.models.siren import SirenArch
from modulus.sym.models.modified_fourier_net import ModifiedFourierNetArch
from modulus.sym.models.dgm import DGMArch
from modulus.sym.geometry import Parameterization

# Define the output directory path
output_dir = "outputs/stirred_vessel_axisym_MFN/MFN/Param_0/"

# Check if the output directory exists and clear it if it does
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir)


@modulus.sym.main(config_path="conf", config_name="FNconfig")
def run(cfg: ModulusConfig) -> None:
    ns = AxisymmetricNavierStokes(nu=0.01, rho=1.0)
    equation_nodes = ns.make_nodes()

    input_keys = input_keys=[Key('x'), Key('y')]
    if cfg.custom.exact_continuity:
        c = CurlAxisymmetric(("a", "b", "c"), ("u", "v", "w"))
        equation_nodes += c.make_nodes()
        output_keys = [Key("a"), Key("b"), Key("c"), Key("p")]
    else:
        output_keys = [Key("u"), Key("v"), Key("w"), Key("p")]

    # select the network and the specific configs
    if cfg.custom.arch == "FullyConnectedArch":
        flow_net = FullyConnectedArch(
            input_keys=input_keys,
            output_keys=output_keys,
            adaptive_activations=cfg.custom.adaptive_activations,
        )
    elif cfg.custom.arch == "FourierNetArch":
        flow_net = FourierNetArch(
            input_keys=input_keys,
            output_keys=output_keys,
            adaptive_activations=cfg.custom.adaptive_activations,
        )
    elif cfg.custom.arch == "SirenArch":
        flow_net = SirenArch(
            input_keys=input_keys,
            output_keys=output_keys,
            normalization={"x": (-2.5, 2.5), "y": (-2.5, 2.5), "z": (-2.5, 2.5)},
        )
    elif cfg.custom.arch == "ModifiedFourierNetArch":
        flow_net = ModifiedFourierNetArch(
            input_keys=input_keys,
            output_keys=output_keys,
            adaptive_activations=cfg.custom.adaptive_activations,
        )
    elif cfg.custom.arch == "DGMArch":
        flow_net = DGMArch(
            input_keys=input_keys,
            output_keys=output_keys,
            layer_size=128,
            adaptive_activations=cfg.custom.adaptive_activations,
        )
    else:
        sys.exit(
            "Network not configured for this script. Please include the network in the script"
        )
    
    nodes = equation_nodes + [flow_net.make_node(name="flow_network")]

    # Define key geometric parameters
    vessel_radius = 0.050  # Radius of the vessel in meters
    vessel_height = 0.110  # Height of the vessel in meters
    stirrer_shaft_radius = 0.005  # Radius of the stirrer shaft in meters
    paddle_width = 0.075  # Width of the paddle at the top in meters
    paddle_height = 0.015  # Height of the paddle in meters
    paddle_clearance = 0.025  # Clearance between paddle bottom and vessel bottom
    stirrer_speed = 50  # rpm (revolutions per minute)
    omega = (-stirrer_speed * 2 * np.pi) / 60  # Convert rpm to radians per second

    # Define vessel boundaries as a combination of a rectangle (side walls) and rectangle (bottom)
    vessel_upper = Rectangle((0, 0), (vessel_radius, vessel_height))  # Upper rectangle
    vessel_lower = Rectangle((0, -vessel_radius), (vessel_radius, 0))  
    vessel = (vessel_upper + vessel_lower) # Combine to form vessel shape

    # parametric variation
    # stirrer_shaft_radius = Symbol("r")
    paddle_width = Symbol("l")
    paddle_height = Symbol("h")
    paddle_clearance = Symbol("c")

    # r_range = (0.005, 0.015)
    l_range = (0.050, 0.075)
    h_range = (0.015, 0.025)
    c_range = (0.025, 0.050)

    param_ranges = {
        # stirrer_shaft_radius: r_range,
        paddle_width: l_range,
        paddle_height: h_range,
        paddle_clearance: c_range
    }

    # define geometry
    class Stirrer(object):
        def __init__(self, parameterized: bool = True):
            
            pr = Parameterization(param_ranges)
            self.pr = param_ranges
            
            # Define stirrer shaft wall
            self.stirrer_shaft_wall = Line((stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height), (stirrer_shaft_radius, vessel_height), parameterization=pr)

            self.paddle_top = Line((stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height), (stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height + (paddle_width/2 - stirrer_shaft_radius)), parameterization=pr).rotate(angle = -np.pi/2, center = (stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height), parameterization=pr)
            
            self.paddle_bottom = Line((0, -vessel_radius + paddle_clearance), (0, -vessel_radius + paddle_clearance + paddle_width/2), parameterization=pr).rotate(angle = -np.pi/2, center = (0, -vessel_radius + paddle_clearance), parameterization=pr)
            
            self.paddle_edge = Line((paddle_width/2, -vessel_radius + paddle_clearance), (paddle_width/2, -vessel_radius + paddle_clearance + paddle_height), parameterization=pr)

            # Define stirrer shaft as a narrow rectangle along the axis of symmetry
            self.stirrer_shaft = Rectangle(
                (0, -vessel_radius + paddle_clearance + paddle_height),
                (stirrer_shaft_radius, vessel_height),
                parameterization=pr
            )
            # Define paddle geometry as reactangle
            self.paddle = Rectangle(
                (0, -vessel_radius + paddle_clearance), 
                (paddle_width/2, -vessel_radius + paddle_clearance +paddle_height),
                parameterization=pr
            )

            # Make stirrer geometry out of stirrer_shaft and paddle
            self.stirrer = self.stirrer_shaft + self.paddle

            # Define symmetry boundary
            self.symmetry_boundary = Line((0, - vessel_radius), (0, -vessel_radius + paddle_clearance), parameterization=pr)

            self.geo = vessel - self.stirrer_shaft - self.paddle

    stirrer_ = Stirrer()

    # Define stirrer shaft as a narrow rectangle along the axis of symmetry
    stirrer_shaft = Rectangle(
        (0, -vessel_radius + paddle_clearance + paddle_height),
        (stirrer_shaft_radius, vessel_height)
    )

    # Define paddle geometry as reactangle
    paddle = Rectangle(
        (0, -vessel_radius + paddle_clearance), 
        (paddle_width/2, -vessel_radius + paddle_clearance +paddle_height)
    )

    # Make stirrer geometry out of stirrer_shaft and paddle
    stirrer = stirrer_shaft + paddle

    # Combine geometries with subtractions for exclusions
    geo = vessel - stirrer_shaft - paddle  # Full geometry with exclusions for stirrer and paddle

    # Define no slip vessel wall
    no_slip_wall_right = Line((vessel_radius, - vessel_radius), (vessel_radius, vessel_height))
    no_slip_wall_bottom = Geometry.rotate(Line((0, -vessel_radius), (0, -vessel_radius + vessel_radius)), angle = -np.pi/2, center = (0, -vessel_radius))

    # Define stirrer shaft wall
    stirrer_shaft_wall = Line((stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height), (stirrer_shaft_radius, vessel_height))

    # Define paddle walls
    paddle_top = Geometry.rotate(
        Line((stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height),
                      (stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height + (paddle_width/2 - stirrer_shaft_radius))),
                      angle = -np.pi/2, center = (stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height))
    
    paddle_bottom = Geometry.rotate(
    Line((0, -vessel_radius + paddle_clearance),
                    (0, -vessel_radius + paddle_clearance + paddle_width/2)),
                    angle = -np.pi/2, center = (0, -vessel_radius + paddle_clearance))
    
    paddle_edge = Line((paddle_width/2, -vessel_radius + paddle_clearance), (paddle_width/2, -vessel_radius + paddle_clearance + paddle_height))

    # Define symmetry boundary
    symmetry_boundary = Line((0, - vessel_radius), (0, -vessel_radius + paddle_clearance))

    # Define free surface
    free_surface  = Geometry.rotate(
    Line((stirrer_shaft_radius, vessel_height),
                    (stirrer_shaft_radius, vessel_height + (vessel_radius - stirrer_shaft_radius))),
                    angle = -np.pi/2, center = (stirrer_shaft_radius, vessel_height))
    
    # Define the pressure point constraint
    pressure_point_loc = Circle(center = (vessel_radius-0.5e-6, vessel_height-0.5e-6), radius = 1e-6)

    # make domain
    domain = Domain()

    # Define the no-slip boundary condition on the vessel walls
    wall_right = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=no_slip_wall_right,  # Apply to the vessel geometry
        outvar={'u': 0, 'v': 0, 'w': 0},  # No-slip condition for radial and axial velocities
        batch_size=cfg.batch_size.wall_right,
    )
    # Add the wall constraint to the domain
    domain.add_constraint(wall_right, 'right wall')

    # Define the no-slip boundary condition on the vessel walls
    wall_bottom = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=no_slip_wall_bottom,  # Apply to the vessel geometry
        outvar={'u': 0, 'v': 0, 'w': 0},  # No-slip condition for radial and axial velocities
        batch_size=cfg.batch_size.wall_bottom,
    )
    # Add the wall constraint to the domain
    domain.add_constraint(wall_bottom, 'bottom wall')

    # Stirrer boundary condition (tangential velocity for swirl component)
    stirrer = PointwiseBoundaryConstraint(
        nodes=nodes, 
        geometry=stirrer_.stirrer,  # Apply to the stirrer shaft
        outvar={'u': 0, 'v': 0, 'w': lambda x, y: omega * x},  # Radial and axial velocities are zero, swirl velocity is -omega * r
        parameterization=stirrer_.pr,
        batch_size=cfg.batch_size.stirrer
    )
    domain.add_constraint(stirrer, 'stirrer')

    # # Stirrer shaft boundary condition (tangential velocity for swirl component)
    # stirrer_shaft_wall = PointwiseBoundaryConstraint(
    #     nodes=nodes, 
    #     geometry= stirrer_shaft_wall,  # Apply to the stirrer shaft
    #     outvar={'u': 0, 'v': 0, 'w': lambda x, y: omega * x},  # Radial and axial velocities are zero, swirl velocity is -omega * r
    #     # parameterization=stirrer.pr,
    #     batch_size=cfg.batch_size.stirrer_shaft_wall
    # )
    # domain.add_constraint(stirrer_shaft_wall, 'stirrer shaft wall')

    # # Paddle boundary condition (tangential velocity for swirl component)
    # paddle_wall_top = PointwiseBoundaryConstraint(
    #     nodes=nodes, 
    #     geometry=paddle_top,
    #     outvar={'u': 0, 'v': 0, 'w': lambda x, y: omega * x},  # No-slip in radial and axial directions, tangential velocity for swirl
    #     # parameterization=stirrer.pr,
    #     batch_size=cfg.batch_size.paddle_wall_top
    # )
    # domain.add_constraint(paddle_wall_top, 'paddle wall top')

    # # Paddle boundary condition (tangential velocity for swirl component)
    # paddle_wall_bottom = PointwiseBoundaryConstraint(
    #     nodes=nodes, 
    #     geometry=paddle_bottom,
    #     outvar={'u': 0, 'v': 0, 'w': lambda x, y: omega * x},  # No-slip in radial and axial directions, tangential velocity for swirl
    #     # parameterization=stirrer.pr,
    #     batch_size=cfg.batch_size.paddle_wall_bottom
    # )
    # domain.add_constraint(paddle_wall_bottom, 'paddle wall bottom')

    # # Paddle boundary condition (tangential velocity for swirl component)
    # paddle_wall_edge= PointwiseBoundaryConstraint(
    #     nodes=nodes, 
    #     geometry=paddle_edge,
    #     outvar={'u': 0, 'v': 0, 'w': lambda x, y: omega * x},  # No-slip in radial and axial directions, tangential velocity for swirl
    #     # parameterization=stirrer.pr,
    #     batch_size=cfg.batch_size.paddle_wall_edge
    # )
    # domain.add_constraint(paddle_wall_edge, 'paddle wall edge')

    # Apply symmetry boundary condition: no flow across the boundary and no swirl component
    symmetry_constraint = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=stirrer_.symmetry_boundary,
        outvar={'u': 0, 'w': 0},  # Zero radial and azimuthal (swirl) velocities for symmetry
        parameterization=stirrer_.pr,
        batch_size=cfg.batch_size.symmetry
    )

    # Add the symmetry constraint to the domain
    domain.add_constraint(symmetry_constraint, 'symmetry boundary')
    
    # Apply free surface boundary condition
    free_surface_constraint = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=free_surface,
        outvar={'v': 0},
        batch_size=cfg.batch_size.free_surface
    )

    # Add the free surface constraint to the domain
    domain.add_constraint(free_surface_constraint, 'free surface')

    # pressure point
    pressure_point = PointwiseBoundaryConstraint(
        nodes = nodes,
        geometry = pressure_point_loc,
        outvar = {'p': 0},
        batch_size = cfg.batch_size.pressure_point,
    )
    domain.add_constraint(pressure_point, 'pressure point')

    # interior 
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=stirrer_.geo,
        outvar={'continuity': 0,
                'momentum_r': 0,
                'momentum_z': 0,
                'momentum_phi': 0,},
        batch_size=cfg.batch_size.interior,
        parameterization=stirrer_.pr,
        lambda_weighting={
            'continuity': 5 * Symbol('sdf'),
            'momentum_r': 2 * Symbol('sdf'),
            'momentum_z': 2 * Symbol('sdf'),
            'momentum_phi': 2 * Symbol('sdf'),
        },
    )
    domain.add_constraint(interior, 'interior')

    # add validation data
    file_path = "comsol/usp2_axisymmetric_v4.csv"
    if os.path.exists(to_absolute_path(file_path)):
        mapping = {"Points:0": "x", "Points:1": "y", "Velocity_field,_r_component": "u", "Velocity_field,_z_component": "v", "Velocity_field,_phi_component": "w", "Pressure": "p"}
        openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
        openfoam_var["x"] -= 0  # normalize pos
        openfoam_var["y"] -= 0
        openfoam_invar_numpy = {
            key: value for key, value in openfoam_var.items() if key in ["x", "y"]
        }
        openfoam_outvar_numpy = {
            key: value for key, value in openfoam_var.items() if key in ["u", "v", "w", "p"]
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
            output_names=["u", "v", "w", "p"],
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

if __name__ == '__main__':
    run()