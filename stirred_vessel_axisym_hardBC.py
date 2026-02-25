import os
import shutil
import warnings

import torch

import numpy as np
from sympy import Symbol, Eq, And, Or
from typing import Dict

import modulus.sym
from AxisymmetricNavierStokes import AxisymmetricNavierStokes
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.utils.io import (csv_to_dict, ValidatorPlotter, InferencerPlotter,)
from modulus.sym.solver import Solver
from modulus.sym.domain import Domain
from modulus.sym.geometry.primitives_2d import Rectangle, Line, Circle, Polygon
from modulus.sym.geometry.primitives_1d import Point1D
from modulus.sym.geometry import Geometry
from modulus.sym.utils.sympy.functions import parabola
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.sym.models.fourier_net import FourierNetArch
from modulus.sym.models.activation import Activation
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)

from modulus.sym.domain.validator import PointwiseValidator
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.key import Key
from modulus.sym.node import Node
from modulus.sym.utils.io.vtk import VTKUniformGrid
from modulus.sym.domain.inferencer import PointVTKInferencer
from modulus.sym.geometry.adf import ADF

# Define the output directory path
output_dir = "outputs//stirred_vessel_axisym_hardBC//Sanofi_network_checkpoint//HARD_BC_1"

# Check if the output directory exists and clear it if it does
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir)

class HardBC(ADF):
    def __init__(self):
        super().__init__()

        # domain parameters
        self.stirrer_shaft_radius = 0.005
        self.vessel_radius = 0.050
        self.paddle_clearance = 0.025
        self.paddle_height = 0.015
        self.paddle_width = 0.075
        self.vessel_height = 0.110
        self.stirrer_speed = 50  # rpm (revolutions per minute)
        self.omega = (-self.stirrer_speed * 2 * np.pi) / 60  # Convert rpm to radians per second

        # parameters
        self.eps: float = 1e-9
        self.mu: float = 2.0
        self.m: float = 2.0

    def forward(self, invar: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forms the solution anstaz for the annular ring example
        """
        outvar = {}
        x, y = invar["x"], invar["y"]

        # ADFs
        # stirrer shaft wall
        omega_0 = ADF.line_segment_adf(
            (x, y),
            (self.stirrer_shaft_radius, -self.vessel_radius + self.paddle_clearance + self.paddle_height),
            (self.stirrer_shaft_radius, self.vessel_height),
        )

        # paddle right wall
        omega_1 = ADF.line_segment_adf(
            (x, y),
            (self.paddle_width/2, -self.vessel_radius + self.paddle_clearance),
            (self.paddle_width/2, -self.vessel_radius + self.paddle_clearance + self.paddle_height)
        )

        # paddle top wall
        omega_2 = ADF.line_segment_adf(
            (x, y),
            (self.stirrer_shaft_radius, -self.vessel_radius + self.paddle_clearance + self.paddle_height),
            (self.paddle_width/2, -self.vessel_radius + self.paddle_clearance + self.paddle_height)
        )

        # paddle bottom wall
        omega_3 = ADF.line_segment_adf(
            (x, y),
            (0, -self.vessel_radius + self.paddle_clearance),
            (self.paddle_width/2, -self.vessel_radius + self.paddle_clearance)
        )

        # top wall
        omega_4 = ADF.line_segment_adf(
            (x, y),
            (self.stirrer_shaft_radius, self.vessel_height),
            (self.vessel_radius, self.vessel_height)
        )

        # right wall
        omega_5 = ADF.line_segment_adf(
            (x, y),
            (self.vessel_radius, self.vessel_height),
            (self.vessel_radius, -self.vessel_radius)
        )

        # bottom wall
        omega_6 = ADF.line_segment_adf(
            (x, y),
            (0, -self.vessel_radius),
            (self.vessel_radius, -self.vessel_radius)
        )

        # # symmetry wall
        # omega_7 = ADF.line_segment_adf(
        #     (x, y),
        #     (0, 0),
        #     (0, self.paddle_clearance - self.vessel_radius)
        # )

        # # pressure point
        # omega_8 = ADF.adf_circle(
        #     (x, y),
        #     Radius=0.001,
        #     Center=(self.vessel_radius - 0.5e-6, self.vessel_height - 0.5e-6)
        # )

        # r equivalence
        omega_E_u = ADF.r_equivalence(
            [omega_0, omega_1, omega_2, omega_3, omega_5, omega_6],
            # [omega_0, omega_1, omega_2, omega_3],
            self.m,
        )
        omega_E_v = ADF.r_equivalence(
             [omega_0, omega_1, omega_2, omega_3, omega_4, omega_5, omega_6],
            # [omega_0, omega_1, omega_2, omega_3],
            self.m,
        )
        omega_E_w = ADF.r_equivalence(
            [omega_0, omega_1, omega_2, omega_3, omega_5, omega_6],
            # [omega_0, omega_1, omega_2, omega_3],
            self.m,
        )

        # u BC
        u_bases = [
            omega_0**self.mu,
            omega_1**self.mu,
            omega_2**self.mu,
            omega_3**self.mu,
            omega_5**self.mu,
            omega_6**self.mu,
        ]
        # v BC
        v_bases = [
            omega_0**self.mu,
            omega_1**self.mu,
            omega_2**self.mu,
            omega_3**self.mu,
            omega_4**self.mu,
            omega_5**self.mu,
            omega_6**self.mu,
        ]
        # w BC
        w_bases = [
            omega_0**self.mu,
            omega_1**self.mu,
            omega_2**self.mu,
            omega_3**self.mu,
            omega_5**self.mu,
            omega_6**self.mu,
        ]

        uw = [
            ADF.transfinite_interpolation(u_bases, idx, self.eps)
            for idx in range(len(u_bases))
        ]
        vw = [
            ADF.transfinite_interpolation(v_bases, idx, self.eps)
            for idx in range(len(v_bases))
        ]
        ww = [
            ADF.transfinite_interpolation(w_bases, idx, self.eps)
            for idx in range(len(w_bases))
        ]

        u_dirichlet_bc = [0, 0, 0, 0, 0, 0]
        v_dirichlet_bc = [0, 0, 0, 0, 0, 0, 0]
        w_dirichlet_bc = [-self.omega * x, -self.omega * x, -self.omega * x, -self.omega * x, 0, 0]

        ug = sum([uw[i] * u_dirichlet_bc[i] for i in range(len(uw))])
        vg = sum([vw[i] * v_dirichlet_bc[i] for i in range(len(vw))])
        wg = sum([ww[i] * w_dirichlet_bc[i] for i in range(len(ww))])
        
        # u BC
        outvar["u"] = ug + omega_E_u * invar["u_star"]

        # v BC
        outvar["v"] = vg + omega_E_v * invar["v_star"]

        # w BC
        outvar["w"] = wg + omega_E_w * invar["w_star"]

        return outvar

@modulus.sym.main(config_path="conf", config_name="Sanofi_config")
def run(cfg: ModulusConfig) -> None:
    hard_bc = HardBC()
    ns = AxisymmetricNavierStokes(nu=0.01, rho=1.0)
    flow_net = instantiate_arch(
            input_keys=[Key('x'), Key('y')],
            output_keys=[Key('u_star'),
                         Key('v_star'),
                         Key('w_star'),
                         Key('u_x'),
                         Key('u_y'),
                         Key('v_x'),
                         Key('v_y'),
                         Key('w_x'),
                         Key('w_y'),
                         Key('p')],
            cfg=cfg.arch.fully_connected,
            activation_fn=Activation.TANH,
            #activation_fn=Activation.SIGMOID,
        )
    
    # # Debug print for output keys
    # print("Flow network output keys:", [k.name for k in flow_net.output_keys])

    nodes = (ns.make_nodes()
    + [flow_net.make_node(name="flow_network")]
    + [Node(inputs=["x", "y", "u_star", "v_star", "w_star"],
            outputs=["u", "v", "w", "p"],
            evaluate=hard_bc,)])

    print("Nodes configured in the network:")
    for node in nodes:
        print(node)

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

    # Combine geometries with subtractions for exclusions
    geo = vessel - stirrer_shaft - paddle  # Full geometry with exclusions for stirrer and paddle

    # Define no slip vessel wall
    no_slip_wall_right = Line((vessel_radius, - vessel_radius), (vessel_radius, vessel_height))
    no_slip_wall_bottom = Geometry.rotate(Line((0, -vessel_radius), (0, -vessel_radius + vessel_radius)), angle = -np.pi/2, center = (0, -vessel_radius))

    # Define stirrer shaft wall
    # stirrer_shaft_wall = Line((stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height), (stirrer_shaft_radius, vessel_height))

    # Define paddle walls
    paddle_top = Geometry.rotate(
        Line((stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height),
                      (stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height + (paddle_width/2 - stirrer_shaft_radius))),
                      angle = -np.pi/2, center = (stirrer_shaft_radius, -vessel_radius + paddle_clearance + paddle_height))
    
    paddle_bottom = Geometry.rotate(
    Line((0, -vessel_radius + paddle_clearance),
                    (0, -vessel_radius + paddle_clearance + paddle_width/2)),
                    angle = -np.pi/2, center = (0, -vessel_radius + paddle_clearance))
    
    # paddle_edge = Line((paddle_width/2, -vessel_radius + paddle_clearance), (paddle_width/2, -vessel_radius + paddle_clearance + paddle_height))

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

    # # Define the no-slip boundary condition on the vessel walls
    # wall_right = PointwiseBoundaryConstraint(
    #     nodes=nodes,
    #     geometry=no_slip_wall_right,  # Apply to the vessel geometry
    #     outvar={'u': 0, 'v': 0, 'w': 0},  # No-slip condition for radial and axial velocities
    #     batch_size=cfg.batch_size.wall_right,
    # )
    # # Add the wall constraint to the domain
    # domain.add_constraint(wall_right, 'right wall')

    # # Define the no-slip boundary condition on the vessel walls
    # wall_bottom = PointwiseBoundaryConstraint(
    #     nodes=nodes,
    #     geometry=no_slip_wall_bottom,  # Apply to the vessel geometry
    #     outvar={'u': 0, 'v': 0, 'w': 0},  # No-slip condition for radial and axial velocities
    #     batch_size=cfg.batch_size.wall_bottom,
    # )
    # # Add the wall constraint to the domain
    # domain.add_constraint(wall_bottom, 'bottom wall')

    # # Stirrer shaft boundary condition (tangential velocity for swirl component)
    # stirrer_shaft_wall = PointwiseBoundaryConstraint(
    #     nodes=nodes, 
    #     geometry= stirrer_shaft_wall,  # Apply to the stirrer shaft
    #     outvar={'u': 0, 'v': 0, 'w': lambda x, y: -omega * x},  # Radial and axial velocities are zero, swirl velocity is -omega * r
    #     batch_size=cfg.batch_size.stirrer_shaft_wall
    # )
    # domain.add_constraint(stirrer_shaft_wall, 'stirrer shaft wall')

    # Paddle boundary condition (tangential velocity for swirl component)
    #paddle_wall_top = PointwiseBoundaryConstraint(
    #    nodes=nodes, 
    #    geometry=paddle_top,
    #    outvar={'u': 0, 'v': 0, 'w': lambda x, y: -omega * x},  # No-slip in radial and axial directions, tangential velocity for swirl
    #    batch_size=cfg.batch_size.paddle_wall_top
    #)
    #domain.add_constraint(paddle_wall_top, 'paddle wall top')

    # Paddle boundary condition (tangential velocity for swirl component)
    # paddle_wall_bottom = PointwiseBoundaryConstraint(
    #     nodes=nodes, 
    #     geometry=paddle_bottom,
    #     outvar={'u': 0, 'v': 0, 'w': lambda x, y: -omega * x},  # No-slip in radial and axial directions, tangential velocity for swirl
    #     batch_size=cfg.batch_size.paddle_wall_bottom
    # )
    # domain.add_constraint(paddle_wall_bottom, 'paddle wall bottom')

    # # Paddle boundary condition (tangential velocity for swirl component)
    # paddle_wall_edge= PointwiseBoundaryConstraint(
    #     nodes=nodes, 
    #     geometry=paddle_edge,
    #     outvar={'u': 0, 'v': 0, 'w': lambda x, y: -omega * x},  # No-slip in radial and axial directions, tangential velocity for swirl
    #     batch_size=cfg.batch_size.paddle_wall_edge
    # )
    # domain.add_constraint(paddle_wall_edge, 'paddle wall edge')

    # Apply symmetry boundary condition: no flow across the boundary and no swirl component
    symmetry_constraint = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=symmetry_boundary,
        outvar={'u': 0, 'w': 0},  # Zero radial and azimuthal (swirl) velocities for symmetry
        batch_size=cfg.batch_size.symmetry
    )

    # Add the symmetry constraint to the domain
    # domain.add_constraint(symmetry_constraint, 'symmetry boundary')
    
    # # Apply free surface boundary condition
    # free_surface_constraint = PointwiseBoundaryConstraint(
    #     nodes=nodes,
    #     geometry=free_surface,
    #     outvar={'v': 0},
    #     batch_size=cfg.batch_size.free_surface
    # )

    # # Add the free surface constraint to the domain
    # domain.add_constraint(free_surface_constraint, 'free surface')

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
        geometry=geo,
        outvar={'continuity': 0,
                'momentum_r': 0,
                'momentum_z': 0,
                'momentum_phi': 0,
                'compatibility_u': 0,
                'compatibility_v': 0},
        batch_size=cfg.batch_size.interior,
        lambda_weighting={
            'continuity': 5 * Symbol('sdf'),
            'momentum_r': 2 * Symbol('sdf'),
            'momentum_z': 2 * Symbol('sdf'),
            'momentum_phi': 2 * Symbol('sdf'),
            'compatibility_u': 0.1 * Symbol('sdf'),
            'compatibility_v': 0.1 * Symbol('sdf'),
        },
    )
    domain.add_constraint(interior, 'interior')

    '''
    # add validation data
    file_path = "comsol/usp2_axisymmetric_v3.csv"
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
            output_names=["u", "v", "p"],
            batch_size=1024,
            plotter=InferencerPlotter(),
        )
        domain.add_inferencer(grid_inference, "inf_data")
    else:
        warnings.warn(
            f"Directory {file_path} does not exist. Will skip adding validators. Please download the additional files from NGC https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/resources/modulus_sym_examples_supplemental_materials"
        )
    '''

    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()

if __name__ == '__main__':
    run()