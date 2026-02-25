import numpy as np
from sympy import Symbol
import os
import shutil
import warnings

import modulus.sym
from AxisymmetricNavierStokes import AxisymmetricNavierStokes, CurlAxisymmetric
from modulus.sym.models.modified_fourier_net import ModifiedFourierNetArch
from modulus.sym.geometry.primitives_3d import Cylinder, Sphere, Box
from modulus.sym.utils.io.vtk import var_to_polyvtk
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.turbulence_zero_eq import ZeroEquation
from modulus.sym.eq.pdes.basic import Curl, NormalDotVec
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.key import Key
from modulus.sym.domain import Domain
from modulus.sym.solver import Solver
from modulus.sym.geometry.tessellation import Tessellation
from modulus.sym.utils.io import (csv_to_dict, ValidatorPlotter, InferencerPlotter, GridValidatorPlotter)
from modulus.sym.domain.validator import PointwiseValidator
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)



# Define the output directory path
# output_dir = "outputs/Sanofi_Mixer_0/MFN/USP_2_0/"

# Check if the output directory exists and clear it if it does
# if os.path.exists(output_dir):
#     shutil.rmtree(output_dir)
# os.makedirs(output_dir)



@modulus.sym.main(config_path='conf', config_name='FNconfig')
def run(cfg: ModulusConfig) -> None:

    # make list of nodes to unroll graph on
    # ns = NavierStokes(nu=0.01, rho=1.0, dim=3, time=False, mixed_form=False)

    cube = Box((-0.05, -0.05, -0.05), (0.05, 0.5, 0.12))

    ze = ZeroEquation(nu=1e-6, dim=3, time=False, max_distance=0.00375)
    ns = NavierStokes(nu=ze.equations["nu"], rho=1000.0, dim=3, time=False, mixed_form=False)
    equation_nodes = ns.make_nodes()

    input_keys = input_keys=[Key('x'), Key('y'), Key('z')]
    output_keys = [Key("u"), Key("v"), Key("w"), Key("p")]

    flow_net = ModifiedFourierNetArch(
            input_keys=input_keys,
            output_keys=output_keys,
            adaptive_activations=cfg.custom.adaptive_activations,
        )
    
    #nodes = equation_nodes + ze.make_nodes() + [flow_net.make_node(name="flow_network")]

    nodes = (
        ns.make_nodes() + ze.make_nodes() + [flow_net.make_node(name="flow_network")]
    )

    # flow_net = instantiate_arch(
    #         input_keys=input_keys,
    #         output_keys=output_keys,
    #         cfg=cfg.arch.fully_connected,
    #     )
    
    # nodes = equation_nodes + [flow_net.make_node(name='flow_network')]

    # define parameters
    R = 0.1/2
    H = 0.11

    # define curl as 50rpm = 5.24
    w = 5.24

    # calculate average velocity for integral continuity 
    av_vel = 0.085719

    # make primitives
    sphere_ = Sphere(center=(0, 0, 0), radius=0.083/2)
    box = Box((-0.0375, -0.002, -0.0358), (0.0375, 0.002, -0.0195))
    paddle = sphere_ & box
    cylinder_ = Cylinder(center=(0, 0, (H + R - 0.025)/2 - 0.0195 - 0.0163), radius=0.009/2, height=(H + R - 0.025))
    stirrer = (paddle + cylinder_).translate((0, 0, 0.0108))

    cylinder = Cylinder(center=(0, 0, H/2), radius=R, height=H).translate((0, 0, 0))
    sphere = Sphere(center=(0, 0, 0), radius=R)
    cylinder_99 = Cylinder(center=(0, 0, H/2), radius=0.99*R, height=H).translate((0, 0, 0))
    sphere_99 = Sphere(center=(0, 0, 0), radius=0.99*R)

    sample_box_0 = Box((-0.05, -0.00025, -0.05), (0.05, 0.00025, 0.11))
    sample_box_1 = Box((-0.00025, -0.05, -0.05), (0.00025, 0.05, 0.11))
    box_0 = Box((-0.05, -0.00025, 0), (0.05, 0.00025, 0.11))
    box_1 = Box((-0.00025, -0.05, 0), (0.00025, 0.05, 0.11))
    sample_cylinder = Cylinder(center=(0, 0, -0.0163), radius=R, height=0.0005)
    sample_interior_0 = sample_box_0 & sphere + box_0 - stirrer
    sample_interior_1 = sample_box_1 & sphere + box_1 - stirrer
    sample_interior_2 = sample_cylinder & sphere - stirrer

    # make disc for top of mixer
    disc = Cylinder(center=(0, 0, H - 0.00025), radius=R, height=0.0005)
    hoop = disc - Cylinder(center=(0, 0, H - 0.00025), radius=0.99*R, height=0.0005)

    # combine with boolean operations
    wall = cylinder + sphere - (cylinder_99 + sphere_99)
    space = cylinder + sphere - stirrer

    # make domain
    domain = Domain()

    # Wall
    Wall = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=wall,
        outvar={'u': 0, 'v': 0, 'w': 0},
        batch_size=cfg.batch_size.big_wall_3D,
    )
    domain.add_constraint(Wall, 'Wall')

    # Pressure disc
    pressure_disc = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=hoop,
        outvar={'p': 0},
        batch_size=cfg.batch_size.disc_3D,
    )
    domain.add_constraint(pressure_disc, 'pressure_disc')

    # Velocity disc
    velocity_disc = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=disc,
        outvar={'w': 0},
        batch_size=cfg.batch_size.disc_3D,
    )
    domain.add_constraint(velocity_disc, 'velocity_disc')
    
    # Stirrer
    Stirrer = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=stirrer,
        outvar={"u": lambda x, y, z: -w * y, "v": lambda x, y, z: w * x, "w": 0 },
        batch_size=cfg.batch_size.small_wall_3D,
    )
    domain.add_constraint(Stirrer, 'Stirrer')
    
    # interior 
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=space,
        outvar={'continuity': 0, 'momentum_x': 0, 'momentum_y': 0, 'momentum_z': 0},
        lambda_weighting={
            'continuity': 5 * Symbol('sdf'),
            'momentum_x': 2 * Symbol('sdf'),
            'momentum_y': 2 * Symbol('sdf'),
            'momentum_z': 2 * Symbol('sdf'),
        },
        batch_size=cfg.batch_size.interior_3D,
        compute_sdf_derivatives=True
    )
    domain.add_constraint(interior, 'interior')

    # sample interior 0
    sample_interior_0_ = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=sample_interior_0,
        outvar={'continuity': 0, 'momentum_x': 0, 'momentum_y': 0, 'momentum_z': 0},
        lambda_weighting={
            'continuity': 5 * Symbol('sdf'),
            'momentum_x': 2 * Symbol('sdf'),
            'momentum_y': 2 * Symbol('sdf'),
            'momentum_z': 2 * Symbol('sdf'),
        },
        batch_size=cfg.batch_size.interior_sample*2,
    )
    domain.add_constraint(sample_interior_0_, 'sample_interior_0')

    # sample interior 1
    sample_interior_1_ = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=sample_interior_1,
        outvar={'continuity': 0, 'momentum_x': 0, 'momentum_y': 0, 'momentum_z': 0},
        lambda_weighting={
            'continuity': 5 * Symbol('sdf'),
            'momentum_x': 2 * Symbol('sdf'),
            'momentum_y': 2 * Symbol('sdf'),
            'momentum_z': 2 * Symbol('sdf'),
        },
        batch_size=cfg.batch_size.interior_sample*2,
    )
    domain.add_constraint(sample_interior_1_, 'sample_interior_1')

    # sample interior 2
    sample_interior_2_ = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=sample_interior_2,
        outvar={'continuity': 0, 'momentum_x': 0, 'momentum_y': 0, 'momentum_z': 0},
        lambda_weighting={
            'continuity': 5 * Symbol('sdf'),
            'momentum_x': 2 * Symbol('sdf'),
            'momentum_y': 2 * Symbol('sdf'),
            'momentum_z': 2 * Symbol('sdf'),
        },
        batch_size=cfg.batch_size.interior_sample,
    )
    domain.add_constraint(sample_interior_2_, 'sample_interior_2')

    # # add validation data for 3 planes
    # def validation_data(path, plane):
    #     file_path = "Sanofi_COMSOL/" + path + ".csv"
    #     if os.path.exists(to_absolute_path(file_path)):
    #         if plane == "xy":
    #             mapping = {"Points:0": "x", "Points:1": "y", "Velocity_field,_x_component": "u", "Velocity_field,_y_component": "v", "Velocity_field,_z_component": "w", "Pressure": "p"}
    #             openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
    #             openfoam_var["x"] -= 0  # normalize pos
    #             openfoam_var["y"] -= 0
    #             openfoam_invar_numpy = {
    #                 key: value for key, value in openfoam_var.items() if key in ["x", "y"]
    #             }
    #         elif plane == "xz":
    #             mapping = {"Points:0": "x", "Points:2": "y", "Velocity_field,_x_component": "u", "Velocity_field,_y_component": "v", "Velocity_field,_z_component": "w", "Pressure": "p"}
    #             openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
    #             openfoam_var["x"] -= 0  # normalize pos
    #             openfoam_var["y"] -= 0
    #             openfoam_invar_numpy = {
    #                 key: value for key, value in openfoam_var.items() if key in ["x", "y"]
    #             }
    #         elif plane == "yz":
    #             mapping = {"Points:1": "x", "Points:2": "y", "Velocity_field,_x_component": "u", "Velocity_field,_y_component": "v", "Velocity_field,_z_component": "w", "Pressure": "p"}
    #             openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
    #             openfoam_var["x"] -= 0  # normalize pos
    #             openfoam_var["y"] -= 0
    #             openfoam_invar_numpy = {
    #                 key: value for key, value in openfoam_var.items() if key in ["x", "y"]
    #             }
    #         openfoam_outvar_numpy = {
    #             key: value for key, value in openfoam_var.items() if key in ["u", "v", "w", "p"]
    #         }

    #         print(plane)

    #         openfoam_validator = PointwiseValidator(
    #             nodes=nodes,
    #             invar=openfoam_invar_numpy,
    #             true_outvar=openfoam_outvar_numpy,
    #             batch_size=1024,
    #             plotter=ValidatorPlotter(),
    #         )
    #         domain.add_validator(openfoam_validator)

    #         # add inferencer data
    #         grid_inference = PointwiseInferencer(
    #             nodes=nodes,
    #             invar=openfoam_invar_numpy,
    #             output_names=["u", "v", "w", "p"],
    #             batch_size=1024,
    #             plotter=InferencerPlotter(),
    #         )
    #         domain.add_inferencer(grid_inference, "inf_data")
    #     else:
    #         warnings.warn(
    #             f"Directory {file_path} does not exist. Will skip adding validators. Please download the additional files from NGC https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/resources/modulus_sym_examples_supplemental_materials"
    #         )
    
    # # paths = ["usp2_plane_xy", "usp2_plane_xz", "usp2_plane_yz"]
    # # planes = ["xy", "xz", "yz"]
    # # for path, plane in zip(paths, planes):
    # #     validation_data(path, plane)

    # file_path = "Sanofi_COMSOL/usp2_plane_xy.csv"
    # if os.path.exists(to_absolute_path(file_path)):
    #     mapping = {"Points:0": "x", "Points:1": "y", "Points:2": "z", "Velocity_field,_x_component": "u", "Velocity_field,_y_component": "v", "Velocity_field,_z_component": "w", "Pressure": "p"}
    #     openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
    #     openfoam_var["x"] -= 0  # normalize pos
    #     openfoam_var["y"] -= 0
    #     openfoam_var["z"] -= 0
    #     openfoam_invar_numpy = {
    #         key: value for key, value in openfoam_var.items() if key in ["x", "y", "z"]
    #     }
    #     openfoam_outvar_numpy = {
    #         key: value for key, value in openfoam_var.items() if key in ["u", "v", "w", "p"]
    #     }

    #     openfoam_validator = PointwiseValidator(
    #         nodes=nodes,
    #         invar=openfoam_invar_numpy,
    #         true_outvar=openfoam_outvar_numpy,
    #         batch_size=1024,
    #         plotter=GridValidatorPlotter(),
    #     )
    #     domain.add_validator(openfoam_validator)

    #     # add inferencer data
    #     # grid_inference = PointwiseInferencer(
    #     #     nodes=nodes,
    #     #     invar=openfoam_invar_numpy,
    #     #     output_names=["u", "v", "w", "p"],
    #     #     batch_size=1024,
    #     #     plotter=InferencerPlotter(),
    #     # )
    #     # domain.add_inferencer(grid_inference, "inf_data")
    # else:
    #     warnings.warn(
    #         f"Directory {file_path} does not exist. Will skip adding validators. Please download the additional files from NGC https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/resources/modulus_sym_examples_supplemental_materials"
    #     )

    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()

if __name__ == '__main__':
    run()