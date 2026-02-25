import numpy as np
from sympy import Symbol


import modulus.sym
from modulus.sym.geometry.primitives_3d import Cylinder, Sphere
from modulus.sym.utils.io.vtk import var_to_polyvtk
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import Curl, NormalDotVec
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.key import Key
from modulus.sym.domain import Domain
from modulus.sym.solver import Solver
from modulus.sym.geometry.tessellation import Tessellation
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)

@modulus.sym.main(config_path='conf', config_name='Sanofi_config')
def run(cfg: ModulusConfig) -> None:

    # make list of nodes to unroll graph on
    ns = NavierStokes(nu=0.01, rho=1.0, dim=3, time=False)

    normal_dot_vel = NormalDotVec(['u', 'v', 'w'])

    flow_net = instantiate_arch(
            input_keys=[Key('x'), Key('y'), Key('z')],
            output_keys=[Key('u'), Key('v'), Key('w'), Key('p')],
            cfg=cfg.arch.fully_connected,
        )
    
    nodes = (
        ns.make_nodes()
        + normal_dot_vel.make_nodes()
        + [flow_net.make_node(name='flow_network')]
    )

    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')

    # number of points to sample
    nr_points = 10000

    # define parameters
    R = 0.1/2
    H = 0.11

    # define curl as 50rpm = 5.24
    w = 5.24

    # calculate average velocity for integral continuity 
    av_vel = 0.085719

    # make primitives
    point_path = to_absolute_path('./STLs')
    #stirrer = Tessellation.from_stl(point_path + '/USP2_Impeller_v3.STL', airtight=False).rotate(angle=float(np.pi / 2.0), axis="x")
    #stirrer = stirrer.translate((-0.074/2, 0 ,0))
    space = Tessellation.from_stl(point_path + '/USP2_Vessel_impeller.STL', airtight=True)
    #cylinder = Cylinder(center=(0, 0, H/2), radius=R, height=H)
    #sphere = Sphere(center=(0, 0, 0), radius=R)
 
    # combine with boolean operations
    #wall = cylinder + sphere
    #space = cylinder + sphere #+ stirrer

    # make domain
    domain = Domain()

    # Wall
    """
    Wall = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=wall,
        outvar={'u': 0, 'v': 0, 'w': 0, 'p': 0},
        batch_size=cfg.batch_size.big_wall_3D,
    )
    domain.add_constraint(Wall, 'Wall')
    
    # Stirrer
    Stirrer = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=stirrer,
        outvar={'u': -w*y, 'v': w*x, 'w': 0},
        batch_size=cfg.batch_size.small_wall_3D,
    )
    domain.add_constraint(Stirrer, 'Stirrer')
    """
    # interior 
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=space,
        outvar={'continuity': 0, 'momentum_x': 0, 'momentum_y': 0, 'momentum_z': 0},
        batch_size=cfg.batch_size.interior_3D,
    )
    domain.add_constraint(interior, 'interior')
    
    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()

if __name__ == '__main__':
    run()