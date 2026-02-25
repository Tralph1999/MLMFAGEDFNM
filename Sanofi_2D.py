import numpy as np
from sympy import Symbol, cos, sin

import modulus.sym
from modulus.sym.geometry.primitives_2d import Circle, Line
from modulus.sym.utils.io.vtk import var_to_polyvtk
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import Curl, NormalDotVec
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.key import Key
from modulus.sym.domain import Domain
from modulus.sym.solver import Solver
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)

@modulus.sym.main(config_path='conf', config_name='Sanofi_config')
def run(cfg: ModulusConfig) -> None:

    # make list of nodes to unroll graph on
    ns = NavierStokes(nu=0.01, rho=1.0, dim=2, time=False, mixed_form=False)

    normal_dot_vel = NormalDotVec(['u', 'v'])

    flow_net = instantiate_arch(
            input_keys=[Key('x'), Key('y')],
            output_keys=[Key('u'), Key('v'), Key('p')],
            cfg=cfg.arch.fully_connected,
        )
    
    nodes = (
        ns.make_nodes()
        + normal_dot_vel.make_nodes()
        + [flow_net.make_node(name='flow_network')]
    )

    x, y = Symbol('x'), Symbol('y')

    # number of points to sample
    nr_points = 100000

    # define parameters
    r = 1
    R = 3

    # define curl as 50rpm = 5.24
    w = 5.24

    # calculate average velocity for integral continuity 
    av_vel = 2.455

    # make primitives
    circle_1 = Circle(center=(0, 0), radius=r)
    circle_2 = Circle(center=(0, 0), radius=R)

    # combine with boolean operations
    beaker = circle_2 - circle_1
    geo = beaker

    # integral line definition
    theta = Symbol('theta')
    integral_line = Line((0, r), (0, R), 1).rotate(theta)
    theta_range = {
        theta: lambda batch_size: np.full(
            (batch_size, 1), np.random.uniform(0, 2*np.pi)
        )
    }

    # make domain
    domain = Domain()
    print('MADE DOMAIN...')

    # big wall
    big_wall = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=circle_2,
        outvar={'u': 0, 'v': 0, 'p': 0},
        batch_size=cfg.batch_size.big_wall,
    )
    domain.add_constraint(big_wall, 'big_wall')
    print('MADE BIG WALL...')

    # small wall
    small_wall = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=circle_1,
        #outvar={'u': -w*r*np.sin(w), 'v': w*r*np.cos(w)},
        outvar={'u': -w*y, 'v': w*x},
        batch_size=cfg.batch_size.small_wall,
    )
    domain.add_constraint(small_wall, 'small_wall')
    print('MADE SMALL WALL...')

    # interior 
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={'continuity': 0, 'momentum_x': 0, 'momentum_y': 0},
        batch_size=cfg.batch_size.interior,
        lambda_weighting={
            'continuity': 2 * Symbol('sdf'),
            'momentum_x': 2 * Symbol('sdf'),
            'momentum_y': 2 * Symbol('sdf'),
        }
    )
    domain.add_constraint(interior, 'interior')
    print('MADE INTERIOR...')

    # integral continuity
    def integral_criteria(invar, params):
        sdf = geo.sdf(invar, params)
        return np.greater(sdf["sdf"], 0)

    integral_continuity = IntegralBoundaryConstraint(
        nodes=nodes,
        geometry=integral_line,
        outvar={'normal_dot_vel': av_vel},
        batch_size=cfg.batch_size.num_integral_continuity,
        integral_batch_size=cfg.batch_size.integral_continuity_3D,
        lambda_weighting={'normal_dot_vel': 1},
        criteria=integral_criteria,
        parameterization=theta_range,
    )
    domain.add_constraint(integral_continuity, "integral_continuity")

    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()

if __name__ == '__main__':
    run()