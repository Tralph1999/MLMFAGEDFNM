import numpy as np
from sympy import Symbol, cos, sin
import torch

import modulus.sym
from modulus.sym.geometry.primitives_2d import Circle, Rectangle, Line
from modulus.sym.utils.io.vtk import var_to_polyvtk
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.eq.pdes.basic import Curl, NormalDotVec
from modulus.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
from modulus.sym.key import Key
from modulus.sym.domain import Domain
from modulus.sym.solver import Solver
from modulus.sym.node import Node
from modulus.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    IntegralBoundaryConstraint,
)
from modulus.sym.geometry.adf import ADF
from typing import Dict



class HardBC(ADF):
    def __init__(self):
        super().__init__()

        # domain measures
        R = 0.0375
        r_0 = 0.005
        r_1 = 0.021
        H = 0.11
        h_0 = -0.0087
        h_1 = -0.025

        self.A = (r_0, H)
        self.B = (r_0, h_0)
        self.C = (R, h_0)
        self.D = (r_1, h_1)
        self.E = (-r_1, h_1)
        self.F = (-R, h_0)
        self.G = (-r_0, h_0)
        self.H = (-r_0, H)
        self.radius = 0.083/2
        self.center = (0.0, 0.0)

        # parameters
        self.eps: float = 1e-9
        self.mu: float = 2.0
        self.m: float = 2.0

    def forward(self, invar: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:

        outvar = {}
        x, y = invar["x"], invar["y"]

        # ADFs
        omega_0 = ADF.line_segment_adf(
            (x, y),
            (self.A[0], self.A[1]),
            (self.B[0], self.B[1]),
        )

        omega_1 = ADF.line_segment_adf(
            (x, y),
            (self.B[0], self.B[1]),
            (self.C[0], self.C[1]),
        )

        omega_2 = ADF.trimmed_circle_adf(
            (x, y),
            (self.C[0], self.C[1]),
            (self.D[0], self.D[1]),
            -1,
            self.radius,
            self.center,
        )

        omega_3 = ADF.line_segment_adf(
            (x, y),
            (self.D[0], self.D[1]),
            (self.E[0], self.E[1]),
        )

        omega_4 = ADF.trimmed_circle_adf(
            (x, y),
            (self.E[0], self.E[1]),
            (self.F[0], self.F[1]),
            -1,
            self.radius,
            self.center,
        )

        omega_5 = ADF.line_segment_adf(
            (x, y),
            (self.F[0], self.F[1]),
            (self.G[0], self.G[1]),
        )

        omega_6 = ADF.line_segment_adf(
            (x, y),
            (self.G[0], self.G[1]),
            (self.H[0], self.H[1]),
        )

        omega_7 = ADF.line_segment_adf(
            (x, y),
            (self.H[0], self.H[1]),
            (self.A[0], self.A[1]),
        )

        # r equivalence
        omega_E_u = ADF.r_equivalence(
            [omega_0, omega_1, omega_2, omega_3, omega_4, omega_5, omega_6, omega_7],
            self.m,
        )
        omega_E_v = ADF.r_equivalence(
            [omega_0, omega_1, omega_2, omega_3, omega_4, omega_5, omega_6, omega_7],
            self.m,
        )
        omega_E_p = ADF.r_equivalence(
            [omega_0, omega_1, omega_2, omega_3, omega_4, omega_5, omega_6, omega_7],
            self.m,
        )

        # u BC
        bases = [
            omega_0**self.mu,
            omega_1**self.mu,
            omega_2**self.mu,
            omega_3**self.mu,
            omega_4**self.mu,
            omega_5**self.mu,
            omega_6**self.mu,
            omega_7**self.mu
        ]
        w = [
            ADF.transfinite_interpolation(bases, idx, self.eps)
            for idx in range(len(bases))
        ]
        dirichlet_bc = -w*x*[1, 1, 1, 1, 1, 1, 1, 1]
        g = sum([w[i] * dirichlet_bc[i] for i in range(len(w))])
        
        outvar["u"] = g + omega_E_u * invar["u_star"]

        # v BC
        outvar["v"] = omega_E_v * invar["v_star"]

        # p BC
        outvar["p"] = omega_E_p * invar["p_star"]

        return outvar


@modulus.sym.main(config_path='conf', config_name='2D_Mixer_config')
def run(cfg: ModulusConfig) -> None:

    #hard_bc = HardBC()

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
   #     + [
   #         Node(
   #             inputs=["x", "y", "u_star", "v_star", "p_star"],
   #             outputs=["u", "v", "p"],
   #             evaluate=hard_bc,
   #         )
   #     ]
    )

    x, y = Symbol('x'), Symbol('y')

    # number of points to sample
    nr_points = 100000

    # define parameters
    r = 0.083/2
    r_0 = 0.005
    R = 0.05
    H = 0.11
    c = 0.025

    # define curl as 50rpm = 5.24
    w = 5.24

    # define average velocity
    av_vel_0 = 0.046269

    # make primitives
    rect = Rectangle((-R, 0), (R, H))
    circle = Circle(center=(0, 0), radius=R)
    vessel = rect + circle

    rect_ = Rectangle((-r_0, -c), (r_0, H))
    circle = Circle(center=(0, 0), radius=r)
    rect = Rectangle((-0.0375, -0.0358), (0.0375, -0.0195))
    Stirrer = (circle & rect).translate((0, 0.0108)) + rect_

    # combine with boolean operations
    geo = vessel - Stirrer

    # integral line definition
    y_pos = Symbol('y_pos')
    integral_line = Line((0, -0.05), (0, 0.05), 1).rotate(np.pi/2).translate((0, y_pos))
    y_pos_range = {
        #y_pos: lambda batch_size: np.full(
        #    (batch_size, 1), np.random.uniform(0, 0.11)
        #)
        y_pos: lambda batch_size: np.full(
            (batch_size, 1), np.random.uniform(0.05, 0.05)
        )
    }

    # make domain
    domain = Domain()

    # wall
    wall = PointwiseBoundaryConstraint(
        nodes=nodes, 
        geometry=vessel,
        outvar={'u': 0, 'v': 0, 'p': 0},
        batch_size=cfg.batch_size.wall,
    )
    domain.add_constraint(wall, 'wall')

    # stirrer
    stirrer = PointwiseBoundaryConstraint(
        nodes=nodes, 
        geometry=Stirrer,
        #outvar={'u': lambda x, y: -w*x, 'v': 0},
        outvar={'u': -w*y, 'v': 0},
        batch_size=cfg.batch_size.stirrer,
    )
    domain.add_constraint(stirrer, 'stirrer')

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

    # integral continuity
    def integral_criteria(invar, params):
        sdf = geo.sdf(invar, params)
        return np.greater(sdf["sdf"], 0)

    integral_continuity = IntegralBoundaryConstraint(
        nodes=nodes,
        geometry=integral_line,
        outvar={'continuity': 0},
        #outvar={'normal_dot_vel': av_vel_0},
        #batch_size=cfg.batch_size.num_integral_continuity,
        batch_size=1,
        integral_batch_size=cfg.batch_size.integral_continuity,
        lambda_weighting={'continuity': 1},
        criteria=integral_criteria,
        parameterization=y_pos_range,
    )
    domain.add_constraint(integral_continuity, "integral_continuity")



    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()

if __name__ == '__main__':
    run()