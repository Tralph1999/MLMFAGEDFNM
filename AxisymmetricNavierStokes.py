from sympy import Symbol, Function
from modulus.sym.eq.pde import PDE
from modulus.sym.node import Node

class AxisymmetricNavierStokes(PDE):
    def __init__(self, nu, rho):
        # Redefine coordinates as x and y for compatibility with Modulus
        x = Symbol('x')  # Radial coordinate, r
        y = Symbol('y')  # Axial coordinate, z
        
        # Define dependent variables
        u = Function('u')(x, y)  # Radial velocity component, u
        v = Function('v')(x, y)  # Axial velocity component, v
        w = Function('w')(x, y)  # Azimuthal (swirl) velocity component, w
        p = Function('p')(x, y)  # Pressure

        u_x = Function("u_x")(*{"x": x, "y": y})
        u_y = Function("u_y")(*{"x": x, "y": y})
        v_x = Function("v_x")(*{"x": x, "y": y})
        v_y = Function("v_y")(*{"x": x, "y": y})
        w_x = Function("w_x")(*{"x": x, "y": y})
        w_y = Function("w_y")(*{"x": x, "y": y})

        epsilon = 1e-6  # Small constant

        # Continuity equation (incompressible flow)
        continuity = (1/x + epsilon)*(x*u).diff(x) + v.diff(y)

        # Radial momentum equation
        radial_momentum = (
            rho * (u * u.diff(x) + v * u.diff(y))
            - (rho * w**2) / (x + epsilon)
            + p.diff(x)
            - nu * (u.diff(x, 2) + (1/(x + epsilon)) * u.diff(x) - u/(x + epsilon)**2 + u.diff(y, 2))
        )

        # Axial momentum equation
        axial_momentum = (
            rho * (u * v.diff(x) + v * v.diff(y))
            + p.diff(y)
            - nu * (v.diff(x, 2) + (1/(x + epsilon)) * v.diff(x) + v.diff(y, 2))
        )

        # Azimuthal (swirl) momentum equation
        swirl_momentum = (
            rho * (u * w.diff(x) + v * w.diff(y) + (u * w)/(x + epsilon))
            - nu * (w.diff(x, 2) + (1/(x + epsilon)) * w.diff(x) - w/(x + epsilon)**2 + w.diff(y, 2))
        )

        # Store equations in dictionary form
        self.equations = {
            'continuity': continuity,
            'momentum_r': radial_momentum,
            'momentum_z': axial_momentum,
            'momentum_phi': swirl_momentum,
        }

class CurlAxisymmetric(PDE):
    """
    Curl operator for axisymmetric systems in cylindrical coordinates.

    Parameters
    ==========
    vector : tuple of 3 strings
        This will be the vector to take the curl of.
    curl_name : tuple of 3 strings
        These will be the output names of the curl operations.

    Examples
    ========
    >>> c = CurlAxisymmetric(("a", "b", "c"), ("u", "v", "w"))
    >>> c.pprint()
      u: -b__y
      v: a__y - c__x
      w: 1/x * (x * b)__x
    """

    name = "CurlAxisymmetric"

    def __init__(self, vector, curl_name=("omega_r", "omega_phi", "omega_z")):
        # Coordinates
        r = Symbol("x")  # Radial coordinate (r)
        z = Symbol("y")  # Axial coordinate (z)
        epsilon = 1e-6  # Small constant

        # Convert strings to Sympy functions
        u_r, u_phi, u_z = [Function(var)(r, z) if isinstance(var, str) else var for var in vector]

        # Curl components in cylindrical coordinates
        curl_0 = -u_phi.diff(z)  # ω_r
        curl_1 = u_r.diff(z) - u_z.diff(r)  # ω_φ
        curl_2 = (1 / (r  + epsilon)) * ((r * u_phi).diff(r))  # ω_z

        # Set equations
        self.equations = {
            curl_name[0]: curl_0,
            curl_name[1]: curl_1,
            curl_name[2]: curl_2,
        }
