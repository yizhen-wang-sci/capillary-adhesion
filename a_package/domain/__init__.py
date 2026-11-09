"""The discrete space, and the numerical problem posed on it."""

from .backend import get_xp, like, to_host
from .fem import FirstOrderElement
from .field import Field, adapt_shape, field_component_ax, field_element_axs, field_sub_pt_ax
from .grid import Grid, factorize_closest
from .optimizer import (
    BoundedLbfgs,
    IterateRecorder,
    Optimizer,
    OptimizerResult,
    Problem,
    ProjectedLbfgs,
    SubspaceLbfgs,
)
from .quadrature import CentroidQuadrature, NodalQuadrature, Quadrature, ThreePtQuadrature
from .switch import (
    AlgebraicSwitch,
    ArctangentSwitch,
    CubicSwitch,
    ExponentialSwitch,
    SharpSwitch,
    SmoothSwitch,
    Switch,
)
