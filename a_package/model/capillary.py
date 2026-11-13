"""Capillary bridge model and formulation."""

import logging

import muGrid
import numpy as np
from NuMPI import MPI

from a_package.domain import (
    CentroidQuadrature,
    Field,
    FirstOrderElement,
    Grid,
    Quadrature,
    Switch,
    field_component_ax,
    field_sub_pt_ax,
    get_xp,
    like,
)

logger = logging.getLogger(__name__)


class PhaseMixture:
    """Liquid-vapour mixture forming an interface, contained in a gap between solids."""

    def __init__(
        self, eta: float, theta: float, switch: Switch, epsilon: float = 1.0, component_axis: int = field_component_ax
    ):
        """Derive the curvature and wetting prefactors from the contact angle.

        Args:
            eta: Interface thickness of the liquid-vapour interface.
            theta: Contact angle at the liquid-solid interface, in radians.
            switch: Smooth indicator of the open gap, in place of (gap > 0).
            epsilon: An extra prefactor on the perimeter term, 1.0 by default.
            component_axis: Index of the axis the penalties reduce over, `field_component_ax`
                by default.
        """
        self._eta = eta
        self._theta = theta
        self._curv = 0.5 * (abs(np.sin(theta)) + np.arcsin(np.cos(theta)) / np.cos(theta))
        self._gamma = -np.cos(theta)
        self._switch = switch
        self._epsilon = epsilon
        self._component_axis = component_axis

    @property
    def phase_vapour(self):
        """Phase-field value representing vapour phase."""
        return 0.0

    @property
    def phase_liquid(self):
        """Phase-field value representing liquid phase."""
        return 1.0

    @property
    def perimeter_prefactor(self):
        """Prefactor taking the liquid-vapour interface energy to the perimeter.

        Note:
            By Modica-Mortola's theorem, the perimeter is proportional to the interface
            energy, the proportion being the integral of the square root of the double-well
            penalty over the interval between the two phases. This is its inverse, hence the
            weighted integral is the perimeter itself.
        """
        return 3

    def compute_local_perimeter(self, phase: Field, phase_grad: Field):
        """Compute local perimeter density of liquid-vapour interface.

        Args:
            phase: Phase-field values.
            phase_grad: Gradient of the phase field.

        Returns:
            Perimeter density, with the component axis kept.
        """
        return self.perimeter_prefactor * (
            (1 / self._eta) * self.double_well_penalty(phase, self._component_axis)
            + self._eta * self.square_penalty(phase_grad, self._component_axis)
        )

    def compute_local_liquid_vapour_area(self, gap: Field, phase: Field, phase_grad: Field):
        """Compute local area density of the liquid-vapour interface.

        Args:
            gap: Gap between the two solid surfaces.
            phase: Phase-field values.
            phase_grad: Gradient of the phase field.

        Returns:
            Area density, with the component axis kept.
        """
        return self.compute_local_perimeter(phase, phase_grad) * gap * self._curv

    def compute_local_liquid_solid_area(self, gap: Field, phase: Field):
        """Compute local area density of the liquid-solid interface, over both solid faces.

        Args:
            gap: Gap between the two solid surfaces.
            phase: Phase-field values.

        Returns:
            Area density.
        """
        # FIXME: switch on whether to use small-slope-approx.?
        # upper and lower surface, hence the 2.
        # (height gradient square is one order higher and omitted)
        return 2.0 * self._switch.value(gap) * phase

    def compute_local_energy(self, gap: Field, phase: Field, phase_grad: Field):
        """Compute local energy density, of the liquid-vapour and liquid-solid interfaces.

        Args:
            gap: Gap between the two solid surfaces.
            phase: Phase-field values.
            phase_grad: Gradient of the phase field.

        Returns:
            Energy density, with the component axis kept.
        """
        return self._epsilon * self.compute_local_liquid_vapour_area(gap, phase, phase_grad) + self._gamma * self.compute_local_liquid_solid_area(gap, phase)

    @staticmethod
    def double_well_penalty(x, axis):
        """Double-well potential W(x) = x^2(1-x)^2, summed over components.

        Args:
            x: Values to evaluate the potential at.
            axis: Component axis to sum over. Kept, not squeezed.
        """
        return (x**2 * (1 - x) ** 2).sum(axis=axis, keepdims=True)

    @staticmethod
    def square_penalty(x, axis):
        """Square norm |x|^2, summed over components.

        Args:
            x: Values to take the norm of.
            axis: Component axis to sum over. Kept, not squeezed.
        """
        return (x**2).sum(axis=axis, keepdims=True)

    def compute_local_energy_jacobian(self, gap: Field, phase: Field, phase_grad: Field):
        """Compute derivatives of local energy w.r.t. phase and phase gradient.

        Args:
            gap: Gap between the two solid surfaces.
            phase: Phase-field values.
            phase_grad: Gradient of the phase field.

        Returns:
            Derivative with respect to the phase, then to its gradient.
        """
        liquid_vapour_D_phase = (
            self.perimeter_prefactor
            * (1 / self._eta)
            * self.double_well_penalty_derivative(phase)
            * gap
            * self._curv
            * self._epsilon
        )
        liquid_vapour_D_phase_grad = (
            self.perimeter_prefactor
            * self._eta
            * self.square_penalty_derivative(phase_grad)
            * gap
            * self._curv
            * self._epsilon
        )

        liquid_solid_D_phase = 2.0 * self._switch.value(gap)

        return liquid_vapour_D_phase + self._gamma * liquid_solid_D_phase, liquid_vapour_D_phase_grad

    def compute_local_energy_gap_jacobian(self, gap: Field, phase: Field, phase_grad: Field):
        """Compute derivative of local energy w.r.t. the gap.

        Args:
            gap: Gap between the two solid surfaces.
            phase: Phase-field values.
            phase_grad: Gradient of the phase field.

        Returns:
            The derivative, with the component axis kept.
        """
        liquid_vapour_D_gap = self.compute_local_perimeter(phase, phase_grad) * self._curv * self._epsilon
        liquid_solid_D_gap = 2.0 * self._switch.derivative(gap) * phase
        return liquid_vapour_D_gap + self._gamma * liquid_solid_D_gap

    @staticmethod
    def double_well_penalty_derivative(x):
        """Derivative of double-well potential: dW/dx = 2x(1-x)(1-2x)."""
        return 2 * x * (1 - x) * (1 - 2 * x)

    @staticmethod
    def square_penalty_derivative(x):
        """Derivative of square norm: d|x|^2/dx = 2x."""
        return 2 * x

    def compute_local_volume(self, gap: Field, phase: Field):
        """Compute local liquid volume density, phase times gap.

        Args:
            gap: Gap between the two solid surfaces.
            phase: Phase-field values.
        """
        return phase * gap

    def compute_local_volume_jacobian(self, gap: Field, phase: Field):
        """Compute derivative of local volume w.r.t. phase, which is the gap alone.

        Args:
            gap: Gap between the two solid surfaces.
            phase: Phase-field values.

        Returns:
            The derivative, a view of the gap field rather than a copy.
        """
        return (gap,)

    @staticmethod
    def compute_local_volume_gap_jacobian(phase: Field):
        """Compute derivative of local volume w.r.t. the gap, which is the phase alone.

        Args:
            phase: Phase-field values.

        Returns:
            The derivative, a view of the phase field rather than a copy.
        """
        return (phase,)


class CapillaryBridge:
    """Nodal-value interface for capillary bridge evaluation."""

    def __init__(
        self,
        grid: Grid,
        phase_mixture,
        communicator=MPI.COMM_SELF,
        energy_quadrature: type[Quadrature] = CentroidQuadrature,
        volume_quadrature: type[Quadrature] = CentroidQuadrature,
    ):
        """Set up the numerics and the fields over a grid.

        Args:
            grid: The discrete space, providing the decomposition and the element sizes.
            phase_mixture: The physics of the liquid-vapour phase mixture.
            communicator: Communicator spanning the ranks the fields are spread across,
                `MPI.COMM_SELF` by default.
            energy_quadrature: Rule integrating the energy, the perimeter and the interface
                areas, `CentroidQuadrature` by default.
            volume_quadrature: Rule integrating the liquid volume and the maximum volume,
                `CentroidQuadrature` by default.
        """
        self._grid = grid
        self._mixture = phase_mixture
        self.communicator = communicator

        # numeric setup
        self._energy_quadrature = energy_quadrature(communicator)
        self._energy_fem = FirstOrderElement(self._energy_quadrature.quad_pt_coords, grid.element_sizes)
        self._volume_quadrature = volume_quadrature(communicator)
        self._volume_fem = FirstOrderElement(self._volume_quadrature.quad_pt_coords, grid.element_sizes)

        # decomposition and field collection setup
        self._decomposition = grid.decomposition
        self._collection = grid.collection_real
        self._collection.set_nb_sub_pts("nodal", 1)
        self._collection.set_nb_sub_pts("energy_quadr", self._energy_quadrature.nb_quad_pts)
        self._collection.set_nb_sub_pts("volume_quadr", self._volume_quadrature.nb_quad_pts)

        # fields
        self._nodal_gap = self._real_field("nodal_gap", 1, "nodal")
        self._nodal_phase = self._real_field("nodal_phase", 1, "nodal")
        self._energy_gap = self._real_field("energy_quadr_gap", 1, "energy_quadr")
        self._energy_phase = self._real_field("energy_quadr_phase", 1, "energy_quadr")
        self._energy_phase_gradient = self._real_field("energy_quadr_phase_gradient", 2, "energy_quadr")
        self._volume_gap = self._real_field("volume_quadr_gap", 1, "volume_quadr")
        self._volume_phase = self._real_field("volume_quadr_phase", 1, "volume_quadr")

        # more fields for backward propagation
        self._energy_D_phase = self._real_field("energy_D_phase", 1, "energy_quadr")
        self._energy_D_phase_back_sens = self._real_field("energy_D_phase_back_sens", 1, "nodal")
        self._energy_D_phase_gradient = self._real_field("energy_D_phase_gradient", 2, "energy_quadr")
        self._energy_D_phase_gradient_back_sens = self._real_field("energy_D_phase_gradient_back_sens", 1, "nodal")
        self._energy_D_gap = self._real_field("energy_D_gap", 1, "energy_quadr")
        self._energy_D_gap_back_sens = self._real_field("energy_D_gap_back_sens", 1, "nodal")
        self._volume_D_phase = self._real_field("volume_D_phase", 1, "volume_quadr")
        self._volume_D_phase_back_sens = self._real_field("volume_D_phase_back_sens", 1, "nodal")
        self._volume_D_gap = self._real_field("volume_D_gap", 1, "volume_quadr")
        self._volume_D_gap_back_sens = self._real_field("volume_D_gap_back_sens", 1, "nodal")

    def _real_field(self, name: str, nb_components: int, sub_pt_tag: str):
        """Register a real field in the collection.

        Args:
            name: Unique name of the field.
            nb_components: Number of components per sub-point.
            sub_pt_tag: Tag of the sub-points the field lives on.
        """
        return muGrid.Field(self._collection.real_field(name, nb_components, sub_pt_tag))

    def get_gap(self):
        """Return nodal gap field."""
        return self._nodal_gap.s

    def set_gap(self, value: np.ndarray):
        """Set nodal gap and update quadrature-point values.

        Args:
            value: Nodal gap values, reshaped to this rank's subdomain.
        """
        self._nodal_gap.s[...] = like(value, self._nodal_gap.s).reshape(
            1, 1, *self._decomposition.nb_subdomain_grid_pts
        )
        self._decomposition.communicate_ghosts(self._nodal_gap)
        self._energy_fem.interpolate_value(self._nodal_gap, self._energy_gap)
        self._volume_fem.interpolate_value(self._nodal_gap, self._volume_gap)

    @property
    def gap_is_closed(self):
        """Boolean mask where gap equals zero (solid contact)."""
        return self._nodal_gap.s == 0

    def get_phase(self):
        """Return nodal phase field."""
        return self._nodal_phase.s

    def set_phase(self, value: np.ndarray):
        """Set nodal phase and update quadrature-point values and gradients.

        Args:
            value: Nodal phase values, reshaped to this rank's subdomain.
        """
        self._nodal_phase.s[...] = like(value, self._nodal_phase.s).reshape(
            1, 1, *self._decomposition.nb_subdomain_grid_pts
        )
        self._nodal_phase.s[self.gap_is_closed] = 0.0
        self._decomposition.communicate_ghosts(self._nodal_phase)
        self._energy_fem.interpolate_value(self._nodal_phase, self._energy_phase)
        self._energy_fem.interpolate_gradient(self._nodal_phase, self._energy_phase_gradient)
        self._volume_fem.interpolate_value(self._nodal_phase, self._volume_phase)

    @property
    def phase_lb(self):
        """Lower bound for phase field (vapour)."""
        return self._mixture.phase_vapour

    @property
    def phase_ub(self):
        """Upper bound for phase field (liquid)."""
        return self._mixture.phase_liquid

    def validate_phase(self):
        """Log warnings if phase field exceeds [0, 1] bounds."""
        phase = self._nodal_phase.s
        xp = get_xp(phase)
        if bool((phase < 0).any()):
            outlier = xp.where(phase < 0, phase, xp.nan)
            count = int(xp.count_nonzero(~xp.isnan(outlier)))
            extreme = float(xp.nanmin(outlier))
            logger.warning(f"Notice: phase field has {count} values < 0, min at {extreme:.2e}")
        if bool((phase > 1).any()):
            outlier = xp.where(phase > 1, phase, xp.nan)
            count = int(xp.count_nonzero(~xp.isnan(outlier)))
            extreme = float(xp.nanmax(outlier))
            logger.warning(f"Notice: phase field has {count} values > 1, max at 1.0+{extreme - 1:.2e}.")

    def get_energy(self):
        """Compute total capillary energy."""
        integrand = self._mixture.compute_local_energy(
            self._energy_gap.s, self._energy_phase.s, self._energy_phase_gradient.s
        )
        return self._energy_quadrature.integrate(integrand, self._grid.element_area).item()

    def get_energy_phase_jacobian(self):
        """Compute gradient of energy w.r.t. nodal phase."""
        [energy_D_phase, energy_D_phase_gradient] = self._mixture.compute_local_energy_jacobian(
            self._energy_gap.s, self._energy_phase.s, self._energy_phase_gradient.s
        )

        self._energy_D_phase.s[...] = self._energy_quadrature.propag_integral_weight(
            energy_D_phase, self._grid.element_area
        )
        self._decomposition.communicate_ghosts(self._energy_D_phase)
        self._energy_fem.propag_sens_value(self._energy_D_phase, self._energy_D_phase_back_sens)

        self._energy_D_phase_gradient.s[...] = self._energy_quadrature.propag_integral_weight(
            energy_D_phase_gradient, self._grid.element_area
        )
        self._decomposition.communicate_ghosts(self._energy_D_phase_gradient)
        self._energy_fem.propag_sens_gradient(self._energy_D_phase_gradient, self._energy_D_phase_gradient_back_sens)

        jacobian = self._energy_D_phase_back_sens.s + self._energy_D_phase_gradient_back_sens.s
        return jacobian.squeeze(axis=(field_component_ax, field_sub_pt_ax))

    get_energy_jacobian = get_energy_phase_jacobian

    def get_energy_gap_jacobian(self):
        """Compute gradient of energy w.r.t. nodal gap."""
        energy_D_gap = self._mixture.compute_local_energy_gap_jacobian(
            self._energy_gap.s, self._energy_phase.s, self._energy_phase_gradient.s
        )

        self._energy_D_gap.s[...] = self._energy_quadrature.propag_integral_weight(
            energy_D_gap, self._grid.element_area
        )
        self._decomposition.communicate_ghosts(self._energy_D_gap)
        self._energy_fem.propag_sens_value(self._energy_D_gap, self._energy_D_gap_back_sens)

        jacobian = self._energy_D_gap_back_sens.s.copy()
        return jacobian.squeeze(axis=(field_component_ax, field_sub_pt_ax))

    def get_volume(self):
        """Compute total liquid volume."""
        integrand = self._mixture.compute_local_volume(self._volume_gap.s, self._volume_phase.s)
        return self._volume_quadrature.integrate(integrand, self._grid.element_area).item()

    def get_volume_phase_jacobian(self):
        """Compute gradient of volume w.r.t. nodal phase."""
        [volume_D_phase] = self._mixture.compute_local_volume_jacobian(self._volume_gap.s, self._volume_phase.s)

        self._volume_D_phase.s[...] = self._volume_quadrature.propag_integral_weight(
            volume_D_phase, self._grid.element_area
        )
        self._decomposition.communicate_ghosts(self._volume_D_phase)
        self._volume_fem.propag_sens_value(self._volume_D_phase, self._volume_D_phase_back_sens)

        jacobian = self._volume_D_phase_back_sens.s.copy()
        return jacobian.squeeze(axis=(field_component_ax, field_sub_pt_ax))

    get_volume_jacobian = get_volume_phase_jacobian

    def get_volume_gap_jacobian(self):
        """Compute gradient of liquid volume w.r.t. nodal gap."""
        [volume_D_gap] = self._mixture.compute_local_volume_gap_jacobian(self._volume_phase.s)

        self._volume_D_gap.s[...] = self._volume_quadrature.propag_integral_weight(
            volume_D_gap, self._grid.element_area
        )
        self._decomposition.communicate_ghosts(self._volume_D_gap)
        self._volume_fem.propag_sens_value(self._volume_D_gap, self._volume_D_gap_back_sens)

        jacobian = self._volume_D_gap_back_sens.s.copy()
        return jacobian.squeeze(axis=(field_component_ax, field_sub_pt_ax))

    def get_perimeter(self):
        """Compute total perimeter of liquid-vapour interface."""
        integrand = self._mixture.compute_local_perimeter(self._energy_phase.s, self._energy_phase_gradient.s)
        return self._energy_quadrature.integrate(integrand, self._grid.element_area).item()

    def get_max_volume(self):
        """Compute maximum available volume."""
        return self._volume_quadrature.integrate(self._volume_gap.s, self._grid.element_area).item()

    def get_liquid_solid_area(self):
        """Compute area of liquid-solid interface."""
        integrand = self._mixture.compute_local_liquid_solid_area(self._energy_gap.s, self._energy_phase.s)
        return self._energy_quadrature.integrate(integrand, self._grid.element_area).item()

    def get_liquid_vapour_area(self):
        """Compute area of liquid-vapour interface."""
        integrand = self._mixture.compute_local_liquid_vapour_area(
            self._energy_gap.s, self._energy_phase.s, self._energy_phase_gradient.s
        )
        return self._energy_quadrature.integrate(integrand, self._grid.element_area).item()
