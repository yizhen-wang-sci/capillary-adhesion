"""Equilibrium formulations for capillary contact problems."""

import numpy as np

from a_package.domain import OptimizerResult, Problem

from .capillary import CapillaryBridge
from .contact import ElasticContact


def formulate_constant_volume_phase_problem(
    capillary: CapillaryBridge, volume: float, explicit_phase_bounds: bool = True
):
    """Minimise energy(phase) subject to volume(phase) == volume.

    Args:
        capillary: The physics model providing the energy and its Jacobian w.r.t. phase field.
        volume: The liquid volume to hold constant.
        explicit_phase_bounds: Whether to pass the phase bounds to the optimizer.

    Returns:
        An adapted problem the optimizer can handle, whose dual variable is the pressure.
    """
    # Exploit the linearity in the volume Jacobian
    args = {
        "get_x": capillary.get_phase,
        "set_x": capillary.set_phase,
        "get_f": capillary.get_energy,
        "get_f_Dx": capillary.get_energy_jacobian,
        "A": capillary.get_volume_jacobian().ravel(),
        "b": volume,
        "communicator": capillary.communicator,
    }

    # Explicit boundaries in case feasibility must be enforced
    if explicit_phase_bounds:
        args.update({"x_lb": capillary.phase_lb, "x_ub": capillary.phase_ub})
    return Problem(**args)


def extract_pressure_in_constant_volume_solution(result: OptimizerResult):
    """Read the pressure out of a solved constant-volume problem.

    Args:
        result: From solving a problem built by `formulate_constant_volume_phase_problem`.

    Returns:
        The pressure, divided by the surface tension.
    """
    # NOTE: in NuMPI LinearConstraint, it defines lagrangian multiplier with "-lambda ...",
    # hence lambda and pressure have the same sign. For this problem, precisely,
    # lambda = pressure / surface tension
    pressure_per_surface_tension = result["dual"]
    return pressure_per_surface_tension


def formulate_constant_pressure_phase_problem(
    capillary: CapillaryBridge, pressure: float, explicit_phase_bounds: bool = True
):
    """Minimise energy(phase) - pressure * volume(phase).

    Args:
        capillary: The physics model providing the energy and its Jacobian w.r.t. phase field.
        pressure: The pressure to hold constant, in units of the surface tension.
        explicit_phase_bounds: Whether to pass the phase bounds to the optimizer.

    Returns:
        An adapted problem the optimizer can handle.
    """

    def helmholtz_potential():
        """Free energy of the capillary minus the work done against the constant pressure."""
        return capillary.get_energy() - pressure * capillary.get_volume()

    def helmholtz_potential_jacobian():
        """Derivative of `helmholtz_potential` with respect to the phase."""
        return capillary.get_energy_jacobian() - pressure * capillary.get_volume_jacobian()

    # Exploit the linearity in the volume Jacobian
    args = {
        "get_x": capillary.get_phase,
        "set_x": capillary.set_phase,
        "get_f": helmholtz_potential,
        "get_f_Dx": helmholtz_potential_jacobian,
        "communicator": capillary.communicator,
    }

    # Explicit boundaries in case feasibility must be enforced
    if explicit_phase_bounds:
        args.update({"x_lb": capillary.phase_lb, "x_ub": capillary.phase_ub})
    return Problem(**args)


def formulate_constant_descent_elastic_problem(elastic: ElasticContact, descent: float, mean_deformation: float = 0.0):
    """Minimise energy(x) subject to mean gap closure(x) == descent + mean_deformation.

    Args:
        elastic: The physics model providing the energy, the gap volume and their Jacobians
            w.r.t. x, with its reference separation already set.
        descent: Descent of the upper surface from the reference configuration, positive
            downwards.
        mean_deformation: Mean displacement of the elastic surface, positive upwards, 0.0 by
            default.

    Returns:
        An adapted problem the optimizer can handle, whose dual variable is the mean traction.
    """
    mean_gap_closure = descent + mean_deformation
    gap_volume = elastic.get_gap_ref_volume() - mean_gap_closure * elastic.domain_area
    # Exploit the linearity in the gap volume Jacobian
    return Problem(
        get_x=elastic.get_x,
        set_x=elastic.set_x,
        get_f=elastic.get_energy,
        get_f_Dx=elastic.get_energy_jacobian,
        A=elastic.get_gap_volume_jacobian().ravel(),
        b=gap_volume - elastic.get_gap_volume_intercept(),
        x_lb=elastic.x_lb,
        x_ub=elastic.x_ub,
        communicator=elastic.communicator,
    )


def extract_load_in_constant_descent_solution(result: OptimizerResult):
    """Read the load out of a solved constant-descent problem.

    Args:
        result: From solving a problem built by `formulate_constant_descent_elastic_problem`.

    Returns:
        The load, the mean pressure pushing the surfaces together, compressive positive.
    """
    return -result["dual"]


def formulate_constant_load_elastic_problem(elastic: ElasticContact, load: float):
    """Minimise energy(x) - load * integral of gap closure(x).

    Args:
        elastic: The physics model providing the energy, the gap volume and their Jacobians
            w.r.t. x, with its reference separation already set.
        load: The mean pressure pushing the surfaces together, compressive positive.

    Returns:
        An adapted problem the optimizer can handle.

    Raises:
        ValueError: If `load` is not positive.
    """
    if not load > 0:
        raise ValueError(f"The load must be positive, got {load}.")

    def total_potential():
        """Elastic energy plus the work done against the load, up to a constant."""
        return elastic.get_energy() + load * elastic.get_gap_volume()

    def total_potential_jacobian():
        """Derivative of `total_potential` with respect to x."""
        return elastic.get_energy_jacobian() + load * elastic.get_gap_volume_jacobian()

    return Problem(
        get_x=elastic.get_x,
        set_x=elastic.set_x,
        get_f=total_potential,
        get_f_Dx=total_potential_jacobian,
        x_lb=elastic.x_lb,
        x_ub=elastic.x_ub,
        communicator=elastic.communicator,
    )


def formulate_constant_load_gap_coupling_constant_pressure_phase_problem(
    capillary: CapillaryBridge, elastic: ElasticContact, surface_tension: float, pressure: float, load: float
):
    """Minimise elastic energy(gap) + load * gap_volume(gap) + helmholtz potential(phase, gap).

    Args:
        capillary: The physics model providing the energy, the liquid volume and their Jacobians
            w.r.t. both phase field and gap.
        elastic: The physics model providing the energy, the gap volume and their Jacobians w.r.t.
            gap, with its reference separation already set.
        surface_tension: The surface tension, scaling the capillary energy into elastic units.
        pressure: The capillary pressure to hold constant, in units of the surface tension.
        load: The mean pressure pushing the surfaces together, compressive positive.

    Returns:
        An adapted problem the optimizer can handle, whose x is the phase followed by the gap.
    """
    nb_nodes = np.size(capillary.get_phase())

    def get_phase_and_gap():
        """Phase and gap, ravelled and concatenated."""
        return np.concatenate((np.ravel(capillary.get_phase()), np.ravel(elastic.get_gap())))

    def set_phase_and_gap(value: np.ndarray):
        """Set the gap in both models, then the phase, so the phase is masked by the new gap."""
        phase, gap = np.split(np.ravel(value), [nb_nodes])
        capillary.set_gap(gap)
        elastic.set_gap(gap)
        capillary.set_phase(phase)

    def gibbs_potential():
        """Elastic energy, plus work against the constant load and capillary helmholtz potential."""
        capillary_potential = capillary.get_energy() - pressure * capillary.get_volume()
        return elastic.get_energy() + load * elastic.get_gap_volume() + surface_tension * capillary_potential

    def gibbs_potential_jacobian():
        """Derivative of `gibbs_potential` with respect to the phase and the gap."""
        phase_jacobian = surface_tension * (
            capillary.get_energy_phase_jacobian() - pressure * capillary.get_volume_phase_jacobian()
        )
        gap_jacobian = (
            elastic.get_energy_jacobian()
            + load * elastic.get_gap_volume_jacobian()
            + surface_tension * (capillary.get_energy_gap_jacobian() - pressure * capillary.get_volume_gap_jacobian())
        )
        return np.concatenate((np.ravel(phase_jacobian), np.ravel(gap_jacobian)))

    return Problem(
        get_x=get_phase_and_gap,
        set_x=set_phase_and_gap,
        get_f=gibbs_potential,
        get_f_Dx=gibbs_potential_jacobian,
        x_lb=np.concatenate((np.full(nb_nodes, capillary.phase_lb), np.full(nb_nodes, elastic.gap_lb))),
        x_ub=np.concatenate((np.full(nb_nodes, capillary.phase_ub), np.full(nb_nodes, elastic.gap_ub))),
        communicator=capillary.communicator,
    )


def formulate_constant_volume_gap_coupling_constant_volume_phase_problem(
    capillary: CapillaryBridge, elastic: ElasticContact, surface_tension: float, volume: float
):
    """Minimise elastic energy(gap) + surface tension * capillary energy(phase, gap).

    Subject to gap_volume(gap) == gap_ref_volume and liquid_volume(phase, gap) == volume.

    Args:
        capillary: The physics model providing the energy, the liquid volume and their Jacobians
            w.r.t. both phase field and gap.
        elastic: The physics model providing the energy, the gap volume and their Jacobians w.r.t.
            gap, with its reference separation already set.
        surface_tension: The surface tension, scaling the capillary energy into elastic units.
        volume: The liquid volume to hold constant.

    Returns:
        An adapted problem the optimizer can handle, whose x is the phase followed by the gap,
        and whose duals are the mean pressure and the surface tension times the liquid pressure.
    """
    nb_nodes = np.size(capillary.get_phase())

    def get_phase_and_gap():
        """Phase and gap, ravelled and concatenated."""
        return np.concatenate((np.ravel(capillary.get_phase()), np.ravel(elastic.get_gap())))

    def set_phase_and_gap(value: np.ndarray):
        """Set the gap in both models, then the phase."""
        phase, gap = np.split(np.ravel(value), [nb_nodes])
        capillary.set_gap(gap)
        elastic.set_gap(gap)
        capillary.set_phase(phase)

    def total_energy():
        """Elastic energy plus the capillary energy in elastic units."""
        return elastic.get_energy() + surface_tension * capillary.get_energy()

    def total_energy_jacobian():
        """Derivative of `total_energy` with respect to the phase and the gap."""
        phase_jacobian = surface_tension * capillary.get_energy_phase_jacobian()
        gap_jacobian = elastic.get_energy_jacobian() + surface_tension * capillary.get_energy_gap_jacobian()
        return np.concatenate((np.ravel(phase_jacobian), np.ravel(gap_jacobian)))

    def volume_residuals():
        """Gap volume minus its reference value, and liquid volume minus `volume`."""
        return np.array([elastic.get_gap_volume() - elastic.get_gap_ref_volume(), capillary.get_volume() - volume])

    def volume_residuals_jacobian():
        """Jacobian of `volume_residuals` with respect to the phase and the gap."""
        rows = np.zeros((2, 2 * nb_nodes))
        rows[0, nb_nodes:] = np.ravel(elastic.get_gap_volume_jacobian())
        rows[1, :nb_nodes] = np.ravel(capillary.get_volume_phase_jacobian())
        rows[1, nb_nodes:] = np.ravel(capillary.get_volume_gap_jacobian())
        return rows

    def volume_residuals_hessian_product(u: np.ndarray):
        """Hessian of each volume residual applied to u."""
        phase_part, gap_part = np.split(np.ravel(u), [nb_nodes])
        phase_now = np.copy(capillary.get_phase())
        gap_now = np.copy(capillary.get_gap())
        capillary.set_gap(gap_part)
        phase_product = np.ravel(capillary.get_volume_phase_jacobian())
        capillary.set_gap(gap_now)
        capillary.set_phase(phase_part)
        gap_product = np.ravel(capillary.get_volume_gap_jacobian())
        capillary.set_phase(phase_now)
        rows = np.zeros((2, 2 * nb_nodes))
        rows[1] = np.concatenate((phase_product, gap_product))
        return rows

    return Problem(
        get_x=get_phase_and_gap,
        set_x=set_phase_and_gap,
        get_f=total_energy,
        get_f_Dx=total_energy_jacobian,
        get_g=volume_residuals,
        get_g_Dx=volume_residuals_jacobian,
        get_g_D2x_dot=volume_residuals_hessian_product,
        g_degree=2,
        x_lb=np.concatenate((np.full(nb_nodes, capillary.phase_lb), np.full(nb_nodes, elastic.gap_lb))),
        x_ub=np.concatenate((np.full(nb_nodes, capillary.phase_ub), np.full(nb_nodes, elastic.gap_ub))),
        communicator=capillary.communicator,
    )
