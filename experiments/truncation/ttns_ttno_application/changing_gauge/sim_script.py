"""
Implements the simulation script for the TTNO-TTNS application with gauge
transformations applied to each bond.

For each parameter instance, a random MPS and MPO are generated. For each bond
in the MPS/MPO, a gauge transformation is inserted with a specified condition
number and generation method. The SDC application is then performed, and the
error compared to direct application is measured.

Each bond gets its own gauge transformation, with different gauge matrices
applied to the MPS and MPO.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import time
from copy import deepcopy
import os
import sys
from typing import TYPE_CHECKING

from pytreenet.ttns.ttns_ttno.application import (ApplicationMethod,
                                                  apply_ttno_to_ttns)
from pytreenet.random.random_matrices import (RandomDistribution,
                                              DiagonalGaugeGenerationMethod,
                                              random_gauge_transformation)
from pytreenet.random.random_special_ttns import random_ttns
from pytreenet.random.random_special_ttno import random_ttno
from pytreenet.special_ttn.special_states import TTNStructure
from pytreenet.time_evolution.results import Results
from pytreenet.util.tensor_splitting import SVDParameters
from pytreenet.util.experiment_util.script_util import script_main
from pytreenet.util.experiment_util.sim_params import SimulationParameters
from pytreenet.core.leg_specification import LegSpecification

# Make the shared code in the parent folder importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if TYPE_CHECKING:
    from pytreenet.core.ttn import TreeTensorNetwork

# Result identifiers
BOND_ID_ID = "bond_index"
CONDITION_NUMBER_ID = "condition_number"
TRUNC_ERROR_ID = "trunc_error"
RUN_TIME_ID = "run_time"


def insert_gauge_transformations(ttn: TreeTensorNetwork,
                                 bond: tuple[str,str],
                                 condition_number: float,
                                 diagonal_generation_method: DiagonalGaugeGenerationMethod,
                                 seed: int | None = None
                                 ) -> TreeTensorNetwork:
    """
    Insert gauge transformations at every bond in the TTN.

    For each bond (child -> parent), inserts an identity and splits it into
    G and G^-1, then contracts G into the parent node and G^-1 into the child node.

    Args:
        ttn: The tree tensor network to modify (a copy is made).
        bond: The bond (as a tuple of child and parent node IDs) to apply
            the gauge transformation to.
        condition_number: The condition number for the gauge transformation.
        diagonal_generation_method: The method to generate diagonal values.
        seed: Optional seed for random number generation.

    Returns:
        A modified copy of the TTN with gauge transformations applied to the
        specified bond.
    """
    # Work on a deep copy to avoid modifying the original
    result = deepcopy(ttn)

    # Generate a unique seed for each bond to ensure different gauges
    # We use the provided seed as a base
    if seed is None:
        bond_seed = None
    else:
        bond_seed = seed + hash(bond) % (2**32)

    # Generate gauge transformation matrices
    # We need to determine the bond dimension
    bond_dim = result.bond_dim(*bond)

    gauge_matrix, inverse_gauge = random_gauge_transformation(
        size=bond_dim,
        condition_number=condition_number,
        largest_singular_value=1.0,
        diagonal_generation_method=diagonal_generation_method,
        seed=bond_seed
    )

    # Insert identity at the bond
    identity_id = "identity"
    result.insert_identity(*bond,
                           new_identifier=identity_id)
    
    id_node = result.nodes[identity_id]
    # Split the identity into gauge_matrix and inverse_gauge
    # Leg specification for the parent side (connects to parent)
    parent_id = id_node.parent
    legs_a = LegSpecification(parent_id, [], [])
    # Leg specification for the child side (connects to child)
    child_id = id_node.children[0]
    legs_b = LegSpecification(None, id_node.children, [])

    # Replace identity with gauge and inverse gauge
    gauge_id = "gauge"
    inverse_gauge_id = "inverse_gauge"
    result.split_node_replace(
        identity_id,
        gauge_matrix,
        inverse_gauge,
        identifier_a=gauge_id,
        identifier_b=inverse_gauge_id,
        legs_a=legs_a,
        legs_b=legs_b
    )

    # Contract gauge into parent and inverse gauge into child
    result.contract_nodes(parent_id, gauge_id, new_identifier=parent_id)
    result.contract_nodes(child_id, inverse_gauge_id, new_identifier=child_id)
    return result


def init_results(num_bonds: int, num_condition_numbers: int) -> Results:
    """
    Initializes the results object for the simulation.

    Args:
        num_bonds: Number of bonds in the MPS.
        num_condition_numbers: Number of condition numbers to test.

    Returns:
        Results: The initialized results object.
    """
    num_res = num_bonds * num_condition_numbers
    res_dtypes: dict[str, type] = {
        BOND_ID_ID: int,
        CONDITION_NUMBER_ID: float,
        TRUNC_ERROR_ID: float,
        RUN_TIME_ID: float
    }
    results = Results()
    results.initialize(res_dtypes, num_res, with_time=False)
    return results


def set_result_values(results: Results,
                      index: int,
                      bond_id: int,
                      condition_number: float,
                      trunc_error: float,
                      run_time: float
                      ) -> None:
    """
    Sets the result values for a specific index.

    Args:
        results: The results object.
        index: The index to set values for.
        bond_id: The bond index.
        condition_number: The condition number used.
        trunc_error: The truncation error.
        run_time: The runtime.
    """
    results.set_element(BOND_ID_ID, index, bond_id)
    results.set_element(CONDITION_NUMBER_ID, index, condition_number)
    results.set_element(TRUNC_ERROR_ID, index, trunc_error)
    results.set_element(RUN_TIME_ID, index, run_time)


@dataclass
class GaugeApplicationParams(SimulationParameters):
    """
    Parameters for the gauge transformation application simulation.

    Attributes:
        structure: The TTN structure (must be MPS).
        sys_size: The number of sites in the MPS/MPO.
        phys_dim: The physical dimension of each site.
        bond_dim: The bond dimension for MPS/MPO generation.
        desired_bond_dim: The desired bond dimension for SDC truncation.
        condition_numbers: Tuple of condition numbers to test.
        diagonal_generation_method: Method to generate diagonal gauge values.
        seed: Random seed for reproducibility.
        distr_scale: Scale for Gaussian distribution.
    """
    structure: TTNStructure = TTNStructure.MPS
    sys_size: int = 10
    phys_dim: int = 2
    bond_dim: int = 10
    desired_bond_dim: int = 10
    condition_numbers: tuple[float, ...] = (1.0, 10.0, 100.0)
    diagonal_generation_method: DiagonalGaugeGenerationMethod = DiagonalGaugeGenerationMethod.LINEAR
    seed: int = 12334
    distr_scale: float = 1.0

    def random_generation_kwargs(self) -> dict:
        """
        Returns keyword arguments for random TTNS/TTNO generation.

        Returns:
            dict: Keyword arguments for random number generation.
        """
        return {
            "seed": self.seed,
            "distribution": RandomDistribution.NORMAL,
            "scale": self.distr_scale
        }

def run_simulation(params: GaugeApplicationParams) -> Results:
    """
    Runs the gauge transformation application simulation.

    For each bond and each condition number, applies gauge transformations
    to both MPS and MPO, then performs SDC application and measures
    the error against direct application.

    Args:
        params: The simulation parameters.

    Returns:
        Results: The results of the simulation.
    """

    # Generate base MPS and MPO
    random_kwargs = params.random_generation_kwargs()
    ttns = random_ttns(
        params.structure,
        params.sys_size,
        params.phys_dim,
        params.bond_dim,
        **random_kwargs
    )
    ttno = random_ttno(
        params.structure,
        params.sys_size,
        params.phys_dim,
        params.bond_dim,
        **random_kwargs
    )

    # Get bonds
    bonds = ttns.get_all_bonds()
    num_bonds = len(bonds)
    num_condition_numbers = len(params.condition_numbers)

    results = init_results(num_bonds, num_condition_numbers)

    # Compute exact (direct) application once
    exact_ttns = apply_ttno_to_ttns(
        deepcopy(ttns),
        deepcopy(ttno),
        ApplicationMethod.DIRECT
    )

    sdc_function = ApplicationMethod.HALF_DENSITY_MATRIX.get_function()
    svd_params = SVDParameters(max_bond_dim=params.desired_bond_dim)

    index = 0
    for bond_idx, bond in enumerate(bonds):
        bond = tuple(bond)  # Ensure bond is a tuple for hashing
        for cond_num in params.condition_numbers:
            # Apply gauge transformations to both MPS and MPO
            # Use different seeds to ensure different gauges for MPS and MPO
            gauged_ttns = insert_gauge_transformations(
                ttns,
                bond,
                condition_number=cond_num,
                diagonal_generation_method=params.diagonal_generation_method,
                seed=params.seed + bond_idx * 10000
            )
            gauged_ttno = insert_gauge_transformations(
                ttno,
                bond,
                condition_number=cond_num,
                diagonal_generation_method=params.diagonal_generation_method,
                seed=params.seed + bond_idx * 10000 + 1  # Different seed for MPO
            )

            # Run SDC application
            start_time = time()
            approx_ttns = sdc_function(
                deepcopy(gauged_ttns),
                deepcopy(gauged_ttno),
                svd_params=svd_params
            )
            end_time = time()

            # Compute error against exact gauged application
            trunc_error = exact_ttns.distance(approx_ttns, normalise=True)

            set_result_values(
                results,
                index,
                bond_idx,
                cond_num,
                trunc_error,
                end_time - start_time
            )
            index += 1

    return results


def save_results(params: GaugeApplicationParams,
                 results: Results,
                 save_directory: str
                 ) -> None:
    """
    Saves the simulation results to an HDF5 file.

    Args:
        params: The simulation parameters.
        results: The results of the simulation.
        save_directory: The directory to save the results in.
    """
    from h5py import File

    # Use the parameter hash for the filename
    filename = params.get_hash() + ".h5"
    filepath = os.path.join(save_directory, filename)

    with File(filepath, "w") as f:
        results.save_to_h5(f)
        params.save_to_h5(f)


def run_and_save(params: GaugeApplicationParams,
                 save_directory: str
                 ) -> None:
    """
    Runs the gauge transformation simulation and saves the result.

    Args:
        params: The simulation parameters.
        save_directory: The directory to save results in.
    """
    results = run_simulation(params)
    save_results(params, results, save_directory)


if __name__ == "__main__":
    script_main(run_and_save, GaugeApplicationParams)
