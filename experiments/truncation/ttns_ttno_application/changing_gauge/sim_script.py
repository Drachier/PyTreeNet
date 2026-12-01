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
from typing import TYPE_CHECKING, Any

import numpy as np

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

# Make the shared code in the parent folder importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if TYPE_CHECKING:
    from pytreenet.core.ttn import TreeTensorNetwork

# Result identifiers
BOND_ID_ID = "bond_index"
CONDITION_NUMBER_ID = "condition_number"
TRUNC_ERROR_ID = "trunc_error"
RUN_TIME_ID = "run_time"


def get_bonds(ttn: TreeTensorNetwork) -> list[tuple[str, str]]:
    """
    Get all parent-child bonds in the TTN.

    Args:
        ttn: The tree tensor network.

    Returns:
        A list of tuples (child_id, parent_id) representing each bond.
    """
    bonds = []
    for node_id, node in ttn.nodes.items():
        if not node.is_root():
            parent_id = node.parent
            bonds.append((node_id, parent_id))
    return bonds


def insert_gauge_transformations(ttn: TreeTensorNetwork,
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
        condition_number: The condition number for the gauge transformation.
        diagonal_generation_method: The method to generate diagonal values.
        seed: Optional seed for random number generation.

    Returns:
        A modified copy of the TTN with gauge transformations applied to all bonds.
    """
    # Work on a deep copy to avoid modifying the original
    result = deepcopy(ttn)

    # Generate a unique seed for each bond to ensure different gauges
    # We use the provided seed as a base
    if seed is None:
        seed = 0

    bonds = get_bonds(result)

    for idx, (child_id, parent_id) in enumerate(bonds):
        # Use a different seed for each bond
        bond_seed = seed + idx * 1000

        # Generate gauge transformation matrices
        # We need to determine the bond dimension
        bond_dim = result.bond_dim(child_id, parent_id)

        gauge_matrix, inverse_gauge = random_gauge_transformation(
            size=bond_dim,
            condition_number=condition_number,
            largest_singular_value=1.0,
            diagonal_generation_method=diagonal_generation_method,
            seed=bond_seed
        )

        # Insert identity at the bond
        result.insert_identity(child_id, parent_id)

        # The identity node was created; we need to get its ID
        # Find the identity node: it's the new node that's between child and parent
        identity_id = None
        for node_id, node in result.nodes.items():
            if node_id not in ttn.nodes and node.parent == parent_id and child_id in node.children:
                identity_id = node_id
                break

        if identity_id is None:
            # Try alternative: the identity node should have exactly one parent and one child
            for node_id, node in result.nodes.items():
                if node_id not in ttn.nodes and len(node.children) == 1 and node.parent is not None:
                    if child_id in node.children and node.parent == parent_id:
                        identity_id = node_id
                        break

        if identity_id is None:
            raise RuntimeError(f"Could not find identity node for bond ({child_id}, {parent_id})")

        # Get the dimensions for splitting
        from pytreenet.core.leg_specification import LegSpecification
        
        id_node = result.nodes[identity_id]
        
        # Split the identity into gauge_matrix and inverse_gauge
        # Leg specification for the parent side (connects to parent)
        legs_a = LegSpecification(id_node.parent, [], [])
        # Leg specification for the child side (connects to child)
        legs_b = LegSpecification(None, id_node.children, [])

        # Replace identity with gauge and inverse gauge
        result.split_node_replace(
            identity_id,
            gauge_matrix,
            inverse_gauge,
            identifier_a=f"{identity_id}_gauge_p",
            identifier_b=f"{identity_id}_gauge_ch",
            legs_a=legs_a,
            legs_b=legs_b
        )

        # Contract gauge_matrix into parent and inverse_gauge into child
        gauge_p_id = f"{identity_id}_gauge_p"
        gauge_ch_id = f"{identity_id}_gauge_ch"

        result.contract_nodes(parent_id, gauge_p_id, new_identifier=parent_id)
        result.contract_nodes(child_id, gauge_ch_id, new_identifier=child_id)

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
    res_dtypes = {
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

    def to_json_dict(self) -> dict[str, Any]:
        """
        Converts the simulation parameters to a dictionary that can be
        converted to JSON, handling tuples properly.

        Returns:
            dict[str, Any]: A dictionary representation of the simulation
                parameters.
        """
        json_dict = super().to_json_dict()
        # Convert tuples to lists for JSON serialization
        if isinstance(json_dict.get("condition_numbers"), tuple):
            json_dict["condition_numbers"] = list(json_dict["condition_numbers"])
        return json_dict

    @classmethod
    def from_dict(cls, param_dict: dict[str, Any]) -> "GaugeApplicationParams":
        """
        Initializes the simulation parameters from a dictionary.

        Args:
            param_dict: A dictionary containing the simulation parameters.

        Returns:
            GaugeApplicationParams: An instance of the simulation parameters.
        """
        # Convert condition_numbers from list back to tuple if needed
        if "condition_numbers" in param_dict and isinstance(param_dict["condition_numbers"], list):
            param_dict = param_dict.copy()
            param_dict["condition_numbers"] = tuple(param_dict["condition_numbers"])
        return super().from_dict(param_dict)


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
    if params.structure is not TTNStructure.MPS:
        raise ValueError("This experiment only supports MPS structure!")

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
    bonds = get_bonds(ttns)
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
    for bond_idx, (child_id, parent_id) in enumerate(bonds):
        for cond_num in params.condition_numbers:
            # Apply gauge transformations to both MPS and MPO
            # Use different seeds to ensure different gauges for MPS and MPO
            gauged_ttns = insert_gauge_transformations(
                ttns,
                condition_number=cond_num,
                diagonal_generation_method=params.diagonal_generation_method,
                seed=params.seed + bond_idx * 10000
            )
            gauged_ttno = insert_gauge_transformations(
                ttno,
                condition_number=cond_num,
                diagonal_generation_method=params.diagonal_generation_method,
                seed=params.seed + bond_idx * 10000 + 1  # Different seed for MPO
            )

            # Also apply the same gauge to the reference for comparison
            # (this ensures we're measuring the error from the gauge, not from truncation)
            # Actually, we need to compute exact application with gauges too
            exact_gauged = apply_ttno_to_ttns(
                deepcopy(gauged_ttns),
                deepcopy(gauged_ttno),
                ApplicationMethod.DIRECT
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
            trunc_error = exact_gauged.distance(approx_ttns, normalise=True)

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
