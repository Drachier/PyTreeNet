"""
Supervisor script for the gauge transformation application experiments.

This script generates parameter sets and runs simulations for testing how
gauge transformations with various condition numbers affect the SDC
application of TTNO to TTNS.
"""
import os
from itertools import product

from pytreenet.util.experiment_util.supervisor import (Supervisor,
                                                       SIMSCRIPT_STANDARD_NAME)
from pytreenet.random.random_matrices import DiagonalGaugeGenerationMethod
from pytreenet.special_ttn.special_states import TTNStructure

from sim_script import GaugeApplicationParams


def generate_parameter_set() -> list[GaugeApplicationParams]:
    """
    Generates a set of parameters for the gauge transformation experiments.

    Returns:
        list[GaugeApplicationParams]: A list of simulation parameters.
    """
    structure = TTNStructure.MPS
    phys_dim = 2
    sys_size = 10
    
    # Bond dimensions for MPS/MPO generation
    bond_dims = (10, 20)
    
    # Desired bond dimensions for SDC truncation
    desired_bond_dims = (10, 20)
    
    # Condition numbers to test
    condition_numbers_sets = (
        (1.0,),
        (1.0, 10.0),
        (1.0, 10.0, 100.0),
    )
    
    # Diagonal generation methods
    generation_methods = (
        DiagonalGaugeGenerationMethod.LINEAR,
        DiagonalGaugeGenerationMethod.FIXED,
        DiagonalGaugeGenerationMethod.GEOMETRIC,
        DiagonalGaugeGenerationMethod.RANDOM,
    )
    
    # Seeds
    seeds = (1234, 4321, 32974)
    
    param_set = []
    for bond_dim, desired_dim, cond_nums, method, seed in product(
        bond_dims,
        desired_bond_dims,
        condition_numbers_sets,
        generation_methods,
        seeds
    ):
        params = GaugeApplicationParams(
            structure=structure,
            sys_size=sys_size,
            phys_dim=phys_dim,
            bond_dim=bond_dim,
            desired_bond_dim=desired_dim,
            condition_numbers=cond_nums,
            diagonal_generation_method=method,
            seed=seed,
            distr_scale=1.0
        )
        param_set.append(params)
    return param_set


def main():
    """
    Main function to set up and run the supervisor for the gauge
    transformation experiments.
    """
    param_set = generate_parameter_set()
    # The simulation script lies in the same directory as this script
    sim_script_path = os.path.join(os.path.dirname(__file__),
                                   SIMSCRIPT_STANDARD_NAME)
    supervisor = Supervisor.from_commandline(param_set,
                                             sim_script_path)
    supervisor.timeout = 5 * 60 * 60  # 5 hours
    supervisor.run_simulations()


if __name__ == "__main__":
    main()
