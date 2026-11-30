"""
This module contains functions to generate random matrices.
"""
from enum import Enum

import numpy as np
from scipy.stats import unitary_group

from ..util.ttn_exceptions import positivity_check
from ..util.crandn import (crandn,
                           # Keep historical dependency
                           crandn_like,
                           RandomDistribution)

def random_matrix(size: int = 2) -> np.ndarray:
    """
    Creates a random matrix of given size.

    Args:
        size (int, optional): Size of the matrix. Defaults to 2.

    Returns:
        np.ndarray: The random matrix.
    """
    positivity_check(size, "size")
    return crandn((size,size))

def random_hermitian_matrix(size: int = 2) -> np.ndarray:
    """
    Creates a random hermitian matrix H^\\dagger = H

    Args:
        size (int, optional): Size of the matrix. Defaults to 2.

    Returns:
        np.ndarray: The hermitian matrix.
    """
    positivity_check(size, "size")
    rmatrix = random_matrix(size)
    return 0.5 * (rmatrix + rmatrix.T.conj())

def random_unitary_matrix(size: int = 2,
                          seed: int | None = None
                          ) -> np.ndarray:
    """
    Creates a random unitary matrix U^\\dagger U = I

    Args:
        size (int, optional): Size of the matrix. Defaults to 2.

    Returns:
        np.ndarray: The unitary matrix.
    """
    return unitary_group.rvs(size, random_state=seed)

def haar_random_state(size: int = 2,
                      seed: int | None = None
                      ) -> np.ndarray:
    """
    Generates a random normalized state vector using the Haar measure.

    Args:
        size (int, optional): Size of the state vector. Defaults to 2.
        seed (int, optional): Seed for the random number generator.
            Defaults to 42.

    Returns:
        np.ndarray: The random normalized state vector.
    """
    unit = random_unitary_matrix(size, seed=seed)
    state = unit[:,0]
    state /= np.linalg.norm(state)
    return state

class DiagonalGaugeGenerationMethod(Enum):
    """
    Enum for the method of generating diagonal matrices.

    Let the largest singular value be L_max, the smallest singular value be
    L_min, and the condition number be k = L_max / L_min. The diagonal values
    of the matrix can be generated in different ways based on the method chosen.
    
    Values:
        LINEAR: Generates diagonal values linearly spaced between L_min=L_max/k
            and L_max.
        FIXED: Generates diagonal values as [L_max, L_max/k, L_max/k, ..., L_max/k].
        GEOMETRIC: Generates diagonal values geometrically spaced between L_min=L_max/k
            and L_max as D_ii = L_max * (1/k)^(i/(n-1)) for i=0,...,n-1.
        RANDOM: Generates diagonal values randomly in the range [L_min, L_max] and then
            sorts them in descending order.
    """
    LINEAR = 1
    FIXED = 2
    GEOMETRIC = 3
    RANDOM = 4

def random_gauge_transformation(size: int = 2,
                                condition_number: float = 1,
                                largest_singular_value: float = 1.0,
                                diagonal_generation_method: DiagonalGaugeGenerationMethod = DiagonalGaugeGenerationMethod.LINEAR,
                                seed: int | None = None
                                ) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates a random gauge transformation matrix and its inverse.

    Args:
        size (int, optional): Size of the matrix. Defaults to 2.
        condition_number (float, optional): Condition number of the matrix.
            This is the ratio of the largest singular value to the smallest
            singular value. Defaults to 1.
        largest_singular_value (float, optional): The largest singular value
            of the matrix. Must be positive. Defaults to 1.0.
        diagonal_generation_method (DiagonalGaugeGenerationMethod, optional):
            Method to generate the diagonal values of the matrix. For details,
            see the DiagonalGaugeGenerationMethod enum. Defaults to
            DiagonalGaugeGenerationMethod.LINEAR.
        seed (int, optional): Seed for the random number generator.
            Defaults to None.

    Returns:
        tuple[np.ndarray, np.ndarray]: The gauge transformation matrix and
            its inverse.
    """
    positivity_check(size, "size")
    positivity_check(condition_number, "condition_number")
    positivity_check(largest_singular_value, "largest_singular_value")
    if diagonal_generation_method == DiagonalGaugeGenerationMethod.LINEAR:
        diagonal_values = np.linspace(largest_singular_value / condition_number,
                                      largest_singular_value, size)
    elif diagonal_generation_method == DiagonalGaugeGenerationMethod.FIXED:
        diagonal_values = np.full(size, largest_singular_value / condition_number)
        diagonal_values[0] = largest_singular_value
    elif diagonal_generation_method == DiagonalGaugeGenerationMethod.GEOMETRIC:
        diagonal_values = np.array([largest_singular_value * (1 / condition_number) ** (i / (size - 1))
                                    for i in range(size)])
    elif diagonal_generation_method == DiagonalGaugeGenerationMethod.RANDOM:
        diagonal_values = np.random.uniform(largest_singular_value / condition_number,
                                            largest_singular_value, size)
        diagonal_values = np.sort(diagonal_values)[::-1]
    else:
        raise ValueError(f"Invalid diagonal_generation_method: {diagonal_generation_method}")
    diagonal_matrix = np.diag(diagonal_values)
    unitary_1 = random_unitary_matrix(size, seed=seed)
    unitary_2 = random_unitary_matrix(size,
                                      seed=seed + 1 if seed is not None else None)
    gauge_transformation = unitary_1 @ diagonal_matrix @ unitary_2.conj().T
    inverse_gauge_transformation = unitary_2 @ np.diag(1 / diagonal_values) @ unitary_1.conj().T
    return gauge_transformation, inverse_gauge_transformation
