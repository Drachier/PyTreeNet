"""
Tests for the random_matrices module.
"""
from __future__ import annotations
import unittest

import numpy as np
import numpy.testing as npt

from pytreenet.random.random_matrices import (random_gauge_transformation,
                                              DiagonalGaugeGenerationMethod)

class TestRandomGaugeTransformation(unittest.TestCase):
    """
    Test cases for the random_gauge_transformation function.
    """

    def setUp(self):
        """
        Set up test fixtures.
        """
        self.sizes = [2, 3, 4]
        self.condition_numbers = [1, 10, 100]

    def _test_diagonal_generation_method(self,
                                         diagonal_generation_method: DiagonalGaugeGenerationMethod):
        """
        Helper method to test a diagonal generation method.

        Args:
            diagonal_generation_method: The diagonal generation method to test.
        """
        for size in self.sizes:
            for condition_number in self.condition_numbers:
                with self.subTest(size=size, condition_number=condition_number):
                    matrix, inverse = random_gauge_transformation(
                        size=size,
                        condition_number=condition_number,
                        largest_singular_value=1.0,
                        diagonal_generation_method=diagonal_generation_method,
                        seed=42
                    )
                    # Check if the product of the matrix and its inverse is close to identity
                    identity = matrix @ inverse
                    npt.assert_allclose(identity, np.eye(size), rtol=1e-5, atol=1e-8)

    def test_linear(self):
        """
        Test the random_gauge_transformation function for the LINEAR diagonal generation method.
        """
        self._test_diagonal_generation_method(DiagonalGaugeGenerationMethod.LINEAR)

    def test_fixed(self):
        """
        Test the random_gauge_transformation function for the FIXED diagonal generation method.
        """
        self._test_diagonal_generation_method(DiagonalGaugeGenerationMethod.FIXED)

    def test_geometric(self):
        """
        Test the random_gauge_transformation function for the GEOMETRIC diagonal generation method.
        """
        self._test_diagonal_generation_method(DiagonalGaugeGenerationMethod.GEOMETRIC)

    def test_random(self):
        """
        Test the random_gauge_transformation function for the RANDOM diagonal generation method.
        """
        self._test_diagonal_generation_method(DiagonalGaugeGenerationMethod.RANDOM)

    def test_negative_size_raises_valueerror(self):
        """
        Test that a negative size raises a ValueError.
        """
        with self.assertRaises(ValueError):
            random_gauge_transformation(size=-1)

    def test_zero_size_raises_valueerror(self):
        """
        Test that a zero size raises a ValueError.
        """
        with self.assertRaises(ValueError):
            random_gauge_transformation(size=0)

    def test_negative_condition_number_raises_valueerror(self):
        """
        Test that a negative condition_number raises a ValueError.
        """
        with self.assertRaises(ValueError):
            random_gauge_transformation(condition_number=-1)

    def test_zero_condition_number_raises_valueerror(self):
        """
        Test that a zero condition_number raises a ValueError.
        """
        with self.assertRaises(ValueError):
            random_gauge_transformation(condition_number=0)

    def test_negative_largest_singular_value_raises_valueerror(self):
        """
        Test that a negative largest_singular_value raises a ValueError.
        """
        with self.assertRaises(ValueError):
            random_gauge_transformation(largest_singular_value=-1)

    def test_zero_largest_singular_value_raises_valueerror(self):
        """
        Test that a zero largest_singular_value raises a ValueError.
        """
        with self.assertRaises(ValueError):
            random_gauge_transformation(largest_singular_value=0)


if __name__ == "__main__":
    unittest.main()