"""
This module provides unittests for the sketching and stack-sketching based
TTNO application.
"""
import unittest
from copy import deepcopy

import numpy.testing as npt

from pytreenet.random.random_ttns_and_ttno import (small_ttns_and_ttno,
                                                   big_ttns_and_ttno,
                                                   RandomTTNSMode)
from pytreenet.random.random_special_ttns import (random_ftps,
                                                  random_binary_state,
                                                  random_mps,
                                                  random_tstar_state)
from pytreenet.random.random_special_ttno import (random_ftpo,
                                                  random_binary_operator,
                                                  random_mpo,
                                                  random_tstar_operator)
from pytreenet.util.tensor_splitting import SVDParameters

from pytreenet.ttns.ttns_ttno.src import (sketch_ttns_ttno_application,
                                          sketch_linear_combination,
                                          sketch_addition,
                                          StackSketchTTNOApplication)


class TestSketchingApproachRandomTTN(unittest.TestCase):
    """
    Test the sketching approach for random TTNs.
    """

    def test_small_ttn(self):
        """
        Test the sketching approach for a small TTN.
        """
        ttns, ttno = small_ttns_and_ttno()
        result = sketch_ttns_ttno_application(ttns,
                                             ttno,
                                             desired_dimension=4,
                                             seed=42)
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_small_ttn(self):
        """
        Test the sketching approach for a linear combination of small TTNs.
        """
        ttns1, ttno1 = small_ttns_and_ttno()
        ttns2, ttno2 = small_ttns_and_ttno()
        ttns3, ttno3 = small_ttns_and_ttno()
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_linear_combination([ttns1, ttns2, ttns3],
                                         [ttno1, ttno2, ttno3],
                                         desired_dimension=4,
                                         seed=42)
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_small_ttn(self):
        """
        Test the addition case of the sketching approach for a small TTN.
        """
        ttns1 = small_ttns_and_ttno()[0]
        ttns2 = small_ttns_and_ttno()[0]
        ttns3 = small_ttns_and_ttno()[0]
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_addition([ttns1,
                                 ttns2,
                                 ttns3
                                 ],
                                desired_dimension=4,
                                seed=42)
        found = found.to_vector()[0]
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_big_ttn(self):
        """
        Test the sketching approach for a bigger TTN.
        """
        ttns, ttno = big_ttns_and_ttno()
        result = sketch_ttns_ttno_application(ttns,
                                             ttno,
                                             desired_dimension=8,
                                             seed=42)
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_big_ttn(self):
        """
        Test the sketching approach for a linear combination of bigger TTNs.
        """
        ttns1, ttno1 = big_ttns_and_ttno(mode=RandomTTNSMode.DIFFVIRT)
        ttns2, ttno2 = big_ttns_and_ttno()
        ttns3, ttno3 = big_ttns_and_ttno()
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_linear_combination([ttns1, ttns2, ttns3],
                                         [ttno1, ttno2, ttno3],
                                         desired_dimension=8,
                                         seed=42)
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_big_ttn(self):
        """
        Test the addition case of the sketching approach for a bigger TTN.
        """
        ttns1 = big_ttns_and_ttno(mode=RandomTTNSMode.DIFFVIRT)[0]
        ttns2 = big_ttns_and_ttno()[0]
        ttns3 = big_ttns_and_ttno()[0]
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_addition([ttns1,
                                 ttns2,
                                 ttns3
                                 ],
                                desired_dimension=8,
                                seed=42)
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)


class TestSketchingApproachSpecialTTN(unittest.TestCase):
    """
    Test the sketching approach for special TTNs.
    """

    def test_mps(self):
        """
        Test the sketching approach for an MPS.
        """
        ttns = random_mps(7, 3, 20, seed=42)
        ttno = random_mpo(7, 3, 15, seed=24)
        result = sketch_ttns_ttno_application(ttns,
                                             ttno,
                                             desired_dimension=50,
                                             seed=42)
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_mps(self):
        """
        Test the addition case of the sketching approach for an MPS.
        """
        ttns1 = random_mps(7, 3, 20, seed=42)
        ttns2 = random_mps(7, 3, 25, seed=43)
        ttns3 = random_mps(7, 3, 15, seed=44)
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_addition([ttns1,
                                 ttns2,
                                 ttns3
                                 ],
                                desired_dimension=50,
                                seed=42)
        found = found.to_vector()[0]
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_mps(self):
        """
        Test the sketching approach for a linear combination of MPS.
        """
        ttns1, ttno1 = random_mps(7, 3, 20, seed=42), random_mpo(7, 3, 15, seed=24)
        ttns2, ttno2 = random_mps(7, 3, 25, seed=43), random_mpo(7, 3, 20, seed=25)
        ttns3, ttno3 = random_mps(7, 3, 15, seed=44), random_mpo(7, 3, 10, seed=26)
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_linear_combination([ttns1, ttns2, ttns3],
                                         [ttno1, ttno2, ttno3],
                                         desired_dimension=50,
                                         seed=42)
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_binary_state(self):
        """
        Test the sketching approach for a binary TTN state.
        """
        ttns = random_binary_state(3, 2, 10, seed=42)
        ttno = random_binary_operator(3, 2, 7, seed=24)
        result = sketch_ttns_ttno_application(ttns,
                                             ttno,
                                             desired_dimension=10,
                                             seed=42)
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_binary_state(self):
        """
        Test the addition case of the sketching approach for a binary TTN state.
        """
        ttns1 = random_binary_state(3, 2, 10, seed=42)
        ttns2 = random_binary_state(3, 2, 5, seed=43)
        ttns3 = random_binary_state(3, 2, 6, seed=44)
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_addition([ttns1,
                                 ttns2,
                                 ttns3
                                 ],
                                desired_dimension=10,
                                seed=42)
        found = found.to_vector()[0]
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_binary_state(self):
        """
        Test the sketching approach for a linear combination of binary TTN states.
        """
        ttns1, ttno1 = random_binary_state(3, 2, 10, seed=42), random_binary_operator(3, 2, 7, seed=24)
        ttns2, ttno2 = random_binary_state(3, 2, 5, seed=43), random_binary_operator(3, 2, 4, seed=25)
        ttns3, ttno3 = random_binary_state(3, 2, 6, seed=44), random_binary_operator(3, 2, 5, seed=26)
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_linear_combination([ttns1, ttns2, ttns3],
                                         [ttno1, ttno2, ttno3],
                                         desired_dimension=10,
                                         seed=42)
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_tstar_state(self):
        """
        Test the sketching approach for a T* state.
        """
        ttns = random_tstar_state(3, 2, 11, seed=42)
        ttno = random_tstar_operator(3, 2, 9, seed=24)
        result = sketch_ttns_ttno_application(ttns,
                                             ttno,
                                             desired_dimension=11,
                                             seed=42)
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_tstar_state(self):
        """
        Test the sketching approach for a linear combination of T* states.
        """
        ttns1, ttno1 = random_tstar_state(3, 2, 15, seed=42), random_tstar_operator(3, 2, 10, seed=24)
        ttns2, ttno2 = random_tstar_state(3, 2, 11, seed=43), random_tstar_operator(3, 2, 7, seed=25)
        ttns3, ttno3 = random_tstar_state(3, 2, 8, seed=44), random_tstar_operator(3, 2, 5, seed=26)
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_linear_combination([ttns1, ttns2, ttns3],
                                         [ttno1, ttno2, ttno3],
                                         desired_dimension=15,
                                         seed=42)
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_tstar_state(self):
        """
        Test the addition case of the sketching approach for a T* state.
        """
        ttns1 = random_tstar_state(3, 2, 15, seed=42)
        ttns2 = random_tstar_state(3, 2, 11, seed=43)
        ttns3 = random_tstar_state(3, 2, 8, seed=44)
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_addition([ttns1,
                                 ttns2,
                                 ttns3
                                 ],
                                desired_dimension=15,
                                seed=42)
        found = found.to_vector()[0]
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_ftps(self):
        """
        Test the sketching approach for a FTPS.
        """
        ttns = random_ftps(3, 2, 10, seed=42)
        ttno = random_ftpo(3, 2, 7, seed=24)
        result = sketch_ttns_ttno_application(ttns,
                                             ttno,
                                             desired_dimension=20,
                                             seed=42)
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_ftps(self):
        """
        Test the sketching approach for a linear combination of FTPS.
        """
        ttns1, ttno1 = random_ftps(3, 2, 10, seed=42), random_ftpo(3, 2, 7, seed=24)
        ttns2, ttno2 = random_ftps(3, 2, 5, seed=43), random_ftpo(3, 2, 4, seed=25)
        ttns3, ttno3 = random_ftps(3, 2, 6, seed=44), random_ftpo(3, 2, 5, seed=26)
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_linear_combination([ttns1, ttns2, ttns3],
                                         [ttno1, ttno2, ttno3],
                                         desired_dimension=20,
                                         seed=42)
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_ftps(self):
        """
        Test the addition case of the sketching approach for a FTPS.
        """
        ttns1 = random_ftps(3, 2, 5, seed=42)
        ttns2 = random_ftps(3, 2, 8, seed=43)
        ttns3 = random_ftps(3, 2, 10, seed=44)
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        found = sketch_addition([ttns1,
                                 ttns2,
                                 ttns3
                                 ],
                                desired_dimension=10,
                                seed=42)
        found = found.to_vector()[0]
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)


class TestStackSketchApproachRandomTTN(unittest.TestCase):
    """
    Test the stack-sketching approach for random TTNs.
    """

    def test_small_ttn(self):
        """
        Test the stack-sketching approach for a small TTN.
        """
        ttns, ttno = small_ttns_and_ttno()
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=4,
                                          sketch_bond_dimension=1,
                                          seed=42)
        result = appl()
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        npt.assert_array_almost_equal(found, ref)

    def test_small_ttn_balanced(self):
        """
        Test the stack-sketching approach for a small TTN with balanced
        copy and sketch dimensions.
        """
        ttns, ttno = small_ttns_and_ttno()
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=2,
                                          sketch_bond_dimension=2,
                                          seed=42)
        result = appl()
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        npt.assert_array_almost_equal(found, ref)

    def test_small_ttn_sketch_only(self):
        """
        Test the stack-sketching approach for a small TTN with copy dimension 1
        (equivalent to pure sketching).
        """
        ttns, ttno = small_ttns_and_ttno()
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=1,
                                          sketch_bond_dimension=4,
                                          seed=42)
        result = appl()
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_small_ttn(self):
        """
        Test the stack-sketching approach for a linear combination of small TTNs.
        """
        ttns1, ttno1 = small_ttns_and_ttno()
        ttns2, ttno2 = small_ttns_and_ttno()
        ttns3, ttno3 = small_ttns_and_ttno()
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        appl = StackSketchTTNOApplication([ttns1, ttns2, ttns3],
                                          ttnos=[ttno1, ttno2, ttno3],
                                          copy_dimension=4,
                                          sketch_bond_dimension=1,
                                          seed=42)
        found = appl()
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_small_ttn(self):
        """
        Test the addition case of the stack-sketching approach for a small TTN.
        """
        ttns1 = small_ttns_and_ttno()[0]
        ttns2 = small_ttns_and_ttno()[0]
        ttns3 = small_ttns_and_ttno()[0]
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        appl = StackSketchTTNOApplication([ttns1, ttns2, ttns3],
                                          copy_dimension=4,
                                          sketch_bond_dimension=1,
                                          seed=42)
        found = appl()
        found = found.to_vector()[0]
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_big_ttn(self):
        """
        Test the stack-sketching approach for a bigger TTN.
        """
        ttns, ttno = big_ttns_and_ttno()
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=8,
                                          sketch_bond_dimension=1,
                                          seed=42)
        result = appl()
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        npt.assert_array_almost_equal(found, ref)

    def test_big_ttn_balanced(self):
        """
        Test the stack-sketching approach for a bigger TTN with balanced
        copy and sketch dimensions.
        """
        ttns, ttno = big_ttns_and_ttno()
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=4,
                                          sketch_bond_dimension=2,
                                          seed=42)
        result = appl()
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_big_ttn(self):
        """
        Test the stack-sketching approach for a linear combination of bigger TTNs.
        """
        ttns1, ttno1 = big_ttns_and_ttno(mode=RandomTTNSMode.DIFFVIRT)
        ttns2, ttno2 = big_ttns_and_ttno()
        ttns3, ttno3 = big_ttns_and_ttno()
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        appl = StackSketchTTNOApplication([ttns1, ttns2, ttns3],
                                          ttnos=[ttno1, ttno2, ttno3],
                                          copy_dimension=8,
                                          sketch_bond_dimension=1,
                                          seed=42)
        found = appl()
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_big_ttn(self):
        """
        Test the addition case of the stack-sketching approach for a bigger TTN.
        """
        ttns1 = big_ttns_and_ttno(mode=RandomTTNSMode.DIFFVIRT)[0]
        ttns2 = big_ttns_and_ttno()[0]
        ttns3 = big_ttns_and_ttno()[0]
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        appl = StackSketchTTNOApplication([ttns1, ttns2, ttns3],
                                          copy_dimension=8,
                                          sketch_bond_dimension=1,
                                          seed=42)
        found = appl()
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)


class TestStackSketchApproachSpecialTTN(unittest.TestCase):
    """
    Test the stack-sketching approach for special TTNs.
    """

    def test_mps(self):
        """
        Test the stack-sketching approach for an MPS.
        """
        ttns = random_mps(7, 3, 20, seed=42)
        ttno = random_mpo(7, 3, 15, seed=24)
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=1,
                                          sketch_bond_dimension=50,
                                          seed=42)
        result = appl()
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_binary_state(self):
        """
        Test the stack-sketching approach for a binary TTN state.
        """
        ttns = random_binary_state(3, 2, 10, seed=42)
        ttno = random_binary_operator(3, 2, 7, seed=24)
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=10,
                                          sketch_bond_dimension=1,
                                          seed=42)
        result = appl()
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_tstar_state(self):
        """
        Test the stack-sketching approach for a T* state.
        """
        ttns = random_tstar_state(3, 2, 11, seed=42)
        ttno = random_tstar_operator(3, 2, 9, seed=24)
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=11,
                                          sketch_bond_dimension=1,
                                          seed=42)
        result = appl()
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_ftps(self):
        """
        Test the stack-sketching approach for a FTPS.
        """
        ttns = random_ftps(3, 2, 10, seed=42)
        ttno = random_ftpo(3, 2, 7, seed=24)
        appl = StackSketchTTNOApplication(ttns,
                                          ttnos=ttno,
                                          copy_dimension=1,
                                          sketch_bond_dimension=20,
                                          seed=42)
        result = appl()
        # Reference tensors
        state, order_state = ttns.to_vector()
        op, order_op = ttno.as_matrix()
        ref = op @ state
        found, order = result.to_vector()
        found = found / (found.T.conj() @ found)
        ref = ref / (ref.T.conj() @ ref)
        npt.assert_array_almost_equal(found, ref)

    def test_addition_mps(self):
        """
        Test the addition case of the stack-sketching approach for an MPS.
        """
        ttns1 = random_mps(7, 3, 20, seed=42)
        ttns2 = random_mps(7, 3, 25, seed=43)
        ttns3 = random_mps(7, 3, 15, seed=44)
        ref = deepcopy(ttns1).to_vector()[0]
        ref += deepcopy(ttns2).to_vector()[0]
        ref += deepcopy(ttns3).to_vector()[0]
        ref = ref / (ref.T.conj() @ ref)
        appl = StackSketchTTNOApplication([ttns1, ttns2, ttns3],
                                          copy_dimension=1,
                                          sketch_bond_dimension=50,
                                          seed=42)
        found = appl()
        found = found.to_vector()[0]
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)

    def test_linear_combination_mps(self):
        """
        Test the stack-sketching approach for a linear combination of MPS.
        """
        ttns1, ttno1 = random_mps(7, 3, 20, seed=42), random_mpo(7, 3, 15, seed=24)
        ttns2, ttno2 = random_mps(7, 3, 25, seed=43), random_mpo(7, 3, 20, seed=25)
        ttns3, ttno3 = random_mps(7, 3, 15, seed=44), random_mpo(7, 3, 10, seed=26)
        ref = [deepcopy(ttno1).as_matrix()[0] @ deepcopy(ttns1).to_vector()[0],
               deepcopy(ttno2).as_matrix()[0] @ deepcopy(ttns2).to_vector()[0],
               deepcopy(ttno3).as_matrix()[0] @ deepcopy(ttns3).to_vector()[0]
              ]
        ref = sum(ref)
        ref = ref / (ref.T.conj() @ ref)
        appl = StackSketchTTNOApplication([ttns1, ttns2, ttns3],
                                          ttnos=[ttno1, ttno2, ttno3],
                                          copy_dimension=1,
                                          sketch_bond_dimension=50,
                                          seed=42)
        found = appl()
        found, order = found.to_vector()
        found = found / (found.T.conj() @ found)
        npt.assert_array_almost_equal(found, ref)
