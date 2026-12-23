"""
Author: Jasper Bussemaker <jasper.bussemaker@dlr.de>
"""

import itertools
import unittest

import numpy as np
from smt.sampling_methods import LHS

from smt_design_space_ext import (
    HAS_ADSG,
    HAS_CONFIG_SPACE,
    BaseDesignSpace,
    CategoricalVariable,
    FloatVariable,
    IntegerVariable,
    OrdinalVariable,
)

if HAS_CONFIG_SPACE:
    from smt_design_space_ext import ConfigSpaceDesignSpaceImpl
if HAS_ADSG:
    from smt_design_space_ext import AdsgDesignSpaceImpl


class Test(unittest.TestCase):
    def test_design_variables(self):
        with self.assertRaises(ValueError):
            FloatVariable(1, 0)

        float_var = FloatVariable(0, 1)
        self.assertEqual(float_var.lower, 0)
        self.assertEqual(float_var.upper, 1)
        self.assertEqual(float_var.get_limits(), (0, 1))
        self.assertTrue(str(float_var))
        self.assertTrue(repr(float_var))
        self.assertEqual("FloatVariable", float_var.get_typename())

        with self.assertRaises(ValueError):
            IntegerVariable(1, 0)

        int_var = IntegerVariable(0, 1)
        self.assertEqual(int_var.lower, 0)
        self.assertEqual(int_var.upper, 1)
        self.assertEqual(int_var.get_limits(), (0, 1))
        self.assertTrue(str(int_var))
        self.assertTrue(repr(int_var))
        self.assertEqual("IntegerVariable", int_var.get_typename())

        with self.assertRaises(ValueError):
            OrdinalVariable([])
        with self.assertRaises(ValueError):
            OrdinalVariable(["1"])

        ord_var = OrdinalVariable(["A", "B", "C"])
        self.assertEqual(ord_var.values, ["A", "B", "C"])
        self.assertEqual(ord_var.get_limits(), ["0", "1", "2"])
        self.assertEqual(ord_var.lower, 0)
        self.assertEqual(ord_var.upper, 2)
        self.assertTrue(str(ord_var))
        self.assertTrue(repr(ord_var))
        self.assertEqual("OrdinalVariable", ord_var.get_typename())

        with self.assertRaises(ValueError):
            CategoricalVariable([])
        with self.assertRaises(ValueError):
            CategoricalVariable(["A"])

        cat_var = CategoricalVariable(["A", "B", "C"])
        self.assertEqual(cat_var.values, ["A", "B", "C"])
        self.assertEqual(cat_var.get_limits(), ["A", "B", "C"])
        self.assertEqual(cat_var.lower, 0)
        self.assertEqual(cat_var.upper, 2)
        self.assertTrue(str(cat_var))
        self.assertTrue(repr(cat_var))
        self.assertEqual("CategoricalVariable", cat_var.get_typename())

    def test_rounding(self):
        ds = BaseDesignSpace(
            [
                IntegerVariable(0, 5),
                IntegerVariable(-1, 1),
                IntegerVariable(2, 4),
            ]
        )

        x = np.array(
            list(
                itertools.product(
                    np.linspace(0, 5, 20), np.linspace(-1, 1, 20), np.linspace(2, 4, 20)
                )
            )
        )
        for i, dv in enumerate(ds.design_variables):
            self.assertIsInstance(dv, IntegerVariable)
            x[:, i] = ds._round_equally_distributed(x[:, i], dv.lower, dv.upper)

        x1, x1_counts = np.unique(x[:, 0], return_counts=True)
        self.assertTrue(np.all(x1 == [0, 1, 2, 3, 4, 5]))
        x1_counts = x1_counts / np.sum(x1_counts)
        self.assertTrue(np.all(np.abs(x1_counts - np.mean(x1_counts)) <= 0.05))

        x2, x2_counts = np.unique(x[:, 1], return_counts=True)
        self.assertTrue(np.all(x2 == [-1, 0, 1]))
        x2_counts = x2_counts / np.sum(x2_counts)
        self.assertTrue(np.all(np.abs(x2_counts - np.mean(x2_counts)) <= 0.05))

        x3, x3_counts = np.unique(x[:, 2], return_counts=True)
        self.assertTrue(np.all(x3 == [2, 3, 4]))
        x3_counts = x3_counts / np.sum(x3_counts)
        self.assertTrue(np.all(np.abs(x3_counts - np.mean(x3_counts)) <= 0.05))

    def test_base_design_space(self):
        ds = BaseDesignSpace(
            [
                CategoricalVariable(["A", "B"]),
                IntegerVariable(0, 3),
                FloatVariable(-0.5, 0.5),
            ]
        )
        self.assertEqual(ds.get_x_limits(), [["A", "B"], (0, 3), (-0.5, 0.5)])
        self.assertTrue(np.all(ds.get_num_bounds() == [[0, 1], [0, 3], [-0.5, 0.5]]))
        self.assertTrue(
            np.all(
                ds.get_unfolded_num_bounds() == [[0, 1], [0, 1], [0, 3], [-0.5, 0.5]]
            )
        )

        x = np.array(
            [
                [0, 0, 0],
                [1, 2, 0.5],
                [0, 3, 0.5],
            ]
        )
        is_acting = np.array(
            [
                [True, True, False],
                [True, False, True],
                [False, True, True],
            ]
        )

        x_unfolded, is_acting_unfolded, is_cat_unfolded = ds.unfold_x(x, is_acting)
        self.assertTrue(
            np.all(
                x_unfolded
                == [
                    [1, 0, 0, 0],
                    [0, 1, 2, 0.5],
                    [1, 0, 3, 0.5],
                ]
            )
        )
        self.assertEqual(is_acting_unfolded.dtype, bool)
        np.testing.assert_array_equal(
            is_acting_unfolded,
            [
                [True, True, True, False],
                [True, True, False, True],
                [False, False, True, True],
            ],
        )
        self.assertEqual(is_cat_unfolded.dtype, bool)

        np.testing.assert_array_equal(is_cat_unfolded, [True, True, False, False])

        x_folded, is_acting_folded = ds.fold_x(x_unfolded, is_acting_unfolded)
        np.testing.assert_array_equal(x_folded, x)
        np.testing.assert_array_equal(is_acting_folded, is_acting)

        x_unfold_mask, is_act_unfold_mask, _ = ds.unfold_x(
            x, is_acting, fold_mask=np.array([False] * 3)
        )
        np.testing.assert_array_equal(x_unfold_mask, x)
        np.testing.assert_array_equal(is_act_unfold_mask, is_acting)

        x_fold_mask, is_act_fold_mask = ds.fold_x(
            x, is_acting, fold_mask=np.array([False] * 3)
        )
        np.testing.assert_array_equal(x_fold_mask, x)

        np.testing.assert_array_equal(is_act_fold_mask, is_acting)

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_create_design_space(self):
        ConfigSpaceDesignSpaceImpl([FloatVariable(0, 1)])

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_design_space(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B", "C"]),
                OrdinalVariable(["0", "1"]),
                IntegerVariable(-1, 2),
                FloatVariable(0.5, 1.5),
            ],
            seed=42,
        )
        self.assertEqual(len(ds.design_variables), 4)
        if HAS_CONFIG_SPACE:
            self.assertEqual(len(list(ds._cs.values())), 4)
        self.assertTrue(np.all(~ds.is_conditionally_acting))
        if HAS_CONFIG_SPACE:
            x, is_acting = ds.sample_valid_x(3, seed=42)
            self.assertEqual(x.shape, (3, 4))
            np.testing.assert_allclose(
                x,
                np.array(
                    [
                        [0.0, 1.0, 0.0, 0.86983110],
                        [0.0, 1.0, 0.0, 1.08229280],
                        [1.0, 1.0, -1.0, 1.07942356],
                    ]
                ),
                atol=1e-6,
            )
        else:
            ds.sample_valid_x(3, seed=42)
            x = np.array(
                [
                    [1, 0, 0, 0.834],
                    [2, 0, -1, 0.6434],
                    [2, 0, 0, 1.151],
                ]
            )
            x, is_acting = ds.correct_get_acting(x)

        self.assertEqual(x.shape, (3, 4))
        self.assertEqual(is_acting.shape, x.shape)

        self.assertEqual(ds.decode_values(x, i_dv=0), ["A", "A", "B"])
        self.assertEqual(ds.decode_values(x, i_dv=1), ["1", "1", "1"])
        self.assertEqual(ds.decode_values(np.array([0, 1, 2]), i_dv=0), ["A", "B", "C"])
        self.assertEqual(ds.decode_values(np.array([0, 1]), i_dv=1), ["0", "1"])

        self.assertEqual(ds.decode_values(x[0, :]), ["A", "1", 0, x[0, 3]])
        self.assertEqual(ds.decode_values(x[[0], :]), [["A", "1", 0, x[0, 3]]])
        self.assertEqual(
            ds.decode_values(x),
            [
                ["A", "1", 0, x[0, 3]],
                ["A", "1", 0, x[1, 3]],
                ["B", "1", -1, x[2, 3]],
            ],
        )

        x_corr, is_act_corr = ds.correct_get_acting(x)
        self.assertTrue(np.all(x_corr == x))
        self.assertTrue(np.all(is_act_corr == is_acting))

        x_sampled_externally = LHS(
            xlimits=ds.get_unfolded_num_bounds(), criterion="ese", seed=42
        )(3)
        x_corr, is_acting_corr = ds.correct_get_acting(x_sampled_externally)
        x_corr, is_acting_corr = ds.fold_x(x_corr, is_acting_corr)
        np.testing.assert_allclose(
            x_corr,
            np.array(
                [
                    [1.0, 0.0, -1.0, 1.14225500],
                    [0.0, 0.0, 2.0, 0.82520745],
                    [2.0, 1.0, 0.0, 1.18793909],
                ]
            ),
            atol=1e-6,
        )
        self.assertTrue(np.all(is_acting_corr))

        x_unfolded, _ = ds.sample_valid_x(3, unfolded=True, seed=42)
        self.assertEqual(x_unfolded.shape, (3, 6))
        if HAS_CONFIG_SPACE:
            np.testing.assert_allclose(
                x_unfolded,
                np.array(
                    [
                        [1.0, 0.0, 0.0, 1.0, 0.0, 0.86983110],
                        [1.0, 0.0, 0.0, 1.0, 0.0, 1.08229280],
                        [0.0, 1.0, 0.0, 1.0, -1.0, 1.07942356],
                    ]
                ),
                atol=1e-6,
            )

        self.assertTrue(str(ds))
        self.assertTrue(repr(ds))

        ds.correct_get_acting(np.array([[0, 0, 0, 1.6]]))

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_folding_mask(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B", "C"]),
                CategoricalVariable(["A", "B", "C"]),
            ]
        )
        x = np.array([[1, 2]])
        is_act = np.array([[True, False]])

        self.assertEqual(ds._get_n_dim_unfolded(), 6)

        x_unfolded, is_act_unfolded, _ = ds.unfold_x(x, is_act, np.array([True, False]))
        self.assertTrue(np.all(x_unfolded == np.array([[0, 1, 0, 2]])))
        self.assertTrue(
            np.all(is_act_unfolded == np.array([[True, True, True, False]]))
        )

        x_folded, is_act_folded = ds.fold_x(
            x_unfolded, is_act_unfolded, np.array([True, False])
        )
        self.assertTrue(np.all(x_folded == x))
        self.assertTrue(np.all(is_act_folded == is_act))

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_float_design_space(self):
        ds = ConfigSpaceDesignSpaceImpl([(0, 1), (0.5, 2.5), (-0.4, 10)])
        assert ds.n_dv == 3
        assert all(isinstance(dv, FloatVariable) for dv in ds.design_variables)
        assert np.all(ds.get_num_bounds() == np.array([[0, 1], [0.5, 2.5], [-0.4, 10]]))

        ds = ConfigSpaceDesignSpaceImpl([[0, 1], [0.5, 2.5], [-0.4, 10]])
        assert ds.n_dv == 3
        assert all(isinstance(dv, FloatVariable) for dv in ds.design_variables)
        assert np.all(ds.get_num_bounds() == np.array([[0, 1], [0.5, 2.5], [-0.4, 10]]))

        ds = ConfigSpaceDesignSpaceImpl(np.array([[0, 1], [0.5, 2.5], [-0.4, 10]]))
        assert ds.n_dv == 3
        assert all(isinstance(dv, FloatVariable) for dv in ds.design_variables)
        assert np.all(ds.get_num_bounds() == np.array([[0, 1], [0.5, 2.5], [-0.4, 10]]))

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_design_space_hierarchical(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B", "C"]),  # x0
                CategoricalVariable(["E", "F"]),  # x1
                IntegerVariable(0, 1),  # x2
                FloatVariable(0.1, 1),  # x3
            ],
            seed=42,
        )
        ds.declare_decreed_var(
            decreed_var=3, meta_var=0, meta_value="A"
        )  # Activate x3 if x0 == A

        x_cartesian = np.array(
            list(itertools.product([0, 1, 2], [0, 1], [0, 1], [0.25, 0.75]))
        )
        self.assertEqual(x_cartesian.shape, (24, 4))

        self.assertTrue(
            np.all(ds.is_conditionally_acting == [False, False, False, True])
        )

        x, is_acting = ds.correct_get_acting(x_cartesian)
        _, is_unique = np.unique(x, axis=0, return_index=True)
        self.assertEqual(len(is_unique), 16)
        np.testing.assert_allclose(
            x[is_unique, :],
            np.array(
                [
                    [0, 0, 0, 0.25],
                    [0, 0, 0, 0.75],
                    [0, 0, 1, 0.25],
                    [0, 0, 1, 0.75],
                    [0, 1, 0, 0.25],
                    [0, 1, 0, 0.75],
                    [0, 1, 1, 0.25],
                    [0, 1, 1, 0.75],
                    [1, 0, 0, 0.55],
                    [1, 0, 1, 0.55],
                    [1, 1, 0, 0.55],
                    [1, 1, 1, 0.55],
                    [2, 0, 0, 0.55],
                    [2, 0, 1, 0.55],
                    [2, 1, 0, 0.55],
                    [2, 1, 1, 0.55],
                ]
            ),
        )
        np.testing.assert_array_equal(
            is_acting[is_unique, :],
            np.array(
                [
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                ]
            ),
        )

        x_sampled, is_acting_sampled = ds.sample_valid_x(100, seed=42)
        assert x_sampled.shape == (100, 4)
        x_sampled[is_acting_sampled[:, 3], 3] = np.round(
            x_sampled[is_acting_sampled[:, 3], 3], 4
        )

        x_corr, is_acting_corr = ds.correct_get_acting(x_sampled)
        self.assertTrue(np.sum(np.abs(x_corr - x_sampled)) < 1e-12)
        self.assertTrue(np.all(is_acting_corr == is_acting_sampled))

        seen_x = set()
        seen_is_acting = set()
        for i, xi in enumerate(x_sampled):
            seen_x.add(tuple(xi))
            seen_is_acting.add(tuple(is_acting_sampled[i, :]))
        assert len(seen_x) == 43
        assert len(seen_is_acting) == 2

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_design_space_hierarchical_config_space(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B", "Cc"]),  # x0
                CategoricalVariable(["E", "F"]),  # x1
                IntegerVariable(0, 1),  # x2
                FloatVariable(0, 1),  # x3
            ],
            seed=42,
        )
        ds.declare_decreed_var(
            decreed_var=3, meta_var=0, meta_value="A"
        )  # Activate x3 if x0 == A
        ds.add_value_constraint(
            var1=0, value1=["Cc"], var2=1, value2="F"
        )  # Prevent a == C and b == F

        x_cartesian = np.array(
            list(itertools.product([0, 1, 2], [0, 1], [0, 1], [0.25, 0.75]))
        )
        self.assertEqual(x_cartesian.shape, (24, 4))

        self.assertTrue(
            np.all(ds.is_conditionally_acting == [False, False, False, True])
        )

        x, is_acting = ds.correct_get_acting(x_cartesian)
        _, is_unique = np.unique(x, axis=0, return_index=True)
        self.assertEqual(len(is_unique), 14)
        np.testing.assert_array_equal(
            x[is_unique, :],
            np.array(
                [
                    [0, 0, 0, 0.25],
                    [0, 0, 0, 0.75],
                    [0, 0, 1, 0.25],
                    [0, 0, 1, 0.75],
                    [0, 1, 0, 0.25],
                    [0, 1, 0, 0.75],
                    [0, 1, 1, 0.25],
                    [0, 1, 1, 0.75],
                    [1, 0, 0, 0.5],
                    [1, 0, 1, 0.5],
                    [1, 1, 0, 0.5],
                    [1, 1, 1, 0.5],
                    [2, 0, 0, 0.5],
                    [2, 0, 1, 0.5],
                ]
            ),
        )
        np.testing.assert_array_equal(
            is_acting[is_unique, :],
            np.array(
                [
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                    [True, True, True, False],
                ]
            ),
        )

        x_sampled, is_acting_sampled = ds.sample_valid_x(100, seed=42)
        assert x_sampled.shape == (100, 4)
        x_sampled[is_acting_sampled[:, 3], 3] = np.round(
            x_sampled[is_acting_sampled[:, 3], 3]
        )

        x_corr, is_acting_corr = ds.correct_get_acting(x_sampled)
        self.assertTrue(np.all(x_corr == x_sampled))
        self.assertTrue(np.all(is_acting_corr == is_acting_sampled))

        seen_x = set()
        seen_is_acting = set()
        for i, xi in enumerate(x_sampled):
            seen_x.add(tuple(xi))
            seen_is_acting.add(tuple(is_acting_sampled[i, :]))
        assert len(seen_x) == 14
        assert len(seen_is_acting) == 2

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_design_space_continuous(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                FloatVariable(0, 1),  # x0
                FloatVariable(0, 1),  # x1
                FloatVariable(0, 1),  # x2
            ],
            seed=42,
        )
        ds.add_value_constraint(
            var1=0, value1="<", var2=1, value2=">"
        )  # Prevent x0 < x1
        ds.add_value_constraint(
            var1=1, value1="<", var2=2, value2=">"
        )  # Prevent x1 < x2

        # correct_get_acting
        x_sampled, _ = ds.sample_valid_x(100, seed=42)
        self.assertTrue(np.min(x_sampled[:, 0] - x_sampled[:, 1]) > 0)
        self.assertTrue(np.min(x_sampled[:, 1] - x_sampled[:, 2]) > 0)
        ds = ConfigSpaceDesignSpaceImpl(
            [
                IntegerVariable(0, 2),  # x0
                FloatVariable(0, 2),  # x1
                IntegerVariable(0, 2),  # x2
            ],
            seed=42,
        )
        ds.add_value_constraint(
            var1=0, value1="<", var2=1, value2=">"
        )  # Prevent x0 < x1
        ds.add_value_constraint(
            var1=1, value1="<", var2=2, value2=">"
        )  # Prevent x0 < x1

        # correct_get_acting
        x_sampled, _ = ds.sample_valid_x(100, seed=42)
        self.assertTrue(np.min(x_sampled[:, 0] - x_sampled[:, 1]) > 0)
        self.assertTrue(np.min(x_sampled[:, 1] - x_sampled[:, 2]) > 0)

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_check_conditionally_acting(self):
        class WrongDesignSpace(ConfigSpaceDesignSpaceImpl):
            def _is_conditionally_acting(self) -> np.ndarray:
                return np.zeros((self.n_dv,), dtype=bool)

        ds = WrongDesignSpace(
            [
                CategoricalVariable(["A", "B", "C"]),  # x0
                CategoricalVariable(["E", "F"]),  # x1
                IntegerVariable(0, 1),  # x2
                FloatVariable(0, 1),  # x3
            ],
            seed=42,
        )
        ds.declare_decreed_var(
            decreed_var=3, meta_var=0, meta_value="A"
        )  # Activate x3 if x0 == A
        self.assertRaises(RuntimeError, lambda: ds.sample_valid_x(10, seed=42))

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_check_conditionally_acting_2(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B", "C"]),  # x0
                CategoricalVariable(["E", "F"]),  # x1
                IntegerVariable(0, 1),  # x2
                FloatVariable(0, 1),  # x3
            ],
            seed=42,
        )
        ds.declare_decreed_var(
            decreed_var=0, meta_var=1, meta_value="E"
        )  # Activate x3 if x0 == A

        ds.sample_valid_x(10, seed=42)

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_restrictive_value_constraint_ordinal(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                OrdinalVariable(["0", "1", "2"]),
                OrdinalVariable(["0", "1", "2"]),
            ]
        )
        assert next(iter(ds._cs.values())).default_value == "0"

        ds.add_value_constraint(var1=0, value1="1", var2=1, value2="1")
        ds.sample_valid_x(100, seed=42)

        x_cartesian = np.array(list(itertools.product([0, 1, 2], [0, 1, 2])))
        x_cartesian2, _ = ds.correct_get_acting(x_cartesian)
        np.testing.assert_array_equal(
            np.array(
                [[0, 0], [0, 1], [0, 2], [1, 0], [0, 1], [1, 2], [2, 0], [2, 1], [2, 2]]
            ),
            x_cartesian2,
        )

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_restrictive_value_constraint_integer(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                IntegerVariable(0, 2),
                IntegerVariable(0, 2),
            ]
        )
        assert next(iter(ds._cs.values())).default_value == 1

        ds.add_value_constraint(var1=0, value1=1, var2=1, value2=1)
        ds.sample_valid_x(100, seed=42)

        x_cartesian = np.array(list(itertools.product([0, 1, 2], [0, 1, 2])))
        ds.correct_get_acting(x_cartesian)
        x_cartesian2, _ = ds.correct_get_acting(x_cartesian)
        np.testing.assert_array_equal(
            np.array(
                [[0, 0], [0, 1], [0, 2], [1, 0], [2, 1], [1, 2], [2, 0], [2, 1], [2, 2]]
            ),
            x_cartesian2,
        )

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_restrictive_value_constraint_categorical(self):
        ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["a", "b", "c"]),
                CategoricalVariable(["a", "b", "c"]),
            ]
        )
        assert next(iter(ds._cs.values())).default_value == "a"

        ds.add_value_constraint(var1=0, value1="b", var2=1, value2="b")
        ds.sample_valid_x(100, seed=42)

        x_cartesian = np.array(list(itertools.product([0, 1, 2], [0, 1, 2])))
        ds.correct_get_acting(x_cartesian)
        x_cartesian2, _ = ds.correct_get_acting(x_cartesian)
        np.testing.assert_array_equal(
            np.array(
                [[0, 0], [0, 1], [0, 2], [1, 0], [2, 1], [1, 2], [2, 0], [2, 1], [2, 2]]
            ),
            x_cartesian2,
        )

    @unittest.skipIf(
        not (HAS_CONFIG_SPACE and HAS_ADSG),
        "Architecture Design Space Graph or ConfigSpace not installed.",
    )
    def test_adsg_to_legacy(self):
        from adsg_core import BasicADSG, DesignVariableNode, NamedNode
        from adsg_core.optimization import GraphProcessor

        from smt_design_space_ext.adsg_ds_imp import ensure_design_space

        # Create the ADSG
        adsg = BasicADSG()
        ndv = 13
        # Create nodes
        n = [NamedNode(f"N{i}") for i in range(ndv)]
        n = [
            NamedNode("MLP"),
            NamedNode("Learning_rate"),
            NamedNode("Activation_function"),
            NamedNode("Optimizer"),
            NamedNode("Decay"),
            NamedNode("Power_update"),
            NamedNode("Average_start"),
            NamedNode("Running_Average_1"),
            NamedNode("Running_Average_2"),
            NamedNode("Numerical_Stability"),
            NamedNode("Nb_layers"),
            NamedNode("Layer_1"),
            NamedNode("Layer_2"),
            NamedNode("Layer_3"),  # NamedNode("Dropout"),
            NamedNode("ASGD"),
            NamedNode("Adam"),
            NamedNode("20...40"),
            NamedNode("40"),
            NamedNode("45"),
            NamedNode("20...40"),
            NamedNode("40"),
            NamedNode("45"),
            NamedNode("20...40"),
            NamedNode("40"),
            NamedNode("45"),
        ]
        adsg.add_node(n[1])
        adsg.add_node(n[2])
        adsg.add_edges(
            [
                (n[3], n[10]),
                (n[14], n[4]),
                (n[14], n[5]),
                (n[14], n[6]),
                (n[15], n[7]),
                (n[15], n[8]),
                (n[15], n[9]),
            ]
        )
        adsg.add_selection_choice("Optimizer_Choice", n[3], [n[14], n[15]])
        adsg.add_selection_choice("#layers", n[10], [n[11], n[12], n[13]])
        a = []
        for i in range(3):
            a.append(NamedNode(str(25 + 5 * i)))
        b = a.copy()
        b.append(n[17])
        b.append(n[18])
        choicel1 = adsg.add_selection_choice("#neurons_1", n[11], b)
        adsg.add_edges([(n[12], choicel1), (n[13], choicel1)])

        a = []
        for i in range(3):
            a.append(NamedNode(str(25 + 5 * i)))
        b = a.copy()
        b.append(n[20])
        b.append(n[21])
        choicel1 = adsg.add_selection_choice("#neurons_2", n[12], b)
        adsg.add_edges([(n[13], choicel1)])

        a = []
        for i in range(3):
            a.append(NamedNode(str(25 + 5 * i)))
        b = a.copy()
        b.append(n[23])
        b.append(n[24])
        choicel1 = adsg.add_selection_choice("#neurons_3", n[13], b)

        adsg.add_incompatibility_constraint([n[15], n[13]])
        adsg.add_incompatibility_constraint([n[14], n[17]])
        adsg.add_incompatibility_constraint([n[14], n[18]])
        adsg.add_incompatibility_constraint([n[14], n[20]])
        adsg.add_incompatibility_constraint([n[14], n[21]])
        adsg.add_incompatibility_constraint([n[14], n[23]])
        adsg.add_incompatibility_constraint([n[14], n[24]])
        start_nodes = set()
        start_nodes.add(n[3])
        start_nodes.add(n[2])
        start_nodes.add(n[1])
        adsg.add_edges(
            [
                (n[1], DesignVariableNode("x0", bounds=(0, 1))),
                (n[4], DesignVariableNode("x1", bounds=(0, 1))),
                (n[5], DesignVariableNode("x2", bounds=(0, 1))),
                (n[6], DesignVariableNode("x3", bounds=(0, 1))),
                (n[7], DesignVariableNode("x4", bounds=(0, 1))),
                (n[8], DesignVariableNode("x5", bounds=(0, 1))),
                (n[9], DesignVariableNode("x6", bounds=(0, 1))),
            ]
        )
        adsg.add_selection_choice(
            "Activation_Choice",
            n[2],
            [NamedNode("ReLU"), NamedNode("Sigmoid"), NamedNode("Tanh")],
        )
        adsg = adsg.set_start_nodes(start_nodes)
        adsg.render()
        gp = GraphProcessor(adsg)
        gp.get_statistics()
        design_space = ensure_design_space(design_space=adsg)
        np.testing.assert_array_equal(
            np.array(
                [
                    False,
                    False,
                    False,
                    True,
                    True,
                    True,
                    False,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                ]
            ),
            design_space.is_conditionally_acting,
        )
        design_space2 = AdsgDesignSpaceImpl(adsg=adsg)
        np.testing.assert_array_equal(
            np.array(
                [
                    False,
                    False,
                    False,
                    True,
                    True,
                    True,
                    False,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                ]
            ),
            design_space2.is_conditionally_acting,
        )
        np.testing.assert_array_equal(
            (
                np.array(
                    [[1.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.6, 0.5, 0.5, 0.5, 0.2, 0.2, 0.2]]
                ),
                np.array(
                    [
                        [
                            True,
                            True,
                            True,
                            True,
                            True,
                            False,
                            True,
                            False,
                            False,
                            False,
                            True,
                            True,
                            True,
                        ]
                    ]
                ),
            ),
            design_space2.correct_get_acting(
                np.array([[1, 1, 1, 2, 2, 2, 0.6, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2]])
            ),
        )

    @unittest.skipIf(
        not (HAS_CONFIG_SPACE and HAS_ADSG),
        "Architecture Design Space Graph or ConfigSpace not installed.",
    )
    def test_legacy_to_adsg(self):
        # Define the mixed hierarchical design space
        design_space3 = AdsgDesignSpaceImpl(
            design_variables=[
                FloatVariable(0, 1),  # Learning rate
                CategoricalVariable(
                    ["ReLU", "Sigmoid", "Tanh"]
                ),  # 3 possible choices for the activation function
                CategoricalVariable(
                    ["ASGD", "Adam"]
                ),  # 2 possible choices for the optimizer
                FloatVariable(0, 1),  # ASGD Decay
                FloatVariable(0, 1),  # ASGD Power update
                FloatVariable(0, 1),  # ASGD Average start
                FloatVariable(0, 1),  # Adam Running Average 1
                FloatVariable(0, 1),  # Adam Running Average 2
                FloatVariable(0, 1),  # Adam Numerical Stability
                OrdinalVariable(
                    ["1", "2", "3"]
                ),  # for the number of hidden layers  (l=x9)
                OrdinalVariable(
                    ["25", "30", "35", "40", "45"]
                ),  # number of hidden neurons layer 1
                OrdinalVariable(
                    ["25", "30", "35", "40", "45"]
                ),  # number of hidden neurons layer 2
                OrdinalVariable(
                    ["25", "30", "35", "40", "45"]
                ),  # number of hidden neurons layer 3
            ]
        )

        # ASGD vs Adam optimizer options activated or deactivated
        design_space3.declare_decreed_var(
            decreed_var=3, meta_var=2, meta_value=["ASGD"]
        )
        design_space3.declare_decreed_var(
            decreed_var=4, meta_var=2, meta_value=["ASGD"]
        )
        design_space3.declare_decreed_var(
            decreed_var=5, meta_var=2, meta_value=["ASGD"]
        )
        design_space3.declare_decreed_var(
            decreed_var=6, meta_var=2, meta_value=["Adam"]
        )
        design_space3.declare_decreed_var(
            decreed_var=7, meta_var=2, meta_value=["Adam"]
        )
        design_space3.declare_decreed_var(
            decreed_var=8, meta_var=2, meta_value=["Adam"]
        )

        # Number of hidden layers: Activate x11 when x9 in [2, 3] and x12 when x9 == 3
        design_space3.add_value_constraint(
            var1=9, value1="3", var2=2, value2=["Adam"]
        )  # Forbid 3  hidden layers with Adam
        design_space3.declare_decreed_var(
            decreed_var=10, meta_var=9, meta_value=["1", "2", "3"]
        )
        design_space3.declare_decreed_var(
            decreed_var=11, meta_var=9, meta_value=["2", "3"]
        )
        design_space3.declare_decreed_var(decreed_var=12, meta_var=9, meta_value="3")
        design_space3.add_value_constraint(
            var1=10, value1=["40", "45"], var2=2, value2=["ASGD"]
        )  # Forbid more than 35 neurons with ASGD
        design_space3.add_value_constraint(
            var1=11, value1=["40", "45"], var2=2, value2=["ASGD"]
        )  # Forbid more than 35 neurons with ASGD
        design_space3.add_value_constraint(
            var1=12, value1=["40", "45"], var2=2, value2=["ASGD"]
        )  # Forbid more than 35 neurons with ASGD

        self.assertEqual(
            len(design_space3._sample_valid_x(1, return_render=False)[0][0]), 13
        )

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_cs_bugfixes_regression(self):
        space = ConfigSpaceDesignSpaceImpl(
            [
                FloatVariable(0.0, 1.0),
                CategoricalVariable(["ASGD", "Adam"]),
                FloatVariable(0.0, 1.0),
                FloatVariable(0.0, 10.0),
                IntegerVariable(1, 3),
                OrdinalVariable([25, 30, 35, 40, 45]),
            ],
            seed=42,
        )
        # Single strings must not be iterated character-by-character
        space.declare_decreed_var(2, 1, "ASGD")
        space.declare_decreed_var(3, 1, "Adam")
        space.add_value_constraint(1, "Adam", 4, [3])
        space.add_value_constraint(1, "ASGD", 5, [40, 45])

        # Valid rows with IntegerVariable + value constraint must stay unchanged
        x_valid = np.array([[0.81393678, 1.0, 0.5, 7.7964228, 2.0, 1.0]])
        x_corr, is_act = space.correct_get_acting(x_valid.copy())
        np.testing.assert_allclose(x_corr, x_valid)
        np.testing.assert_array_equal(
            is_act, np.array([[True, True, False, True, True, True]])
        )

        # Out-of-bounds floats must not mutate FloatVariable bounds
        x_oob = np.array([[1.5, 1.0, 0.5, 99.0, 2.0, 1.0]])
        x_corr_oob, _ = space.correct_get_acting(x_oob)
        self.assertEqual(space.design_variables[0].upper, 1.0)
        self.assertEqual(space.design_variables[3].upper, 10.0)
        self.assertEqual(x_corr_oob[0, 0], 1.0)
        self.assertEqual(x_corr_oob[0, 3], 10.0)

        # Forbidden integer row with non-zero lower bound must repair from the
        # actual point instead of truncating normalized floats in [0, 1]
        ds_int = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B"]),
                IntegerVariable(10, 20),
            ],
            seed=42,
        )
        ds_int.add_value_constraint(0, "B", 1, [19, 20])
        x_forb = np.array([[1.0, 19.0]])
        x_rep, _ = ds_int.correct_get_acting(x_forb)
        self.assertFalse(x_rep[0, 0] == 1.0 and x_rep[0, 1] in (19.0, 20.0))
        # Single-coordinate neighbor of ("B", 19): either cat flips to "A" keeping 19,
        # or cat stays "B" and the integer moves off {19, 20}
        self.assertTrue(
            (x_rep[0, 0] == 0.0 and x_rep[0, 1] == 19.0)
            or (x_rep[0, 0] == 1.0 and x_rep[0, 1] not in (19.0, 20.0))
        )

        # sample_valid_x must be deterministic when seed is passed
        s1, _ = space.sample_valid_x(5, seed=123)
        s2, _ = space.sample_valid_x(5, seed=123)
        np.testing.assert_array_equal(s1, s2)

    @unittest.skipIf(
        not (HAS_ADSG and HAS_CONFIG_SPACE),
        "Hierarchy ADSG/ConfigSpace dependency not installed",
    )
    def test_adsg_numeric_ordinal_value_constraint(self):
        space = AdsgDesignSpaceImpl(
            design_variables=[
                CategoricalVariable(["ASGD", "Adam"]),
                FloatVariable(0.0, 1.0),
                OrdinalVariable([25, 30, 35, 40, 45]),
            ],
            seed=42,
        )
        space.declare_decreed_var(1, 0, ["ASGD"])
        space.add_value_constraint(0, ["ASGD"], 2, [40, 45])
        x_sample, _ = space.sample_valid_x(50, seed=42)
        self.assertEqual(x_sample.shape, (50, 3))
        forbidden_hits = np.sum((x_sample[:, 0] == 0) & (x_sample[:, 2] >= 3))
        self.assertEqual(int(forbidden_hits), 0)

    @unittest.skipIf(
        not (HAS_ADSG and HAS_CONFIG_SPACE),
        "Hierarchy ADSG/ConfigSpace dependency not installed",
    )
    def test_minimal_bugfixes_regression(self):
        # 1. Numeric OrdinalVariable as var1 in add_value_constraint
        ds_ord = ConfigSpaceDesignSpaceImpl(
            [OrdinalVariable([25, 30, 35]), CategoricalVariable(["A", "B"])], seed=42
        )
        ds_ord.add_value_constraint(0, 30, 1, "A")
        x_ord, _ = ds_ord.correct_get_acting(np.array([[1.0, 0.0]]))
        self.assertFalse(x_ord[0, 0] == 1.0 and x_ord[0, 1] == 0.0)

        # 2. Simultaneous float inequality and integer/categorical forbidden clauses
        ds_both = ConfigSpaceDesignSpaceImpl(
            [
                FloatVariable(0.0, 1.0),
                FloatVariable(0.0, 1.0),
                IntegerVariable(0, 2),
                CategoricalVariable(["A", "B"]),
            ],
            seed=42,
        )
        ds_both.add_value_constraint(0, "<", 1, ">")
        ds_both.add_value_constraint(2, 1, 3, "B")
        x_both, _ = ds_both.correct_get_acting(np.array([[0.2, 0.8, 1.0, 1.0]]))
        self.assertGreaterEqual(x_both[0, 0], x_both[0, 1])
        self.assertFalse(x_both[0, 2] == 1.0 and x_both[0, 3] == 1.0)

        # 3. Deterministic cross-process seed for forbidden-value repair
        import hashlib

        vec = np.array([0.2, 0.8, 1.0, 1.0], dtype=np.float64)
        expected_seed = int.from_bytes(
            hashlib.blake2b(vec.tobytes(), digest_size=4).digest(), "little"
        ) % (2**31)
        self.assertEqual(ds_both._get_int_seed(vec), expected_seed)

        # 4. ADSG preserves spaces and commas in category names
        ads = AdsgDesignSpaceImpl(
            design_variables=[
                CategoricalVariable(["opt A", "opt, B"]),
                FloatVariable(0.0, 1.0),
            ],
            seed=42,
        )
        self.assertEqual(ads._design_variables[0].values, ["opt A", "opt, B"])
        ads.declare_decreed_var(1, 0, "opt A")

        # 5. ADSG sample_valid_x honors seed
        s1, _ = ads.sample_valid_x(5, seed=42)
        s2, _ = ads.sample_valid_x(5, seed=42)
        np.testing.assert_array_equal(s1, s2)

        # 6. ADSG correct_get_acting does not mutate caller array in place
        x_in = np.array([[0.0, 0.7], [1.0, 0.7]])
        x_orig = x_in.copy()
        ads.correct_get_acting(x_in)
        np.testing.assert_array_equal(x_in, x_orig)

    @unittest.skipIf(
        not (HAS_ADSG and HAS_CONFIG_SPACE),
        "Hierarchy ADSG/ConfigSpace dependency not installed",
    )
    def test_adsg_is_ordinal_support(self):
        from adsg_core import BasicADSG, DesignVariableNode, NamedNode

        # 1. Raw BasicADSG with explicit is_ordinal on SelectionChoiceNode and discrete DesignVariableNode
        adsg = BasicADSG()
        root_cat = NamedNode("root_cat")
        root_ord = NamedNode("root_ord")
        opt_a, opt_b = NamedNode("A"), NamedNode("B")
        opt_low, opt_med, opt_high = (
            NamedNode("low"),
            NamedNode("med"),
            NamedNode("high"),
        )
        dv_ord = DesignVariableNode("dv_ord", options=[10, 20, 30], is_ordinal=True)
        dv_cat = DesignVariableNode("dv_cat", options=["u", "v"], is_ordinal=False)
        dv_cont = DesignVariableNode("dv_cont", bounds=(0.0, 2.0))

        adsg.add_selection_choice(
            "cat_choice", root_cat, [opt_a, opt_b], is_ordinal=False
        )
        adsg.add_selection_choice(
            "ord_choice", root_ord, [opt_low, opt_med, opt_high], is_ordinal=True
        )
        adsg.add_edges([(opt_a, dv_ord), (opt_b, dv_cat), (root_cat, dv_cont)])
        adsg = adsg.set_start_nodes({root_cat, root_ord})

        ds_raw = AdsgDesignSpaceImpl(adsg=adsg, seed=42)
        dv_by_name = {
            dv.name: smt_dv
            for dv, smt_dv in zip(
                ds_raw.graph_proc.all_des_vars, ds_raw.design_variables, strict=True
            )
        }
        self.assertIsInstance(dv_by_name["cat_choice"], CategoricalVariable)
        self.assertEqual(dv_by_name["cat_choice"].values, ["A", "B"])
        self.assertIsInstance(dv_by_name["ord_choice"], OrdinalVariable)
        self.assertEqual(dv_by_name["ord_choice"].values, ["low", "med", "high"])
        self.assertIsInstance(dv_by_name["dv_ord"], OrdinalVariable)
        self.assertEqual(dv_by_name["dv_ord"].values, ["10", "20", "30"])
        self.assertIsInstance(dv_by_name["dv_cat"], CategoricalVariable)
        self.assertEqual(dv_by_name["dv_cat"].values, ["u", "v"])
        self.assertIsInstance(dv_by_name["dv_cont"], FloatVariable)

        x_s, act_s = ds_raw.sample_valid_x(10, seed=42)
        self.assertEqual(x_s.shape, (10, 5))
        self.assertEqual(act_s.shape, (10, 5))

        # Rounding float-like discrete values works for ordinal variables too
        x_probe = x_s[:1].copy()
        ord_idx = [dv.name for dv in ds_raw.graph_proc.all_des_vars].index("ord_choice")
        x_probe[0, ord_idx] = 1.9
        x_corr, _ = ds_raw.correct_get_acting(x_probe)
        self.assertEqual(x_corr[0, ord_idx], 2.0)

        # 2. Round-trip via AdsgDesignSpaceImpl(design_variables=...) preserves ordinality
        ds_rt = AdsgDesignSpaceImpl(
            design_variables=[
                CategoricalVariable(["ASGD", "Adam"]),
                OrdinalVariable(["1", "2", "3"]),
                IntegerVariable(10, 12),
                FloatVariable(0.0, 1.0),
            ],
            seed=42,
        )
        # Access cached properties before mutating the graph to verify cache invalidation
        self.assertFalse(np.any(ds_rt.is_conditionally_acting))
        _ = ds_rt.is_cat_mask

        ds_rt.declare_decreed_var(decreed_var=3, meta_var=1, meta_value=["2", "3"])
        ds_rt.add_value_constraint(var1=0, value1="Adam", var2=1, value2="3")

        self.assertTrue(np.any(ds_rt.is_conditionally_acting))
        gvars = ds_rt.graph_proc.all_des_vars
        dv_map = {
            dv.name: (dv, smt_dv)
            for dv, smt_dv in zip(gvars, ds_rt.design_variables, strict=True)
        }
        self.assertFalse(dv_map["choice_x0"][0].is_ordinal)
        self.assertIsInstance(dv_map["choice_x0"][1], CategoricalVariable)
        self.assertTrue(dv_map["choice_x1"][0].is_ordinal)
        self.assertIsInstance(dv_map["choice_x1"][1], OrdinalVariable)
        self.assertTrue(dv_map["choice_x2"][0].is_ordinal)
        self.assertIsInstance(dv_map["choice_x2"][1], OrdinalVariable)
        self.assertIsInstance(dv_map["x3"][1], FloatVariable)

        x_rt, act_rt = ds_rt.sample_valid_x(30, seed=42)
        self.assertEqual(x_rt.shape, (30, 4))
        idx_x0 = [dv.name for dv in gvars].index("choice_x0")
        idx_x1 = [dv.name for dv in gvars].index("choice_x1")
        idx_x3 = [dv.name for dv in gvars].index("x3")
        # Forbid Adam (1) with "3" (2)
        self.assertEqual(
            int(np.sum((x_rt[:, idx_x0] == 1) & (x_rt[:, idx_x1] == 2))), 0
        )
        # x3 active iff x1 in {"2", "3"} -> index in {1, 2}
        np.testing.assert_array_equal(act_rt[:, idx_x3], x_rt[:, idx_x1] >= 1)

    @unittest.skipIf(
        not HAS_CONFIG_SPACE, "Hierarchy ConfigSpace dependency not installed"
    )
    def test_smt(self):
        from smt.applications.tests import TestMixedInteger

        test_smt_mi = TestMixedInteger()
        test_smt_mi.run_mixed_cs_example()
        test_smt_mi.run_hierarchical_design_space_example()
        test_smt_mi.run_mixed_homo_gaussian_example()


if __name__ == "__main__":
    unittest.main()
