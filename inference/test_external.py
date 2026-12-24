"""Offline checks. No checkpoint or dataset required."""

import unittest

import numpy as np
import torch

from tasks.sudoku import donor_indices, read_manifest, solve_unique, swap_indices
from .external import SEEDS, batch_seed, paired


class ScriptedSteps:
    def initial(self, x):
        zero = torch.zeros((len(x), 1, 1), dtype=torch.int32)
        return zero, zero

    def step(self, x, state):
        high, low = state
        grid = x.clone()
        grid[:, 1] = high[:, 0, 0]
        grid[:, 2] = low[:, 0, 0]
        grid[:, 3] = torch.randint(1, 10, (len(x),))
        q = high[:, 0, 0] - torch.tensor([-1, 1, 14, 15])
        return (high + 1, low + 2), grid, q


class Checks(unittest.TestCase):
    def test_capture(self):
        old = torch.ones((4, 81), dtype=torch.int32)
        new = old.clone()
        new[:, 0] = 2
        trace = paired(ScriptedSteps(), old, new, 7)
        np.testing.assert_array_equal(trace['H'], [1, 3, 16, 0])
        np.testing.assert_array_equal(trace['R_H'][:, 0, 1], [1, 3, 16, 16])
        np.testing.assert_array_equal(trace['R_H'][:, 0, 2], [2, 6, 32, 32])
        np.testing.assert_array_equal(trace['F'][:, 0, 1:3], 0)
        np.testing.assert_array_equal(trace['R_H'][:, :, 0], 2)
        np.testing.assert_array_equal(trace['C_H'][:, :, 0], 1)
        np.testing.assert_array_equal(trace['R_H'][:, :, 3], trace['F'][:, :, 3])
        np.testing.assert_array_equal(trace['R_H'][:, :1, 1:], trace['C_H'][:, :, 1:])

    def test_seeds(self):
        seeds = [
            batch_seed(b, s, i) + offset
            for b in SEEDS
            for s in range(2)
            for i in range(19)
            for offset in (0, 10000, 20000)
        ]
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_manifest(self):
        rows = read_manifest()
        for b, count in [('b1', 587), ('b2', 592)]:
            group = [r for r in rows if r['cohort'] == b]
            partners = swap_indices(np.array([int(r['depth']) for r in group]))
            self.assertEqual((partners >= 0).sum(), 2 * count)
            np.testing.assert_array_equal(partners, [int(r['swap_index']) for r in group])
            np.testing.assert_array_equal(donor_indices(), [int(r['donor_index']) for r in group])

    def test_unique(self):
        board = np.array([(3 * r + r // 3 + c) % 9 + 2 for r in range(9) for c in range(9)])
        puzzle = board.copy()
        puzzle[1] = 1
        np.testing.assert_array_equal(solve_unique(puzzle), board)
        puzzle[1] = puzzle[0]
        with self.assertRaisesRegex(ValueError, 'Contradictory'):
            solve_unique(puzzle)
        with self.assertRaisesRegex(ValueError, 'Multiple'):
            solve_unique(np.ones(81, dtype=np.uint8))
