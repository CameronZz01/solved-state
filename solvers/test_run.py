"""Check per-row capture and branch alignment without loading checkpoints."""

import unittest
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import torch

from . import released, run


Carry = namedtuple("Carry", "z_H z_L")


class Toy:
    def __init__(self, family):
        self.family = family
        self.calls = [0]
        self.L_level = SimpleNamespace(noise_scale=released.NATIVE)

    def initial(self, n, *args):
        return Carry(torch.zeros(n), torch.zeros(n))

    def step(self, high, low, board, gen=None):
        self.calls[0] += 1
        logits = torch.nn.functional.one_hot(board.long(), 11).float()
        q = high - torch.tensor([-1, 0, 14, 15])
        return high + 1, low + 2, logits, q, torch.zeros_like(q)

    def empty_carry(self, n, device):
        return self.initial(n)

    def reset_carry(self, mask, state):
        return state

    def __call__(self, state, inputs):
        h, l, logits, q, _ = self.step(*state, inputs["inputs"])
        return Carry(h, l), logits, q


class PairedRuns(unittest.TestCase):
    def test_capture(self):
        old = np.full((4, 81), 2, np.int32)
        new = old.copy()
        new[:, 0] = 3
        device = torch.device("cpu")
        for family in ("trm", "gram", "eqr", "attractor", "hrm", "released"):
            with self.subTest(family=family):
                model = Toy(family)
                if family == "hrm":
                    result = run.run_hrm(torch, model, device, old, new)
                elif family == "released":
                    result = released.depth_batch(torch, model, device, old, new, 123, "toy")
                else:
                    result = run.run_ics(torch, model, device, 123, 0, 0, 0, old, new)
                np.testing.assert_array_equal(result["H"], [1, 2, 16, 0])
                np.testing.assert_array_equal(result["C_H"][:, 0], old)
                np.testing.assert_array_equal(result["R_H"][:, 0], new)
                np.testing.assert_array_equal(result["F"][:, 0], new)
                suffix = "_qh" if family == "hrm" else "_q"
                delta = result["R_H" + suffix][:, 0] - result["F" + suffix][:, 0]
                np.testing.assert_array_equal(delta, [1, 2, 16, 16])
