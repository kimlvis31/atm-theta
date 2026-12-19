"""Shared exact comparison; serial arithmetic remains the reference."""
import unittest
import torch
from test_gpu_analysis import ParallelSimulationIndicatorTests, marketRows, PROJECT


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class IndicatorEquivalenceCase(unittest.TestCase):
    compare = ParallelSimulationIndicatorTests._compare_serial
