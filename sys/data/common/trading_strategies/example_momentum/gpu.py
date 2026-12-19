"""Trusted CUDA metadata for the public momentum example."""
from research.core.simulation.gpu.strategy_registry import FeatureSpec, StrategySpec
from research.core.simulation.gpu.strategies import momentum_strategy


def build(project_path):
    return momentum_strategy()


GPU_STRATEGY = StrategySpec('example_momentum', build, ('threshold', 'quantity'),
    (FeatureSpec('timestamp', 0, 'timestamp', 0, closed = False),))
