"""Declarations for bundled external targets and moving-average inputs."""


def _empty_tracker(state, metadata, timestamp):
    return {}


def window_targets(prices, window, *, output=None, dtype=None):
    """Bundled moving-average strategy's signal conversion."""
    import torch
    if output is not None:
        if output.data_ptr() == window.data_ptr():
            window = window.clone()
        output[..., 0] = torch.where(prices[..., 3] >= window.to(prices.dtype), 1., -1.)
        output[..., 1] = torch.isfinite(window).to(window.dtype)
        return output
    dtype = window.dtype if dtype is None else dtype
    return torch.stack((torch.where(prices[..., 3] >= window.to(prices.dtype), 1., -1.),
                        torch.isfinite(window).to(dtype)), dim=-1).to(dtype)


def window_input_defaults():
    return 'SMA', 'SMA', window_targets


def register_defaults(registry):
    from .strategies import target_strategy
    from .strategy_registry import StrategySpec, FeatureSpec
    features = (FeatureSpec('direction', 0, 'external', 'GPU_DIRECTION'),
                FeatureSpec('target', 0, 'external', 'GPU_TARGET'))
    for name, input_kind in (('target', 'external_target'), ('sma', 'kline_window')):
        registry.register(StrategySpec(name, lambda project_path: target_strategy(),
            ('scale',), features, input_kind=input_kind,
            input_indicator='SMA' if input_kind == 'kline_window' else None,
            input_field='SMA' if input_kind == 'kline_window' else None,
            input_transform=window_targets if input_kind == 'kline_window' else None,
            export_columns=('GPU_DIRECTION', 'GPU_TARGET')))
        registry.tracker_decoders[name] = _empty_tracker
