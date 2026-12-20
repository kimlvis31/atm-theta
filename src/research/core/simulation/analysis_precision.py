"""Announce module precision floors once before a GPU analysis run."""


def used_analysis_codes(features_by_symbol, *, analysis_parameters=None, combined=None, models=None):
    codes, visited = set(), set()
    analysis_parameters, combined, models = analysis_parameters or {}, combined or {}, models or {}

    def indicator(symbol, code, parameters):
        codes.add(code)
        if code != 'NNA':
            return
        model_code = parameters['nnCode']
        key = symbol, model_code
        if key in visited:
            return
        visited.add(key)
        for dependency in models[model_code].getInputs() or ():
            consume(symbol, dependency)

    def consume(symbol, dependency):
        if dependency['source'] == 'analysis':
            target = dependency['target']
            code = target.split('_')[0]
            parameters = analysis_parameters.get(symbol, {}).get(dependency['intervalID'], {}).get(target, {})
            indicator(symbol, code, parameters)

    for symbol, features in features_by_symbol.items():
        for feature in features:
            if feature.source == 'indicator':
                indicator(symbol, feature.analysis, dict(feature.parameters))
        # The combined scheduler runs every configured callback, including its
        # dependencies, even when the strategy selects only some output fields.
        for configuration in combined.get(symbol, {}).values():
            if configuration.get('analysisType') == 'NNA':
                indicator(symbol, 'NNA', configuration)
            else:
                for dependency in configuration.get('dependencies', ()):
                    consume(symbol, dependency)
    return codes


def announce_analysis_precision(requested, features_by_symbol=None, *, analysis_parameters=None,
                                combined=None, models=None, codes=()):
    # Every ordinary module floor is at most FP32. Avoid inspecting model or
    # feature metadata when no module can require a precision increase.
    if requested >= 32:
        return ()
    from .gpu.plugins import effective_analysis_precision
    selected = set(codes)
    if features_by_symbol:
        selected.update(used_analysis_codes(features_by_symbol, analysis_parameters=analysis_parameters,
                                           combined=combined, models=models))
    adjustments = [(code, effective_analysis_precision(code, requested))
                   for code in sorted(selected) if code != 'NNA']
    adjustments = [(code, effective) for code, effective in adjustments if effective > requested]
    if adjustments:
        print('[Research precision] GPU analysis minimum precision: ' + ', '.join(
            f'{code} FP{requested} -> FP{effective}' for code, effective in adjustments) +
            ' (module minimum; engine, strategy parameters and NNA inference retain their selected precision).')
    return tuple(adjustments)
