"""Decode interval and combined analysis configuration maps without GUI state."""
from copy import deepcopy
import json
import math
import re


def _finiteNonnegative(value, name):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(name + ' must be finite nonnegative seconds')


def validateCombinedConfiguration(configuration):
    if not isinstance(configuration, dict):
        raise ValueError('combined must be an analysis map')
    for code, settings in configuration.items():
        if not isinstance(code, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*(?:_[0-9]+)?', code):
            raise ValueError('Invalid combined analysis code')
        if not isinstance(settings, dict) or not isinstance(settings.get('analysisType'), str) or not settings['analysisType']:
            raise ValueError('Combined analysisType is required')
        if settings['analysisType'] == 'NNA':
            if set(settings) - {'analysisType', 'nnCode', 'alpha', 'beta'}:
                raise ValueError('Unknown combined NNA settings')
            if not isinstance(settings.get('nnCode'), str) or not re.fullmatch(r'[A-Za-z0-9_-]+', settings['nnCode']):
                raise ValueError('Invalid combined NNA nnCode')
            alpha, beta = settings.get('alpha', 0.5), settings.get('beta', 2)
            if type(alpha) not in (int, float) or not 0.01 <= alpha <= 1:
                raise ValueError('Invalid combined NNA alpha')
            if type(beta) is not int or not 2 <= beta <= 20:
                raise ValueError('Invalid combined NNA beta')
        else:
            if set(settings) - {'analysisType', 'minInterval', 'dependencies', 'params'}:
                raise ValueError('Unknown combined analysis settings')
            _finiteNonnegative(settings.get('minInterval'), 'Combined minInterval')
            if 'params' in settings and not isinstance(settings['params'], dict):
                raise ValueError('Combined params must be a dictionary')
            dependencies = settings.get('dependencies')
            if not isinstance(dependencies, list) or not dependencies:
                raise ValueError('Combined dependencies must be a nonempty list')
            for dependency in dependencies:
                if not isinstance(dependency, dict) or set(dependency) - {'source', 'target', 'intervalID', 'referenceLength'}:
                    raise ValueError('Invalid combined dependency')
                source, target = dependency.get('source'), dependency.get('target')
                if source not in ('raw', 'aggregated', 'analysis', 'combined') or not isinstance(target, str) or not target:
                    raise ValueError('Invalid combined dependency source or target')
                length = dependency.get('referenceLength')
                if type(length) is not int or length < 1:
                    raise ValueError('Dependency referenceLength must be a positive integer')
                interval = dependency.get('intervalID', 0 if source == 'raw' else None)
                if source == 'combined':
                    if 'intervalID' in dependency:
                        raise ValueError('Combined dependency has no intervalID')
                elif type(interval) is not int or interval not in range(15) or source == 'raw' and interval != 0:
                    raise ValueError('Invalid dependency intervalID')
    try:
        json.dumps(configuration, allow_nan = False)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Combined settings must be finite JSON data') from error
    return deepcopy(configuration)


def decodeConfiguration(configuration, allowExecutionMode = False):
    if not isinstance(configuration, dict) or not configuration:
        raise ValueError('Analysis configuration must be a nonempty map')
    result = {}
    for key, settings in configuration.items():
        if key == 'nnaExecutionMode':
            if not allowExecutionMode:
                raise ValueError('nnaExecutionMode is only supported by Live Core')
            if settings not in ('LOCAL', 'DEDICATED'):
                raise ValueError('nnaExecutionMode must be LOCAL or DEDICATED')
            result[key] = settings
            continue
        if key == 'combined':
            result[key] = validateCombinedConfiguration(settings)
            continue
        if type(key) is int:
            interval = key
        elif type(key) is str and key in tuple(str(index) for index in range(15)):
            interval = int(key)
        else:
            raise ValueError('Use interval IDs 0..14 or combined')
        if interval not in range(15) or interval in result or not isinstance(settings, dict):
            raise ValueError('Invalid or duplicate interval configuration')
        result[interval] = deepcopy(settings)
    if not any(type(key) is int for key in result):
        raise ValueError('At least one interval configuration is required')
    return result
