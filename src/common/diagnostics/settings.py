"""Small fixed bounds are intentional: diagnostics must not grow with traffic."""
import math
import copy


def defaultSettings():
    return {'enabled': True, 'detailedRecords': True, 'accountDetails': False,
            'memoryDetails': False, 'memoryDetailInterval_s': 300.0,
            'queueSize': 256, 'maxSeries': 1024, 'maxSeriesByProcess': {'TRADEMANAGER': 3072},
            'samplesPerSeries': 256, 'recentEvents': 32,
            'summaryInterval_s': 60.0, 'resourceInterval_s': 30.0,
            'retentionDays': 7, 'rollupRetentionDays': 7,
            'maxFileSize_MB': 16, 'maxTotalLogs_GB': 20,
            'shutdownTimeout_s': 3.0}


def normalize(settings = None):
    result = defaultSettings()
    if not isinstance(settings, dict):
        return result
    legacy = defaultSettings()
    legacy.pop('maxSeriesByProcess')
    legacy['rollupRetentionDays'] = 90
    previous = defaultSettings()
    previous['maxSeriesByProcess'] = {'TRADEMANAGER': 2048}
    if settings == legacy or settings == previous:
        # Older releases persisted the complete default object automatically.
        # Only this exact schema is a known default, never a customized cap.
        return result
    for key, value in settings.items():
        if key not in result:
            result[key] = copy.deepcopy(value)
    result['enabled'] = settings.get('enabled', True) is True
    result['detailedRecords'] = settings.get('detailedRecords', True) is True
    result['accountDetails'] = settings.get('accountDetails', False) is True
    result['memoryDetails'] = settings.get('memoryDetails', False) is True
    bounds = {'queueSize': (8, 4096), 'maxSeries': (8, 1024),
              'samplesPerSeries': (16, 1024), 'recentEvents': (0, 64),
              'summaryInterval_s': (1, 60), 'resourceInterval_s': (5, 30),
              'memoryDetailInterval_s': (300, 3600),
              'retentionDays': (1, 30), 'rollupRetentionDays': (1, 365),
              'maxFileSize_MB': (1, 100), 'maxTotalLogs_GB': (0.01, 20),
              'shutdownTimeout_s': (0.1, 10)}
    for key, (low, high) in bounds.items():
        value = settings.get(key, result[key])
        if type(value) in (int, float) and math.isfinite(value):
            value = min(high, max(low, value))
            result[key] = float(value) if type(result[key]) is float else int(value)
    overrides = settings.get('maxSeriesByProcess')
    if isinstance(overrides, dict):
        result['maxSeriesByProcess'] = {name: min(4096, max(8, int(value)))
                                       for name, value in overrides.items()
                                       if isinstance(name, str) and len(name) <= 96 and type(value) in (int, float)
                                       and math.isfinite(value)}
    elif 'maxSeries' in settings:
        # An explicitly supplied global cap must keep its original meaning.
        result['maxSeriesByProcess'] = {}
    return result
