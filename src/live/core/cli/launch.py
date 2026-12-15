"""Bounded live analysis input; never sends requests or accepts credentials."""
import json
import re
from pathlib import Path


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', value):
        raise ValueError('Use 1..100 letters, digits, underscores or hyphens for identifiers.')
    if value.upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}:
        raise ValueError('Reserved filenames are not allowed.')
    return value


def validate(data):
    rows = data.get('analyses') if isinstance(data, dict) and set(data) == {'analyses'} else [data]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError('Provide 1..100 analysis entries.')
    result, codes = [], set()
    for row in rows:
        fields = ('currencySymbol', 'currencyAnalysisCode', 'currencyAnalysisConfigurationCode')
        if not isinstance(row, dict) or set(row) != set(fields):
            raise ValueError('Each analysis requires exactly currencySymbol, currencyAnalysisCode and currencyAnalysisConfigurationCode.')
        params = {field: identifier(row[field]) for field in fields}
        if params['currencyAnalysisCode'] in codes:
            raise ValueError('Analysis codes must be unique within the batch.')
        codes.add(params['currencyAnalysisCode'])
        result.append(params)
    return result


def readInput(project, name, configuration = False):
    project = Path(project).resolve(strict = True)
    expected = project / 'scripts' / 'live' / 'analysis'
    base = expected.resolve(strict = True)
    if base != expected:
        raise ValueError('Live input directory must not be linked.')
    requested = Path(name)
    candidate = requested if requested.is_absolute() else base / requested
    resolved = candidate.resolve(strict = True)
    if not resolved.is_relative_to(base) or resolved.suffix.lower() != '.json' or not resolved.is_file():
        raise ValueError('Choose JSON inside scripts/live/analysis/.')
    for component in (candidate, *candidate.parents):
        if component == base.parent:
            break
        if component.is_symlink() or (hasattr(component, 'is_junction') and component.is_junction()):
            raise ValueError('Linked JSON paths are not supported.')
    with resolved.open('rb') as source:
        raw = source.read(65537)
    if len(raw) > 65536:
        raise ValueError('Live JSON input exceeds 64 KiB.')
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError('Duplicate field')
            result[key] = value
        return result
    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook = pairs)
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError('Live input must be valid UTF-8 JSON.') from None
    return validateConfiguration(data) if configuration else validate(data)


MASTERS = ('SMA', 'EMA', 'WMA', 'BOL', 'DMIxADX', 'IVP', 'MST', 'MFI', 'MMACD',
           'NES', 'NNA', 'PSAR', 'STS', 'SWING', 'TPD', 'VOL', 'WOI')


def validateConfiguration(data):
    import math
    from common.market_analysis import analyzers
    from common.market_analysis.configuration import decodeConfiguration
    data = decodeConfiguration(data, allowExecutionMode = True)
    defaults = {'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2}
    for master in MASTERS:
        descriptor = analyzers.ANALYSES.get(master)
        defaults[master + '_Master'] = False
        if descriptor is not None:
            defaults.update(descriptor['FN_PG_AUTOTRADE_GDAC']())
    result = {}
    for key, settings in data.items():
        if key == 'nnaExecutionMode':
            result[key] = settings
            continue
        if key == 'combined':
            result[key] = settings
            continue
        if type(key) is int:
            interval = key
        elif type(key) is str and key in tuple(str(i) for i in range(15)):
            interval = int(key)
        else:
            raise ValueError('Use interval IDs 0..14.')
        if not 0 <= interval <= 14 or interval in result:
            raise ValueError('Invalid or duplicate normalized interval ID.')
        if not isinstance(settings, dict) or set(settings) - set(defaults):
            raise ValueError('Unknown analysis configuration fields.')
        for master in MASTERS:
            if type(settings.get(master + '_Master')) is not bool:
                raise ValueError('Every known master field must be boolean.')
            if settings[master + '_Master'] and master not in analyzers.ANALYSES:
                raise ValueError('Enabled analysis master is unavailable.')
        for field, minimum in (('NI_MinCompleteAnalysis', 1), ('NI_NAnalysisToDisplay', 2)):
            if type(settings.get(field)) is not int or not minimum <= settings[field]:
                raise ValueError('Invalid analysis memory settings.')
        for field, value in settings.items():
            if field.endswith('_LineActive') and type(value) is not bool:
                raise ValueError('LineActive fields must be boolean.')
            if value is not None and type(value) not in (str, bool, int, float):
                raise ValueError('Analysis settings must contain scalar values.')
            if type(value) in (int, float):
                try:
                    finite = math.isfinite(value)
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValueError('Analysis settings must be finite.')
        try:
            parameters, invalid = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(settings)
        except (KeyError, TypeError, ValueError, OverflowError, IndexError):
            raise ValueError('Incomplete or invalid enabled analysis settings.') from None
        if invalid or not parameters and not data.get('combined'):
            raise ValueError('At least one valid analysis line must be active.')
        result[interval] = dict(settings)
    return result
