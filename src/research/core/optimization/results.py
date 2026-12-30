"""Seeker-compatible result documents and per-target trade configurations."""
from copy import deepcopy
import json
import os
import ntpath
from pathlib import Path
import uuid

from .jobs import validate_code


class OptimizationResultStore:
    def __init__(self, project):
        self.project = Path(project).resolve()
        self.root = Path(project).resolve() / 'sys/data/research/core/optimization'

    def _folder(self, code):
        validate_code(code)
        folder = self.root / code
        # Reject redirected storage rather than writing outside the project.
        for path in (self.root, *self.root.parents, folder):
            if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
                raise ValueError('Optimization storage cannot contain links or junctions.')
        return folder

    def exists(self, code):
        return self._folder(code).exists()

    def read(self, code):
        folder = self._folder(code)
        with (folder / (code + '_result.json')).open(encoding = 'utf-8') as source:
            return json.load(source)

    def read_trade_config(self, code, target):
        validate_code(str(target))
        with (self._folder(code) / f'{code}_{target}_tc.tc').open(encoding = 'utf-8') as source:
            return json.load(source)

    def list(self):
        if not self.root.exists():
            return []
        return sorted(path.name for path in self.root.iterdir()
                      if path.is_dir() and not path.name.startswith('.') and
                      (path / (path.name + '_result.json')).is_file())

    def save(self, code, time, results):
        """Publish the complete result directory atomically, never overwrite."""
        destination = self._folder(code)
        if destination.exists():
            raise ValueError('Optimization result code already exists.')
        document = {'rCode': code, 'time': time, 'results': deepcopy(results)}
        def check(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    normalized = str(key).replace('_', '').replace('-', '').lower()
                    if any(word in normalized for word in ('password', 'secret', 'credential', 'apikey', 'token')):
                        raise ValueError('Credentials cannot be stored in optimization results.')
                    check(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    check(child)
            elif isinstance(value, str) and (ntpath.isabs(value) or value.startswith('/')):
                raise ValueError('Absolute paths cannot be stored in optimization results.')
        check(document)
        expected = {'config', 'genTime_ns', 'simulationCode', 'positionSymbol', 'bestResult', 'records'}
        bestFields = {'repetitionIndex', 'tradeParams', 'modelParams', 'finalBalance',
                      'growthRate', 'volatility', 'tradeVolume', 'score', 'nTrades'}
        exports = {}
        for target, item in document['results'].items():
            validate_code(str(target))
            if set(item) != expected or set(item['bestResult']) != bestFields:
                raise ValueError('Optimization result fields must match Seeker results.')
            if any(set(record) != bestFields for record in item['records']):
                raise ValueError('Optimization improvement record fields must match Seeker results.')
            st, best = item['config'], item['bestResult']
            leverage = st['leverage']
            if type(leverage) is float and leverage.is_integer():
                leverage = int(leverage)
            exports[str(target)] = {'leverage': leverage, 'isolated': st['isolated'],
                'direction': st.get('direction', 'BOTH'), 'orderType': st['orderType'],
                'orderOffset': None if st['orderType'] == 'MARKET' else st['orderOffset'],
                'fullStopLossImmediate': best['tradeParams'][0],
                'fullStopLossClose': best['tradeParams'][1], 'postStopLossReentry': st['pslReentry'],
                'teff_functionType': st.get('exitFunctionType'),
                'teff_functionParams': list(best['modelParams']['strategy'] if isinstance(best['modelParams'], dict) and
                                          'strategy' in best['modelParams'] else best['modelParams'])}
            if 'strategyType' in st:
                exports[str(target)].pop('teff_functionType')
                exports[str(target)].pop('teff_functionParams')
                exports[str(target)]['strategyType'] = st['strategyType']
                parameters = best['modelParams']
                exports[str(target)]['strategyParams'] = deepcopy(parameters.get('strategy', parameters))
                input_kind = st.get('strategyInputKind')
                if input_kind is None and parameters.get('analysis'):
                    from ..simulation.gpu.strategy_registry import load_registry
                    registered = load_registry(self.project)
                    try:
                        input_kind = registered.resolve(st['strategyType']).input_kind
                    except ValueError:
                        # Older general-strategy results remain portable even
                        # when their original local strategy is not installed.
                        input_kind = None
                if input_kind == 'kline_window':
                    exports[str(target)]['strategyParams'].update(parameters.get('analysis', {}))
        # Serialize before creating any directories so malformed data has no side effects.
        files = {code + '_result.json': json.dumps(document, indent = 4, allow_nan = False)}
        files.update({f'{code}_{target}_tc.tc': json.dumps(value, indent = 4, allow_nan = False)
                      for target, value in exports.items()})
        self.root.mkdir(parents = True, exist_ok = True)
        staging = self.root / ('.' + code + '-' + uuid.uuid4().hex)
        staging.mkdir()
        try:
            for name, content in files.items():
                with (staging / name).open('x', encoding = 'utf-8') as output:
                    output.write(content)
                    output.flush()
                    os.fsync(output.fileno())
            staging.rename(destination)
        except BaseException:
            for path in staging.iterdir():
                path.unlink()
            staging.rmdir()
            raise
        return document
