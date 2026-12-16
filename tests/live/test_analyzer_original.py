"""Replay the pinned pre-refactor suite from the local Git database, without a checkout."""
import importlib
import os
import subprocess
import sys
from importlib.abc import MetaPathFinder, SourceLoader
from importlib.util import spec_from_loader
from pathlib import Path


REVISION = 'ea822c8502251d9c541a85b01ef397f185b7ed6f'
ROOT = Path(__file__).resolve().parents[2]
SOURCES = {'live.core.market_analysis.' + name: 'src/live/core/market_analysis/' + name + '.py'
           for name in ('analyzer', 'currency_analysis', 'currency_analyses')}
SOURCES.update({name: 'tests/live/' + name + '.py'
                for name in ('test_analyzer_baseline', 'test_analyzer_integration')})

# Compare the original result buffer with the same validation-compatible fixtures.
if os.getenv('ATM_ANALYZER_ORIGINAL') == 'analysis_history_size':
    REVISION = 'b7885147b74d061f685a316caa9657c37fc3ca8b'
    SOURCES = {'live.core.market_analysis.' + name: 'src/live/core/market_analysis/' + name + '.py'
               for name in ('currency_analysis_record', 'currency_analyses')}
    SOURCES['live.core.trading.accounts.account'] = 'src/live/core/trading/accounts/account.py'


class OriginalSources(MetaPathFinder, SourceLoader):
    def find_spec(self, fullname, path = None, target = None):
        if fullname in SOURCES:
            return spec_from_loader(fullname, self)

    def get_filename(self, fullname):
        return str(ROOT / SOURCES[fullname])

    def get_data(self, path):
        name = Path(path).relative_to(ROOT).as_posix()
        if name not in SOURCES.values():
            raise OSError(path)
        return subprocess.check_output(['git', '--no-replace-objects', 'show', REVISION + ':' + name], cwd = ROOT)


if set(sys.modules).intersection(SOURCES):
    raise RuntimeError('Run the original Analyzer benchmark alone via tests/run_tests.py')
sys.meta_path.insert(0, OriginalSources())


def load_tests(loader, tests, pattern):
    original = importlib.import_module('test_analyzer_baseline')
    return loader.loadTestsFromModule(original)
