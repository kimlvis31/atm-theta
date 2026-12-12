import argparse
import sys
import unittest
from pathlib import Path


def main():
    testDir = Path(__file__).resolve().parent
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(testDir.parent / 'src'), str(testDir / 'common')]

    modules = ('test_ipc_socket', 'test_prog_config')
    parser = argparse.ArgumentParser(description='Run selected ATM test modules.')
    parser.add_argument('modules', nargs='*', metavar='MODULE', help=', '.join(modules))
    selected = parser.parse_args().modules or modules
    for name in selected:
        if name not in modules:
            parser.error(f'Unknown test module: {name}')

    suite = unittest.defaultTestLoader.loadTestsFromNames(selected)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
