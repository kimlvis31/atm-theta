#!/bin/sh
tests_dir=$(dirname -- "$0") || exit 1
exec "$tests_dir/../.venv/bin/python" "$tests_dir/run_tests.py"
