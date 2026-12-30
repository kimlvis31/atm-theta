import argparse
import importlib
import sys
import unittest
from pathlib import Path


TEST_MODULES = {
    'test_diagnostics': Path('common/test_diagnostics.py'),
    'test_diagnostics_lifecycle': Path('common/test_diagnostics_lifecycle.py'),
    'test_diagnostics_cli': Path('common/test_diagnostics_cli.py'),
    'test_diagnostics_rules': Path('common/test_diagnostics_rules.py'),
    'test_diagnostics_series': Path('common/test_diagnostics_series.py'),
    'test_diagnostic_dynamic': Path('common/test_diagnostic_dynamic.py'),
    'test_diagnostic_inspection_dynamic': Path('common/test_diagnostic_inspection_dynamic.py'),
    'test_log_archive': Path('common/test_log_archive.py'),
    'test_gpu_jobs_market': Path('research/test_gpu_jobs_market.py'),
    'test_ipc_socket': Path('common/test_ipc_socket.py'),
    'test_prog_config': Path('common/test_prog_config.py'),
    'test_data_manager': Path('common/test_data_manager.py'),
    'test_core_messaging': Path('common/test_core_messaging.py'),
    'test_core_shutdown': Path('common/test_core_shutdown.py'),
    'test_core_logs': Path('common/test_core_logs.py'),
    'test_core_cli': Path('common/test_core_cli.py'),
    'test_log_viewer': Path('common/test_log_viewer.py'),
    'test_model_store': Path('common/test_model_store.py'),
    'test_neural_inference': Path('common/test_neural_inference.py'),
    'test_analysis_packages': Path('common/test_analysis_packages.py'),
    'test_combined_analysis': Path('common/test_combined_analysis.py'),
    'test_trading_context': Path('common/test_trading_context.py'),
    'test_trading_strategy': Path('common/test_trading_strategy.py'),
    'test_strategy_integration': Path('common/test_strategy_integration.py'),
    'test_strategy_execution': Path('common/test_strategy_execution.py'),
    'test_live_core_split': Path('live/test_live_core_split.py'),
    'test_live_cli_launch': Path('live/test_live_cli_launch.py'),
    'test_inspection_logs': Path('live/test_inspection_logs.py'),
    'test_inspection_market': Path('live/test_inspection_market.py'),
    'test_collection_inspection': Path('live/test_collection_inspection.py'),
    'test_collection_minute_coverage': Path('live/test_collection_minute_coverage.py'),
    'test_paper_inspection': Path('live/test_paper_inspection.py'),
    'test_paper_decisions': Path('live/test_paper_decisions.py'),
    'test_analyzer_worker': Path('live/test_analyzer_worker.py'),
    'test_analyzer_control': Path('live/test_analyzer_control.py'),
    'test_analyzer_placement': Path('live/test_analyzer_placement.py'),
    'test_analyzer_pool': Path('live/test_analyzer_pool.py'),
    'test_research_data_manager': Path('research/test_research_data_manager.py'),
    'test_research_core_split': Path('research/test_research_core_split.py'),
    'test_training_input': Path('research/test_training_input.py'),
    'test_safetensors_training': Path('research/test_safetensors_training.py'),
    'test_training_features': Path('research/test_training_features.py'),
    'test_simulation_input': Path('research/test_simulation_input.py'),
    'test_strategy_batch': Path('research/test_strategy_batch.py'),
    'test_example_strategy': Path('research/test_example_strategy.py'),
    'test_research_launch': Path('research/test_research_launch.py'),
}

OPTIONAL_TEST_MODULES = {'test_simulation_paths': Path('research/test_simulation_paths.py'),
                         'test_gpu_tick_comparison': Path('research/test_gpu_tick_comparison.py'),
                         'test_gpu_error_indicators': Path('research/test_gpu_error_indicators.py'),
                         'test_gpu_error_arithmetic': Path('research/test_gpu_error_arithmetic.py'),
                         'test_gpu_error_nna': Path('research/test_gpu_error_nna.py'),
                         'test_gpu_error_trading': Path('research/test_gpu_error_trading.py'),
                         'test_gpu_regression': Path('research/test_gpu_regression.py'),
                         'test_gpu_indicator_batch': Path('research/test_gpu_indicator_batch.py'),
                         'gpu_regression_market': Path('research/gpu_regression_market.py'),
                         'test_gpu_regression_causality': Path('research/test_gpu_regression_causality.py'),
                         'test_gpu_regression_boundaries': Path('research/test_gpu_regression_boundaries.py'),
                         'test_paper_delay_evidence': Path('live/test_paper_delay_evidence.py'),
                         'test_minimum_order_selection': Path('live/test_minimum_order_selection.py'),
                         'test_minimum_order_guard': Path('live/test_minimum_order_guard.py'),
                         'test_minimum_order_rehearsal': Path('live/test_minimum_order_rehearsal.py'),
                         'test_two_symbol_strategy': Path('live/test_two_symbol_strategy.py'),
                         'test_live_trade_test_momentum': Path('live/test_live_trade_test_momentum.py'),
                         'test_live_trade_test_monitor': Path('live/test_live_trade_test_monitor.py'),
                         'test_live_trade_test_monitor_cli': Path('live/test_live_trade_test_monitor_cli.py'),
                         'test_live_aaf': Path('live/test_live_aaf.py'),
                         'test_account_strategy_switch': Path('live/test_account_strategy_switch.py'),
                         'test_master_trade_orders': Path('live/test_master_trade_orders.py'),
                         'test_analyzer_cpu': Path('live/test_analyzer_cpu.py'),
                         'test_live_bar_close': Path('live/test_live_bar_close.py'),
                         'test_live_analysis_latency': Path('live/test_live_analysis_latency.py'),
                         'test_live_no_trade_speed': Path('live/test_live_no_trade_speed.py'),
                         'test_account_shadow': Path('live/test_account_shadow.py'),
                          'test_account_diagnostics': Path('live/test_account_diagnostics.py'),
                         'test_account_stream': Path('live/test_account_stream.py'),
                         'test_order_diagnostics': Path('live/test_order_diagnostics.py'),
                         'test_virtual_user_settings': Path('live/test_virtual_user_settings.py'),
                         'test_paper_shadow': Path('live/test_paper_shadow.py'),
                         'test_account_shadow_speed': Path('live/test_account_shadow_speed.py'),
                         'test_live_paper_performance': Path('live/test_live_paper_performance.py'),
                         'test_live_paper_retention': Path('live/test_live_paper_retention.py'),
                         'test_paper_cancel_race': Path('live/test_paper_cancel_race.py'),
                         'test_paper_handler_expiry': Path('live/test_paper_handler_expiry.py'),
                         'test_live_order_reconciliation': Path('live/test_live_order_reconciliation.py'),
                         'paper_models': Path('live/paper_models.py'),
                         'paper_large_models': Path('live/paper_large_models.py'),
                         'paper_large_switch': Path('live/paper_large_switch.py'),
                         'paper_statistics': Path('live/paper_statistics.py'),
                         'test_neural_benchmark': Path('common/test_neural_benchmark.py'),
                         'test_inference_service': Path('common/test_inference_service.py'),
                         'test_diagnostics_performance': Path('common/test_diagnostics_performance.py'),
                         'test_dynamic_live_limits': Path('live/test_dynamic_live_limits.py'),
                         'test_live_dynamic_inputs': Path('live/test_live_dynamic_inputs.py'),
                         'test_inference_transport': Path('common/test_inference_transport.py'),
                         'test_gpu_runtime': Path('research/test_gpu_runtime.py'),
                         'test_gpu_reference': Path('research/test_gpu_reference.py'),
                         'test_gpu_portfolio_data': Path('research/test_gpu_portfolio_data.py'),
                         'test_gpu_portfolio_parity': Path('research/test_gpu_portfolio_parity.py'),
                         'test_gpu_portfolio_speed': Path('research/test_gpu_portfolio_speed.py'),
                         'test_gpu_portfolio_pathfinder': Path('research/test_gpu_portfolio_pathfinder.py'),
                         'test_gpu_portfolio_long': Path('research/test_gpu_portfolio_long.py'),
                         'test_gpu_simulation': Path('research/test_gpu_simulation.py'),
                         'test_gpu_reports': Path('research/test_gpu_reports.py'),
                         'test_gpu_analysis': Path('research/test_gpu_analysis.py'),
                         'test_optimizer_scale': Path('research/test_optimizer_scale.py'),
                         'test_gpu_indicator_profile': Path('research/test_gpu_indicator_profile.py'),
                         'test_gpu_market_indicators': Path('research/test_gpu_market_indicators.py'),
                         'test_gpu_execution_matrix': Path('research/test_gpu_execution_matrix.py'),
                         'test_gpu_tef_parity': Path('research/test_gpu_tef_parity.py'),
                         'test_parameter_optimizer': Path('research/test_parameter_optimizer.py'),
                         'test_job_diagnostics': Path('research/test_job_diagnostics.py'),
                         'test_streaming_market_analysis': Path('research/test_streaming_market_analysis.py'),
                         'test_gpu_jobs': Path('research/test_gpu_jobs.py'),
                         'test_teffpseeker_baseline': Path('research/test_teffpseeker_baseline.py'),
                         'test_inference_live_load': Path('common/test_inference_live_load.py'),
                         'test_analyzer_memory': Path('live/test_analyzer_memory.py'),
                         'test_dedicated_memory': Path('live/test_dedicated_memory.py'),
                         'test_live_multisymbol_http': Path('live/test_live_multisymbol_http.py'),
                         'test_market_diagnostics': Path('live/test_market_diagnostics.py'),
                         'test_pipeline_diagnostics': Path('live/test_pipeline_diagnostics.py'),
                         'test_live_multisymbol_recheck': Path('live/test_live_multisymbol_recheck.py'),
                         'test_live_multisymbol_load': Path('live/test_live_multisymbol_load.py'),
                         'test_live_multisymbol_timing': Path('live/test_live_multisymbol_timing.py'),
                         'test_live_multisymbol_eof': Path('live/test_live_multisymbol_eof.py'),
                         'test_live_multisymbol_diagnostic': Path('live/test_live_multisymbol_diagnostic.py'),
                         'test_live_multisymbol': Path('live/test_live_multisymbol.py'),
                         'test_live_multisymbol_end': Path('live/test_live_multisymbol_end.py'),
                         'test_live_multisymbol_review': Path('live/test_live_multisymbol_review.py'),
                         'test_analyzer_integration': Path('live/test_analyzer_integration.py'),
                         'test_analyzer_baseline': Path('live/test_analyzer_baseline.py'),
                         'test_analyzer_original': Path('live/test_analyzer_original.py'),
                         'test_analyzer_delivery': Path('live/test_analyzer_delivery.py'),
                         'test_live_collection': Path('live/test_live_collection.py'),
                         'test_live_history_rate': Path('live/test_live_history_rate.py'),
                         'test_live_history_control': Path('live/test_live_history_control.py'),
                         'test_live_history_pipeline': Path('live/test_live_history_pipeline.py'),
                         'test_live_history_writer': Path('live/test_live_history_writer.py'),
                         'test_live_collection_speed': Path('live/test_live_collection_speed.py'),
                         'test_live_function_speed': Path('live/test_live_function_speed.py'),
                         'test_live_stage_speed': Path('live/test_live_stage_speed.py'),
                         'test_live_recovery_scheduler_speed': Path('live/test_live_recovery_scheduler_speed.py')}


def main():
    testDir = Path(__file__).resolve().parent
    sys.dont_write_bytecode = True
    projectDir = testDir.parent
    testPaths = [testDir / 'common', testDir / 'live', testDir / 'research']
    sys.path[:0] = [str(projectDir), str(projectDir / 'src'),
                    str(projectDir / 'src' / 'common'), str(projectDir / 'sys'),
                    *(str(path) for path in testPaths)]

    modules = tuple(TEST_MODULES) + tuple(OPTIONAL_TEST_MODULES)
    parser = argparse.ArgumentParser(description='Run selected ATM test modules.')
    parser.add_argument('modules', nargs='*', metavar='MODULE', help=', '.join(modules))
    parser.add_argument('--case', action='append', default=[], metavar='[MODULE.]CLASS.METHOD')
    args = parser.parse_args()
    selected = args.modules or tuple(TEST_MODULES)
    if args.case and not args.modules:
        parser.error('--case requires explicit modules.')
    if args.case and len(set(selected)) != len(selected):
        parser.error('Duplicate module selection.')
    if 'test_teffpseeker_baseline' in selected and len(selected) != 1:
        parser.error('Run the external Seeker baseline in a dedicated process.')
    if 'test_analyzer_original' in selected and len(selected) != 1:
        parser.error('The original Analyzer benchmark requires its own process.')
    if any(name in selected for name in ('test_gpu_regression','gpu_regression_market')) and len(selected) != 1:
        parser.error('GPU regression and public market preparation each require a dedicated process.')
    for name in selected:
        if name not in modules:
            parser.error(f'Unknown test module: {name}')

    cases = {}
    for case in args.case:
        parts = case.split('.')
        if len(parts) == 2 and len(selected) == 1:
            name, (cls, method) = selected[0], parts
        elif len(parts) == 3:
            name, cls, method = parts
        else:
            parser.error(f'Invalid or ambiguous case: {case}')
        if name not in selected or not cls.isidentifier() or not method.isidentifier() or not method.startswith('test'):
            parser.error(f'Invalid case: {case}')
        key = (name, cls, method)
        if key in cases:
            parser.error(f'Duplicate case: {case}')
        cases[key] = case

    suite = unittest.TestSuite()
    for name in selected:
        module = importlib.import_module(name)
        if not args.case:
            suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
            continue
        module_cases = [(cls, method) for mod, cls, method in cases if mod == name]
        if not module_cases:
            parser.error(f'No cases specified for module: {name}')
        for cls, method in module_cases:
            test_class = getattr(module, cls, None)
            if (not isinstance(test_class, type) or not issubclass(test_class, unittest.TestCase)
                    or test_class.__module__ != module.__name__
                    or not callable(getattr(test_class, method, None))):
                parser.error(f'Unknown case: {name}.{cls}.{method}')
            suite.addTest(test_class(method))

    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
elif __name__ == '__mp_main__' and sys.argv[1:] == ['test_analyzer_original']:
    # A spawned worker must load the same revision as the benchmark parent.
    import test_analyzer_original
