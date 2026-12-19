"""CLI validation, lifecycle and small real CUDA jobs with memory-backed file IO."""
import asyncio
import io
from pathlib import Path
import queue
import threading
import unittest
from unittest import mock

from research.core.cli import gpu_jobs
from research.core.cli.commands import ResearchCommands


class GPUInputTests(unittest.TestCase):
    def test_explicit_precision_and_defaults_are_independent_of_global_precision(self):
        from research.core.simulation.gpu import precision
        project=Path(__file__).resolve().parents[2]
        data={'strategy':'target','symbols':{'BTCUSDT':{}},'data':{'prices':'a.npy','analysis':'b.npy'},
              'parameterSpecs':[{'name':'scale','minimum':.1,'maximum':1}]}
        path=project/'scripts/research/optimization/example.json'
        with mock.patch.object(gpu_jobs,'safe_path',return_value=path),\
             mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:dict(data)),\
             mock.patch.object(precision,'DATATYPE_PRECISION',64):
            self.assertEqual(gpu_jobs.prepare(project,'example.json','optimization')['input']['precision'],32)
            data['precision']='FP16'
            self.assertEqual(gpu_jobs.prepare(project,'example.json','optimization')['input']['precision'],16)
            for value in (4,8,64,'FP4','FP8','FP64',True):
                data['precision']=value
                with self.subTest(precision=value),self.assertRaises(ValueError):
                    gpu_jobs.prepare(project,'example.json','optimization')
            data.pop('parameterSpecs');data['parameters']=[[1]];data.pop('precision')
            self.assertEqual(gpu_jobs.prepare(project,'example.json','simulation')['input']['precision'],32)
            data['precision']='FP64'
            self.assertEqual(gpu_jobs.prepare(project,'example.json','simulation')['input']['precision'],64)

    def test_reject_external_and_hidden_paths(self):
        project=Path(__file__).resolve().parents[2]
        for name in (str(project/'README.md'),'../outside.npy','.git/config'):
            with self.subTest(path=name),self.assertRaises((ValueError,OSError)):
                gpu_jobs.safe_path(project,name,'.npy')

    def test_duplicate_json_fields_rejected(self):
        path=mock.Mock()
        path.open.return_value=io.BytesIO(b'{"strategy":"target","strategy":"sma"}')
        with self.assertRaises(ValueError):gpu_jobs.read_json(path)

    def test_input_size_bounded(self):
        path=mock.Mock();path.open.return_value=io.BytesIO(b' '*30)
        with self.assertRaisesRegex(ValueError,'size limit'):gpu_jobs.read_json(path,10)

    def test_explicit_source_contract(self):
        project=Path(__file__).resolve().parents[2]
        data={'strategy':'target','symbols':{'BTCUSDT':{}},'data':{'prices':'a.npy'},'parameters':[[1]]}
        path=project/'scripts/research/optimization/example.json'
        with mock.patch.object(gpu_jobs,'safe_path',return_value=path),mock.patch.object(gpu_jobs,'read_json',return_value=data):
            with self.assertRaisesRegex(ValueError,'data fields'):
                gpu_jobs.prepare(project,'example.json','simulation')


class GPUJobLifecycleTests(unittest.TestCase):
    def test_strategy_without_native_fp16_is_rejected_before_market_loading(self):
        project=Path(__file__).resolve().parents[2]
        jobs=gpu_jobs.OptimizationJobs(project)
        self.addCleanup(jobs.close)
        with mock.patch('research.core.simulation.gpu.precision.require_precision',return_value=16),\
             mock.patch('research.core.simulation.gpu.strategy_precision.require_strategy_precision',side_effect=NotImplementedError('strategy has no native FP16')),\
             mock.patch('research.core.optimization.results.OptimizationResultStore.exists',return_value=False),\
             mock.patch.object(gpu_jobs,'_load_arrays') as load:
            code=jobs.start({'kind':'optimization','project':str(project),
                'input':{'jobCode':'unsupported_strategy','strategy':'target','precision':16}})
            with jobs.manager._condition:
                jobs.manager._condition.wait_for(lambda:jobs.status(code)['state']=='failed',timeout=2)
            self.assertEqual(jobs.status(code)['state'],'failed')
            self.assertIn('no native FP16',jobs.status(code)['error'])
        load.assert_not_called()

    def test_unsupported_precision_fails_before_market_loading_without_fallback(self):
        project=Path(__file__).resolve().parents[2]
        jobs=gpu_jobs.OptimizationJobs(project)
        self.addCleanup(jobs.close)
        with mock.patch('research.core.simulation.gpu.precision.require_precision',side_effect=RuntimeError('native FP16 unavailable')) as required,\
             mock.patch('research.core.optimization.results.OptimizationResultStore.exists',return_value=False),\
             mock.patch.object(gpu_jobs,'_load_arrays') as load:
            code=jobs.start({'kind':'optimization','input':{'jobCode':'unsupported_precision','precision':'FP16'}})
            with jobs.manager._condition:
                jobs.manager._condition.wait_for(lambda:jobs.status(code)['state']=='failed',timeout=2)
            status=jobs.status(code)
        self.assertEqual(status['state'],'failed')
        self.assertEqual(status['precision'],16)
        self.assertEqual(status['precisionMode'],'FP16')
        self.assertIn('native FP16 unavailable',status['error'])
        required.assert_called_once_with('optimization','FP16')
        load.assert_not_called()

    def test_nonblocking_start_stop_and_join(self):
        jobs=gpu_jobs.GPUJobs();entered=threading.Event()
        def work(job):
            entered.set();jobs._stop.wait(2)
            with jobs._lock:jobs._state['status']='STOPPED'
        with mock.patch.object(jobs,'_run',side_effect=work):
            jobs.start({'kind':'simulation','input':{'jobCode':'test'}})
            self.assertTrue(entered.wait(1))
            self.assertTrue(jobs._thread.is_alive())
            with self.assertRaises(ValueError):jobs.start({'kind':'simulation','input':{}})
            jobs.close()
        self.assertFalse(jobs._thread.is_alive())
        self.assertEqual(jobs.status()['status'],'STOPPED')

    def test_status_commands_do_not_send_ipc(self):
        console=mock.Mock();commands=ResearchCommands(console)
        self.assertTrue(commands.execute('optimization',['status']))
        self.assertTrue(commands.execute('simulation',['gpu','stop']))
        self.assertTrue(commands.execute('optimization',['result']))
        console.request.assert_not_called()
        commands.cancelInputs()


class GPUActualWorkerTests(unittest.TestCase):
    def test_existing_export_sma_worker_from_memory_npy(self):
        import numpy
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA is required')
        project=Path(__file__).resolve().parents[2]
        names=['OPENTIME','CLOSETIME','KLINE_OPENPRICE','KLINE_HIGHPRICE','KLINE_LOWPRICE',
               'KLINE_CLOSEPRICE','KLINE_NTRADES','KLINE_VOLBASE','KLINE_VOLQUOTE',
               'KLINE_VOLBASETAKERBUY','KLINE_VOLQUOTETAKERBUY']
        rows=[]
        for i in range(20):
            price=100+i*.25
            rows.append([1767225600+i*60,1767225659+i*60,price,price+1,price-1,price+.1,10,10,1000,5,500])
        buffer=io.BytesIO();numpy.save(buffer,numpy.array(rows,dtype=numpy.float64));payload=buffer.getvalue()
        descriptor={'positionSymbol':'BTCUSDT','indexIdentifier':dict(zip(names,range(len(names))))}
        data={'strategy':'sma','symbols':{'BTCUSDT':{'market_fee':0,'limit_fee':0}},
              'data':{'exports':[{'data':'outputs/analysis_exports/memory_data.npy',
                                 'descriptor':'outputs/analysis_exports/memory_descriptor.json'}]},
              'parameters':[[.5]],'analysisParameters':{'nSamples':3}}
        console=mock.Mock();console.pathProject=str(project)
        console._closed=threading.Event();console._shutdownRequested=threading.Event();console._commands=queue.Queue()
        commands=ResearchCommands(console)
        actual_load=numpy.load
        async def ask(prompt):return 'yes'
        def path(root,name,suffix):return Path(root)/name
        def read(path):return descriptor if path.name.endswith('descriptor.json') else data
        # Only file IO is backed by in-memory NPY bytes; all analysis, strategy,
        # kernel launches, account updates and thread shutdown run unchanged.
        with mock.patch.object(gpu_jobs,'safe_path',side_effect=path),mock.patch.object(gpu_jobs,'read_json',side_effect=read),\
             mock.patch.object(numpy,'load',side_effect=lambda *args,**kwargs:actual_load(io.BytesIO(payload),allow_pickle=False)):
            self.assertTrue(asyncio.run(commands.readCommand('simulation gpu start --file memory.json',ask)))
            event,token=console._commands.get_nowait()
            self.assertEqual(event,'research-launch')
            commands.dispatchLaunch(token)
            commands._gpu._thread.join(30)
            self.assertFalse(commands._gpu._thread.is_alive())
            self.assertEqual(commands._gpu.status()['status'],'COMPLETED',commands._gpu.status())
            output=commands._gpu.result()
            self.assertEqual(len(output['candidates']),1)
            # The rising market leaves an open long. With zero fees the wallet
            # remains 1000; profit is unrealized and appears in margin balance.
            self.assertEqual(output['candidates'][0][0],1000)
            self.assertGreater(output['candidates'][0][1],1000)
            self.assertGreater(output['candidates'][0][2],0)
            data.pop('parameters');data.pop('analysisParameters')
            data['parameterSpecs']=[{'name':'scale','minimum':.25,'maximum':.75,'decimals':2},
                {'name':'nSamples','minimum':3,'maximum':3,'decimals':0,'kind':'analysis'}]
            data['optimizer']={'seeker_points':2,'batch_size':8,'max_steps':1,'repetitions':1}
            self.assertTrue(asyncio.run(commands.readCommand('optimization start --file memory.json',ask)))
            event,token=console._commands.get_nowait()
            with mock.patch('research.core.optimization.results.OptimizationResultStore.exists', return_value=False),\
                 mock.patch('research.core.optimization.results.OptimizationResultStore.save', side_effect=lambda code,time,results: {'rCode':code,'time':time,'results':results}):
                commands.dispatchLaunch(token)
                manager=commands._optimization.manager
                # Close only after the running worker has naturally completed.
                import time
                deadline=time.monotonic()+30
                while manager.status()['state'] not in ('completed','failed','cancelled') and time.monotonic()<deadline:
                    threading.Event().wait(.01)
                self.assertEqual(manager.status()['state'],'completed',manager.status())
                saved=commands._optimization.result()
                self.assertIn('modelParams',saved['results']['0']['bestResult'])
            commands.cancelInputs()
        console.request.assert_not_called()

    def test_gpu_start_requires_explicit_file(self):
        console=mock.Mock();commands=ResearchCommands(console)
        async def ask(prompt):raise AssertionError('Invalid syntax must not prompt')
        handled=asyncio.run(commands.readCommand('optimization start',ask))
        self.assertTrue(handled)
        console.notify.assert_called()
        console.request.assert_not_called()
        commands.cancelInputs()
