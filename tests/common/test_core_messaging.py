import ast
import unittest
from pathlib import Path
from unittest import mock

from common.communication.core_messaging import CoreIPC
from common.runtime.core_startup import waitForManager, cleanupProcesses
from common.ipc import _THREADTYPE_MT, _THREADTYPE_AT
from common.runtime.loader import loadTradeManager


class CoreMessagingTests(unittest.TestCase):
    def testCoreSourceSyntaxWithoutApplicationImports(self):
        projectPath = Path(__file__).resolve().parents[2]
        sourceRoots = (projectPath / 'src' / 'common',
                       projectPath / 'src' / 'live' / 'core',
                       projectPath / 'src' / 'research' / 'core')
        for sourceRoot in sourceRoots:
            for sourcePath in sorted(sourceRoot.rglob('*.py')):
                with self.subTest(source = sourcePath.relative_to(projectPath)):
                    ast.parse(sourcePath.read_text(encoding = 'utf-8'),
                              filename = str(sourcePath))

    def testCoreIPCHandlerReferencesResolveToClassMethods(self):
        projectPath = Path(__file__).resolve().parents[2]
        sourceRoots = (projectPath / 'src' / 'common',
                       projectPath / 'src' / 'live' / 'core',
                       projectPath / 'src' / 'research' / 'core')
        for sourceRoot in sourceRoots:
            for sourcePath in sorted(sourceRoot.rglob('*.py')):
                if sourcePath.name == 'gui_manager.py':
                    continue
                tree = ast.parse(sourcePath.read_text(encoding = 'utf-8'),
                                 filename = str(sourcePath))
                for classNode in (node for node in ast.walk(tree)
                                  if isinstance(node, ast.ClassDef)):
                    methods = {node.name for node in classNode.body
                               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
                    for methodNode in (node for node in classNode.body
                                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
                        for node in ast.walk(methodNode):
                            if (isinstance(node, ast.Attribute)
                                    and isinstance(node.value, ast.Name)
                                    and node.value.id == 'self'
                                    and node.attr.startswith(('__far_', '__farr_'))):
                                with self.subTest(source = sourcePath.relative_to(projectPath),
                                                  className = classNode.name,
                                                  method = methodNode.name,
                                                  handler = node.attr):
                                    self.assertIn(node.attr, methods)

    def testOptionalGUIAndNormalIPCRemainSeparate(self):
        assistant = mock.Mock(processName = 'TRADEMANAGER', programID = 'live-core')
        coreIPC   = CoreIPC(assistant)

        coreIPC.sendFAR('GUI', 'onAccountUpdate', {'localID': 'virtual'})
        coreIPC.sendPRDEDIT('GUI', 'ACCOUNTS', {})
        coreIPC.sendPRDREMOVE('GUI', 'ACCOUNTS')
        self.assertEqual(assistant.mock_calls, [])

        coreIPC.sendFAR('DATAMANAGER', 'readMarketData', {'symbol': 'BTCUSDT'})
        assistant.sendFAR.assert_called_once_with(targetProcess  = 'DATAMANAGER',
                                                  functionID     = 'readMarketData',
                                                  functionParams = {'symbol': 'BTCUSDT'},
                                                  farrHandler    = None,
                                                  farrHandlerThread = _THREADTYPE_MT)
        callback = mock.Mock()
        coreIPC.sendFAR('DATAMANAGER', 'readMarketData', None, callback, _THREADTYPE_AT)
        assistant.sendFAR.assert_called_with(targetProcess  = 'DATAMANAGER',
                                             functionID     = 'readMarketData',
                                             functionParams = None,
                                             farrHandler    = callback,
                                             farrHandlerThread = _THREADTYPE_AT)
        coreIPC.sendFARR(targetProcess = 'live-gui/GUI', functionResult = True, requestID = 7)
        assistant.sendFARR.assert_called_once_with(targetProcess = 'live-gui/GUI', functionResult = True, requestID = 7)
        self.assertEqual(coreIPC.processName, 'TRADEMANAGER')
        self.assertEqual(coreIPC.programID, 'live-core')

        coreIPC.guiRecipient = 'live-gui/GUI'
        coreIPC.sendPRDEDIT('GUI', 'ACCOUNTS', {'virtual': {}})
        assistant.sendPRDEDIT.assert_called_once_with(targetProcess = 'live-gui/GUI',
                                                      prdAddress    = 'ACCOUNTS',
                                                      prdContent    = {'virtual': {}})

    def testInitializationFailureReportsChildAndCleansOnlyOwnedProcesses(self):
        assistant = mock.Mock()
        assistant.getPRD.return_value = '#INVALIDADDRESS#'
        failed = mock.Mock(pid = 100, exitcode = 1)
        failed.is_alive.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'DATAMANAGER.*exit code: 1'):
            waitForManager(assistant, 'DATAMANAGER', failed)

        waiting = mock.Mock(pid = 101, exitcode = None)
        waiting.is_alive.return_value = True
        unstarted = mock.Mock(pid = None)
        cleanupProcesses({'DATAMANAGER': failed, 'TRADEMANAGER': waiting, 'ANALYZER0': unstarted}, timeout_s = 0)
        waiting.terminate.assert_called_once_with()
        unstarted.join.assert_not_called()
        unstarted.terminate.assert_not_called()

    def testTradeManagerLoaderImportsOnlyTheRequestedRole(self):
        for programID, moduleName in (('live-core', 'live.core.trading.trade_manager'),
                                       ('research-core', 'research.core.trading.trade_manager')):
            with self.subTest(programID = programID), mock.patch('common.runtime.loader.importlib.import_module') as importer:
                managerClass = object()
                importer.return_value.TradeManager = managerClass
                self.assertIs(loadTradeManager(programID), managerClass)
                importer.assert_called_once_with(moduleName)
        with mock.patch('common.runtime.loader.importlib.import_module') as importer:
            with self.assertRaises(ValueError):
                loadTradeManager('live-gui')
            importer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
