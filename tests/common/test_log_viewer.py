import fnmatch
import io
import json
import os
import subprocess
import sys
import time
import unittest
import uuid
from datetime import date
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import psutil

from common.logs.viewer import LogTail, SLOT_SIZE, readSlot, writeSlot, sanitizeStyled, runViewer
from common.logs.viewer_manager import LogViewerManager


def record(message, process = 'MAIN', level = 'INFO', styled = None):
    value = {'timestamp': '2026-12-12T00:00:00Z', 'process': process, 'level': level,
             'pid': 12, 'module': 'test', 'message': message,
             'styled': message + '\n' if styled is None else styled}
    return json.dumps(value, ensure_ascii = False).encode('utf-8') + b'\n'


class MemoryFiles:
    def __init__(self):
        self.files = {}
        self.handles = []

    def put(self, path, content, inode = 1):
        self.files[Path(path)] = (content, inode)

    def stat(self, path):
        if path not in self.files:
            raise FileNotFoundError(str(path))
        content, inode = self.files[path]
        return SimpleNamespace(st_size = len(content), st_dev = 1, st_ino = inode)

    def open(self, path):
        if path not in self.files:
            raise FileNotFoundError(str(path))
        stream = io.BytesIO(self.files[path][0])
        self.handles.append(stream)
        return stream

    def glob(self, directory, pattern):
        return [path for path in self.files if path.parent == directory
                and fnmatch.fnmatch(path.name, pattern)]


class FakeMemory:
    def __init__(self):
        self.buf = bytearray(SLOT_SIZE * 2)
        self.name = 'in-memory-viewer'
        self.close = mock.Mock()
        self.unlink = mock.Mock()


class LogViewerTests(unittest.TestCase):
    def setUp(self):
        self.files = MemoryFiles()
        self.today = date(2026, 12, 12)
        self.directory = Path('/in-memory/logs/live/core')
        self.path = self.directory / '2026-12-12.log'
        self.statPatch = mock.patch.object(Path, 'stat', lambda path: self.files.stat(path))
        self.globPatch = mock.patch.object(Path, 'glob', lambda path, pattern: self.files.glob(path, pattern))
        self.statPatch.start()
        self.globPatch.start()
        self.addCleanup(self.statPatch.stop)
        self.addCleanup(self.globPatch.stop)

    def tail(self, **options):
        return LogTail(self.directory, clock = lambda: self.today, opener = self.files.open, **options)

    def messages(self, tail):
        return [value['message'] for value, _ in tail.records]

    def testPartialUTF8AndMalformedLinesNeverProducePartialRecords(self):
        data = record('한글 메시지')
        split = data.index('글'.encode('utf-8')) + 1
        self.files.put(self.path, data[:split])
        tail = self.tail()
        tail.poll()
        self.assertEqual(self.messages(tail), [])
        self.files.put(self.path, data + b'{bad json}\n' + record('next'))
        tail.poll()
        self.assertEqual(self.messages(tail), ['한글 메시지', 'next'])
        self.assertTrue(all(stream.closed for stream in self.files.handles))

    def testDateAndSizeRotationDrainPreviousInodeBeforeFollowingNewFile(self):
        self.files.put(self.path, record('first'))
        tail = self.tail()
        tail.poll()
        self.files.put(self.directory / '2026-12-12.1.log', record('first') + record('before rotation'))
        self.files.put(self.path, record('new file'), inode = 2)
        tail.poll()
        self.assertEqual(self.messages(tail), ['first', 'before rotation', 'new file'])
        self.today = date(2026, 12, 13)
        self.files.put(self.path, record('new file') + record('last yesterday'), inode = 2)
        self.files.put(self.directory / '2026-12-13.log', record('today'), inode = 3)
        tail.poll()
        self.assertEqual(self.messages(tail)[-2:], ['last yesterday', 'today'])

    def testSameInodeTruncationRestartsAtBeginning(self):
        self.files.put(self.path, record('long message ' * 20))
        tail = self.tail()
        tail.poll()
        self.files.put(self.path, record('short'))
        tail.poll()
        self.assertEqual(self.messages(tail)[-1], 'short')

    def testSeveralSizeRotationsBetweenPollsFollowEveryArchiveNumerically(self):
        self.files.put(self.path, record('first'), inode = 1)
        tail = self.tail()
        tail.poll()
        self.files.put(self.directory / '2026-12-12.9.log', record('first') + record('last in ninth'), inode = 1)
        self.files.put(self.directory / '2026-12-12.10.log', record('tenth'), inode = 2)
        self.files.put(self.directory / '2026-12-12.11.log', record('eleventh'), inode = 3)
        self.files.put(self.path, record('active'), inode = 4)
        tail.poll()
        self.assertEqual(self.messages(tail), ['first', 'last in ninth', 'tenth', 'eleventh', 'active'])
        self.assertTrue(tail.caughtUp())

    def testRotationBudgetResumesArchiveAndContinuesAcrossMidnight(self):
        self.files.put(self.path, record('first'), inode = 1)
        tail = self.tail()
        tail.poll()
        # JSONL stores both message and styled, so 60 records total about 1.45 MiB.
        large = b''.join(record('detail ' + str(index) + 'x' * 12000) for index in range(60))
        self.files.put(self.directory / '2026-12-12.1.log', record('first') + large, inode = 1)
        self.files.put(self.path, record('yesterday active'), inode = 2)
        self.today = date(2026, 12, 13)
        self.files.put(self.directory / '2026-12-13.1.log', record('today archive'), inode = 3)
        self.files.put(self.directory / '2026-12-13.log', record('today active'), inode = 4)
        tail.poll()
        self.assertFalse(tail.caughtUp())
        tail.poll()
        self.assertTrue(tail.caughtUp())
        self.assertEqual(len(self.messages(tail)), 64)
        self.assertEqual(self.messages(tail)[-3:], ['yesterday active', 'today archive', 'today active'])

    def testClearSkipsOldRecordsAndIncompleteOldRecordWithoutWritingFiles(self):
        partial = record('unfinished')
        self.files.put(self.path, record('old') + partial[:-5])
        original = self.files.files.copy()
        tail = self.tail()
        tail.poll()
        tail.clear()
        tail.poll()
        self.assertEqual(self.messages(tail), [])
        self.assertEqual(self.files.files, original)
        self.files.put(self.path, record('old') + partial + record('after clear'))
        tail.poll()
        self.assertEqual(self.messages(tail), ['after clear'])

    def testClearBeforeFirstLogCreationAndMissingMidnightFile(self):
        tail = self.tail()
        tail.clear()
        tail.poll()
        self.assertIn('Waiting', tail.error)
        self.files.put(self.path, record('created'))
        tail.poll()
        self.assertEqual(self.messages(tail), ['created'])
        self.today = date(2026, 12, 13)
        self.files.put(self.path, record('created') + record('late previous day'))
        tail.poll()
        self.assertEqual(self.messages(tail)[-1], 'late previous day')

    def testHistoryAndOversizedFragmentsAreBounded(self):
        self.files.put(self.path, b''.join(record(str(number)) for number in range(8)))
        tail = self.tail(historyLimit = 3, maxHistoryBytes = 1000)
        tail.poll()
        self.assertEqual(self.messages(tail), ['5', '6', '7'])
        self.assertLessEqual(tail.historyBytes, 1000)
        tail._consume(b'x' * (1024 * 1024 + 1))
        self.assertEqual(tail.fragment, b'')
        tail._consume(b'ignored\n' + record('valid'))
        self.assertEqual(self.messages(tail)[-1], 'valid')

    def testFilteringKeepsExactStyledBlankAndMultilineText(self):
        styled = '\x1b[31mfirst\n\nsecond\x1b[0m\n'
        self.files.put(self.path, record('first\n\nsecond', 'ANALYZER2', 'ERROR', styled)
                       + record('first debug', 'MAIN', 'DEBUG') + record('other', 'SIMULATOR3'))
        tail = self.tail()
        tail.poll()
        state = {'process': 'ANALYZER', 'level': 'WARNING', 'search': 'SECOND', 'lines': 10}
        self.assertEqual(tail.visible(state), [styled])
        state.update(process = 'SIMULATOR', level = 'DEBUG', search = '')
        self.assertEqual(tail.visible(state), ['other\n'])
        state.update(process = 'ALL', lines = 1)
        self.assertEqual(tail.visible(state), ['other\n'])

    def testSanitizerOnlyReplaysSGRAndPreservesLayout(self):
        text = '\x1b[31mred\x1b[0m\n\n\tvalue\x1b[2J\x1b]0;title\x07\r\b\x9b'
        self.assertEqual(sanitizeStyled(text), '\x1b[31mred\x1b[0m\n\n\tvalue')

    def testSharedStateRejectsTornPayload(self):
        memory = FakeMemory()
        value = {'search': '한글', 'clear': 2}
        writeSlot(memory.buf, 0, value)
        self.assertEqual(readSlot(memory.buf, 0), value)
        memory.buf[37] ^= 1
        self.assertIsNone(readSlot(memory.buf, 0))
        with self.assertRaises(ValueError):
            writeSlot(memory.buf, 0, {'search': 'x' * SLOT_SIZE})

    def testOpenReusesOneWindowAndCommandsImmediatelyPublishAndCleanup(self):
        memory = FakeMemory()
        child = mock.Mock()
        child.poll.return_value = None
        manager = LogViewerManager('/project', 'live-core')
        with mock.patch.object(manager, '_terminal', side_effect = lambda args: (args, {})), \
                mock.patch('common.logs.viewer_manager.shared_memory.SharedMemory', return_value = memory), \
                mock.patch('common.logs.viewer_manager.subprocess.Popen', return_value = child) as popen, \
                mock.patch('common.logs.viewer_manager.threading.Thread'):
            self.assertIn('launch requested', manager.command('open'))
            self.assertIn('already open', manager.command('open'))
            self.assertEqual(popen.call_count, 1)
            argv = popen.call_args.args[0]
            self.assertEqual(argv[0], __import__('sys').executable)
            self.assertNotIn('shell', popen.call_args.kwargs)
            manager.command('filter', process = 'ANALYZER2', level = 'ERROR', search = 'a;b', lines = 25)
            manager.command('pause')
            manager.command('clear')
            state = readSlot(memory.buf, 0)
            self.assertEqual((state['process'], state['level'], state['search'], state['lines']),
                             ('ANALYZER2', 'ERROR', 'a;b', 25))
            self.assertTrue(state['paused'])
            self.assertEqual(state['clear'], 1)
            manager.command('resume')
            manager.command('reset')
            self.assertEqual(readSlot(memory.buf, 0)['clear'], 1)
            child.poll.return_value = 0
            writeSlot(memory.buf, 1, {'token': manager._token, 'closed': True})
            manager.close()
            self.assertTrue(readSlot(memory.buf, 0)['closing'])
            memory.close.assert_called_once()
            memory.unlink.assert_called_once()

    def testClosedChildAllowsReopenAndOldHeartbeatCannotPublishToNewInstance(self):
        memory = FakeMemory()
        manager = LogViewerManager('/project', 'research-core')
        manager._memory, manager._token = memory, 'new-token'
        manager._process = mock.Mock()
        manager._process.poll.return_value = 0
        manager._started = __import__('time').monotonic()
        writeSlot(memory.buf, 1, {'token': 'new-token', 'closed': True})
        self.assertIn('closed', manager.command('status'))
        memory.unlink.assert_called_once()
        wake = mock.Mock()
        wake.wait.return_value = False
        with mock.patch.object(manager, '_check') as check:
            manager._heartbeat(wake, 'old-token')
        check.assert_not_called()

    def testClearGenerationBelongsToOneWindowAndReopenKeepsFiltersAndNewLogs(self):
        first, reopened = FakeMemory(), FakeMemory()
        child = mock.Mock()
        child.poll.return_value = None
        manager = LogViewerManager('/project', 'live-core')
        filters = {'process': 'ANALYZER2', 'level': 'ERROR', 'search': 'checkpoint', 'lines': 25}
        with mock.patch.object(manager, '_terminal', side_effect = lambda args: (args, {})), \
                mock.patch('common.logs.viewer_manager.shared_memory.SharedMemory',
                           side_effect = [first, reopened]), \
                mock.patch('common.logs.viewer_manager.subprocess.Popen', return_value = child) as popen, \
                mock.patch('common.logs.viewer_manager.threading.Thread'):
            try:
                manager.command('open')
                manager.command('filter', **filters)
                manager.command('clear')
                self.assertEqual(readSlot(first.buf, 0)['clear'], 1)
                self.assertIn('already open', manager.command('open'))
                self.assertEqual(readSlot(first.buf, 0)['clear'], 1)
                child.poll.return_value = 0
                writeSlot(first.buf, 1, {'token': manager._token, 'closed': True})
                manager.command('close')

                self.files.put(self.path, record('checkpoint after close', 'ANALYZER2', 'ERROR'))
                child.poll.return_value = None
                manager.command('open')
                controls = readSlot(reopened.buf, 0)
                self.assertEqual(controls['clear'], 0)
                self.assertEqual({key: controls[key] for key in filters}, filters)
                self.assertEqual(popen.call_count, 2)

                tail = self.tail()
                output = io.StringIO()
                def stop(_):
                    writeSlot(reopened.buf, 0, dict(controls, closing = True))
                with mock.patch('common.logs.viewer.TierLogTail', return_value = tail), \
                        mock.patch.object(tail, 'clear', wraps = tail.clear) as clear, \
                        mock.patch('common.logs.viewer.time.sleep', side_effect = stop), \
                        mock.patch('sys.stdout', output):
                    runViewer(self.directory, reopened, manager._token)
                clear.assert_not_called()
                self.assertIn('checkpoint after close\n', output.getvalue())

                manager.command('clear')
                manager.command('reset')
                self.assertEqual(readSlot(reopened.buf, 0)['clear'], 1)
                self.assertEqual(manager._state['process'], 'ALL')
            finally:
                manager.close()

    def testOpenOptionsUseFilterValidationForNewAndExistingWindows(self):
        memory = FakeMemory()
        child = mock.Mock()
        child.poll.return_value = None
        manager = LogViewerManager('/project', 'live-core')
        with mock.patch.object(manager, '_terminal', side_effect = lambda args: (args, {})), \
                mock.patch('common.logs.viewer_manager.shared_memory.SharedMemory', return_value = memory) as create, \
                mock.patch('common.logs.viewer_manager.subprocess.Popen', return_value = child) as popen, \
                mock.patch('common.logs.viewer_manager.threading.Thread'):
            try:
                with self.assertRaises(ValueError):
                    manager.command('open', process = 'MAIN', level = 'invalid')
                self.assertEqual(manager._state, manager._defaults())
                create.assert_not_called()
                popen.assert_not_called()

                options = {'process': 'MAIN', 'level': 'WARNING', 'search': 'BTC', 'lines': 30}
                self.assertIn('launch requested', manager.command('open', **options))
                controls = readSlot(memory.buf, 0)
                self.assertEqual({key: controls[key] for key in options}, options)
                self.assertIn('already open', manager.command('open', level = 'ERROR', search = 'ETH'))
                controls = readSlot(memory.buf, 0)
                self.assertEqual((controls['level'], controls['search']), ('ERROR', 'ETH'))
                self.assertEqual(create.call_count, 1)
                self.assertEqual(popen.call_count, 1)

                previous = manager._state.copy()
                with self.assertRaises(ValueError):
                    manager.command('open', process = 'ANALYZER', level = 'invalid')
                self.assertEqual(manager._state, previous)
                self.assertEqual(readSlot(memory.buf, 0), controls)
            finally:
                manager.close()

    def testFilterValidationIsAtomicAndHeadlessGivesManualReadOnlyCommand(self):
        manager = LogViewerManager('/project name', 'research-core')
        for options in ({'level': 'INVALID'}, {'lines': True}, {'lines': 0}, {'process': ''},
                        {'search': 10}, {'unknown': 'x'}):
            with self.subTest(options = options), self.assertRaises(ValueError):
                manager.command('filter', **options)
        self.assertEqual(manager._state, manager._defaults())
        with mock.patch.object(manager, '_terminal', return_value = (None, {})), \
                mock.patch('common.logs.viewer_manager.shared_memory.SharedMemory') as create:
            message = manager.command('open')
        self.assertIn('another terminal', message)
        self.assertIn('viewer.py', message)
        create.assert_not_called()

    def testInteractiveCloseDoesNotWaitOrAllowDuplicateWindowAndHeartbeatKeepsClosing(self):
        memory = FakeMemory()
        manager = LogViewerManager('/project', 'live-core')
        manager._memory, manager._token = memory, 'token'
        manager._process = child = mock.Mock()
        child.poll.return_value = None
        with mock.patch('common.logs.viewer_manager.time.monotonic', return_value = 100):
            self.assertIn('close requested', manager.close())
            child.wait.assert_not_called()
            self.assertIn('still closing', manager.command('open'))
            manager._publish()
            self.assertTrue(readSlot(memory.buf, 0)['closing'])
            writeSlot(memory.buf, 1, {'token': 'token', 'closed': True})
            child.poll.return_value = 0
            self.assertFalse(manager._check())
        memory.close.assert_called_once()
        memory.unlink.assert_called_once()

    def testUnresponsiveOwnedViewerIsStoppedInNonblockingCloseSteps(self):
        memory = FakeMemory()
        manager = LogViewerManager('/project', 'live-core')
        manager._memory, manager._token = memory, 'token'
        manager._process = child = mock.Mock()
        child.poll.return_value = None
        with mock.patch('common.logs.viewer_manager.time.monotonic', return_value = 100):
            manager.close()
        with mock.patch('common.logs.viewer_manager.time.monotonic', return_value = 100.6):
            manager._check()
        child.terminate.assert_called_once()
        with mock.patch('common.logs.viewer_manager.time.monotonic', return_value = 100.9):
            manager._check()
        child.kill.assert_called_once()
        child.wait.assert_not_called()
        child.poll.return_value = 1
        with mock.patch('common.logs.viewer_manager.time.monotonic', return_value = 110):
            self.assertFalse(manager._check())
        self.assertIn('without an exit acknowledgement', manager._message)

    def testDetachedLauncherWithoutAcknowledgementHasBoundedClosingChannel(self):
        memory = FakeMemory()
        manager = LogViewerManager('/project', 'research-core')
        manager._memory, manager._token = memory, 'token'
        manager._process = child = mock.Mock()
        child.poll.return_value = 0
        with mock.patch('common.logs.viewer_manager.os.name', 'posix'), \
                mock.patch('common.logs.viewer_manager.time.monotonic', return_value = 100):
            manager.close()
            self.assertIs(manager._memory, memory)
        with mock.patch('common.logs.viewer_manager.os.name', 'posix'), \
                mock.patch('common.logs.viewer_manager.time.monotonic', return_value = 110):
            self.assertFalse(manager._check())
        child.terminate.assert_not_called()
        child.kill.assert_not_called()
        memory.unlink.assert_called_once()

    def testMaximumRefreshStillAcknowledgesControlsAndHeartbeatsPromptly(self):
        memory = FakeMemory()
        state = {'process': 'ALL', 'level': 'DEBUG', 'search': '', 'lines': 20,
                 'paused': False, 'clear': 0, 'token': 'token', 'heartbeat': 100, 'closing': False}
        writeSlot(memory.buf, 0, state)
        tail = mock.Mock(revision = 0, error = '')
        tail.visible.return_value = []
        clock = [100.0]
        heartbeats = []
        def advance(duration):
            heartbeats.append(readSlot(memory.buf, 1)['heartbeat'])
            clock[0] += duration
            if clock[0] >= 100.5:
                writeSlot(memory.buf, 0, dict(state, closing = True))
        with mock.patch('common.logs.viewer.TierLogTail', return_value = tail), \
                mock.patch('common.logs.viewer.time.monotonic', side_effect = lambda: clock[0]), \
                mock.patch('common.logs.viewer.time.sleep', side_effect = advance), \
                mock.patch('sys.stdout', io.StringIO()):
            runViewer(self.directory, memory, 'token', interval = 10)
        self.assertEqual(tail.poll.call_count, 1)
        self.assertGreater(heartbeats[-1], 100.3)
        self.assertLessEqual(clock[0], 100.7)

    def testFinalCloseReportsMissingAcknowledgementAndIncompleteDrain(self):
        for status, expected in ((None, 'without an exit acknowledgement'),
                                 ({'token': 'token', 'closed': True, 'finalDrained': False}, 'final log drain')):
            with self.subTest(status = status):
                memory = FakeMemory()
                manager = LogViewerManager('/project', 'live-core')
                manager._memory, manager._token = memory, 'token'
                if status is not None:
                    writeSlot(memory.buf, 1, status)
                with mock.patch('common.logs.viewer_manager.os.name', 'nt'), \
                        mock.patch.object(manager, '_reap', return_value = (True, False)):
                    self.assertIn(expected, manager.close(final = True))
                self.assertIsNone(manager._memory)

    def testFinalCloseDrainsLastRecordsAndKeepsPauseAndFilters(self):
        for paused in (False, True):
            with self.subTest(paused = paused):
                memory = FakeMemory()
                state = {'process': 'MAIN', 'level': 'INFO', 'search': 'Terminated', 'lines': 20,
                         'paused': paused, 'clear': 0, 'token': 'token', 'heartbeat': 100,
                         'closing': True, 'final': True}
                writeSlot(memory.buf, 0, state)
                self.files.put(self.path, record('<Program Terminated!>') + record('hidden record'))
                tail, output, clock = self.tail(), io.StringIO(), [100.0]
                def advance(duration):
                    clock[0] += duration
                with mock.patch('common.logs.viewer.TierLogTail', return_value = tail), \
                        mock.patch('common.logs.viewer.time.monotonic', side_effect = lambda: clock[0]), \
                        mock.patch('common.logs.viewer.time.sleep', side_effect = advance), \
                        mock.patch('sys.stdout', output):
                    runViewer(self.directory, memory, 'token', interval = 10)
                status = readSlot(memory.buf, 1)
                self.assertTrue(status['closed'])
                self.assertTrue(status['finalDrained'])
                self.assertGreaterEqual(clock[0], 101)
                self.assertNotIn('hidden record', output.getvalue())
                self.assertEqual('<Program Terminated!>' in output.getvalue(), not paused)

    def testClearWhilePausedClearsConsoleImmediately(self):
        memory = FakeMemory()
        state = {'process': 'ALL', 'level': 'DEBUG', 'search': '', 'lines': 20,
                 'paused': True, 'clear': 1, 'token': 'token',
                 'heartbeat': __import__('time').monotonic(), 'closing': False}
        writeSlot(memory.buf, 0, state)
        output = io.StringIO()
        tail = mock.Mock(revision = 0, error = '')
        def stop(_):
            writeSlot(memory.buf, 0, dict(state, closing = True))
        with mock.patch('common.logs.viewer.TierLogTail', return_value = tail), \
                mock.patch('common.logs.viewer.time.sleep', side_effect = stop), \
                mock.patch('sys.stdout', output):
            runViewer(self.directory, memory, 'token')
        self.assertEqual(output.getvalue(), '\x1b[2J\x1b[H')
        tail.clear.assert_called_once()
        tail.visible.assert_not_called()

    def testViewerRendersOriginalStyledTextWithoutAddedPrefixOrNewline(self):
        memory = FakeMemory()
        state = {'process': 'ALL', 'level': 'DEBUG', 'search': '', 'lines': 20,
                 'paused': False, 'clear': 0, 'token': 'token',
                 'heartbeat': __import__('time').monotonic(), 'closing': False}
        writeSlot(memory.buf, 0, state)
        output = io.StringIO()
        styled = '\x1b[32mold checkpoint\x1b[0m\n\ninline'
        tail = mock.Mock(revision = 1, error = '')
        tail.visible.return_value = [(1, styled)]
        def stop(_):
            writeSlot(memory.buf, 0, dict(state, closing = True))
        with mock.patch('common.logs.viewer.TierLogTail', return_value = tail), \
                mock.patch('common.logs.viewer.time.sleep', side_effect = stop), \
                mock.patch('sys.stdout', output):
            runViewer(self.directory, memory, 'token')
        self.assertEqual(output.getvalue(), '\x1b[2J\x1b[H' + styled)


class LogViewerSubprocessTests(unittest.TestCase):
    def testActualViewerAcknowledgesControlsAndClosesWithoutFilesOrVisibleConsole(self):
        # This path is never created: the real viewer must only report a missing log.
        project = Path(__file__).resolve().parents[2] / ('__nonexistent_log_viewer_' + uuid.uuid4().hex)
        self.assertFalse(project.exists())
        manager = LogViewerManager(project, 'research-core', {'refreshInterval_ms': 20})
        child, observer = None, None
        stdout, stderr = b'', b''
        forcedCleanup = False
        terminalOptions = {'stdin': subprocess.DEVNULL, 'stdout': subprocess.PIPE,
                           'stderr': subprocess.PIPE}
        if os.name == 'nt':
            terminalOptions['creationflags'] = subprocess.CREATE_NO_WINDOW

        def waitForStatus(predicate):
            deadline = time.monotonic() + 5
            status = None
            while time.monotonic() < deadline:
                status = readSlot(observer.buf, 1)
                if status is not None and status.get('token') == manager._token and predicate(status):
                    return status
                if child.poll() is not None:
                    output, errors = child.communicate(timeout = 1)
                    self.fail(f'Viewer exited before acknowledgement: exit={child.returncode}, '
                              f'stdout={output!r}, stderr={errors!r}')
                time.sleep(0.01)
            self.fail(f'Timed out waiting for actual viewer acknowledgement; last status={status!r}')

        def isViewerProcess(status):
            pid = status.get('pid')
            if type(pid) is not int or pid <= 0:
                return False
            if pid == child.pid:
                return True
            # Windows virtual-environment python.exe may redirect to another
            # python.exe process; only accept a verified descendant of our child.
            try:
                return any(process.pid == pid for process in psutil.Process(child.pid).children(recursive = True))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return False

        def nextHeartbeat(previous):
            return waitForStatus(lambda status: status.get('pid') == respondingPID
                                 and status.get('heartbeat', 0) > previous['heartbeat'])

        try:
            # All transport, process creation and the viewer loop remain real.
            with mock.patch.object(manager, '_terminal',
                                   side_effect = lambda arguments: (arguments, terminalOptions)):
                self.assertIn('launch requested', manager.command('open'))
                child = manager._process
                name = manager._memory.name
                observer = shared_memory.SharedMemory(name = name)
                ack = waitForStatus(isViewerProcess)
                respondingPID = ack['pid']
                self.assertEqual(ack['token'], manager._token)
                self.assertEqual(child.args[0:2], [sys.executable, '-B'])
                self.assertEqual(Path(child.args[2]).name, 'viewer.py')
                self.assertIn('already open', manager.command('open'))
                self.assertIs(manager._process, child)
                self.assertEqual(manager._memory.name, name)
                self.assertIn('Log viewer open', manager.command('status'))

                manager.command('filter', process = 'SIMULATOR', level = 'WARNING',
                                search = 'integration controls', lines = 7)
                manager.command('pause')
                manager.command('clear')
                controls = readSlot(observer.buf, 0)
                self.assertEqual((controls['process'], controls['level'], controls['search'],
                                  controls['lines'], controls['paused'], controls['clear']),
                                 ('SIMULATOR', 'WARNING', 'integration controls', 7, True, 1))
                self.assertIn('(paused)', manager.command('status'))
                # Two subsequent real loop heartbeats ensure the published controls
                # have passed through the child, including clear while paused.
                ack = nextHeartbeat(ack)
                ack = nextHeartbeat(ack)
                manager.command('resume')
                self.assertFalse(readSlot(observer.buf, 0)['paused'])
                ack = nextHeartbeat(ack)

                start = time.monotonic()
                self.assertIn('close requested', manager.command('close'))
                self.assertLess(time.monotonic() - start, 1,
                                'Closing the viewer must promptly return control to the core CLI')
                self.assertTrue(readSlot(observer.buf, 0)['closing'])
                waitForStatus(lambda status: status.get('closed') is True)
                stdout, stderr = child.communicate(timeout = 3)
                self.assertEqual(child.returncode, 0, stderr.decode('utf-8', errors = 'replace'))
                manager._check()
                self.assertIsNone(manager._memory)
                self.assertIsNone(manager._process)
                self.assertIn('Log viewer closed', manager.command('status'))
        finally:
            manager.close()
            if child is not None:
                try:
                    stdout, stderr = child.communicate(timeout = 3)
                except subprocess.TimeoutExpired:
                    forcedCleanup = True
                    child.kill()
                    stdout, stderr = child.communicate(timeout = 3)
            if observer is not None:
                observer.close()
            if manager._thread is not None:
                manager._thread.join(timeout = 1)

        self.assertFalse(forcedCleanup, 'Viewer required forced termination during cleanup')
        self.assertFalse(manager._thread.is_alive())
        self.assertEqual(stderr, b'')
        self.assertGreaterEqual(stdout.count(b'\x1b[2J\x1b[H'), 2,
                                'The real console loop must apply the paused clear command')
        # Windows removes the mapping after the final observer handle is closed;
        # POSIX removes its name when the owning manager unlinks it.
        with self.assertRaises(FileNotFoundError):
            leaked = shared_memory.SharedMemory(name = name)
            leaked.close()
        self.assertFalse(project.exists())

