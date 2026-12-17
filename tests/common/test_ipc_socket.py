import multiprocessing
import json
import os
import queue
import secrets
import socket
import threading
import time
import unittest
from contextlib import ExitStack
from unittest import mock

from common.comm import ipc, ipc_socket


def makeConfigs():
    #Reserve both endpoints together so the OS selects distinct loopback ports.
    with ExitStack() as stack:
        ports = {}
        for programID in ('live-core', 'research-core'):
            reservation = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            reservation.bind(('127.0.0.1', 0))
            ports[programID] = reservation.getsockname()[1]
    key = secrets.token_hex(32)
    return {
        name: dict(programID=name, host='127.0.0.1', port=port,
                   peers={peer: dict(host='127.0.0.1', port=peerPort)
                          for peer, peerPort in ports.items() if peer != name},
                   authKey=key, connectTimeout_s=0.5, requestTimeout_s=3.0,
                   reconnectInterval_s=0.05, maxMessageBytes=2 * 1024 * 1024)
        for name, port in ports.items()
    }


def runActor(processName, queues, config, control):
    #Spawned actor uses only the IPC module and the queues of its own program.
    assistant = ipc.IPCAssistant(processName, queues, config['programID'], config)
    try:
        if processName == 'WORKER':
            def handleEcho(requester, requestID, value):
                return (os.getpid(), requester, value, assistant.getPRD(requester, 'snapshot'))
            assistant.addFARHandler('echo', handleEcho, ipc._THREADTYPE_AT)
        control.send(os.getpid())
        control.recv()
    finally:
        assistant.terminate()
        control.close()


class IPCTests(unittest.TestCase):
    def setUp(self):
        self.assistants = []

    def makeAssistant(self, name, queues, config = None, remoteReady = True):
        if config is None:
            assistant = ipc.IPCAssistant(name, queues)
        else:
            assistant = ipc.IPCAssistant(name, queues, config['programID'], config,
                                         remoteReady = remoteReady)
        self.assistants.append(assistant)
        self.addCleanup(assistant.terminate)
        return assistant

    def waitFor(self, condition, timeout = 6, drainFARs = True):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for assistant in self.assistants:
                if drainFARs:
                    assistant.processFARs()
                assistant.processFARRs()
            if condition():
                return
            time.sleep(0.005)
        self.fail('IPC condition did not complete before its deadline')

    def makeProgram(self, config):
        queues = {name: queue.Queue() for name in ('MAIN', 'WORKER')}
        gateway = self.makeAssistant('MAIN', queues, config)
        worker = self.makeAssistant('WORKER', queues, config)
        return gateway, worker

    def testMonitoringIsSafeAndDoesNotProbeByDefault(self):
        configs = makeConfigs()
        gateway, worker = self.makeProgram(configs['live-core'])
        status = gateway.getIPCStatus()
        self.assertEqual(status['transport']['peers']['research-core']['sent'], 0)
        self.assertFalse(status['transport']['peers']['research-core']['probePending'])
        self.assertIsNone(status['transport']['peers']['research-core']['lastProbeOutcome'])
        encoded = json.dumps(status)
        self.assertNotIn(configs['live-core']['authKey'], encoded)
        self.assertNotIn('payload', encoded)
        self.assertIsNone(worker.getIPCStatus()['transport'])
        self.assertEqual(worker.probePeers(), 0)
        with self.assertRaises(ValueError):
            gateway.probePeers('unknown')
        with self.assertRaises(ValueError):
            gateway.probePeers([])

    def testAuthenticatedProbeReadinessWithoutBusinessMessages(self):
        configs = makeConfigs()
        source, _ = self.makeProgram(configs['live-core'])
        target, _ = self.makeProgram(configs['research-core'])
        self.assertEqual(source.probePeers('research-core'), 1)
        self.waitFor(lambda: not source.getIPCStatus()['transport']['peers']['research-core']['probePending'])
        stats = source.getIPCStatus()['transport']['peers']['research-core']
        self.assertEqual(stats['lastProbeOutcome'], 'ready')
        self.assertGreaterEqual(stats['lastProbeRTT_s'], 0)
        self.assertEqual(stats['sent'], 0)
        self.assertEqual(target.getIPCStatus()['transport']['peers']['live-core']['received'], 0)
        self.assertEqual(target.getLocalIPCStatus()['receivedMessages'], 0)
        target.stopRemote()
        self.assertEqual(source.probePeers(), 1)
        self.waitFor(lambda: not source.getIPCStatus()['transport']['peers']['research-core']['probePending'])
        self.assertEqual(source.getIPCStatus()['transport']['peers']['research-core']['lastProbeOutcome'], 'failed')
        target.terminate()
        target = self.makeAssistant('MAIN', {name: queue.Queue() for name in ('MAIN', 'WORKER')}, configs['research-core'])
        self.assertEqual(source.probePeers(), 1)
        self.waitFor(lambda: not source.getIPCStatus()['transport']['peers']['research-core']['probePending'])
        self.assertEqual(source.getIPCStatus()['transport']['peers']['research-core']['lastProbeOutcome'], 'ready')

    def testProbeDeduplicationAndShutdown(self):
        source, _ = self.makeProgram(makeConfigs()['live-core'])
        bridge = source._IPCAssistant__bridge
        entered, release = threading.Event(), threading.Event()
        def blocked(*args, **kwargs):
            entered.set()
            release.wait(2)
        with mock.patch.object(bridge, '_transmit', side_effect=blocked):
            self.assertEqual(source.probePeers(), 1)
            self.assertTrue(entered.wait(1))
            try:
                self.assertEqual(source.probePeers(), 0)
                self.assertTrue(source.getIPCStatus()['transport']['peers']['research-core']['probePending'])
            finally:
                release.set()
            self.waitFor(lambda: not bridge.getStatus()['peers']['research-core']['probePending'])
        source.terminate()
        self.assertEqual(source.probePeers(), 0)
        self.assertFalse(bridge.getStatus()['listening'])
        self.assertFalse(any(thread.is_alive() for thread in bridge.probes))

    def testLocalStatusOnlyAcceptsMainWithoutArguments(self):
        queues = {name: queue.Queue() for name in ('MAIN', 'WORKER', 'OTHER')}
        main = self.makeAssistant('MAIN', queues)
        worker = self.makeAssistant('WORKER', queues)
        other = self.makeAssistant('OTHER', queues)
        replies = []
        main.sendFAR('WORKER', 'getLocalIPCStatus', {}, lambda *args: replies.append(args[-1]))
        self.waitFor(lambda: len(replies) == 1, drainFARs=False)
        self.assertEqual(replies[0]['processName'], 'WORKER')
        self.assertEqual(replies[0]['receivedMessages'], 1)
        self.assertTrue(all(value is None or type(value) in (str, int, bool, float) for value in replies[0].values()))
        for sender, params in ((other, {}), (main, {'secret': True}), (main, None)):
            sender.sendFAR('WORKER', 'getLocalIPCStatus', params, lambda *args: replies.append(args[-1]))
            self.waitFor(lambda: len(replies) >= 2)
            self.assertEqual(replies.pop(), ipc._FAR_INVALIDFUNCTIONID)
        worker._IPCAssistant__messageInterpreter_FAR('research-core/MAIN', ('getLocalIPCStatus', {}, None))
        self.assertEqual(main.getLocalIPCStatus()['sentMessages'], 3)

    def testQueueEstimateSupportsMailboxAndUnsupportedQueue(self):
        queues = {'MAIN': queue.Queue()}
        main = self.makeAssistant('MAIN', queues)
        mailbox = mock.Mock(spec=['queue'])
        mailbox.queue.qsize.return_value = 7
        activeMailbox = mock.Mock(spec=['queue', 'active'])
        activeMailbox.queue.qsize.return_value = 2
        activeMailbox.active = multiprocessing.RawValue('b', True)
        unavailable = mock.Mock(spec=['qsize'])
        unavailable.qsize.side_effect = NotImplementedError
        queues.update(ANALYZER=mailbox, ACTIVE=activeMailbox, UNAVAILABLE=unavailable)
        status = main.getIPCStatus()
        self.assertEqual(status['localQueues']['ANALYZER']['estimatedSize'], 7)
        self.assertIsNone(status['localQueues']['UNAVAILABLE']['estimatedSize'])
        self.assertIs(status['localQueues']['ACTIVE']['active'], True)
        self.assertIsInstance(status['localQueues']['MAIN']['estimatedSize'], int)

    def testSensitiveFARLoggingDoesNotExposeParametersOrExceptionText(self):
        source = self.makeAssistant('MAIN', {'MAIN': queue.Queue()})
        secret = 'do-not-log-this-password'
        with mock.patch.object(source, '_IPCAssistant__logger') as logger:
            for functionID, params in (('addVirtualAccount', {'data': {'password': secret}}),
                                       ('missing', {'controlKey': secret, 'value': 'visible'}),
                                       ('missing', {'secretKey': secret, 'secret_key': secret,
                                                    'password': secret, 'apiKey': secret, 'value': 'visible'})):
                source._IPCAssistant__messageInterpreter_FAR('MAIN', (functionID, params, None))
            def fail(*args, **kwargs):
                raise ValueError(secret)
            for mode in (ipc._THREADTYPE_MT, ipc._THREADTYPE_AT):
                source.addFARHandler('addVirtualAccount', fail, mode)
                source._IPCAssistant__messageInterpreter_FAR('MAIN', ('addVirtualAccount', {'password': secret}, None))
                source.processFARs()
                source.addFARHandler('secretCall', fail, mode)
                source._IPCAssistant__messageInterpreter_FAR('MAIN', ('secretCall', {'secretKey': secret}, None))
                source.processFARs()
            messages = str(logger.call_args_list)
            self.assertNotIn(secret, messages)
            self.assertIn('visible', messages)
            self.assertIn('[REDACTED]', messages)

    def testLocalQueuesAndStreamingResponses(self):
        queues = {name: queue.Queue() for name in ('MAIN', 'WORKER')}
        source = self.makeAssistant('MAIN', queues)
        worker = self.makeAssistant('WORKER', queues)
        source.sendPRDEDIT('WORKER', 'state', {'a': 1})
        self.waitFor(lambda: worker.getPRD('MAIN', 'state') == {'a': 1})
        source.sendPRDEDIT('WORKER', ('state', 'a'), 2)
        self.waitFor(lambda: worker.getPRD('MAIN', ('state', 'a')) == 2)
        source.sendPRDREMOVE('WORKER', ('state', 'a'))
        self.waitFor(lambda: worker.getPRD('MAIN', 'state') == {})

        mainThread = threading.get_ident()
        for mode in (ipc._THREADTYPE_MT, ipc._THREADTYPE_AT):
            with self.subTest(mode=mode):
                calls = []
                replies = []
                def handleStream(requester, rid):
                    calls.append((threading.get_ident(), requester, rid))
                    worker.sendFARR(requester, 'first', rid, complete=False)
                def receive(responder, rid, result):
                    replies.append((threading.get_ident(), responder, rid, result))
                worker.addFARHandler('stream', handleStream, mode, immediateResponse=False)
                requestID = source.sendFAR('WORKER', 'stream', {}, receive, mode)
                self.waitFor(lambda: len(replies) == 1)
                self.assertEqual(calls[0][1:], ('MAIN', requestID))
                self.assertEqual(replies[0][1:], ('WORKER', requestID, 'first'))
                self.assertEqual(calls[0][0] == mainThread, mode == ipc._THREADTYPE_MT)
                self.assertEqual(replies[0][0] == mainThread, mode == ipc._THREADTYPE_MT)
                self.assertNotIn(requestID, source.requestIDs_Availables)
                worker.sendFARR('MAIN', 'last', requestID)
                self.waitFor(lambda: len(replies) == 2 and requestID in source.requestIDs_Availables)
                self.assertEqual(replies[1][1:], ('WORKER', requestID, 'last'))

    def testIndependentGatewaysAndWorkerProcesses(self):
        configs = makeConfigs()
        ctx = multiprocessing.get_context('spawn')
        programs = {}
        def closeQueue(q):
            q.close()
            q.join_thread()
        def stopActor(proc, control):
            try:
                if proc.is_alive():
                    try:
                        control.send('stop')
                    except (OSError, EOFError):
                        pass
                proc.join(6)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(3)
                    self.fail('IPC actor did not terminate cleanly')
                self.assertEqual(proc.exitcode, 0)
            finally:
                control.close()
                if not proc.is_alive():
                    proc.close()
        childPIDs = []
        for programID, config in configs.items():
            queues = {name: ctx.Queue() for name in ('MAIN', 'WORKER')}
            programs[programID] = queues
            for q in queues.values():
                self.addCleanup(closeQueue, q)
            processes = ('MAIN', 'WORKER') if programID == 'research-core' else ('MAIN',)
            for name in processes:
                control, child = ctx.Pipe()
                proc = ctx.Process(target=runActor, args=(name, queues, config, child))
                proc.start()
                child.close()
                self.addCleanup(stopActor, proc, control)
                self.assertTrue(control.poll(10), f'{programID}/{name} did not start')
                childPIDs.append(control.recv())
        self.assertEqual(len(set(childPIDs + [os.getpid()])), 4)
        source = self.makeAssistant('WORKER', programs['live-core'], configs['live-core'])
        target = 'research-core/WORKER'
        payload = ({1, 3}, (4, 5), bytes(range(256)) * 1024)
        snapshot = {'rank': 7}
        self.assertTrue(source.sendPRDEDIT(target, 'snapshot', snapshot))
        results = []
        requestID = source.sendFAR(target, 'echo', {'value': payload},
                                   lambda *args: results.append(args))
        self.waitFor(lambda: len(results) == 1)
        self.assertEqual(results[0], (target, requestID, (childPIDs[-1], 'live-core/WORKER', payload, snapshot)))

    def testBidirectionalConcurrentCallsAndIDReuse(self):
        configs = makeConfigs()
        leftGateway, left = self.makeProgram(configs['live-core'])
        _, right = self.makeProgram(configs['research-core'])
        for source in (left, right):
            source.addFARHandler('echo', lambda requester, rid, tag: tag, ipc._THREADTYPE_AT)
        replies = []
        expected = []
        #Both directions have requests in flight before MT replies are drained.
        for i in range(8):
            for source, target in ((left, 'research-core/WORKER'), (right, 'live-core/WORKER')):
                requestID = source.sendFAR(target, 'echo', {'tag': i}, lambda *args: replies.append(args))
                self.assertIsNotNone(requestID)
                expected.append((target, requestID, i))
        self.waitFor(lambda: len(replies) == len(expected))
        self.assertCountEqual(replies, expected)
        self.assertEqual(len({rid for _, rid, _ in expected}), len(expected))
        #Keep all but one local ID in flight. Local IDs can be reused safely;
        #remote IDs remain unique so a late reply cannot claim a new request.
        leftGateway.addDummyFARHandler('hold')
        leftGateway.addFARHandler('echo', lambda requester, rid, tag: tag, ipc._THREADTYPE_AT)
        count = len(left.requestIDs_Availables) - 1
        localReplies = []
        held = [left.sendFAR('MAIN', 'hold', {}, lambda *args: localReplies.append(args))
                for _ in range(count)]
        self.assertEqual(len(set(held)), count)
        target = 'MAIN'
        recycled = next(iter(left.requestIDs_Availables))
        final = []
        for tag in (98, 99):
            rid = left.sendFAR(target, 'echo', {'tag': tag}, lambda *args: final.append(args))
            self.assertEqual(rid, recycled)
            self.waitFor(lambda: final and final[-1] == (target, recycled, tag))
        for rid in held:
            leftGateway.sendFARR('WORKER', None, rid)
        self.waitFor(lambda: len(localReplies) == count)

    def testUnavailablePeerThenReconnect(self):
        configs = makeConfigs()
        _, source = self.makeProgram(configs['live-core'])
        replies = []
        target = 'research-core/WORKER'
        source.sendFAR(target, 'echo', {'tag': 'offline'}, lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 1)
        self.assertIn(replies[0][2], (ipc._FAR_DELIVERYFAILED, ipc._FAR_TIMEOUT))
        _, worker = self.makeProgram(configs['research-core'])
        seen = []
        def record(requester, requestID, tag):
            seen.append(tag)
            return tag
        worker.addFARHandler('echo', record, ipc._THREADTYPE_AT)
        source.sendFAR(target, 'echo', {'tag': 'online'}, lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 2)
        self.assertEqual(replies[1][2], 'online')
        self.assertEqual(seen, ['online'])

    def testRemoteStreamingAndPRDRemoval(self):
        configs = makeConfigs()
        _, source = self.makeProgram(configs['live-core'])
        _, worker = self.makeProgram(configs['research-core'])
        target = 'research-core/WORKER'
        origin = 'live-core/WORKER'
        source.sendPRDEDIT(target, 'active', 1)
        self.waitFor(lambda: worker.getPRD(origin, 'active') == 1)
        source.sendPRDREMOVE(target, 'active')
        self.waitFor(lambda: worker.getPRD(origin, 'active') == ipc._PRD_INVALIDADDRESS)
        streamRequests = []
        replies = []
        def stream(sender, requestID):
            streamRequests.append((sender, requestID))
            worker.sendFARR(sender, 'partial', requestID, complete=False)
        worker.addFARHandler('stream', stream, ipc._THREADTYPE_MT, False)
        rid = source.sendFAR(target, 'stream', {}, lambda *args: replies.append(args), ipc._THREADTYPE_AT)
        self.waitFor(lambda: len(replies) == 1)
        self.assertEqual(replies[0], (target, rid, 'partial'))
        self.assertEqual(streamRequests, [(origin, rid)])
        worker.sendFARR(origin, 'complete', rid)
        self.waitFor(lambda: len(replies) == 2)
        self.assertEqual(replies[-1], (target, rid, 'complete'))

    def testTimeoutDoesNotReplayOrDeliverLateReply(self):
        configs = makeConfigs()
        configs['live-core']['requestTimeout_s'] = 0.6
        _, source = self.makeProgram(configs['live-core'])
        _, worker = self.makeProgram(configs['research-core'])
        deliveries = []
        results = []
        worker.addFARHandler('hold', lambda *args: deliveries.append(args), ipc._THREADTYPE_AT, False)
        target = 'research-core/WORKER'
        rid = source.sendFAR(target, 'hold', {}, lambda *args: results.append(args))
        self.waitFor(lambda: len(deliveries) == 1 and len(results) == 1)
        self.assertEqual(results[0], (target, rid, ipc._FAR_TIMEOUT))
        requester, replyID = deliveries[0]
        worker.sendFARR(requester, 'late', replyID)
        worker.addFARHandler('barrier', lambda *_: 'ready', ipc._THREADTYPE_AT)
        source.sendFAR(target, 'barrier', {}, lambda *args: results.append(args))
        self.waitFor(lambda: len(results) == 2)
        self.assertEqual(results[-1][2], 'ready')
        self.assertEqual(len(deliveries), 1)

    def testIncorrectKeyCannotDispatch(self):
        configs = makeConfigs()
        configs['research-core']['authKey'] = secrets.token_hex(32)
        _, source = self.makeProgram(configs['live-core'])
        _, worker = self.makeProgram(configs['research-core'])
        seen = []
        replies = []
        worker.addFARHandler('record', lambda *args: seen.append(args), ipc._THREADTYPE_AT)
        source.sendFAR('research-core/WORKER', 'record', {}, lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 1)
        self.assertIn(replies[0][2], (ipc._FAR_DELIVERYFAILED, ipc._FAR_TIMEOUT))
        self.assertEqual(seen, [])

    def testIncompleteFrameAndShutdown(self):
        configs = makeConfigs()
        receiver = configs['research-core']
        gateway, worker = self.makeProgram(receiver)
        with socket.create_connection((receiver['host'], receiver['port']), timeout=2) as client:
            client.sendall(b'\x00\x00')
            client.shutdown(socket.SHUT_WR)
            try:
                self.assertEqual(client.recv(1), b'')
            except ConnectionResetError:
                pass
        _, source = self.makeProgram(configs['live-core'])
        worker.addFARHandler('health', lambda *_: 'ok', ipc._THREADTYPE_AT)
        replies = []
        source.sendFAR('research-core/WORKER', 'health', {}, lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 1)
        self.assertEqual(replies[0][2], 'ok')
        gateway.terminate()
        with self.assertRaises(OSError):
            socket.create_connection((receiver['host'], receiver['port']), timeout=1).close()

    def testRequesterMatchingRetainsExplicitProgramIdentity(self):
        config = makeConfigs()['live-core']
        worker = self.makeAssistant('WORKER', {'WORKER': queue.Queue()}, config)
        cases = (
            ('MAIN', (), True),
            ('research-core/MAIN', (), False),
            ('research-core/MAIN', ('research-core',), True),
            ('research-core/WORKER', ('research-core',), False),
            ('live-core/MAIN', ('live-core',), False),
            ('unknown/MAIN', ('unknown',), False),
            ('research-core/MAIN/extra', ('research-core',), False),
            ('research-core/MAIN', ('research',), False),
        )
        for requester, allowedPrograms, expected in cases:
            with self.subTest(requester = requester, allowedPrograms = allowedPrograms):
                self.assertEqual(worker.requesterMatches(requester, 'MAIN', allowedPrograms), expected)

    def testListenerStartsAfterExplicitReadiness(self):
        configs = makeConfigs()
        receiver = configs['research-core']
        queues = {name: queue.Queue() for name in ('MAIN', 'WORKER')}
        gateway = self.makeAssistant('MAIN', queues, receiver, remoteReady = False)
        worker = self.makeAssistant('WORKER', queues, receiver, remoteReady = False)
        with self.assertRaises(OSError):
            socket.create_connection((receiver['host'], receiver['port']), timeout = 0.2).close()

        seen = []
        worker.addFARHandler('ready', lambda requester, requestID: seen.append(requester) or 'ready',
                             ipc._THREADTYPE_AT)
        self.assertTrue(worker.startRemote())
        self.assertTrue(gateway.startRemote())
        self.assertTrue(gateway.startRemote())
        _, source = self.makeProgram(configs['live-core'])
        replies = []
        requestID = source.sendFAR('research-core/WORKER', 'ready', {},
                                   lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 1)
        self.assertEqual(seen, ['live-core/WORKER'])
        self.assertEqual(replies, [('research-core/WORKER', requestID, 'ready')])

    def testExpiryMonitorRunsWhileAssistantHandlerIsBlocked(self):
        mainThread = threading.get_ident()
        for callbackMode in (ipc._THREADTYPE_MT, ipc._THREADTYPE_AT):
            with self.subTest(callbackMode = callbackMode):
                config = makeConfigs()['live-core']
                config['requestTimeout_s'] = 0.15
                queues = {name: queue.Queue() for name in ('MAIN', 'WORKER')}
                source = self.makeAssistant('WORKER', queues, config)
                entered = threading.Event()
                release = threading.Event()
                self.addCleanup(release.set)
                assistantThread = []
                def block(requester):
                    assistantThread.append(threading.get_ident())
                    entered.set()
                    release.wait(3)
                source.addFARHandler('block', block, ipc._THREADTYPE_AT)
                queues['WORKER'].put(('MAIN', ipc._MESSAGETYPE_FAR, ('block', {}, None)))
                self.assertTrue(entered.wait(2), 'The AT handler did not enter')
                replies = []
                def receive(*args):
                    replies.append((threading.get_ident(), args))
                requestID = source.sendFAR('research-core/WORKER', 'hold', {}, receive, callbackMode)
                self.assertIsNotNone(requestID)
                def requestExpired():
                    with source._IPCAssistant__requestLock:
                        return requestID not in source._IPCAssistant__remoteRequests

                #[1]: State expiry proceeds without releasing the receiver thread.
                self.waitFor(requestExpired)
                if callbackMode == ipc._THREADTYPE_AT:
                    self.assertEqual(replies, [])
                else:
                    source.processFARRs()
                    self.assertEqual(replies, [(mainThread,
                                               ('research-core/WORKER', requestID, ipc._FAR_TIMEOUT))])
                release.set()
                self.waitFor(lambda: len(replies) == 1)
                self.assertEqual(replies[0][1], ('research-core/WORKER', requestID, ipc._FAR_TIMEOUT))
                expectedThread = mainThread if callbackMode == ipc._THREADTYPE_MT else assistantThread[0]
                self.assertEqual(replies[0][0], expectedThread)

    def testBoundedTerminationRetainsFinalMainThreadCallback(self):
        config = makeConfigs()['live-core']
        queues = {name: queue.Queue() for name in ('MAIN', 'WORKER')}
        source = self.makeAssistant('WORKER', queues, config)
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        def block(requester):
            entered.set()
            release.wait(3)
        source.addFARHandler('block', block, ipc._THREADTYPE_AT)
        queues['WORKER'].put(('MAIN', ipc._MESSAGETYPE_FAR, ('block', {}, None)))
        self.assertTrue(entered.wait(2), 'The AT handler did not enter')
        replies = []
        requestID = source.sendFAR('research-core/WORKER', 'hold', {}, lambda *args: replies.append(args))
        started = time.monotonic()
        self.assertFalse(source.terminate(timeout_s = 0.05))
        self.assertLess(time.monotonic() - started, 0.75)
        self.assertEqual(replies, [])
        source.processFARRs()
        self.assertEqual(replies, [('research-core/WORKER', requestID, ipc._FAR_DELIVERYUNKNOWN)])
        release.set()
        self.assertTrue(source.terminate(timeout_s = 1.5))
        source.processFARRs()
        self.assertEqual(len(replies), 1)

    def testLostAcceptanceAckReportsUnknownWithoutReplayingCommand(self):
        configs = makeConfigs()
        _, source = self.makeProgram(configs['live-core'])
        _, worker = self.makeProgram(configs['research-core'])
        seen = []
        replies = []
        worker.addFARHandler('record', lambda *args: seen.append(args),
                             ipc._THREADTYPE_AT, immediateResponse = False)
        originalWrite = ipc_socket._write
        lostAck = threading.Event()
        def writeWithoutFirstAck(sock, data, deadline):
            if (threading.current_thread().name.endswith('-reader')
                    and len(data) == ipc_socket._DIGEST_BYTES and not lostAck.is_set()):
                lostAck.set()
                raise ConnectionError('Simulated acceptance ACK loss')
            return originalWrite(sock, data, deadline)

        #[1]: The recipient accepts the command, but confirmation never reaches its sender.
        with mock.patch.object(ipc_socket, '_write', writeWithoutFirstAck):
            requestID = source.sendFAR('research-core/WORKER', 'record', {},
                                       lambda *args: replies.append(args))
            self.waitFor(lambda: len(replies) == 1 and len(seen) == 1)
        self.assertTrue(lostAck.is_set())
        self.assertEqual(replies, [('research-core/WORKER', requestID, ipc._FAR_DELIVERYUNKNOWN)])
        worker.addFARHandler('barrier', lambda *_: 'ready', ipc._THREADTYPE_AT)
        source.sendFAR('research-core/WORKER', 'barrier', {}, lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 2)
        self.assertEqual(replies[-1][2], 'ready')
        self.assertEqual(len(seen), 1)

    def testMainThreadRemoteCallExpiresBeforeItsQueuedInvocation(self):
        configs = makeConfigs()
        configs['live-core']['requestTimeout_s'] = 0.4
        _, source = self.makeProgram(configs['live-core'])
        _, worker = self.makeProgram(configs['research-core'])
        seen = []
        replies = []
        expired = threading.Event()
        worker.addFARHandler('record', lambda *args: seen.append(args), ipc._THREADTYPE_MT)
        def receive(*args):
            replies.append(args)
            expired.set()
        requestID = source.sendFAR('research-core/WORKER', 'record', {}, receive, ipc._THREADTYPE_AT)
        self.waitFor(lambda: bool(worker._IPCAssistant__FARs_MT), drainFARs = False)
        self.assertTrue(expired.wait(2), 'The queued MT call did not expire')
        worker.processFARs()
        self.assertEqual(seen, [])
        self.assertEqual(replies, [('research-core/WORKER', requestID, ipc._FAR_TIMEOUT)])

    def testAssistantThreadRemoteCallExpiresWhileWaitingInLocalQueue(self):
        configs = makeConfigs()
        configs['live-core']['requestTimeout_s'] = 0.2
        _, source = self.makeProgram(configs['live-core'])
        _, worker = self.makeProgram(configs['research-core'])
        entered = threading.Event()
        release = threading.Event()
        barrier = threading.Event()
        expired = threading.Event()
        self.addCleanup(release.set)
        seen = []
        replies = []
        def block(requester):
            entered.set()
            release.wait(3)
        worker.addFARHandler('block', block, ipc._THREADTYPE_AT)
        worker.addFARHandler('record', lambda *args: seen.append(args), ipc._THREADTYPE_AT)
        worker.addFARHandler('barrier', lambda requester: barrier.set(), ipc._THREADTYPE_AT)
        workerQueue = worker._IPCAssistant__queues['WORKER']
        workerQueue.put(('MAIN', ipc._MESSAGETYPE_FAR, ('block', {}, None)))
        self.assertTrue(entered.wait(2), 'The receiver AT handler did not enter')
        def receive(*args):
            replies.append(args)
            expired.set()
        requestID = source.sendFAR('research-core/WORKER', 'record', {}, receive, ipc._THREADTYPE_AT)
        self.waitFor(lambda: not workerQueue.empty(), drainFARs = False)
        self.assertTrue(expired.wait(2), 'The queued AT call did not expire')
        release.set()
        workerQueue.put(('MAIN', ipc._MESSAGETYPE_FAR, ('barrier', {}, None)))
        self.assertTrue(barrier.wait(2), 'The receiver did not drain the expired call')
        self.assertEqual(seen, [])
        self.assertEqual(replies, [('research-core/WORKER', requestID, ipc._FAR_TIMEOUT)])

    def testReconnectResynchronizesCurrentPRDWithoutReplayingCalls(self):
        configs = makeConfigs()
        configs['live-core'].update(connectTimeout_s = 0.15, requestTimeout_s = 1.0,
                                    prdResyncInterval_s = 0.05)
        source, _ = self.makeProgram(configs['live-core'])
        gateway, worker = self.makeProgram(configs['research-core'])
        target = 'research-core/WORKER'
        origin = 'live-core/MAIN'
        seen = []
        replies = []
        worker.addFARHandler('record', lambda requester, requestID, value: seen.append(value) or value,
                             ipc._THREADTYPE_AT)
        source.sendPRDEDIT(target, 'obsolete', {'old': 1})
        source.sendPRDEDIT(target, 'current', {'rank': 1})
        published = {'nested': {'values': [1, 2]}}
        source.sendPRDEDIT(target, 'published', published)
        source.sendFAR(target, 'record', {'value': 'before'}, lambda *args: replies.append(args))
        self.waitFor(lambda: worker.getPRD(origin, 'obsolete') == {'old': 1}
                     and worker.getPRD(origin, 'published') == {'nested': {'values': [1, 2]}}
                     and len(replies) == 1)
        self.assertTrue(gateway.terminate())
        published['nested']['values'].append(99)

        #[1]: State changes while disconnected; an unsuccessful command stays final.
        self.assertTrue(source.sendPRDREMOVE(target, 'obsolete'))
        self.assertTrue(source.sendPRDEDIT(target, 'current', {'rank': 2}))
        source.sendFAR(target, 'record', {'value': 'offline'}, lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 2)
        self.assertIn(replies[-1][2], (ipc._FAR_DELIVERYFAILED, ipc._FAR_TIMEOUT))
        self.assertEqual(worker.getPRD(origin, 'obsolete'), {'old': 1})
        self.assertEqual(seen, ['before'])

        #[2]: The existing worker receives the complete current snapshot after reconnect.
        replacement = self.makeAssistant('MAIN', worker._IPCAssistant__queues,
                                          configs['research-core'], remoteReady = False)
        self.assertTrue(replacement.startRemote())
        self.waitFor(lambda: worker.getPRD(origin, 'current') == {'rank': 2}
                     and worker.getPRD(origin, 'obsolete') == ipc._PRD_INVALIDADDRESS)
        self.assertEqual(worker.getPRD(origin, 'published'), {'nested': {'values': [1, 2]}})
        source.sendFAR(target, 'record', {'value': 'after'}, lambda *args: replies.append(args))
        self.waitFor(lambda: len(replies) == 3)
        self.assertEqual(replies[-1][2], 'after')
        self.assertEqual(seen, ['before', 'after'])

    def testOlderSnapshotGenerationCannotOverwriteNewerState(self):
        config = makeConfigs()['live-core']
        queues = {'WORKER': queue.Queue()}
        worker = self.makeAssistant('WORKER', queues, config)
        barrier = threading.Event()
        worker.addFARHandler('barrier', lambda requester: barrier.set(), ipc._THREADTYPE_AT)
        origin = 'research-core/MAIN'
        def deliverSnapshot(generation, revision, value):
            barrier.clear()
            snapshot = (generation, revision, {'state': value})
            queues['WORKER'].put((origin, ipc._MESSAGETYPE_REMOTE,
                                  (ipc._MESSAGETYPE_PRDSNAPSHOT, snapshot, time.monotonic() + 5)))
            queues['WORKER'].put(('MAIN', ipc._MESSAGETYPE_FAR, ('barrier', {}, None)))
            self.assertTrue(barrier.wait(2), 'The snapshot queue did not drain')

        deliverSnapshot((200, 'b' * 32), 2, 'newer')
        self.assertEqual(worker.getPRD(origin, 'state'), 'newer')
        #[1]: An unseen older session stays stale even with a much larger revision.
        deliverSnapshot((100, 'z' * 32), 999, 'unseen-old')
        self.assertEqual(worker.getPRD(origin, 'state'), 'newer')
        deliverSnapshot((200, 'b' * 32), 1, 'old-revision')
        self.assertEqual(worker.getPRD(origin, 'state'), 'newer')
        deliverSnapshot((300, 'a' * 32), 1, 'restarted')
        self.assertEqual(worker.getPRD(origin, 'state'), 'restarted')
        deliverSnapshot((200, 'b' * 32), 1000, 'old-session')
        self.assertEqual(worker.getPRD(origin, 'state'), 'restarted')
