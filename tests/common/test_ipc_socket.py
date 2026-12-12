import multiprocessing
import os
import queue
import secrets
import socket
import threading
import time
import unittest
from contextlib import ExitStack

from common import ipc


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
        name: dict(enabled=True, programID=name, host='127.0.0.1', port=port,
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

    def makeAssistant(self, name, queues, config=None):
        if config is None:
            assistant = ipc.IPCAssistant(name, queues)
        else:
            assistant = ipc.IPCAssistant(name, queues, config['programID'], config)
        self.assistants.append(assistant)
        self.addCleanup(assistant.terminate)
        return assistant

    def waitFor(self, condition, timeout=6):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for assistant in self.assistants:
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
