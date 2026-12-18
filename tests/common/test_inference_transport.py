"""Offline inference IPC latency controls. No model, accounts or Live endpoint.

Run alone with tests/run_tests.py test_inference_transport. Compare the stock
multiprocessing TCP channel against options applied only to disposable sockets.
The peer reads actual Connection frames and returns a synthetic scalar. An
optional NumPy check uses the project's unmodified InferenceClient and proxy.
"""
from contextlib import contextmanager
from importlib.util import find_spec
import json
import multiprocessing
from multiprocessing.connection import Client, Listener
from multiprocessing.reduction import ForkingPickler
import os
import socket
import statistics
import struct
import sys
from time import perf_counter_ns as clock, monotonic
import unittest
import uuid


@contextmanager
def _socket(connection):
    view = socket.socket(socket.AF_INET, socket.SOCK_STREAM, fileno = connection.fileno())
    try:
        yield view
    finally:
        view.detach()


def _noDelay(connection):
    with _socket(connection) as view:
        view.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def _peer(pipe, key, mode, raw):
    with Listener(('127.0.0.1', 0), authkey = key) as listener:
        pipe.send(listener.address)
        with listener.accept() as connection, _socket(connection) as view:
            if mode == 'reply_nodelay':
                _noDelay(connection)
            timestamps = []
            while connection.poll(10):
                ready = clock()
                first = -1
                if mode != 'plain':
                    first = len(view.recv(65536, socket.MSG_PEEK))
                    if mode == 'quickack':
                        view.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
                if raw:
                    data = connection.recv_bytes()
                    finish = clock()
                    if not data:
                        break
                    connection.send_bytes(struct.pack('<I', len(data)))
                else:
                    request = connection.recv()
                    finish = clock()
                    operation = request['operation']
                    if operation == 'load':
                        result = {'formatVersion': 2, 'inputs': [{}] * 3000, 'nKlines': 10}
                    elif operation == 'forward':
                        payload = request['payload']
                        expected = 120000 if payload['kind'] == 'full' else 12000
                        if len(payload['values']) != expected or len(payload.get('indices', b'')) != (12000 if expected == 12000 else 0):
                            raise ValueError('Unexpected tensor transfer size')
                        result = {'shape': (1, 1), 'values': struct.pack('<f', .5)}
                    else:
                        result = None
                    connection.send(dict(id = request['id'], client = request['client'],
                        generation = request['generation'], ok = True, error = None, result = result, resync = False))
                    if operation == 'disconnect':
                        break
                    if operation != 'forward':
                        continue
                timestamps.append((ready, finish, first))
            pipe.send(timestamps)
    pipe.close()


@contextmanager
def _channel(mode, raw):
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe(False)
    key = os.urandom(32)
    peer = ctx.Process(target = _peer, args = (child, key, mode, raw), daemon = True)
    peer.start()
    child.close()
    try:
        if not parent.poll(15):
            raise TimeoutError('No IPC test listener')
        yield parent.recv(), key, parent
    finally:
        parent.close()
        peer.join(12)
        if peer.is_alive():
            peer.terminate()
            peer.join(3)
        code = peer.exitcode
        peer.close()
        if code != 0 and sys.exc_info()[0] is None:
            raise RuntimeError('Transport probe failed')


def _summary(values):
    values = sorted(values)
    return [round(x, 4) for x in (statistics.mean(values), statistics.median(values),
                                 values[(len(values) * 95 - 1) // 100], max(values))]


def _report(mode, size, samples, peer):
    if len(peer) != len(samples):
        raise ValueError('Incomplete timing sequence')
    rows = [((end - start) / 1e6, (ready - start) / 1e6, (finish - ready) / 1e6,
             (end - finish) / 1e6, (sent - start) / 1e6, first)
            for (start, sent, end), (ready, finish, first) in zip(samples[3:], peer[3:])]
    record = {'mode': mode, 'bytes': size, 'count': len(rows),
              'first_four': sum(row[5] == 4 for row in rows),
              'over30': sum(row[0] >= 30 for row in rows)}
    for i, name in enumerate(('total', 'to_readable', 'read', 'return', 'send_call')):
        if i != 4 or rows[0][4] >= 0:
            record[name] = _summary([row[i] for row in rows])
    print('INFERENCE_TRANSPORT=' + json.dumps(record), flush = True)


def _request(step):
    return dict(owner = 'COMPARE_OWNER', shape = (1, 10, 3000), sequence = step + 1, base = step,
                payload = dict(kind = 'patch', indices = bytes(12000), values = bytes(12000)),
                operation = 'forward', id = uuid.uuid4().hex, client = 'c' * 32,
                index = 0, pid = os.getpid(), generation = 1, deadline = monotonic() + 30)


class InferenceTransportTests(unittest.TestCase):
    def test_frame_boundary(self):
        print('INFERENCE_TRANSPORT_ENV', sys.platform, sys.version.split()[0],
              'ms: mean / median / p95 / max', flush = True)
        patch = len(ForkingPickler.dumps(_request(0)))
        modes = ['plain', 'default', 'send_nodelay', 'reply_nodelay']
        if hasattr(socket, 'TCP_QUICKACK'):
            modes.append('quickack')
        for mode in modes:
            with _channel(mode, True) as (address, key, pipe):
                groups = []
                with Client(address, authkey = key) as connection:
                    if mode == 'send_nodelay':
                        _noDelay(connection)
                    for size in (16384, 16385, patch, 120000):
                        payload = bytes(size)
                        samples = []
                        for _ in range(23):
                            start = clock()
                            connection.send_bytes(payload)
                            sent = clock()
                            self.assertTrue(connection.poll(5))
                            result = connection.recv_bytes()
                            end = clock()
                            self.assertEqual(struct.unpack('<I', result)[0], size)
                            samples.append((start, sent, end))
                        groups.append((size, samples))
                    connection.send_bytes(b'')
                    self.assertTrue(pipe.poll(5))
                    times = pipe.recv()
                for size, samples in groups:
                    _report(mode, size, samples, times[:len(samples)])
                    times = times[len(samples):]
                self.assertFalse(times)

    def test_forward_request(self):
        # Same dict and Connection.send()/recv() as the inference service.
        for mode in ('plain', 'send_nodelay', 'reply_nodelay', 'default'):
            with _channel(mode, False) as (address, key, pipe):
                with Client(address, authkey = key) as connection:
                    if mode == 'send_nodelay':
                        _noDelay(connection)
                    samples = []
                    for i in range(43):
                        request = _request(i)
                        start = clock()
                        connection.send(request)
                        sent = clock()
                        self.assertTrue(connection.poll(5))
                        response = connection.recv()
                        end = clock()
                        self.assertEqual(response['id'], request['id'])
                        samples.append((start, sent, end))
                    request['operation'] = 'disconnect'
                    connection.send(request)
                    self.assertTrue(connection.poll(5))
                    connection.recv()
                    self.assertTrue(pipe.poll(5))
                    _report(mode, 'forward', samples, pipe.recv())

    @unittest.skipUnless(find_spec('numpy'), 'The project client requires NumPy')
    def test_project_client(self):
        import numpy
        from common.neural_networks.inference_service import InferenceClient, _Endpoint
        ctx = multiprocessing.get_context('spawn')
        for mode in ('plain', 'send_nodelay', 'default'):
            with _channel(mode, False) as (address, key, pipe):
                endpoint = _Endpoint(ctx.RawValue('i', address[1]), key, ctx.RawValue('i', 1),
                                     ctx.RawValue('b', True), ctx.RawValue('b', False), 0)
                client = InferenceClient(endpoint)
                samples = []
                try:
                    proxy, version = client.load('NATIVE_COMPARE_MLP', 'COMPARE_OWNER')
                    self.assertEqual(version, 2)
                    if mode == 'send_nodelay':
                        _noDelay(client._connection)
                    values = numpy.zeros((10, 3000), dtype = numpy.float32)
                    for i in range(43):
                        values[-1] = i + 1
                        start = clock()
                        result = proxy.forward(values)
                        end = clock()
                        self.assertEqual(float(result.item()), .5)
                        samples.append((start, 0, end))
                finally:
                    client.close()
                self.assertTrue(pipe.poll(5))
                _report(mode, 'proxy', samples, pipe.recv())
