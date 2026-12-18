"""Opt-in binary bridge to the standalone LibTorch inference worker.

Only metadata and wire bytes are handled here; this module never imports torch.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time

import numpy

from .metadata import _validateMetadata
from .model_store import inferenceModelPath


def nativeExecutable(value):
    """A configured executable must be an explicit absolute file path."""
    if value is None:
        value = os.environ.get('ATM_NNA_NATIVE_EXE') or None
    if value is None:
        return None
    path = Path(os.fspath(value))
    if not path.is_absolute() or not path.is_file():
        raise ValueError('Native inference executable must be an existing absolute file path')
    return str(path.resolve())


def loadNativeData(path_project, code):
    """Validate the same safetensors snapshot without constructing Python tensors."""
    path = inferenceModelPath(path_project, code)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        if len(data) < 8:
            raise ValueError('Missing safetensors header')
        headerSize = struct.unpack_from('<Q', data)[0]
        if headerSize > len(data) - 8:
            raise ValueError('Truncated safetensors header')
        def uniqueObject(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError('Duplicate safetensors JSON key')
                result[key] = value
            return result
        header = json.loads(data[8:8 + headerSize], object_pairs_hook = uniqueObject)
        fileMetadata = header.pop('__metadata__', None)
        if not isinstance(fileMetadata, dict) or set(fileMetadata) != {'metadata'}:
            raise ValueError('Expected a single metadata JSON string')
        metadata = json.loads(fileMetadata['metadata'], object_pairs_hook = uniqueObject)
        if not isinstance(metadata, dict) or metadata.get('neuralNetworkCode') != code:
            raise ValueError('Stored neuralNetworkCode does not match the requested model')
        metadata.setdefault('device', 'auto')
        _validateMetadata(metadata)
        json.dumps(metadata, allow_nan = False)
        width = len(metadata['inputs']) if metadata['formatVersion'] == 2 else 6
        hidden = metadata['hiddenSize']
        kind = metadata['neuralNetworkType']
        if kind == 'RNN':
            expected = [('hidden.weight_ih_l0', (hidden, width)), ('hidden.weight_hh_l0', (hidden, hidden)),
                        ('hidden.bias_ih_l0', (hidden,)), ('hidden.bias_hh_l0', (hidden,))]
        else:
            shape = (hidden, metadata['nKlines'] * width) if kind == 'MLP' else (hidden, width, 3)
            expected = [('hidden.weight', shape), ('hidden.bias', (hidden,))]
        expected += [('output.weight', (1, hidden)), ('output.bias', (1,))]
        if set(header) != {name for name, shape in expected}:
            raise ValueError('stateDict keys do not match the model architecture')
        descriptors = []
        ranges = []
        body = 8 + headerSize
        for name, shape in expected:
            tensor = header[name]
            if not isinstance(tensor, dict) or set(tensor) != {'dtype', 'shape', 'data_offsets'}:
                raise ValueError('Invalid safetensors tensor descriptor: ' + name)
            if tensor['dtype'] != 'F32' or tensor['shape'] != list(shape) or any(type(n) is not int for n in tensor['shape']):
                raise ValueError('stateDict tensor shape or dtype mismatch: ' + name)
            offsets = tensor['data_offsets']
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets):
                raise ValueError('Invalid safetensors tensor offsets: ' + name)
            begin, end = offsets
            if begin < 0 or end - begin != math.prod(shape) * 4 or body + end > len(data):
                raise ValueError('Invalid safetensors tensor byte count: ' + name)
            if not numpy.isfinite(numpy.frombuffer(data, dtype = '<f4', count = (end - begin) // 4, offset = body + begin)).all():
                raise ValueError('stateDict contains non-finite values: ' + name)
            ranges.append((begin, end))
            descriptors.append((body + begin, end - begin))
        cursor = 0
        for begin, end in sorted(ranges):
            if begin != cursor:
                raise ValueError('Safetensors tensor data overlaps or contains gaps')
            cursor = end
        if body + cursor != len(data):
            raise ValueError('Unexpected trailing safetensors bytes')
        metadata['revision'] = hashlib.sha256(data).hexdigest()
        return {'metadata': metadata, 'path': str(path.resolve()), 'descriptors': descriptors}
    except Exception as error:
        raise ValueError('Invalid inference model ' + code + ': ' + str(error)) from error


class NativeInference:
    """Serialize pipe transactions and bound every wait, including blocked writes."""
    def __init__(self, executable, timeout = 30.0):
        environment = os.environ.copy()
        dllPaths = [str(Path(executable).parent), str(Path(executable).parent / 'lib')]
        spec = importlib.util.find_spec('torch')
        if spec is not None and spec.submodule_search_locations:
            dllPaths += [str(Path(path) / 'lib') for path in spec.submodule_search_locations]
        environment['PATH'] = os.pathsep.join(dllPaths + [environment.get('PATH', '')])
        self.process = subprocess.Popen([executable, '--parent-pid', str(os.getpid())], stdin = subprocess.PIPE, stdout = subprocess.PIPE,
            stderr = subprocess.PIPE, bufsize = 0, env = environment,
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.timeout = timeout
        self._requests = queue.Queue()
        self._closed = threading.Event()
        self._stderr = bytearray()
        self._identity = 0
        self._identityLock = threading.Lock()
        self._thread = threading.Thread(target = self._exchange, name = 'NNA-Native-Pipe', daemon = True)
        self._thread.start()
        threading.Thread(target = self._readErrors, name = 'NNA-Native-Errors', daemon = True).start()
        try:
            self.memory()
        except Exception:
            self.close()
            raise

    def next_identity(self):
        with self._identityLock:
            self._identity += 1
            if self._identity > 0xffffffff:
                raise RuntimeError('Native inference identity space exhausted')
            return self._identity

    def _readErrors(self):
        while True:
            part = self.process.stderr.read(4096)
            if not part:
                return
            self._stderr.extend(part)
            if len(self._stderr) > 16384:
                del self._stderr[:-16384]

    def _read(self, size):
        result = bytearray()
        while len(result) < size:
            part = self.process.stdout.read(size - len(result))
            if not part:
                raise RuntimeError('Native inference pipe closed: ' + bytes(self._stderr).decode('utf-8', errors = 'replace'))
            result.extend(part)
        return bytes(result)

    def _exchange(self):
        while not self._closed.is_set():
            item = self._requests.get()
            if item is None:
                return
            operation, payload, done, result = item
            try:
                packet = memoryview(struct.pack('<II', operation, len(payload)) + payload)
                while packet:
                    count = self.process.stdin.write(packet)
                    if not count:
                        raise RuntimeError('Native inference pipe write failed')
                    packet = packet[count:]
                status, length = struct.unpack('<II', self._read(8))
                if status not in (0, 1) or length > 256 * 1024 * 1024:
                    raise RuntimeError('Invalid native inference response frame')
                response = self._read(length)
                if status:
                    result['error'] = RuntimeError(response.decode('utf-8', errors = 'replace'))
                else:
                    result['value'] = response
            except Exception as error:
                result['error'] = error
                self.abort()
            finally:
                done.set()

    def alive(self):
        return not self._closed.is_set() and self.process.poll() is None

    def request(self, operation, payload = b''):
        if not self.alive():
            raise RuntimeError('Native inference worker is unavailable')
        done, result = threading.Event(), {}
        self._requests.put((operation, payload, done, result))
        deadline = time.monotonic() + self.timeout
        remaining = self.timeout
        while not done.wait(min(0.1, remaining)):
            remaining = max(0.0, deadline - time.monotonic())
            if remaining <= 0 or not self.alive():
                self.abort()
                raise RuntimeError('Native inference worker exited or timed out')
        if 'error' in result:
            raise result['error']
        return result['value']

    def load(self, data):
        metadata = data['metadata']
        identity = self.next_identity()
        path = data['path'].encode('utf-8')
        payload = struct.pack('<7I', identity, {'MLP': 1, 'CNN': 2, 'RNN': 3}[metadata['neuralNetworkType']],
            {'cpu': 0, 'cuda': 1, 'cuda:0': 1, 'auto': 2}[metadata['device']], metadata['nKlines'],
            len(metadata['inputs']) if metadata['formatVersion'] == 2 else 6, metadata['hiddenSize'], len(path))
        payload += path + bytes.fromhex(metadata['revision'])
        payload += b''.join(struct.pack('<QQ', *descriptor) for descriptor in data['descriptors'])
        response = self.request(1, payload)
        if len(response) != 4 or struct.unpack('<I', response)[0] not in (0, 1):
            self.abort()
            raise RuntimeError('Invalid native load response')
        return identity, 'cuda:0' if struct.unpack('<I', response)[0] else 'cpu'

    def update(self, model, owner, shape, payload):
        patch = payload['kind'] == 'patch'
        wire = struct.pack('<5I', model, owner, shape[0], int(patch), len(payload['values']) // 4)
        if patch:
            wire += payload['indices']
        self._empty(2, wire + payload['values'])

    def forward(self, model, owners, samples):
        response = self.request(3, struct.pack('<II', model, len(owners)) + struct.pack('<' + 'I' * len(owners), *owners))
        if len(response) != 8 + samples * 4:
            self.abort()
            raise RuntimeError('Invalid native inference output length')
        elapsed = struct.unpack_from('<d', response)[0]
        values = numpy.frombuffer(response, dtype = '<f4', offset = 8).reshape(samples, 1)
        if not math.isfinite(elapsed) or elapsed < 0 or not numpy.isfinite(values).all():
            self.abort()
            raise RuntimeError('Invalid native inference output values')
        return values, elapsed

    def release(self, owner):
        self._empty(4, struct.pack('<I', owner))

    def unload(self, model):
        self._empty(5, struct.pack('<I', model))

    def _empty(self, operation, payload):
        if self.request(operation, payload):
            self.abort()
            raise RuntimeError('Unexpected native inference response payload')

    def memory(self):
        response = self.request(7)
        if len(response) != 16:
            self.abort()
            raise RuntimeError('Invalid native memory response')
        return struct.unpack('<QQ', response)

    def abort(self):
        self._closed.set()
        if self.process.poll() is None:
            try:
                self.process.kill()
            except OSError:
                pass

    def close(self):
        self.abort()
        self._requests.put(None)
        try:
            self.process.wait(timeout = 2)
        except subprocess.TimeoutExpired:
            self.process.kill()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()
