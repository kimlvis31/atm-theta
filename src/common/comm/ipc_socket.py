"""Authenticated loopback transport between program MAIN processes."""

import hashlib
import hmac
import ipaddress
import math
import os
import queue
import socket
import struct
import threading
import time
from contextlib import contextmanager
from common import diagnostics as diagnostics


def _diagnostic(name, value = 1, **tags):
    try:
        if diagnostics.enabled():
            diagnostics.observe(name, value, **tags)
    except Exception:
        pass


def _incident(name, recovered = False, **tags):
    try:
        if diagnostics.enabled():
            (diagnostics.recover if recovered else diagnostics.incident)(name, **tags)
    except Exception:
        pass


_PROTOCOL = b'ATM-IPC\x01'
_NONCE_BYTES = 32
_DIGEST_BYTES = hashlib.sha256().digest_size
_FRAME_LENGTH = struct.Struct('!I')
_MAX_INCOMING = 16
_QUEUE_LIMIT = 256
_PROBE_PAYLOAD = b'ATM-IPC-PROBE\x01'
_MAX_PROBES = 4


class DeliveryUnknown(ConnectionError):
    """The payload may have reached the peer; commands must not be replayed."""


def _programName(name):
    if not isinstance(name, str) or not name or '/' in name or len(name.encode('utf-8')) > 255:
        raise ValueError('IPC program ID must be 1..255 UTF-8 bytes without a slash')
    return name


def _endpoint(config):
    host = config['host']
    if host == 'localhost':
        host = '127.0.0.1'
    if not isinstance(host, str) or not ipaddress.IPv4Address(host).is_loopback:
        raise ValueError('IPC sockets require an IPv4 loopback address')
    port = config['port']
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('IPC port must be in the range 1..65535')
    return host, port


class SocketSettings:
    #Initialization ----------------------------------------------------------------------------------
    def __init__(self, programID, config):
        self.programID = _programName(programID if programID is not None else config['programID'])
        if config.get('programID', self.programID) != self.programID:
            raise ValueError('IPC program IDs disagree')
        self.endpoint = _endpoint(config)
        self.peers = {_programName(name): _endpoint(peer) for name, peer in config['peers'].items()}
        if self.programID in self.peers:
            raise ValueError('IPC peer list must exclude the local program')
        key = config['authKey']
        if not isinstance(key, str) or len(key.encode('utf-8')) < 32:
            raise ValueError('IPC requires a shared random authKey of at least 32 UTF-8 bytes')
        self.authKey = key.encode('utf-8')
        self.maxMessageBytes = config.get('maxMessageBytes', 16 * 1024 * 1024)
        if type(self.maxMessageBytes) is not int or not 1 <= self.maxMessageBytes <= 0xFFFFFFFF:
            raise ValueError('Invalid IPC maxMessageBytes')
        for name, default in (('connectTimeout_s', 2.0), ('requestTimeout_s', 30.0), ('reconnectInterval_s', 0.25), ('prdResyncInterval_s', 5.0)):
            value = config.get(name, default)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid IPC {name}')
            setattr(self, name, value)


def _timeLeft(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError('IPC message deadline expired')
    return seconds


def _read(sock, size, deadline):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        sock.settimeout(_timeLeft(deadline))
        count = sock.recv_into(view)
        if not count:
            raise ConnectionError('IPC socket closed mid-frame')
        view = view[count:]
    return data


def _write(sock, data, deadline):
    sock.settimeout(_timeLeft(deadline))
    sock.sendall(data)


def _nameField(name):
    encoded = name.encode('utf-8')
    return bytes([len(encoded)]) + encoded


def _tag(key, role, context, data = b''):
    mac = hmac.new(key, role + context, hashlib.sha256)
    mac.update(data)
    return mac.digest()


def _verify(received, expected):
    if not hmac.compare_digest(received, expected):
        raise ValueError('IPC peer authentication failed')


class SocketBridge:
    #Initialization ----------------------------------------------------------------------------------
    # One FIFO sender per peer. Each message gets fresh client and server challenges.
    def __init__(self, settings, receive, failed, log, resync = None, ready = None):
        self.settings = settings
        self.receive = receive
        self.failed = failed
        self.log = log
        self.resync = resync
        self.ready = ready
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.sockets = set()
        self.incoming = set()
        self.probes = set()
        self.probeQueue = queue.Queue()
        self.listening = False
        self.statistics = {peer: dict(sent = 0, received = 0, failures = 0, retries = 0,
                                      lastOutcome = None, lastTime = None, lastLatency_s = None,
                                      probePending = False, lastProbeOutcome = None,
                                      lastProbeTime = None, lastProbeRTT_s = None)
                           for peer in settings.peers}
        self.outboxes = {name: queue.Queue(_QUEUE_LIMIT) for name in settings.peers}
        self.workers = []
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.listener.bind(settings.endpoint)
            self.listener.listen(_MAX_INCOMING)
            self.listener.settimeout(0.25)
            self.listening = True
            for peer in self.outboxes:
                self._start(self._sendLoop, (peer,))
            self._start(self._acceptLoop, ())
        except BaseException:
            self.close()
            raise

    def _start(self, target, args):
        worker = threading.Thread(target = target,
                                  args   = args,
                                  name   = f'IPC-{self.settings.programID}-{target.__name__}')
        worker.start()
        self.workers.append(worker)

    #Process -----------------------------------------------------------------------------------------
    @contextmanager
    def _tracked(self, sock):
        try:
            with self.lock:
                if self.stopped.is_set():
                    raise ConnectionAbortedError('IPC bridge closed')
                self.sockets.add(sock)
            yield sock
        finally:
            with self.lock:
                self.sockets.discard(sock)
            sock.close()

    def _sendLoop(self, peer):
        outbox = self.outboxes[peer]
        nextResync = time.monotonic() + self.settings.prdResyncInterval_s
        while not self.stopped.is_set():
            if self.resync is not None and time.monotonic() >= nextResync:
                try:
                    for payload, deadline in self.resync(peer):
                        if self.stopped.is_set():
                            break
                        self._sendToPeer(peer, payload, deadline)
                except Exception as error:
                    if not self.stopped.is_set():
                        self.log(f'IPC PRD resynchronization to {peer} deferred: {error}')
                nextResync = time.monotonic() + self.settings.prdResyncInterval_s
            try:
                invocation = outbox.get(timeout = 0.25)
                payload, deadline, failureInfo = invocation
                with self.lock:
                    samples = getattr(self, '_diagnosticQueued', None)
                    queued = samples.pop(id(invocation), None) if samples else None
                if queued is not None:
                    _diagnostic('ipc_socket_queue_wait_ms', max(0, time.monotonic()-queued)*1000, stage = 'send')
            except queue.Empty:
                continue
            try:
                self._sendToPeer(peer, payload, deadline)
            except Exception as error:
                self.failed(*failureInfo, error)
                nextResync = time.monotonic()

    def _sendToPeer(self, peer, payload, deadline):
        started = time.monotonic()
        try:
            self._transmit(peer, payload, deadline)
        except Exception:
            self._record(peer, 'failed', started)
            raise
        self._record(peer, 'sent', started)
        _diagnostic('ipc_socket_sent_bytes', len(payload), stage = 'send')

    def _record(self, peer, outcome, started):
        now = time.monotonic()
        _diagnostic('ipc_socket_latency_ms', max(0, now-started)*1000, stage = outcome)
        _diagnostic('ipc_socket_messages', stage = outcome)
        _incident('ipc_socket_delivery_failure', recovered = outcome != 'failed', stage = 'transport')
        with self.lock:
            stats = self.statistics[peer]
            stats['failures' if outcome == 'failed' else outcome] += 1
            stats.update(lastOutcome = outcome, lastTime = now, lastLatency_s = now - started)

    def _transmit(self, peer, payload, deadline, probe = False):
        cfg = self.settings
        connectDeadline = min(deadline, time.monotonic() + cfg.connectTimeout_s)
        while not self.stopped.is_set():
            with self._tracked(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
                sock.settimeout(_timeLeft(connectDeadline))
                try:
                    sock.connect(cfg.peers[peer])
                except OSError:
                    if probe:
                        raise
                    with self.lock:
                        self.statistics[peer]['retries'] += 1
                    _diagnostic('ipc_socket_reconnect_attempts', stage = 'connect')
                    wait = min(cfg.reconnectInterval_s, _timeLeft(connectDeadline))
                    self.stopped.wait(wait)
                    continue
                # Once connected, a failure may mean the recipient already accepted the command.
                # Only connection establishment is retried.
                client = _nameField(cfg.programID)
                server = _nameField(peer)
                clientNonce = os.urandom(_NONCE_BYTES)
                _write(sock, _PROTOCOL + client + clientNonce, deadline)
                serverNonce = _read(sock, _NONCE_BYTES, deadline)
                context = _PROTOCOL + client + server + clientNonce + serverNonce
                _verify(_read(sock, _DIGEST_BYTES, deadline), _tag(cfg.authKey, b'server', context))
                length = _FRAME_LENGTH.pack(len(payload))
                _write(sock, _tag(cfg.authKey, b'client', context + length) + length, deadline)
                try:
                    # After transmission starts, losing the connection/ACK cannot prove rejection.
                    _write(sock, payload, deadline)
                    _write(sock, _tag(cfg.authKey, b'message', context + length, payload), deadline)
                    _verify(_read(sock, _DIGEST_BYTES, deadline), _tag(cfg.authKey, b'accepted', context))
                except Exception as error:
                    raise DeliveryUnknown(f'IPC acceptance could not be confirmed: {error}') from error
                return
        raise ConnectionAbortedError('IPC bridge closed')

    def _acceptLoop(self):
        while not self.stopped.is_set():
            try:
                sock, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError as error:
                with self.lock:
                    self.listening = False
                if not self.stopped.is_set():
                    self.log(f'IPC listener error: {error}')
                return
            with self.lock:
                if self.stopped.is_set() or len(self.incoming) >= _MAX_INCOMING:
                    sock.close()
                    continue
                worker = threading.Thread(target = self._readConnection,
                                          args   = (sock,),
                                          name   = f'IPC-{self.settings.programID}-reader')
                self.incoming.add(worker)
                try:
                    worker.start()
                except RuntimeError:
                    self.incoming.discard(worker)
                    sock.close()

    def _readConnection(self, sock):
        cfg = self.settings
        started = time.monotonic()
        try:
            with self._tracked(sock):
                deadline = time.monotonic() + cfg.connectTimeout_s
                if _read(sock, len(_PROTOCOL), deadline) != _PROTOCOL:
                    raise ValueError('Invalid IPC protocol')
                size = _read(sock, 1, deadline)[0]
                peer = _read(sock, size, deadline).decode('utf-8')
                if peer not in cfg.peers:
                    raise ValueError('Unknown IPC peer')
                clientNonce = _read(sock, _NONCE_BYTES, deadline)
                serverNonce = os.urandom(_NONCE_BYTES)
                context = _PROTOCOL + _nameField(peer) + _nameField(cfg.programID) + clientNonce + serverNonce
                _write(sock, serverNonce + _tag(cfg.authKey, b'server', context), deadline)
                clientTag = _read(sock, _DIGEST_BYTES, deadline)
                length = _read(sock, _FRAME_LENGTH.size, deadline)
                _verify(clientTag, _tag(cfg.authKey, b'client', context + length))
                size, = _FRAME_LENGTH.unpack(length)
                if not 0 < size <= cfg.maxMessageBytes:
                    raise ValueError('Invalid IPC message size')
                deadline = time.monotonic() + cfg.requestTimeout_s
                payload = _read(sock, size, deadline)
                _verify(_read(sock, _DIGEST_BYTES, deadline), _tag(cfg.authKey, b'message', context + length, payload))
                if payload == _PROBE_PAYLOAD:
                    if self.ready is None or not self.ready():
                        raise ConnectionError('IPC remote endpoint is not ready')
                else:
                    self.receive(peer, payload)
                    _diagnostic('ipc_socket_received_bytes', len(payload), stage = 'receive')
                    _incident('ipc_socket_receive_failure', recovered = True, stage = 'transport')
                    self._record(peer, 'received', started)
                _write(sock, _tag(cfg.authKey, b'accepted', context), deadline)
        except Exception as error:
            if not self.stopped.is_set():
                _diagnostic('ipc_socket_errors', stage = 'receive', reason = type(error).__name__)
                _incident('ipc_socket_receive_failure', stage = 'transport')
                self.log(f'IPC connection rejected: {error}')
        finally:
            with self.lock:
                self.incoming.discard(threading.current_thread())

    #Interfaces --------------------------------------------------------------------------------------
    def getStatus(self):
        now = time.monotonic()
        with self.lock:
            peers = {}
            for peer, stats in self.statistics.items():
                item = dict(stats)
                item['lastAge_s'] = None if item['lastTime'] is None else max(0.0, now - item['lastTime'])
                item['lastProbeAge_s'] = None if item['lastProbeTime'] is None else max(0.0, now - item['lastProbeTime'])
                del item['lastTime'], item['lastProbeTime']
                item['queued'] = self.outboxes[peer].qsize()
                peers[peer] = item
            return dict(listening = self.listening and not self.stopped.is_set(), activeConnections = len(self.sockets),
                        incomingConnections = len(self.incoming), peers = peers)

    def probePeers(self, peer = None):
        if peer is not None and (not isinstance(peer, str) or peer not in self.statistics):
            raise ValueError('IPC peer is not configured')
        scheduled = 0
        with self.lock:
            for name in self.statistics if peer is None else (peer,):
                if self.stopped.is_set():
                    break
                if self.statistics[name]['probePending']:
                    continue
                self.statistics[name]['probePending'] = True
                self.probeQueue.put_nowait(name)
                scheduled += 1
            while not self.stopped.is_set() and len(self.probes) < min(_MAX_PROBES, self.probeQueue.qsize()):
                worker = threading.Thread(target = self._probeLoop,
                                          name = f'IPC-{self.settings.programID}-probe')
                self.probes.add(worker)
                try:
                    worker.start()
                except RuntimeError:
                    self.probes.discard(worker)
                    if not self.probes:
                        while True:
                            try:
                                name = self.probeQueue.get_nowait()
                            except queue.Empty:
                                break
                            self.statistics[name].update(probePending = False, lastProbeOutcome = 'failed',
                                                         lastProbeTime = time.monotonic(), lastProbeRTT_s = None)
                        scheduled = 0
                    break
        return scheduled

    def _probeLoop(self):
        try:
            while not self.stopped.is_set():
                with self.lock:
                    try:
                        peer = self.probeQueue.get_nowait()
                    except queue.Empty:
                        self.probes.discard(threading.current_thread())
                        return
                self._probe(peer)
        finally:
            with self.lock:
                self.probes.discard(threading.current_thread())

    def _probe(self, peer):
        started = time.monotonic()
        outcome = 'failed'
        try:
            self._transmit(peer, _PROBE_PAYLOAD, started + self.settings.connectTimeout_s, probe = True)
            outcome = 'ready'
        except Exception:
            pass
        finally:
            now = time.monotonic()
            with self.lock:
                self.statistics[peer].update(probePending = False, lastProbeOutcome = outcome,
                                             lastProbeTime = now, lastProbeRTT_s = now - started)

    def send(self, peer, payload, deadline, failureInfo):
        with self.lock:
            if self.stopped.is_set():
                raise ConnectionError('IPC bridge closed')
            invocation = (payload, deadline, failureInfo)
            sampled = False
            try:
                if diagnostics.enabled():
                    now = time.monotonic()
                    if now >= getattr(self, '_diagnosticQueueAt', 0):
                        self._diagnosticQueueAt = now+1
                        samples = getattr(self, '_diagnosticQueued', None)
                        if samples is None:
                            samples = self._diagnosticQueued = {}
                        if len(samples) < _QUEUE_LIMIT:
                            samples[id(invocation)] = now
                            sampled = True
            except Exception:
                pass
            try:
                self.outboxes[peer].put_nowait(invocation)
            except Exception as error:
                if sampled:
                    self._diagnosticQueued.pop(id(invocation), None)
                _diagnostic('ipc_socket_errors', stage = 'queue', reason = type(error).__name__)
                raise

    def close(self, timeout_s = 2.0):
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self.lock:
            self.stopped.set()
            sockets = tuple(self.sockets)
            probes = tuple(self.probes)
            while True:
                try:
                    peer = self.probeQueue.get_nowait()
                except queue.Empty:
                    break
                self.statistics[peer]['probePending'] = False
        self.listener.close()
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for worker in (*self.workers, *probes):
            if worker is not threading.current_thread():
                worker.join(max(0.0, deadline - time.monotonic()))
        with self.lock:
            readers = tuple(self.incoming)
        for worker in readers:
            if worker is not threading.current_thread():
                worker.join(max(0.0, deadline - time.monotonic()))
        for outbox in self.outboxes.values():
            while True:
                try:
                    _, _, failureInfo = outbox.get_nowait()
                except queue.Empty:
                    break
                self.failed(*failureInfo, ConnectionAbortedError('IPC bridge closed before delivery'))
        return not any(worker.is_alive() for worker in (*self.workers, *readers, *probes)
                       if worker is not threading.current_thread())
