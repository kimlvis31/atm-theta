"""Nonblocking, file-only core log producers and legacy text capture."""
import datetime
import difflib
import json
import os
import queue
import re
import sys
import threading
import traceback
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode


_ANSI = re.compile(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))')
_SGR = re.compile(r'\x1b\[[0-9;:]*m')
_KEY_PATTERN = r'password|passwd|pwd|secret(?:[_-]?key)?|(?:access[_-]?|refresh[_-]?)?token|api[_-]?key|auth(?:orization|[_-]?key)|control[_-]?key|credential|signature|private[_-]?key'
_SECRET_KEY = re.compile(_KEY_PATTERN, re.I)
_SECRET_TEXT = re.compile(r'''(?i)(["']?(?:''' + _KEY_PATTERN + r''')["']?\s*[:=]\s*)(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;}]+)''')
_SECRET_PREFIX = re.compile(r'''(?i)(?:["']?(?:''' + _KEY_PATTERN + r''')["']?\s*[:=]\s*|Bearer\s+)$''')
_URL = re.compile(r'(?i)\b(?:https?|wss?|ftp)://[^\s<>"\']+')
_BEARER = re.compile(r'(?i)\bBearer\s+[^\s,;}]+')
_LEVELS = {'DEBUG': 10, 'INFO': 20, 'WARNING': 30, 'ERROR': 40, 'CRITICAL': 50}
_producer = None


def sanitize(value):
    if isinstance(value, dict):
        return {str(key): '[REDACTED]' if _SECRET_KEY.search(str(key)) else sanitize(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = _ANSI.sub('', str(value))
    def redactPlain(item):
        item = _BEARER.sub('Bearer [REDACTED]', item)
        return _SECRET_TEXT.sub(lambda match: match.group(1) + '[REDACTED]', item)
    def redactURL(match):
        original = match.group(0)
        try:
            parts = urlsplit(original)
            netloc = parts.netloc
            if '@' in netloc:
                netloc = 'REDACTED@' + netloc.rsplit('@', 1)[1]
            query = parse_qsl(parts.query, keep_blank_values = True)
            if any(_SECRET_KEY.search(key) for key, item in query):
                queryText = urlencode([(key, '[REDACTED]' if _SECRET_KEY.search(key) else item) for key, item in query])
            else:
                queryText = parts.query
            return urlunsplit((parts.scheme, netloc, parts.path, queryText, redactPlain(parts.fragment)))
        except ValueError:
            return '[REDACTED_URL]'
    result, cursor = [], 0
    for match in _URL.finditer(text):
        prefix = text[cursor:match.start()]
        result.append(redactPlain(prefix))
        result.append('[REDACTED]' if _SECRET_PREFIX.search(prefix) else redactURL(match))
        cursor = match.end()
    result.append(redactPlain(text[cursor:]))
    return ''.join(result)


def sanitizeStyled(value):
    original = str(value)
    pieces, styles = [], []
    cursor, plainLength = 0, 0
    for match in _ANSI.finditer(original):
        piece = original[cursor:match.start()]
        pieces.append(piece)
        plainLength += len(piece)
        if _SGR.fullmatch(match.group(0)):
            styles.append((plainLength, match.group(0)))
        cursor = match.end()
    pieces.append(original[cursor:])
    plain = ''.join(pieces)
    redacted = sanitize(plain)
    if not styles:
        return redacted
    if plain == redacted:
        # Ordinary styled checkpoint lines need no replacement-position mapping.
        result, cursor = [], 0
        for position, style in styles:
            result.extend((plain[cursor:position], style))
            cursor = position
        result.append(plain[cursor:])
        return ''.join(result)
    # Redact the plain text first, so styling inserted inside a password/key
    # cannot defeat matching. Translate style positions after replacements.
    opcodes = difflib.SequenceMatcher(a = plain, b = redacted).get_opcodes()
    insertions = {}
    for position, style in styles:
        target = len(redacted)
        for tag, begin, end, outBegin, outEnd in opcodes:
            if begin <= position < end:
                target = outBegin + position - begin if tag == 'equal' else outBegin
                break
        insertions.setdefault(target, []).append(style)
    result, cursor = [], 0
    for position in sorted(insertions):
        result.append(redacted[cursor:position])
        result.extend(insertions[position])
        cursor = position
    result.append(redacted[cursor:])
    return ''.join(result)


class LogProducer:
    def __init__(self, logQueue, processName, dropped = None, level = 'INFO'):
        self.queue = logQueue
        self.processName = processName
        self.dropped = dropped
        self.level = _LEVELS.get(str(level).upper(), 20)

    def emit(self, level, module, message, fields = None, styled = None):
        level = str(level).upper()
        if _LEVELS.get(level, 20) < self.level:
            return
        record = {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec = 'milliseconds'),
                  'level': level, 'process': self.processName, 'pid': os.getpid(),
                  'module': sanitize(module), 'message': sanitize(message),
                  'styled': sanitizeStyled(str(message) + '\n' if styled is None else styled)}
        if fields:
            # Serialize before Queue's asynchronous feeder sees the record.
            record['context'] = json.loads(json.dumps(sanitize(fields), ensure_ascii = False, default = str))
        try:
            self.queue.put_nowait(record)
        except (queue.Full, OSError, EOFError, ValueError):
            if self.dropped is not None:
                lock = self.dropped.get_lock()
                if lock.acquire(False):
                    try:
                        self.dropped.value += 1
                    finally:
                        lock.release()


class CoreLogger:
    def __init__(self, module):
        self.module = module

    def log(self, level, message, *args, **fields):
        if args:
            try:
                message = str(message) % args
            except (TypeError, ValueError):
                message = ' '.join(str(item) for item in (message, *args))
        if fields.get('traceback'):
            message = str(message) + '\n' + str(fields['traceback']).rstrip('\n')
        if _producer is not None:
            _producer.emit(level, self.module, message, fields)

    def debug(self, message, *args, **fields): self.log('DEBUG', message, *args, **fields)
    def info(self, message, *args, **fields): self.log('INFO', message, *args, **fields)
    def warning(self, message, *args, **fields): self.log('WARNING', message, *args, **fields)
    def error(self, message, *args, **fields): self.log('ERROR', message, *args, **fields)
    def critical(self, message, *args, **fields): self.log('CRITICAL', message, *args, **fields)

    def exception(self, message, *args, **fields):
        fields['traceback'] = traceback.format_exc()
        self.log('ERROR', message, *args, **fields)


def getLogger(module):
    return CoreLogger(module)


class LogStream:
    """Preserve each original write, including blank lines and inline fragments."""
    encoding = 'utf-8'
    errors = 'replace'

    def __init__(self, producer, level, module):
        self.producer = producer
        self.level = level
        self.module = module
        self.buffers = {}
        self.lock = threading.RLock()

    def _metadata(self):
        frame = sys._getframe(2)
        module, level = self.module, self.level
        try:
            for index in range(12):
                if frame is None:
                    break
                name = frame.f_globals.get('__name__', '')
                if not name.startswith(('common.logs', 'colorama', 'termcolor')):
                    module = name or module
                    logType = str(frame.f_locals.get('logType', '')).upper()
                    if logType in _LEVELS:
                        level = logType
                    break
                frame = frame.f_back
        finally:
            del frame
        return level, module

    def write(self, text):
        if not text:
            return 0
        with self.lock:
            threadID = threading.get_ident()
            pending, level, module = self.buffers.pop(threadID, ('', *self._metadata()))
            pending += str(text)
            # Newlines are retained verbatim, including deliberately blank lines.
            while '\n' in pending:
                line, pending = pending.split('\n', 1)
                line += '\n'
                self.producer.emit(level, module, line, styled = line)
            if pending:
                self.buffers[threadID] = (pending, level, module)
        return len(text)

    def flush(self):
        with self.lock:
            for pending, level, module in self.buffers.values():
                if _SGR.sub('', pending):
                    self.producer.emit(level, module, pending, styled = pending)
            self.buffers.clear()

    def isatty(self):
        return False

    def writable(self):
        return True


def configureProducer(logQueue, processName, dropped = None, level = 'INFO', capture = True):
    global _producer
    _producer = LogProducer(logQueue, processName, dropped, level)
    if capture:
        os.environ['FORCE_COLOR'] = '1'
        sys.stdout = LogStream(_producer, 'INFO', 'stdout')
        sys.stderr = LogStream(_producer, 'ERROR', 'stderr')
    return _producer


def flushProducer():
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, LogStream):
            stream.flush()


def closeProducer(timeout_s = 1.0):
    """Allow normal child tail records to flush, with a bounded exit on failure."""
    flushProducer()
    if _producer is None:
        return
    logQueue = _producer.queue
    try:
        logQueue.close()
        finished = threading.Event()
        def joinFeeder():
            try:
                logQueue.join_thread()
            finally:
                finished.set()
        threading.Thread(target = joinFeeder, daemon = True).start()
        if not finished.wait(timeout_s):
            logQueue.cancel_join_thread()
    except (OSError, ValueError):
        pass
