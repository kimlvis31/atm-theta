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
_LEVELS = {'TRACE': 5, 'DEBUG': 10, 'INFO': 20, 'WARNING': 30, 'ERROR': 40, 'CRITICAL': 50}
_producer = None


def _sgrState(text, state = ''):
    """Keep a bounded, replayable SGR state for independently displayed lines."""
    active = {}
    groups = {1: 'bold', 2: 'dim', 3: 'italic', 4: 'underline',
              5: 'blink', 6: 'blink', 7: 'inverse', 8: 'conceal', 9: 'strike',
              20: 'font', 21: 'underline', 26: 'proportional', 51: 'frame',
              52: 'frame', 53: 'overline', 73: 'script', 74: 'script'}
    off = {22: ('bold', 'dim'), 23: ('italic', 'font'), 24: ('underline',),
           25: ('blink',), 27: ('inverse',), 28: ('conceal',), 29: ('strike',),
           39: ('foreground',), 49: ('background',), 50: ('proportional',),
           54: ('frame',), 55: ('overline',), 59: ('underlineColor',), 75: ('script',)}
    for match in _SGR.finditer(state + text):
        params = match[0][2:-1].split(';')
        index = 0
        while index < len(params):
            item = params[index] or '0'
            try:
                code = int(item.split(':', 1)[0])
            except ValueError:
                index += 1
                continue
            if code == 0:
                active.clear()
            elif code in off:
                for group in off[code]:
                    active.pop(group, None)
            else:
                group = groups.get(code, code)
                if 30 <= code <= 37 or 90 <= code <= 97 or code == 38:
                    group = 'foreground'
                elif 40 <= code <= 47 or 100 <= code <= 107 or code == 48:
                    group = 'background'
                elif code == 58:
                    group = 'underlineColor'
                elif 10 <= code <= 19:
                    group = 'font'
                if code in (38, 48, 58) and ':' not in item and index + 1 < len(params):
                    count = 4 if params[index + 1] == '2' else 2 if params[index + 1] == '5' else 0
                    item = ';'.join(params[index:index + count + 1])
                    index += count
                # SGR codes are numeric; replacing a category keeps repeated
                # progress writes from accumulating an unbounded escape history.
                if 0 <= code <= 107:
                    active[group] = item
            index += 1
    return ''.join('\x1b[' + value + 'm' for value in active.values())


def _legacyLevel(text, fallback):
    codes = set()
    for match in _SGR.finditer(text):
        params, index = match[0][2:-1].split(';'), 0
        while index < len(params):
            part = params[index].split(':', 1)[0]
            code = int(part) if part.isdigit() else 0
            codes.add(code)
            if code in (38, 48, 58) and ':' not in params[index] and index + 1 < len(params):
                index += 4 if params[index + 1] == '2' else 2 if params[index + 1] == '5' else 0
            index += 1
    if codes.intersection((31, 91)):
        return 'ERROR'
    if codes.intersection((33, 93)) and _LEVELS[fallback] < _LEVELS['WARNING']:
        return 'WARNING'
    return fallback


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

    def emit(self, level, module, message, fields = None, styled = None, stylePrefix = ''):
        level = str(level).upper()
        if _LEVELS.get(level, 20) < self.level:
            return
        record = {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec = 'milliseconds'),
                  'level': level, 'process': self.processName, 'pid': os.getpid(),
                  'module': sanitize(module), 'message': sanitize(message),
                  'styled': sanitizeStyled(str(message) + '\n' if styled is None else styled)}
        if stylePrefix:
            record['stylePrefix'] = sanitizeStyled(stylePrefix)
        after = _sgrState(record['styled'], stylePrefix)
        if after:
            record['styleAfter'] = after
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

    def isEnabledFor(self, level):
        return _producer is not None and _LEVELS.get(str(level).upper(), 20) >= _producer.level

    def log(self, level, message, *args, **fields):
        if not self.isEnabledFor(level):
            return
        if args:
            try:
                message = str(message) % args
            except (TypeError, ValueError):
                message = ' '.join(str(item) for item in (message, *args))
        if fields.get('traceback'):
            message = str(message) + '\n' + str(fields['traceback']).rstrip('\n')
        if _producer is not None:
            _producer.emit(level, self.module, message, fields)

    def trace(self, message, *args, **fields): self.log('TRACE', message, *args, **fields)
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
        self.styles = {}
        self.lock = threading.RLock()

    def _metadata(self):
        frame = sys._getframe(2)
        module, level, explicit = self.module, self.level, False
        try:
            for index in range(12):
                if frame is None:
                    break
                name = frame.f_globals.get('__name__', '')
                if not name.startswith(('common.logs', 'colorama', 'termcolor')):
                    module = name or module
                    logType = str(frame.f_locals.get('logType', '')).upper()
                    if logType == 'UPDATE':
                        logType = 'INFO'
                    if logType in _LEVELS:
                        level = logType
                        explicit = True
                    break
                frame = frame.f_back
        finally:
            del frame
        return level, module, explicit

    def write(self, text):
        if not text:
            return 0
        with self.lock:
            threadID = threading.get_ident()
            pending, level, module, explicit = self.buffers.pop(threadID, ('', *self._metadata()))
            pending += str(text)
            # Newlines are retained verbatim, including deliberately blank lines.
            while '\n' in pending:
                line, pending = pending.split('\n', 1)
                line += '\n'
                prefix = self.styles.get(threadID, '')
                self.producer.emit(level if explicit else _legacyLevel(prefix + line, level),
                                   module, line, styled = line, stylePrefix = prefix)
                active = _sgrState(line, prefix)
                if active:
                    self.styles[threadID] = active
                else:
                    self.styles.pop(threadID, None)
            if pending:
                self.buffers[threadID] = (pending, level, module, explicit)
        return len(text)

    def flush(self):
        with self.lock:
            for threadID, (pending, level, module, explicit) in self.buffers.items():
                prefix = self.styles.get(threadID, '')
                self.producer.emit(level if explicit else _legacyLevel(prefix + pending, level),
                                   module, pending, styled = pending, stylePrefix = prefix)
                active = _sgrState(pending, prefix)
                if active:
                    self.styles[threadID] = active
                else:
                    self.styles.pop(threadID, None)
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
        return True
    logQueue = _producer.queue
    failure = []
    try:
        logQueue.close()
        finished = threading.Event()
        def joinFeeder():
            try:
                logQueue.join_thread()
            except (OSError, ValueError, AssertionError) as error:
                failure.append(f'{type(error).__name__}: {error}')
            finally:
                finished.set()
        threading.Thread(target = joinFeeder, daemon = True).start()
        if not finished.wait(timeout_s):
            logQueue.cancel_join_thread()
            failure.append('feeder flush timed out; final records may be missing')
    except (OSError, ValueError, AssertionError) as error:
        failure.append(f'{type(error).__name__}: {error}')
    if failure:
        # The failed queue cannot reliably carry its own diagnostic. Use the
        # original error stream only for this critical shutdown failure.
        output = sys.__stderr__
        if output is not None:
            try:
                output.write(f'[Core logs/{sanitize(_producer.processName)}] {sanitize(failure[0])}\n')
                output.flush()
            except (OSError, ValueError):
                pass
        return False
    return True
