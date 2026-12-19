"""Independent, serial optimization queue; pause state exists only in memory."""
from collections import deque
from dataclasses import asdict, is_dataclass
import re
import threading

def validate_code(code):
    if not isinstance(code, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', code) is None:
        raise ValueError('Job code must contain 1-64 letters, digits, underscores or hyphens.')
    if code.upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
                        *(f'LPT{i}' for i in range(1, 10))}:
        raise ValueError('Job code is a reserved device name.')
    return code


class OptimizationJobManager:
    def __init__(self):
        self._condition = threading.Condition()
        self._jobs = {}
        self._queue = deque()
        self._closed = False
        self._thread = None

    def submit(self, code, runner):
        validate_code(code)
        if not callable(runner) and not callable(getattr(runner, 'run', None)):
            raise TypeError('runner must be callable or expose run().')
        with self._condition:
            if self._closed:
                raise RuntimeError('Optimization manager is shut down.')
            if code in self._jobs:
                raise ValueError('Optimization code already exists.')
            self._jobs[code] = {'code': code, 'state': 'queued', 'progress': None,
                                'result': None, 'error': None, 'runner': runner, 'cancel': False}
            self._queue.append(code)
            if self._thread is None:
                self._thread = threading.Thread(target = self._work, daemon = True,
                                                name = 'research-optimization')
                self._thread.start()
            self._condition.notify_all()
        return code

    def _job(self, code):
        if code is None:
            if not self._jobs:
                raise ValueError('No optimization job exists.')
            code = next(reversed(self._jobs))
        validate_code(code)
        if code not in self._jobs:
            raise ValueError('Unknown optimization code.')
        return self._jobs[code]

    def status(self, code = None):
        with self._condition:
            if code is None and not self._jobs:
                return {'code': None, 'state': 'idle', 'progress': None, 'error': None}
            job = self._job(code)
            return {key: job[key] for key in ('code', 'state', 'progress', 'error')}

    def list(self):
        with self._condition:
            return [self.status(code) for code in self._jobs]

    def result(self, code = None):
        with self._condition:
            if code is None and not self._jobs:
                return None
            return self._job(code)['result']

    def pause(self, code = None):
        with self._condition:
            job = self._job(code)
            if job['state'] not in ('queued', 'running'):
                raise ValueError('Only queued or running optimization can pause.')
            job['state'] = 'paused'
            self._condition.notify_all()

    def resume(self, code = None):
        with self._condition:
            job = self._job(code)
            if job['state'] != 'paused':
                raise ValueError('Optimization is not paused.')
            job['state'] = 'queued' if code_in_queue(self._queue, job['code']) else 'running'
            self._condition.notify_all()

    def cancel(self, code = None):
        with self._condition:
            job = self._job(code)
            if job['state'] in ('completed', 'failed', 'cancelled'):
                return
            job['cancel'] = True
            if job['code'] in self._queue:
                self._queue.remove(job['code'])
                job.pop('runner', None)
                job['state'] = 'cancelled'
                self._condition.notify_all()
                return
            job['state'] = 'cancelling'
            self._condition.notify_all()

    def shutdown(self, wait = True):
        with self._condition:
            self._closed = True
            for job in self._jobs.values():
                if job['state'] not in ('completed', 'failed', 'cancelled'):
                    job['cancel'] = True
                    job['state'] = 'cancelling'
            self._condition.notify_all()
        if wait and self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join()

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or bool(self._queue))
                if not self._queue:
                    return
                code = self._queue[0]
                job = self._jobs[code]
                self._condition.wait_for(lambda: job['state'] != 'paused' or job['cancel'])
                if code not in self._queue:
                    continue
                self._queue.popleft()
                if job['cancel']:
                    job['state'] = 'cancelled'
                    job.pop('runner', None)
                    continue
                job['state'] = 'running'

            def should_stop():
                with self._condition:
                    self._condition.wait_for(lambda: job['state'] != 'paused' or job['cancel'])
                    return job['cancel']

            def progress(summary):
                with self._condition:
                    job['progress'] = asdict(summary) if is_dataclass(summary) else summary

            try:
                runner = job['runner']
                result = getattr(runner, 'run', runner)(should_stop = should_stop, progress = progress)
                with self._condition:
                    job['result'] = result
                    job['state'] = 'cancelled' if job['cancel'] else 'completed'
            except Exception as error:
                with self._condition:
                    if type(error).__name__ == 'OptimizationCancelled':
                        job['state'] = 'cancelled'
                    else:
                        job['state'], job['error'] = 'failed', str(error)
            finally:
                with self._condition:
                    job.pop('runner', None)
                    self._condition.notify_all()
                runner = None
                result = None


def code_in_queue(queue, code):
    return code in queue
