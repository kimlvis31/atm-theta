"""Research-owned simulation results. Binary files contain trusted local Python data only."""
import os
import hashlib
import pickle
import queue
import sqlite3
import threading
from pathlib import Path
from contextlib import closing
from research.core.managers.legacy_results import readLegacyDescriptions, readLegacyDetail

_MAGIC   = b'ATMTHETA-SIM\x00'
_VERSION = 1


def writeResult(stream, simulationCode, result, deleted = False):
    stream.write(_MAGIC)
    pickle.dump({'version': _VERSION, 'simulationCode': simulationCode,
                 'deleted': deleted, 'result': result}, stream, protocol = 5)


def readResult(stream):
    if stream.read(len(_MAGIC)) != _MAGIC:
        raise ValueError('Invalid Research simulation result signature')
    record = pickle.load(stream)
    if record.get('version') != _VERSION:
        raise ValueError('Unsupported Research simulation result version')
    return record


class ResultStore:
    def __init__(self, path_project):
        self.path_results = Path(path_project) / 'sys' / 'data' / 'research' / 'core' / 'simulations'
        self.path_legacy  = Path(path_project) / 'sys' / 'data' / 'db' / 'atmTheta_simulations.db'

    def resultPath(self, simulationCode):
        # The envelope retains the full code; fixed length filenames also support long Unicode codes.
        digest = hashlib.sha256(simulationCode.encode('utf-8')).hexdigest()
        return self.path_results / ('sim_' + digest + '.bin')

    def __legacyConnection(self):
        return sqlite3.connect(self.path_legacy.resolve().as_uri() + '?mode=ro', uri = True)

    def descriptions(self):
        descriptions = {}
        if self.path_legacy.is_file():
            with closing(self.__legacyConnection()) as sqlConn:
                descriptions.update(readLegacyDescriptions(sqlConn))
        for path in self.path_results.glob('sim_*.bin'):
            with path.open('rb') as stream:
                record = readResult(stream)
            code = record['simulationCode']
            if record['deleted']:
                descriptions.pop(code, None)
            else:
                descriptions[code] = {key: value for key, value in record['result'].items()
                                      if key not in ('tradeLogs', 'periodicReports')}
        return descriptions

    def save(self, simulationCode, result):
        self.__write(simulationCode, result, False)

    def __write(self, simulationCode, result, deleted):
        self.path_results.mkdir(parents = True, exist_ok = True)
        path = self.resultPath(simulationCode)
        pendingPath = path.with_suffix('.pending')
        try:
            with pendingPath.open('wb') as stream:
                writeResult(stream, simulationCode, result, deleted)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pendingPath, path)
        finally:
            if pendingPath.exists():
                pendingPath.unlink()

    def remove(self, simulationCode):
        # A tombstone hides historical SQLite data while leaving its original database untouched.
        self.__write(simulationCode, None, True)

    def detail(self, simulationCode, dataName):
        if dataName not in ('tradeLogs', 'periodicReports'):
            raise ValueError('Unknown simulation result data')
        path = self.resultPath(simulationCode)
        if path.is_file():
            with path.open('rb') as stream:
                record = readResult(stream)
            if record['deleted']:
                raise KeyError(simulationCode)
            return record['result'][dataName]
        if not self.path_legacy.is_file():
            raise KeyError(simulationCode)
        with closing(self.__legacyConnection()) as sqlConn:
            description = readLegacyDescriptions(sqlConn)[simulationCode]
            return readLegacyDetail(sqlConn, description, dataName)


class ResultWorker:
    def __init__(self, path_project, ipcA):
        self.store   = ResultStore(path_project)
        self.ipcA    = ipcA
        self.tasks   = queue.Queue()
        self.thread  = threading.Thread(target = self.__run, name = 'ResearchResults', daemon = False)
        self.stopped = False
        import ipc
        for functionID, handler in (('saveSimulationData', self.__save), ('removeSimulationData', self.__remove),
                                     ('fetchSimulationTradeLogs', self.__tradeLogs), ('fetchSimulationPeriodicReports', self.__reports)):
            ipcA.addFARHandler(functionID, handler, executionThread = ipc._THREADTYPE_MT, immediateResponse = False)

    def start(self):
        self.thread.start()

    def terminate(self):
        self.stopped = True
        if self.thread.is_alive():
            self.tasks.put(None)
            self.thread.join()

    def __run(self):
        while True:
            task = self.tasks.get()
            try:
                if task is None:
                    return
                action, requester, requestID, code, parameters = task
                response = {'simulationCode': code}
                try:
                    if action == 'save':
                        self.store.save(code, parameters)
                        response.update(saveResult = True, errorMsg = None)
                    elif action == 'remove':
                        self.store.remove(code)
                        response.update(result = True, errorMsg = None)
                    else:
                        response.update(result = True, failureType = None)
                        response[action] = self.store.detail(code, action)
                except Exception as error:
                    response.update(result = False, saveResult = False, errorMsg = str(error), failureType = str(error))
                if requestID is not None:
                    self.ipcA.sendFARR(targetProcess = requester, requestID = requestID, functionResult = response, complete = True)
            finally:
                self.tasks.task_done()

    def __save(self, requester, requestID, simulationCode, **parameters):
        if requester.startswith('SIMULATOR') and not self.stopped:
            self.tasks.put(('save', requester, requestID, simulationCode, parameters))

    def __remove(self, requester, simulationCode, requestID = None):
        if (requester == 'SIMULATIONMANAGER' or requester.startswith('SIMULATOR')) and not self.stopped:
            self.tasks.put(('remove', requester, requestID, simulationCode, None))

    def remove(self, simulationCode):
        self.__remove('SIMULATIONMANAGER', simulationCode)

    def __tradeLogs(self, requester, requestID, simulationCode):
        if not self.stopped:
            self.tasks.put(('tradeLogs', requester, requestID, simulationCode, None))

    def __reports(self, requester, requestID, simulationCode):
        if not self.stopped:
            self.tasks.put(('periodicReports', requester, requestID, simulationCode, None))
