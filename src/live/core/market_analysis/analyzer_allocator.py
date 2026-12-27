#Python Modules
import time
import json
import struct
from pathlib import Path

_MODEL_ROOT = Path(__file__).resolve().parents[4]


def _cpuModelWeights(records, metadataCache = None):
    """Count explicitly CPU NNA lines, reading headers only (never model tensors)."""
    from common.neural_networks.model_store import inferenceModelPath, MAX_HEADER_BYTES
    devices, weights = {}, {}
    for code, analysis in records.items():
        configuration = getattr(analysis, 'configuration', None) or {}
        if not isinstance(configuration, dict):
            weights[code] = 0
            continue
        models = []
        for interval, settings in configuration.items():
            if not isinstance(settings, dict):
                continue
            if interval == 'combined':
                models.extend(line.get('nnCode') for line in settings.values()
                              if isinstance(line, dict) and line.get('analysisType') == 'NNA')
            elif type(interval) is int and settings.get('NNA_Master'):
                models.extend(value for key, value in settings.items()
                              if isinstance(key, str) and key.startswith('NNA_') and key.endswith('_NeuralNetworkCode')
                              and settings.get(key.removesuffix('_NeuralNetworkCode') + '_LineActive'))
        for model in models:
            if not isinstance(model, str):
                continue
            if model in devices:
                continue
            devices[model] = None
            try:
                cached = None if metadataCache is None else metadataCache.get(model)
                path = cached[2] if cached is not None else inferenceModelPath(_MODEL_ROOT, model)
                stat = path.stat()
                signature = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
                if cached is not None and cached[0] == signature:
                    devices[model] = cached[1]
                    continue
                if cached is not None:
                    # Revalidate the storage boundary before opening a changed file.
                    path = inferenceModelPath(_MODEL_ROOT, model)
                with path.open('rb') as source:
                    size = struct.unpack('<Q', source.read(8))[0]
                    if size < 2 or size > MAX_HEADER_BYTES or size > stat.st_size - 8:
                        continue
                    metadata = json.loads(json.loads(source.read(size))['__metadata__']['metadata'])
                if isinstance(metadata, dict) and metadata.get('neuralNetworkCode') == model:
                    devices[model] = metadata.get('device')
                if metadataCache is not None:
                    metadataCache[model] = (signature, devices[model], path)
            except (OSError, ValueError, TypeError, KeyError, struct.error):
                # Placement is a hint; normal model loading remains authoritative.
                continue
        weights[code] = sum(devices.get(model) == 'cpu' for model in models if isinstance(model, str))
    return weights


class AnalyzerAllocator:
    def __init__(self, ipcA, analyzerProcessNames, records, resetAnalysis, announceOwner,
                 placementFinished, logger, hasPendingLifecycle = None, nextGeneration = None):
        self.__ipcA = ipcA
        self.__records = records
        self.__resetAnalysis = resetAnalysis
        self.__announceOwner = announceOwner
        self.__placementFinished = placementFinished
        self.__logger = logger
        self.__hasPendingLifecycle = hasPendingLifecycle or (lambda: False)
        self.__nextGeneration = nextGeneration
        self.__modelMetadata = {}
        self.__cpuWeights = {}
        self.__generationSequence = 0
        self.__liveAnalyzerNames = set(analyzerProcessNames)
        self.__analyzerLiveness = None
        self.__analysisMoves = None
        self.__analysisMoveSequence = 0
        self.analyzers = []
        self.central = {'nAnalyzers': 0, 'nCurrencyAnalysis': {'UNALLOCATED': 0},
                        'averageAnalysisGenerationTime_ns': {}}
        self.rebuildCentral(analyzerProcessNames, announce = False)

    @property
    def busy(self):
        return self.__analysisMoves is not None

    def liveNames(self):
        if self.__analyzerLiveness is not None:
            return set(self.__analyzerLiveness())
        return self.__liveAnalyzerNames

    def setAnalyzerLiveness(self, provider):
        self.__analyzerLiveness = provider
        self.setLiveAnalyzerNames(provider())

    def setLiveAnalyzerNames(self, names, force = False):
        live = set(names)
        if not force and live == self.__liveAnalyzerNames:
            return
        self.__liveAnalyzerNames = live
        moving = set() if self.__analysisMoves is None else set(self.__analysisMoves['moves'])
        changed = False
        for code, analysis in self.__records.items():
            owner = analysis.allocatedAnalyzer
            if (code not in moving and owner is not None
                    and (not 0 <= owner < len(self.analyzers) or self.analyzers[owner]['processName'] not in live)):
                analysis.allocatedAnalyzer = None
                self.__reset(code, 'ERROR')
                self.__announceOwner(code)
                changed = True
        if changed:
            self.rebuildCentral()

    def isOwner(self, requester, code, generationID):
        analysis = self.__records.get(code)
        if (type(generationID) is not int or generationID <= 0 or analysis is None
                or analysis.allocatedAnalyzer is None or requester not in self.liveNames()):
            return False
        transaction = self.__analysisMoves
        if transaction is not None and code in transaction['moves']:
            phase = transaction['phase']
            if phase in ('rollback', 'recover'):
                return False
            if phase == 'finalize':
                return (requester == transaction['names'][transaction['moves'][code]]
                        and generationID == transaction['destinationGenerations'][code])
            return (requester == transaction['originalNames'][transaction['sources'][code]]
                    and generationID == transaction['sourceGenerations'][code])
        owner = analysis.allocatedAnalyzer
        return (0 <= owner < len(self.analyzers) and requester == self.analyzers[owner]['processName']
                and generationID is not None and generationID == analysis.generationID)

    def allocate(self, code):
        if self.busy:
            return None
        analysis = self.__records[code]
        if analysis.allocatedAnalyzer is not None:
            return self.analyzers[analysis.allocatedAnalyzer]['processName']
        live = self.liveNames()
        available = [i for i, analyzer in enumerate(self.analyzers) if analyzer['processName'] in live]
        if not available:
            self.__reset(code, 'ERROR')
            return None
        # Retain symbol affinity and count balancing; CPU load breaks equal choices.
        matches = [i for i in available if analysis.symbol in self.analyzers[i]['currencySymbols']]
        assigned = {other: record for other, record in self.__records.items()
                    if record.allocatedAnalyzer is not None or other == code}
        pending = {other: record for other, record in assigned.items()
                   if other == code or other not in self.__cpuWeights
                   or self.__cpuWeights[other][0] is not getattr(record, 'configuration', None)}
        for other, weight in _cpuModelWeights(pending, self.__modelMetadata).items():
            self.__cpuWeights[other] = (getattr(self.__records[other], 'configuration', None), weight)
        weights = {other: self.__cpuWeights[other][1] for other in assigned}
        # Leave low-CPU ties available for CPU models when adding other analyses.
        cpuPriority = 1 if weights[code] else -1
        owner = min(matches or available, key = lambda i: (len(self.analyzers[i]['currencyAnalysisCodes']),
                    cpuPriority * sum(weights[other] for other in self.analyzers[i]['currencyAnalysisCodes']), i))
        analysis.allocatedAnalyzer = owner
        analyzer = self.analyzers[owner]
        analyzer['currencyAnalysisCodes'].add(code)
        analyzer['currencySymbols'].add(analysis.symbol)
        self.central['nCurrencyAnalysis'][owner] += 1
        self.central['nCurrencyAnalysis']['UNALLOCATED'] -= 1
        self.__announceCounts([owner, 'UNALLOCATED'])
        self.__announceOwner(code)
        return self.analyzers[owner]['processName']

    def register(self, code):
        self.central['nCurrencyAnalysis']['UNALLOCATED'] += 1
        self.__announceCounts(['UNALLOCATED'])

    def __removePlacement(self, code):
        analysis = self.__records[code]
        self.__cpuWeights.pop(code, None)
        owner = analysis.allocatedAnalyzer
        if owner is not None:
            analyzer = self.analyzers[owner]
            analyzer['currencyAnalysisCodes'].discard(code)
            if not any(self.__records[other].symbol == analysis.symbol for other in analyzer['currencyAnalysisCodes']):
                analyzer['currencySymbols'].discard(analysis.symbol)
        self.central['nCurrencyAnalysis']['UNALLOCATED' if owner is None else owner] -= 1
        return owner

    def unregister(self, code):
        owner = self.__removePlacement(code)
        self.__records[code].allocatedAnalyzer = None
        self.__announceCounts(['UNALLOCATED' if owner is None else owner])

    def deallocate(self, code):
        analysis = self.__records.get(code)
        if analysis is None or analysis.allocatedAnalyzer is None:
            return
        owner = self.__removePlacement(code)
        analysis.allocatedAnalyzer = None
        self.central['nCurrencyAnalysis']['UNALLOCATED'] += 1
        self.__announceCounts([owner, 'UNALLOCATED'])
        self.__announceOwner(code)

    def __announceCounts(self, owners):
        for owner in owners:
            self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('ANALYZERCENTRAL', 'nCurrencyAnalysis', owner),
                                    prdContent = self.central['nCurrencyAnalysis'][owner])
        self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onAnalyzerCentralUpdate',
                            functionParams = {'updatedContents': [('nCurrencyAnalysis', owner) for owner in owners]},
                            farrHandler = None)

    def resizeAnalyzers(self, analyzerProcessNames, onComplete):
        names = list(analyzerProcessNames)
        current = [analyzer['processName'] for analyzer in self.analyzers]
        if (not 1 <= len(names) <= 20 or names != [f'ANALYZER{i}' for i in range(len(names))]
                or current[:min(len(current), len(names))] != names[:min(len(current), len(names))]):
            onComplete({'result': False, 'moved': [], 'message': 'Invalid analyzer process list.', 'nAnalyzers': len(current)})
            return
        self.__startMoves(names, False, onComplete)

    def rebalanceAnalyzers(self, onComplete):
        self.__startMoves([analyzer['processName'] for analyzer in self.analyzers], True, onComplete)

    def __newGeneration(self):
        if self.__nextGeneration is not None:
            return self.__nextGeneration()
        self.__generationSequence = max([self.__generationSequence] +
                                        [analysis.generationID for analysis in self.__records.values()
                                         if type(analysis.generationID) is int]) + 1
        return self.__generationSequence

    def __startMoves(self, names, rebalance, onComplete):
        if self.busy or self.__hasPendingLifecycle():
            onComplete({'result': False, 'moved': [], 'message': 'Analyzer placement or lifecycle request is in progress.',
                        'nAnalyzers': len(self.analyzers)})
            return
        assignments = {code: analysis.allocatedAnalyzer for code, analysis in self.__records.items()
                       if analysis.allocatedAnalyzer is not None}
        live = self.liveNames()
        if not names or any(name not in live for name in names):
            onComplete({'result': False, 'moved': [], 'message': 'Analyzer destination is unavailable.',
                        'nAnalyzers': len(self.analyzers)})
            return
        loads = [sum(owner == i for owner in assignments.values()) for i in range(len(names))]
        weights = _cpuModelWeights(self.__records, self.__modelMetadata)
        self.__cpuWeights = {code: (getattr(self.__records[code], 'configuration', None), weight)
                             for code, weight in weights.items()}
        cpuLoads = [sum(weights[code] for code, owner in assignments.items() if owner == i)
                    for i in range(len(names))]
        if rebalance:
            base, remainder = divmod(len(assignments), len(names))
            larger = set(sorted(range(len(names)), key = lambda i: (-loads[i], i))[:remainder])
            targets = [base + (i in larger) for i in range(len(names))]
            while any(loads[i] > targets[i] for i in range(len(names))):
                # Every move fills a count deficit. Among those minimum moves,
                # prefer the one reducing squared CPU loads the most.
                choices = ((2 * weights[code] * (cpuLoads[destination] - cpuLoads[owner] + weights[code]),
                            code, cpuLoads[destination], destination)
                           for code, owner in assignments.items() if loads[owner] > targets[owner]
                           for destination in range(len(names)) if loads[destination] < targets[destination])
                _, code, _, destination = min(choices)
                owner = assignments[code]
                assignments[code] = destination
                loads[owner] -= 1
                loads[destination] += 1
                cpuLoads[owner] -= weights[code]
                cpuLoads[destination] += weights[code]
        else:
            symbolOwners = {}
            for code, owner in assignments.items():
                if owner < len(names):
                    symbolOwners.setdefault(self.__records[code].symbol, set()).add(owner)
            for code in sorted(assignments):
                if assignments[code] < len(names):
                    continue
                symbol = self.__records[code].symbol
                matches = symbolOwners.get(symbol, set())
                cpuPriority = 1 if weights[code] else -1
                destination = min(matches or range(len(names)), key = lambda i: (loads[i], cpuPriority * cpuLoads[i], i))
                assignments[code] = destination
                loads[destination] += 1
                cpuLoads[destination] += weights[code]
                symbolOwners.setdefault(symbol, set()).add(destination)
        moves = {code: owner for code, owner in assignments.items() if self.__records[code].allocatedAnalyzer != owner}
        self.__analysisMoveSequence += 1
        transaction = {'id': self.__analysisMoveSequence, 'names': names, 'moves': moves, 'callback': onComplete,
                       'phase': 'prepare', 'pending': set(), 'sent': time.monotonic(), 'attempts': 0,
                       'sources': {code: self.__records[code].allocatedAnalyzer for code in moves},
                       'sourceGenerations': {code: self.__records[code].generationID for code in moves},
                       'destinationGenerations': {code: self.__newGeneration() for code in moves},
                       'originalNames': [analyzer['processName'] for analyzer in self.analyzers], 'resetCodes': set()}
        self.__analysisMoves = transaction
        if not moves:
            self.__finishMoves(True, 'Analyzer placement completed.')
            return
        participants = ({names[owner] for owner in moves.values()} |
                        {transaction['originalNames'][owner] for owner in transaction['sources'].values()})
        self.__setPhase('prepare', participants)

    def __parameters(self, code, generationID):
        analysis = self.__records[code]
        return {'currencyAnalysisCode': code, 'currencySymbol': analysis.symbol,
                'currencyAnalysisConfigurationCode': analysis.configCode,
                'currencyAnalysisConfiguration': analysis.configuration, 'generationID': generationID}

    def __phaseGenerations(self, name, phase):
        transaction = self.__analysisMoves
        if phase in ('prepare', 'activate', 'rollback'):
            return {code: transaction['destinationGenerations'][code] for code, owner in transaction['moves'].items()
                    if transaction['names'][owner] == name}
        if phase == 'finalize':
            return {code: transaction['sourceGenerations'][code] for code, owner in transaction['sources'].items()
                    if transaction['originalNames'][owner] == name}
        return {code: transaction['recoveryGenerations'][code] for code, owner in transaction['recoveryOwners'].items()
                if owner == name}

    def __sendPhase(self):
        transaction = self.__analysisMoves
        phase = transaction['phase']
        transaction['sent'] = time.monotonic()
        transaction['attempts'] += 1
        for name in sorted(transaction['pending']):
            if self.__analysisMoves is not transaction or transaction['phase'] != phase:
                break
            generations = self.__phaseGenerations(name, phase)
            params = {'moveID': transaction['id'], 'generations': generations}
            if phase in ('prepare', 'recover'):
                params['analyses'] = [self.__parameters(code, generation) for code, generation in sorted(generations.items())]
                if phase == 'recover':
                    for parameters in params['analyses']:
                        code = parameters['currencyAnalysisCode']
                        parameters['existingGenerationID'] = transaction['recoveryExistingGenerations'][code]
            elif phase in ('activate', 'rollback'):
                params['activateCodes'] = sorted(generations)
            elif phase == 'finalize':
                params['removeCodes'] = sorted(generations)
            try:
                self.__ipcA.sendFAR(targetProcess = name, functionID = phase + 'AnalysisMoves',
                                    functionParams = params, farrHandler = None)
            except Exception as error:
                if self.__analysisMoves is transaction:
                    self.onMovesResponse(name, transaction['id'], phase, False, str(error))

    def onMovesResponse(self, requester, moveID, phase, result, message = '', generations = None):
        transaction = self.__analysisMoves
        if (transaction is None or moveID != transaction['id'] or phase != transaction['phase']
                or requester not in transaction['pending']):
            return
        expected = self.__phaseGenerations(requester, phase)
        validGenerations = (isinstance(generations, dict) and generations == expected
                            and all(type(generation) is int and generation > 0 for generation in generations.values()))
        if phase == 'recover' and isinstance(generations, dict) and generations.keys() == expected.keys():
            validGenerations = all(type(generations[code]) is int and generations[code] > 0
                                   and generations[code] in (generation, transaction['recoveryExistingGenerations'][code])
                                   for code, generation in expected.items())
        if result is True and not validGenerations:
            result = False
            message = 'Analysis generation acknowledgment does not match the move manifest.'
        if result is not True:
            if phase in ('rollback', 'recover'):
                transaction['pending'].discard(requester)
                transaction['failed'].add(requester)
                if not transaction['pending']:
                    self.__advanceMoves()
            else:
                self.__recoverMoves('Analyzer ' + phase + ' failed: ' + message)
            return
        transaction['pending'].discard(requester)
        if phase == 'recover':
            transaction['recovered'].add(requester)
            transaction['recoveryActualGenerations'].update(generations)
        if not transaction['pending']:
            self.__advanceMoves()

    def __setPhase(self, phase, names):
        transaction = self.__analysisMoves
        transaction['phase'] = phase
        transaction['pending'] = set(names)
        transaction['attempts'] = 0
        if not transaction['pending']:
            self.__advanceMoves()
            return
        self.__sendPhase()

    def __advanceMoves(self):
        transaction = self.__analysisMoves
        phase = transaction['phase']
        live = self.liveNames()
        if phase == 'prepare':
            self.__setPhase('activate', {transaction['names'][owner] for owner in transaction['moves'].values()})
        elif phase == 'activate':
            if any(transaction['names'][owner] not in live for owner in transaction['moves'].values()):
                self.__recoverMoves('Analyzer destination exited before ownership transfer.')
                return
            for code in sorted(transaction['moves']):
                transaction['resetCodes'].add(code)
                self.__records[code].generationID = transaction['destinationGenerations'][code]
                self.__reset(code, 'WAITINGSTREAM')
            self.__setPhase('finalize', {transaction['originalNames'][owner] for owner in transaction['sources'].values()})
        elif phase == 'finalize':
            self.__finishMoves(True, 'Analyzer placement completed.')
        elif phase == 'rollback':
            transaction['recoveryOwners'] = {}
            transaction['recoveryGenerations'] = {}
            transaction['recoveryExistingGenerations'] = {}
            transaction['recoveryActualGenerations'] = {}
            for code, source in transaction['sources'].items():
                original = transaction['originalNames'][source]
                destination = transaction['names'][transaction['moves'][code]]
                owner = original if original in live else destination
                rollbackUnknown = destination in transaction['failed'] and destination in live
                owner = owner if owner in live and not rollbackUnknown else None
                transaction['recoveryOwners'][code] = owner
                transaction['recoveryGenerations'][code] = self.__newGeneration()
                transaction['recoveryExistingGenerations'][code] = (transaction['sourceGenerations'][code] if owner == original
                                                                    else transaction['destinationGenerations'][code])
            self.__setPhase('recover', {name for name in transaction['recoveryOwners'].values() if name is not None})
        elif phase == 'recover':
            for code, name in transaction['recoveryOwners'].items():
                analysis = self.__records[code]
                restored = name in transaction['recovered'] and name in live
                analysis.allocatedAnalyzer = transaction['originalNames'].index(name) if restored else None
                analysis.generationID = transaction['recoveryActualGenerations'][code] if restored else 0
                original = transaction['originalNames'][transaction['sources'][code]]
                if (not restored or name != original or code in transaction['resetCodes']
                        or analysis.generationID != transaction['sourceGenerations'][code]):
                    self.__reset(code, 'WAITINGSTREAM' if restored else 'ERROR')
                self.__announceOwner(code)
            self.__finishMoves(False, transaction['error'])

    def __recoverMoves(self, message):
        transaction = self.__analysisMoves
        if transaction['phase'] == 'prepare':
            self.__finishMoves(False, message)
            return
        transaction['error'] = message + ' Original ownership recovery attempted; unavailable analyses are marked ERROR.'
        transaction['failed'] = set()
        transaction['recovered'] = set()
        self.__setPhase('rollback', {transaction['names'][owner] for owner in transaction['moves'].values()} & self.liveNames())

    def processAnalyzerMoves(self):
        transaction = self.__analysisMoves
        if transaction is None:
            return
        lost = transaction['pending'] - self.liveNames()
        if lost:
            if transaction['phase'] in ('rollback', 'recover'):
                transaction['failed'].update(lost)
                transaction['pending'].difference_update(lost)
                if not transaction['pending']:
                    self.__advanceMoves()
                    return
            else:
                self.__recoverMoves('Analyzer exited during ' + transaction['phase'] + ': ' + ', '.join(sorted(lost)))
                return
        if time.monotonic() - transaction['sent'] < 5:
            return
        if transaction['phase'] == 'prepare':
            self.__finishMoves(False, 'Analyzer preparation timed out.')
        elif transaction['attempts'] < 3:
            self.__sendPhase()
        elif transaction['phase'] in ('rollback', 'recover'):
            transaction['failed'].update(transaction['pending'])
            transaction['pending'].clear()
            self.__advanceMoves()
        else:
            self.__recoverMoves('Analyzer ' + transaction['phase'] + ' acknowledgment timed out.')

    def getAnalyzerMoveStatus(self):
        transaction = self.__analysisMoves
        if transaction is None:
            return {'busy': False, 'awaitingRetry': False}
        return {'busy': True, 'phase': transaction['phase'], 'awaitingRetry': False,
                'pending': sorted(transaction['pending']), 'nAnalyzers': len(self.analyzers),
                'message': 'Analyzer placement is in progress.'}

    def resumeAnalyzerMoves(self):
        # Repeating a request cannot extend the bounded recovery deadline.
        return self.busy

    def __reset(self, code, status):
        self.__resetAnalysis(code, status)

    def __finishMoves(self, success, message):
        transaction = self.__analysisMoves
        if success and not set(transaction['names']).issubset(self.liveNames()):
            self.__recoverMoves('Analyzer destination exited before placement completion.')
            return
        moved = sorted(transaction['moves']) if success else []
        if success:
            for code in moved:
                analysis = self.__records[code]
                analysis.allocatedAnalyzer = transaction['moves'][code]
                analysis.generationID = transaction['destinationGenerations'][code]
                self.__announceOwner(code)
        self.rebuildCentral(transaction['names'] if success else transaction['originalNames'])
        self.__analysisMoves = None
        self.setLiveAnalyzerNames(self.liveNames(), force = True)
        participants = ({transaction['names'][owner] for owner in transaction['moves'].values()} |
                        {transaction['originalNames'][owner] for owner in transaction['sources'].values()})
        refreshByOwner = {name: {} for name in participants}
        for code in transaction['moves']:
            analysis = self.__records[code]
            if analysis.allocatedAnalyzer is not None:
                name = self.analyzers[analysis.allocatedAnalyzer]['processName']
                refreshByOwner[name][code] = analysis.generationID
        errors = []
        for name in sorted(participants):
            refresh = refreshByOwner[name]
            try:
                self.__ipcA.sendFAR(targetProcess = name, functionID = 'cancelAnalysisMoves',
                                    functionParams = {'moveID': transaction['id'], 'refreshCodes': sorted(refresh),
                                                      'generations': refresh}, farrHandler = None)
            except Exception as error:
                errors.append('Move cleanup/status refresh for ' + name + ': ' + str(error))
        try:
            self.__placementFinished()
        except Exception as error:
            errors.append('Deferred placement update: ' + str(error))
        if errors:
            success = False
            message += ' ' + '; '.join(errors)
        transaction['callback']({'result': success, 'moved': moved, 'message': message, 'nAnalyzers': len(self.analyzers)})

    def rebuildCentral(self, names = None, announce = True):
        if names is None:
            names = [analyzer['processName'] for analyzer in self.analyzers]
        names = list(names)
        self.analyzers = [{'processName': name, 'currencyAnalysisCodes': set(), 'currencySymbols': set()} for name in names]
        timings = self.central['averageAnalysisGenerationTime_ns']
        self.central['nAnalyzers'] = len(names)
        self.central['nCurrencyAnalysis'] = {'UNALLOCATED': 0, **{i: 0 for i in range(len(names))}}
        self.central['averageAnalysisGenerationTime_ns'] = {i: timings.get(i) for i in range(len(names))}
        for code, analysis in self.__records.items():
            owner = analysis.allocatedAnalyzer
            self.central['nCurrencyAnalysis']['UNALLOCATED' if owner is None else owner] += 1
            if owner is not None:
                self.analyzers[owner]['currencyAnalysisCodes'].add(code)
                self.analyzers[owner]['currencySymbols'].add(analysis.symbol)
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'ANALYZERCENTRAL', prdContent = self.central)
        if announce:
            self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onAnalyzerCentralUpdate',
                                functionParams = {'updatedContents': [('nAnalyzers',), ('nCurrencyAnalysis',),
                                                                     ('averageAnalysisGenerationTime_ns',)]}, farrHandler = None)
