"""Guard analysis integration until version-two input alignment is defined."""


def validateAnalysisModel(modelData):
    if modelData['formatVersion'] == 2:
        scope = modelData.get('analysisScope', 'unknown')
        raise ValueError(f"Version 2 neural-network analysis ({scope}) is not available: input time alignment is pending")
    if modelData['formatVersion'] != 1:
        raise ValueError('Unsupported neural-network analysis formatVersion')
