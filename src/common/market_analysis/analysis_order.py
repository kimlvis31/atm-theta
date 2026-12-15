"""Shared interval validation and combined analysis scheduling."""
from .combined_analysis import CombinedAnalysis


def getHistoryTimestamp(intervalID, timestamp, nTicks = 0):
    from common import auxiliaries, constants
    if nTicks < 0 and intervalID == constants.KLINE_INTERVAL_ID_1M:
        from datetime import datetime, timezone
        current = datetime.fromtimestamp(timestamp, tz = timezone.utc)
        year, month = divmod(current.year * 12 + current.month - 1 + nTicks, 12)
        return int(datetime(year, month + 1, 1, tzinfo = timezone.utc).timestamp())
    return auxiliaries.getNextIntervalTickTimestamp(intervalID = intervalID, timestamp = timestamp, nTicks = nTicks)


def validateAnalysisModel(modelData):
    if type(modelData.get('formatVersion')) is not int or modelData['formatVersion'] not in (1, 2):
        raise ValueError('Unsupported neural-network analysis formatVersion')
