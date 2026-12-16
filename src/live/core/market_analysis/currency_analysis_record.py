from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional
from common.trade_strat.strategy_loader import DEFAULT_ANALYSIS_HISTORY_SIZE


class CurrencyAnalysisStatus(str, Enum):
    CURRENCYNOTFOUND = 'CURRENCYNOTFOUND'
    WAITINGTRADING = 'WAITINGTRADING'
    CONFIGNOTFOUND = 'CONFIGNOTFOUND'
    WAITINGSTREAM = 'WAITINGSTREAM'
    WAITINGDATAAVAILABLE = 'WAITINGDATAAVAILABLE'
    QUEUED = 'QUEUED'
    FETCHING = 'FETCHING'
    INITIALANALYZING = 'INITIALANALYZING'
    ANALYZING = 'ANALYZING'
    ERROR = 'ERROR'


@dataclass(slots = True)
class CurrencyAnalysisRecord:
    code: str
    symbol: str
    configCode: Optional[str]
    configuration: Optional[dict]
    status: CurrencyAnalysisStatus
    allocatedAnalyzer: Optional[int] = None
    appliedAccounts: dict[str, Callable] = field(default_factory = dict)
    generationID: int = 0
    heldAccounts: set[str] = field(default_factory = set)
    accountReceivers: Optional[tuple] = field(default = None, init = False, repr = False, compare = False)
    accountAnalysisHistorySizes: dict[str, int] = field(default_factory = dict, init = False, repr = False)
    analysisHistorySize: int = field(default = DEFAULT_ANALYSIS_HISTORY_SIZE, init = False, repr = False)

    def setStatus(self, status):
        self.status = status if type(status) is CurrencyAnalysisStatus else CurrencyAnalysisStatus(status)

    def attachAccount(self, accountID, receiver):
        # Replacing a callback is not a fresh attachment.
        self.appliedAccounts[accountID] = receiver
        self.accountReceivers = None

    def detachAccount(self, accountID):
        self.appliedAccounts.pop(accountID, None)
        self.accountReceivers = None
        if self.heldAccounts:
            self.heldAccounts.discard(accountID)

    def descriptor(self):
        return {'currencySymbol': self.symbol,
                'currencyAnalysisConfigurationCode': self.configCode,
                'currencyAnalysisConfiguration': self.configuration,
                'status': self.status._value_,
                'allocatedAnalyzer': self.allocatedAnalyzer,
                'appliedAccounts': dict(self.appliedAccounts)}
