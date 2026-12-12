import importlib


def loadTradeManager(programID):
    #[1]: Import only the manager belonging to the selected core role.
    managerModules = {'live-core':     'live.core.managers.trade_manager',
                       'research-core': 'research.core.managers.trade_manager'}
    if programID not in managerModules:
        raise ValueError(f"Unsupported TradeManager program: {programID!r}")
    return importlib.import_module(managerModules[programID]).TradeManager
