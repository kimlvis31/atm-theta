from copy import deepcopy


def getInitializedTradeControlTracker():
    tc_initialized = {'slExited':   None,
                      'teff_model': dict()}
    return tc_initialized

def updateTradeControlTracker(position, tradeControlTrackerUpdate, updateMode):
    #[1]: Instances
    tcTracker = position['tradeControlTracker']

    #[2]: Trade Control Tracker Update
    #---[2-1]: SL Exited
    if 'slExited' in tradeControlTrackerUpdate:
        tcTracker['slExited'] = tradeControlTrackerUpdate['slExited'][updateMode]

def copyTradeControlTracker(tradeControlTracker):
    tcTracker_copy = {'slExited':   tradeControlTracker['slExited'],
                      'teff_model': tradeControlTracker['teff_model'].copy()}
    if 'strategyState' in tradeControlTracker:
        tcTracker_copy['strategyState'] = deepcopy(tradeControlTracker['strategyState'])
    if 'strategyObservations' in tradeControlTracker:
        tcTracker_copy['strategyObservations'] = deepcopy(tradeControlTracker['strategyObservations'])
    if 'clearSafety' in tradeControlTracker:
        tcTracker_copy['clearSafety'] = deepcopy(tradeControlTracker['clearSafety'])
    return tcTracker_copy
