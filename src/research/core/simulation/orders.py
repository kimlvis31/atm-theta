"""Order requests and handler dispatch for the Research simulator only.

The class name preserves Simulation's existing private state and method names.
It is inherited by the public Simulation, never constructed independently.
"""
from common.trade_strat.contracts import usesTargetExposure
import time
from common.trade_core import order_sizing, trade_control_tracker


class Simulation:
    def __processTradeHandlers(self, symbol, timestamp):
        #[1]: Instances
        position     = self.__positions[symbol]
        position_def = self.__positions_def[symbol]
        asset        = self.__assets[position_def['quoteAsset']]
        tc           = self.__tradeConfigurations[position_def['tradeConfigurationCode']]
        tradeHandlers = position['_tradeHandlers']
        precisions    = position_def['precisions']
        ocr = position['_orderCreationRequest']
        if (getattr(self, '_Simulation__partialLimitFills', False) and ocr is not None and
                ocr.get('expiration') is not None and ocr['expiration'] <= timestamp):
            self.__removeOrder(orderCode = ocr['orderCode'])
            position['_orderCreationRequest'] = None

        #[2]: Explicit Strategy Cancellations & OCR Check
        # A persistent generic order must never obstruct a newly triggered FSL.
        if any(handler['type'] in ('FSLIMMED', 'FSLCLOSE') for handler in tradeHandlers):
            retained = [handler for handler in tradeHandlers if usesTargetExposure(handler.get('strategyID'))]
            tradeHandlers.clear()
            tradeHandlers.extend(retained)
            ocr = position['_orderCreationRequest']
            if (ocr is not None and not usesTargetExposure(ocr.get('strategyID')) and
                ocr['logicSource'] in ('ENTRY', 'EXIT', 'CLEAR') and ocr['result'] is None):
                self.__removeOrder(orderCode = ocr['orderCode'])
                position['_orderCreationRequest'] = None
        cancellations = [handler for handler in tradeHandlers if handler['type'] == 'CANCEL']
        for cancel in cancellations:
            tradeHandlers.remove(cancel)
            if cancel.get('expiration') is not None and cancel['expiration'] <= timestamp:
                continue
            ocr = position['_orderCreationRequest']
            if (ocr is not None and ocr['result'] is None and ocr['logicSource'] in ('ENTRY', 'EXIT', 'CLEAR') and
                cancel.get('strategyID') is not None and cancel['strategyID'] == ocr.get('strategyID') and
                cancel.get('tradeConfigurationCode') is not None and
                cancel['tradeConfigurationCode'] == ocr.get('tradeConfigurationCode') and
                ocr['orderParams']['symbol'] == symbol and cancel['side'] == ocr['orderParams']['side']):
                self.__removeOrder(orderCode = ocr['orderCode'])
                position['_orderCreationRequest'] = None
        if position['_orderCreationRequest'] is not None:
            return

        #[3]: Trade Handlers Processing
        while tradeHandlers:
            #[3-1]: Trade Handler
            th = tradeHandlers.popleft()
            th_type      = th['type']
            th_orderType = th['orderType']
            th_side      = th['side']
            th_tefVal    = th['tefVal']
            th_timestamp = th['timestamp']
            th_price     = th['price']
            if (not usesTargetExposure(th.get('strategyID')) and
                th.get('tradeConfigurationCode') != position_def['tradeConfigurationCode']):
                continue
            if th.get('expiration') is not None and th['expiration'] <= timestamp:
                continue

            #[3-2]: Handling
            #---[3-2-1]: ENTRY
            if th_type == 'ENTRY':
                if th.get('reduceOnly', False):
                    continue
                if not usesTargetExposure(th.get('strategyID')):
                    if not tc['postStopLossReentry'] and position['tradeControlTracker']['slExited'] is not None:
                        continue
                    if tc['direction'] not in ('BOTH', 'LONG' if th_side == 'BUY' else 'SHORT'):
                        continue

                #[3-2-1-1]: Balance Commitment Check
                balance_allocated = position['allocatedBalance'] or self.__allocateBalance(symbol = symbol, apply = False)
                balance_committed = abs(position['quantity'])*position['entryPrice']/tc['leverage'] if position['entryPrice'] is not None else 0
                if th.get('sizeType', 'TARGET_EXPOSURE') == 'TARGET_EXPOSURE' and usesTargetExposure(th.get('strategyID')):
                    balance_toCommit  = balance_allocated*abs(th_tefVal)
                    balance_toEnter   = balance_toCommit-balance_committed
                    if not (0 < balance_toEnter):
                        continue

                    balance_toEnter_eff = min(balance_toEnter, asset['availableBalance'])
                    if not (0 < balance_toEnter_eff):
                        continue

                    #[3-2-1-2]: Quantity Determination
                    quantity_minUnit = pow(10, -precisions['quantity'])
                    quantity         = round(int((balance_toEnter_eff/position['currentPrice']*tc['leverage'])/quantity_minUnit)*quantity_minUnit, precisions['quantity'])
                else:
                    quantity = order_sizing.getExplicitOrderQuantity(th, position, balance_allocated,
                                                                      asset['availableBalance'], tc['leverage'], precisions['quantity'])
                if quantity <= 0:
                    continue

                #[3-2-1-3]: Side Confirm
                if not ((position['quantity'] <= 0 and th_side == 'SELL') or \
                        (0 <= position['quantity'] and th_side == 'BUY')):
                    continue

                #[3-2-1-4]: Finally
                self.__allocateBalance(symbol = symbol, apply = True)
                self.__orderCreationRequest_generate(symbol          = symbol,
                                                     logicSource     = 'ENTRY',
                                                     orderType       = th_orderType,
                                                     side            = th_side,
                                                     quantity        = quantity,
                                                     price           = th_price,
                                                     tcTrackerUpdate = None,
                                                     strategyID      = th.get('strategyID'),
                                                     expiration      = th.get('expiration'))
                return

            #---[3-2-2]: CLEAR
            elif th_type == 'CLEAR':
                #[3-2-2-1]: Quantity Determination
                quantity = round(abs(position['quantity']), precisions['quantity'])
                if not 0 < quantity:
                    continue

                #[3-2-2-2]: Side Confirm
                if not ((position['quantity'] < 0 and th_side == 'BUY') or \
                        (0 < position['quantity'] and th_side == 'SELL')):
                    continue

                #[3-2-2-3]: Finally
                self.__orderCreationRequest_generate(symbol          = symbol,
                                                     logicSource     = 'CLEAR',
                                                     orderType       = th_orderType,
                                                     side            = th_side,
                                                     quantity        = quantity,
                                                     price           = th_price,
                                                     tcTrackerUpdate = None,
                                                     strategyID      = th.get('strategyID'),
                                                     expiration      = th.get('expiration'))
                return

            #---[3-2-3]: EXIT
            elif th_type == 'EXIT':
                #[3-2-3-1]: Balance Commitment Check
                balance_allocated = position['allocatedBalance'] or self.__allocateBalance(symbol = symbol, apply = False)
                balance_committed = abs(position['quantity'])*position['entryPrice']/tc['leverage'] if position['entryPrice'] is not None else 0
                if th.get('sizeType', 'TARGET_EXPOSURE') == 'TARGET_EXPOSURE' and usesTargetExposure(th.get('strategyID')):
                    balance_toCommit  = balance_allocated*abs(th_tefVal)
                    balance_toEnter   = balance_toCommit-balance_committed
                    if not (balance_toEnter < 0):
                        continue

                    #[3-2-3-2]: Quantity Determination
                    if th_tefVal == 0.0:
                        quantity = abs(position['quantity'])
                    else:
                        quantity_minUnit = pow(10, -precisions['quantity'])
                        quantity         = round(int((-balance_toEnter/position['entryPrice']*tc['leverage'])/quantity_minUnit)*quantity_minUnit, precisions['quantity'])
                else:
                    quantity = order_sizing.getExplicitOrderQuantity(th, position, balance_allocated,
                                                                      asset['availableBalance'], tc['leverage'], precisions['quantity'])
                if quantity < 0:
                    continue
                if quantity == 0:
                    continue

                #[3-2-3-3]: Side Confirm
                if not ((position['quantity'] < 0 and th_side == 'BUY') or \
                        (0 < position['quantity'] and th_side == 'SELL')):
                    continue

                #[3-2-3-4]: Finally
                self.__orderCreationRequest_generate(symbol          = symbol,
                                                     logicSource     = 'EXIT',
                                                     orderType       = th_orderType,
                                                     side            = th_side,
                                                     quantity        = quantity,
                                                     price           = th_price,
                                                     tcTrackerUpdate = None,
                                                     strategyID      = th.get('strategyID'),
                                                     expiration      = th.get('expiration'))
                return

            #---[3-2-4]: FSLIMMED & FSLCLOSE
            elif th_type == 'FSLIMMED' or th_type == 'FSLCLOSE':
                #[3-2-4-1]: Quantity Determination
                quantity = round(abs(position['quantity']), precisions['quantity'])
                if not (0 < quantity):
                    continue

                #[3-2-4-2]: Side Confirm
                if not ((position['quantity'] < 0 and th_side == 'BUY') or \
                        (0 < position['quantity'] and th_side == 'SELL')):
                    continue

                #[3-2-4-3]: Finally
                if   position['quantity'] < 0: slTriggeredSide = 'SHORT'
                elif 0 < position['quantity']: slTriggeredSide = 'LONG'
                self.__orderCreationRequest_generate(symbol          = symbol,
                                                     logicSource     = th_type,
                                                     orderType       = th_orderType,
                                                     side            = th_side,
                                                     quantity        = quantity,
                                                     price           = th_price,
                                                     tcTrackerUpdate = {'slExited': {'onComplete': (slTriggeredSide, th_timestamp),
                                                                                     'onPartial':  (slTriggeredSide, th_timestamp),
                                                                                     'onFail':     (slTriggeredSide, th_timestamp)}},
                                                     strategyID      = th.get('strategyID'),
                                                     expiration      = th.get('expiration'))
                return

    def __orderCreationRequest_generate(self, symbol, logicSource, orderType, side, quantity, price, tcTrackerUpdate = None, strategyID = None, expiration = None):
        #[1]: Instances
        position     = self.__positions[symbol]
        position_def = self.__positions_def[symbol]
        precisions   = position_def['precisions']

        #[2]: OCR Generation
        if   side == 'BUY':  targetQuantity = round(position['quantity']+quantity, precisions['quantity'])
        elif side == 'SELL': targetQuantity = round(position['quantity']-quantity, precisions['quantity'])
        ocr = {'tradeConfigurationCode': position_def['tradeConfigurationCode'],
               'strategyID':       strategyID,
               'logicSource':      logicSource,
               'originalQuantity': position['quantity'],
               'targetQuantity':   targetQuantity,
               'orderParams':      {'symbol':     symbol,
                                    'side':       side,
                                    'type':       orderType,
                                    'recompare':  (logicSource == 'FSLIMMED'),
                                    'quantity':   quantity,
                                    'price':      price},
               'tcTrackerUpdate':  tcTrackerUpdate,
               'orderCode':        None,
               'result':           None}
        if getattr(self, '_Simulation__partialLimitFills', False) and orderType == 'LIMIT':
            ocr['expiration'] = expiration
        position['_orderCreationRequest'] = ocr

        #[3]: Request Dispatch
        ocr['orderCode'] = self.__submitOrder(orderParams = ocr['orderParams'].copy())

        #[4]: Finally
        return True

    def __orderCreationRequest_terminate(self, symbol):
        #[1]: Instances
        position = self.__positions[symbol]
        ocr      = position['_orderCreationRequest']

        #[2]: Trade Control Tracker Update
        if ocr['tcTrackerUpdate'] is not None:
            trade_control_tracker.updateTradeControlTracker(position                  = position,
                                                        tradeControlTrackerUpdate = ocr['tcTrackerUpdate'],
                                                        updateMode                = 'onComplete')

        #[3]: OCR Initialization
        position['_orderCreationRequest'] = None

    def __submitOrder(self, orderParams):
        #[1]: Instances
        orders = self.__orders

        #[2]: Order Generation
        symbol = orderParams['symbol']
        oCode = (symbol, time.perf_counter_ns())
        order = {'symbol':    symbol,
                 'side':      orderParams['side'],
                 'orderType': orderParams['type'],
                 'quantity':  orderParams['quantity'],
                 'price':     orderParams['price'],
                 'recompare': orderParams['recompare']}
        orders[oCode] = order

        #[3]: Return Order Number
        return oCode

    def __removeOrder(self, orderCode):
        #[1]: Instances
        orders = self.__orders

        #[2]: Existence Check
        if orderCode not in orders:
            return False

        #[3]: Order Cancellation
        del orders[orderCode]

        #[4]: Result Return
        return True
