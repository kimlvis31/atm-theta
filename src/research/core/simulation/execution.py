"""Fill calculations and liquidation for the Research simulator only.

The class name preserves Simulation's existing private state and method names.
It is inherited by the public Simulation, never constructed independently.
partialLimitFills defaults OFF. When enabled, LIMIT fills consume the current
execution bar's opposite taker quantity; MARKET execution remains unchanged.
"""
from common.trade_strat.contracts import usesTargetExposure
import auxiliaries
import constants
import math
from decimal import Decimal
from common.trade_core import fees, slippage, order_sizing
from .parameters import _MARKETOPENLOSSRATE


KLINDEX_OPENTIME = constants.KLINDEX_OPENTIME
KLINDEX_OPENPRICE = constants.KLINDEX_OPENPRICE
KLINDEX_HIGHPRICE = constants.KLINDEX_HIGHPRICE
KLINDEX_LOWPRICE = constants.KLINDEX_LOWPRICE
KLINDEX_CLOSEPRICE = constants.KLINDEX_CLOSEPRICE
KLINTERVAL = constants.KLINTERVAL
_TRADINGFEE = fees.TRADINGFEE


class Simulation:
    def __handleKlines(self, timestamp):
        #[1]: Instances
        positions = self.__positions
        dRaw      = self.__data_raw

        #[2]: Generate Analysis and Handle Generated Analysis Results
        for symbol, position in positions.items():
            #[2-1]: Instances
            position_def = self.__positions_def[symbol]
            position     = self.__positions[symbol]
            tc           = self.__tradeConfigurations[position_def['tradeConfigurationCode']]
            precisions   = position_def['precisions']
            kline     = dRaw[symbol]['kline'][timestamp]

            #[2-2]: Force Exit Check
            tradeHandler_checkList = {'FSLIMMED': None,
                                      'FSLCLOSE': None}
            if position['quantity'] != 0 and not (kline[KLINDEX_OPENPRICE] is None or kline[KLINDEX_LOWPRICE] is None or kline[KLINDEX_HIGHPRICE] is None or kline[KLINDEX_CLOSEPRICE] is None):
                #FSL IMMED
                if tc['fullStopLossImmediate'] is not None:
                    #<SHORT>
                    if position['quantity'] < 0:
                        price_FSL = round(position['entryPrice']*(1+tc['fullStopLossImmediate']), precisions['price'])
                        if price_FSL <= kline[KLINDEX_HIGHPRICE]:
                            tradeHandler_checkList['FSLIMMED'] = ('BUY', price_FSL)
                    #<LONG>
                    elif 0 < position['quantity']:
                        price_FSL = round(position['entryPrice']*(1-tc['fullStopLossImmediate']), precisions['price'])
                        if kline[KLINDEX_LOWPRICE] <= price_FSL:
                            tradeHandler_checkList['FSLIMMED'] = ('SELL', price_FSL)
                #FSL CLOSE
                if tc['fullStopLossClose'] is not None:
                    #<SHORT>
                    if position['quantity'] < 0:
                        price_FSL = round(position['entryPrice']*(1+tc['fullStopLossClose']), precisions['price'])
                        if price_FSL <= kline[KLINDEX_CLOSEPRICE]:
                            tradeHandler_checkList['FSLCLOSE'] = ('BUY', kline[KLINDEX_CLOSEPRICE])
                    #<LONG>
                    elif 0 < position['quantity']:
                        price_FSL = round(position['entryPrice']*(1-tc['fullStopLossClose']), precisions['price'])
                        if kline[KLINDEX_CLOSEPRICE] <= price_FSL:
                            tradeHandler_checkList['FSLCLOSE'] = ('SELL', kline[KLINDEX_CLOSEPRICE])

            #[2-3]: Trade Handlers Execution
            tradeHandlers = []
            if   tradeHandler_checkList['FSLIMMED'] is not None: tradeHandlers = ['FSLIMMED',]
            elif tradeHandler_checkList['FSLCLOSE'] is not None: tradeHandlers = ['FSLCLOSE',]

            #[2-4]: Finally
            position_ths = position['_tradeHandlers']
            for thType in tradeHandlers:
                side, price = tradeHandler_checkList[thType]
                th = {'type':      thType,
                      'orderType': 'MARKET',
                      'side':      side,
                      'tefVal':    None,
                      'timestamp': kline[KLINDEX_OPENTIME],
                      'price':     price}
                position_ths.append(th)

    def __processTrades(self, symbol, timestamp):
        #[1]: Instances
        position       = self.__positions[symbol]
        position_def   = self.__positions_def[symbol]
        orders         = self.__orders
        timestamp_prev = auxiliaries.getNextIntervalTickTimestamp(intervalID = KLINTERVAL, timestamp = timestamp, nTicks = -1)
        ocr            = position['_orderCreationRequest']
        price_liq      = position['liquidationPrice']
        precisions     = position_def['precisions']
        dRaw_symbol    = self.__data_raw[symbol]
        kline          = dRaw_symbol['kline'][timestamp]
        depth_prev     = dRaw_symbol['depth'].get(timestamp_prev, None)
        processTarget  = None

        #[2]: Kline Check
        if (kline[KLINDEX_OPENPRICE] is None or kline[KLINDEX_LOWPRICE] is None or kline[KLINDEX_HIGHPRICE] is None or kline[KLINDEX_CLOSEPRICE] is None):
            return

        #[3]: Liquidation Check
        liquidation = None
        if price_liq is not None:
            if   position['quantity'] < 0 and (price_liq <= kline[KLINDEX_HIGHPRICE]): liquidation = (price_liq - kline[KLINDEX_OPENPRICE])
            elif 0 < position['quantity'] and (kline[KLINDEX_LOWPRICE] <= price_liq):  liquidation = (kline[KLINDEX_OPENPRICE] - price_liq)

        #[4]: Order Check
        order                    = None if ocr is None else orders.get(ocr['orderCode'], None)
        partial = getattr(self, '_Simulation__partialLimitFills', False)
        if partial and order is not None and ocr.get('expiration') is not None and ocr['expiration'] <= timestamp:
            self.__removeOrder(orderCode = ocr['orderCode'])
            position['_orderCreationRequest'] = None
            order = None
        order_execution_distance = None
        if order is not None:
            o_side      = order['side']
            o_orderType = order['orderType']
            o_quantity  = order['quantity']
            o_price     = order['price']
            o_recompare = order['recompare']
            if o_orderType == 'LIMIT':
                if   o_side == 'BUY'  and (kline[KLINDEX_LOWPRICE] < o_price):  order_execution_distance = max(0, kline[KLINDEX_OPENPRICE] - o_price)
                elif o_side == 'SELL' and (o_price < kline[KLINDEX_HIGHPRICE]): order_execution_distance = max(0, o_price - kline[KLINDEX_OPENPRICE])
            elif o_orderType == 'MARKET':
                if o_recompare:
                    if   o_side == 'BUY':  order_execution_distance = max(0, kline[KLINDEX_OPENPRICE] - o_price)
                    elif o_side == 'SELL': order_execution_distance = max(0, o_price - kline[KLINDEX_OPENPRICE])
                else:
                    order_execution_distance = 0

        #[5]: Process Target Determination
        if liquidation is None:
            if order_execution_distance is not None: processTarget = 'ORDER'
        else:
            if order_execution_distance is None: processTarget = 'LIQUIDATION'
            else:                                processTarget = 'ORDER' if order_execution_distance < liquidation else 'LIQUIDATION'

        #[6]: Target Processing
        #---[6-1]: Liquidation
        if processTarget == 'LIQUIDATION':
            self.__liquidatePosition(timestamp = timestamp, symbol = symbol)
            return True

        #---[6-2]: Order
        elif processTarget == 'ORDER':
            limited = partial and o_orderType == 'LIMIT' and ocr['logicSource'] not in ('FSLIMMED', 'FSLCLOSE')
            if limited:
                volume, taker_buy = kline[constants.KLINDEX_VOLBASE], kline[constants.KLINDEX_VOLBASETAKERBUY]
                used = self.__partialLimitUsed.get((symbol, o_side), (None, 0))
                consumed = used[1] if used[0] == timestamp else 0
                scale = 10 ** precisions['quantity']
                capacity = (int(((Decimal(str(volume)) - Decimal(str(taker_buy))) if o_side == 'BUY' else Decimal(str(taker_buy))) * scale)
                            if kline[constants.KLINDEX_SOURCE] in
                            (constants.FORMATTEDDATATYPE_FETCHED, constants.FORMATTEDDATATYPE_STREAMED, constants.FORMATTEDDATATYPE_INCOMPLETE) and
                            volume is not None and taker_buy is not None and math.isfinite(volume) and
                            math.isfinite(taker_buy) and 0 <= taker_buy <= volume else 0.0)
                o_quantity = min(o_quantity, max(0, capacity - consumed) / scale)
                if o_quantity <= 0:
                    if liquidation is not None:
                        self.__liquidatePosition(timestamp = timestamp, symbol = symbol)
                        return True
                    return False
            #[6-2-1]: Trade Parameters Determination
            if   o_orderType == 'LIMIT':  t_price = o_price
            elif o_orderType == 'MARKET':
                if self.__considerSlippage:
                    t_price = slippage.getSlippedPrice(side            = o_side,
                                                                quantity        = o_quantity,
                                                                reference_price = o_price,
                                                                depth           = depth_prev,
                                                                precision_price = precisions['price'])
                else:
                    t_price = o_price

            # Recheck persistent generic requests against the current position and
            # funds. An unaffordable request remains pending for explicit control.
            if not usesTargetExposure(ocr.get('strategyID')):
                valid = True
                if ocr['logicSource'] == 'ENTRY':
                    direction = 'LONG' if o_side == 'BUY' else 'SHORT'
                    tc = self.__tradeConfigurations[position_def['tradeConfigurationCode']]
                    valid = (ocr.get('tradeConfigurationCode') == position_def['tradeConfigurationCode'] and
                             tc['direction'] in ('BOTH', direction) and
                             (tc['postStopLossReentry'] or position['tradeControlTracker']['slExited'] is None) and
                             ((position['quantity'] <= 0 and o_side == 'SELL') or
                              (0 <= position['quantity'] and o_side == 'BUY')))
                    if valid:
                        allocated = position['allocatedBalance'] or self.__allocateBalance(symbol = symbol, apply = False)
                        asset = self.__assets[position_def['quoteAsset']]
                        bounded = order_sizing.getExplicitOrderQuantity(
                            {'type': 'ENTRY', 'sizeType': 'QUANTITY', 'sizeValue': o_quantity, 'price': t_price},
                            position, allocated, asset['availableBalance'], tc['leverage'], precisions['quantity'])
                        valid = o_quantity <= bounded
                elif ocr['logicSource'] in ('EXIT', 'CLEAR'):
                    valid = (o_quantity <= abs(position['quantity']) and
                             ((position['quantity'] < 0 and o_side == 'BUY') or
                              (0 < position['quantity'] and o_side == 'SELL')))
                if not valid:
                    if liquidation is not None:
                        self.__liquidatePosition(timestamp = timestamp, symbol = symbol)
                        return True
                    return False

            #[6-2-2]: Simulated Trade Processing
            self.__processTrade(timestamp = timestamp,
                                symbol    = symbol,
                                side      = o_side,
                                orderType = o_orderType,
                                quantity  = o_quantity,
                                price     = t_price)

            #[6-2-3]: Clear Order
            if limited:
                self.__partialLimitUsed[(symbol, o_side)] = (timestamp, consumed + round(o_quantity * scale))
                order['quantity'] = round(order['quantity'] - o_quantity, precisions['quantity'])
                ocr['orderParams']['quantity'] = order['quantity']
            if not limited or order['quantity'] <= 0:
                del orders[ocr['orderCode']]
            return True

        #[7]: If No Trades Are Processed, Return False
        return False

    def __processTrade(self, timestamp, symbol, side, orderType, quantity, price):
        #[1]: Instances
        position_def = self.__positions_def[symbol]
        position     = self.__positions[symbol]
        precisions   = position_def['precisions']
        asset        = self.__assets[position_def['quoteAsset']]
        ocr          = position['_orderCreationRequest']

        #[2]: Compute New Values
        #---[2-1]: Quantity
        if   side == 'BUY':  quantity_new = round(position['quantity']+quantity, precisions['quantity'])
        elif side == 'SELL': quantity_new = round(position['quantity']-quantity, precisions['quantity'])
        quantity_dirDelta = round(abs(quantity_new)-abs(position['quantity']), precisions['quantity'])
        #---[2-2]: Cost, Profit & Entry Price
        if 0 < quantity_dirDelta:
            if position['quantity'] == 0: notional_prev = 0
            else:                         notional_prev = abs(position['quantity'])*position['entryPrice']
            notional_new = notional_prev+quantity_dirDelta*price
            entryPrice_new = round(notional_new/abs(quantity_new), precisions['price'])
            profit = 0
        elif quantity_dirDelta < 0:
            if quantity_new == 0: entryPrice_new = None
            else:                 entryPrice_new = position['entryPrice']
            if   side == 'BUY':  profit = round(quantity*(position['entryPrice']-price), precisions['quote'])
            elif side == 'SELL': profit = round(quantity*(price-position['entryPrice']), precisions['quote'])
        #---[2-3]: Trading Fee
        tradingFee = round(quantity*price*_TRADINGFEE[position_def['contractType']][orderType][position_def['quoteAsset']], precisions['quote'])

        #[3]: Apply New Values
        #---[3-1]: Realized PnL & Trading Fee → Cross Wallet
        asset['crossWalletBalance'] = round(asset['crossWalletBalance']+profit-tradingFee, precisions['quote'])
        #---[3-2]: Isolated Mode: Cross ↔ Isolated Wallet Transfer
        if position_def['isolated']:
            if 0 < quantity_dirDelta:   # Entry: cross → isolated
                wb_transfer = round(quantity*price*((1/position_def['leverage'])+_MARKETOPENLOSSRATE), precisions['quote'])
            elif quantity_dirDelta < 0: # Exit: isolated → cross
                if quantity_new == 0: wb_transfer = -position['isolatedWalletBalance']
                else:                 wb_transfer = -round(quantity*position['entryPrice']/position_def['leverage'], precisions['quote'])
            position['isolatedWalletBalance'] = round(position['isolatedWalletBalance']+wb_transfer, precisions['quote'])
            asset['crossWalletBalance']       = round(asset['crossWalletBalance']      -wb_transfer, precisions['quote'])
            asset['isolatedWalletBalance']    = round(asset['isolatedWalletBalance']   +wb_transfer, precisions['quote'])
        #---[3-3]: Position Status
        position['_quantity_new']   = quantity_new
        position['_entryPrice_new'] = entryPrice_new

        #[3]: Order Result Update
        ocr['result'] = {'timestamp':     timestamp,
                         'side':          side,
                         'orderType':     orderType,
                         'price':         price,
                         'quantity':      quantity,
                         'profit':        profit,
                         'tradingFee':    tradingFee,
                         'walletBalance': asset['crossWalletBalance']+asset['isolatedWalletBalance']}

    def __liquidatePosition(self, timestamp, symbol):
        #[1]: Instances
        position_def = self.__positions_def[symbol]
        position     = self.__positions[symbol]
        precisions   = position_def['precisions']
        asset        = self.__assets[position_def['quoteAsset']]
        price_liq    = position['liquidationPrice']

        #[2]: Quantity & Side Determination
        quantity_prev = position['quantity']
        quantity_abs  = abs(quantity_prev)
        if   0 < quantity_prev: side = 'SELL'
        elif quantity_prev < 0: side = 'BUY'

        #[3]: Profit, Trading Fee, and Clearance Fee
        if   side == 'SELL': profit = round(quantity_abs*(price_liq-position['entryPrice'])-position['maintenanceMargin'], precisions['quote'])
        elif side == 'BUY':  profit = round(quantity_abs*(position['entryPrice']-price_liq)-position['maintenanceMargin'], precisions['quote'])
        tradingFee = round(quantity_abs*price_liq*_TRADINGFEE[position_def['contractType']]['MARKET']['DEFAULT'], precisions['quote'])
        netProfit = profit - tradingFee

        #[4]: Apply State Changes
        if position_def['isolated']:
            new_iwb = max(position['isolatedWalletBalance'] + netProfit, 0)
            asset['isolatedWalletBalance']         = round(asset['isolatedWalletBalance']-position['isolatedWalletBalance'], precisions['quote'])
            asset['crossWalletBalance']            = round(asset['crossWalletBalance']+new_iwb, precisions['quote'])
            position['isolatedWalletBalance']      = 0
        else:
            new_cwb = max(asset['crossWalletBalance'] + netProfit, 0)
            asset['crossWalletBalance'] = round(new_cwb, precisions['quote'])

        #[5]: Reset Position State
        position['_quantity_new']   = 0
        position['_entryPrice_new'] = None
        position['_liquidationReport'] = {'timestamp':     timestamp,
                                          'side':          side,
                                          'price':         price_liq,
                                          'quantity':      quantity_abs,
                                          'profit':        profit,
                                          'tradingFee':    tradingFee,
                                          'walletBalance': asset['crossWalletBalance']+asset['isolatedWalletBalance']}
