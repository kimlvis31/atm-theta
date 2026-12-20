"""Account updates for the Research simulator only.

The class name preserves Simulation's existing private state and method names.
It is inherited by the public Simulation, never constructed independently.
"""
from common import constants
from common.trade_core import margin, trade_control_tracker
from .parameters import _BASEASSETALLOCATABLERATIO, _ASSETPRECISIONS


KLINDEX_CLOSEPRICE = constants.KLINDEX_CLOSEPRICE


class Simulation:
    def __updateAccount(self, timestamp):
        #[1]: Instances
        assets_def    = self.__assets_def
        assets        = self.__assets
        positions_def = self.__positions_def
        positions     = self.__positions
        dRaw          = self.__data_raw
        func_rlr         = self.__readLiquidationReport
        func_ct          = self.__checkTrade
        func_rab         = self.__releaseAllocatedBalance
        get_mmraa        = margin.getMaintenanceMarginRateAndAmount
        compute_liqPrice = margin.computeLiquidationPrice

        #[2]: Update Positions
        for symbol, position in positions.items():
            #[2-1]: Instances
            position_def = positions_def[symbol]
            kl           = dRaw[symbol]['kline'].get(timestamp, None)
            kl_cp        = None if kl is None else kl[KLINDEX_CLOSEPRICE]
            cp           = position['currentPrice'] if kl_cp is None else kl_cp

            #[2-2]: Liquidation & OCR Check
            if not func_rlr(symbol = symbol):
                func_ct(symbol         = symbol,
                        quantity_new   = position['_quantity_new'],
                        entryPrice_new = position['_entryPrice_new'])
            position['quantity']   = position['_quantity_new']
            position['entryPrice'] = position['_entryPrice_new']
            if position['quantity'] == 0 and 0 < position['allocatedBalance']:
                func_rab(symbol = symbol)

            #[2-3]: Computed Values
            if cp is None:
                position['positionInitialMargin'] = None
                position['maintenanceMargin']     = None
                position['unrealizedPNL']         = None
            else:
                position['currentPrice'] = cp
                position['positionInitialMargin'] = round(cp*abs(position['quantity'])/position_def['leverage'], position_def['precisions']['quote'])
                if position['quantity'] == 0:
                    position['maintenanceMargin'] = 0
                else:
                    notional_cur = abs(position['quantity']) * cp
                    mmr, mma = get_mmraa(positionSymbol=symbol, notional=notional_cur)
                    position['maintenanceMargin'] = round(notional_cur*mmr - mma, position_def['precisions']['quote'])
                if   position['quantity'] < 0:  position['unrealizedPNL'] = round((position['entryPrice']-cp)*abs(position['quantity']), position_def['precisions']['quote'])
                elif position['quantity'] == 0: position['unrealizedPNL'] = None
                elif 0 < position['quantity']:  position['unrealizedPNL'] = round((cp-position['entryPrice'])*abs(position['quantity']), position_def['precisions']['quote'])

        #[3]: Update Assets
        for assetName, asset in assets.items():
            asset_def = assets_def[assetName]
            asset['isolatedPositionInitialMargin'] = sum(pim  for symbol in asset_def['_positionSymbols_isolated'] if (pim  := positions[symbol]['positionInitialMargin']) is not None)
            asset['crossPositionInitialMargin']    = sum(pim  for symbol in asset_def['_positionSymbols_crossed']  if (pim  := positions[symbol]['positionInitialMargin']) is not None)
            asset['crossMaintenanceMargin']        = sum(mm   for symbol in asset_def['_positionSymbols_crossed']  if (mm   := positions[symbol]['maintenanceMargin'])     is not None)
            asset['isolatedUnrealizedPNL']         = sum(uPNL for symbol in asset_def['_positionSymbols_isolated'] if (uPNL := positions[symbol]['unrealizedPNL'])         is not None)
            asset['crossUnrealizedPNL']            = sum(uPNL for symbol in asset_def['_positionSymbols_crossed']  if (uPNL := positions[symbol]['unrealizedPNL'])         is not None)
            asset['walletBalance']      = asset['crossWalletBalance']+asset['isolatedWalletBalance']
            asset['unrealizedPNL']      = asset['isolatedUnrealizedPNL']+asset['crossUnrealizedPNL']
            asset['marginBalance']      = asset['walletBalance']+asset['unrealizedPNL']
            asset['availableBalance']   = asset['crossWalletBalance']-asset['crossPositionInitialMargin']+asset['crossUnrealizedPNL']
            asset['allocatableBalance'] = round((asset['walletBalance'])*_BASEASSETALLOCATABLERATIO*asset_def['allocationRatio'], _ASSETPRECISIONS[assetName])
            if asset['allocatableBalance'] < 0: asset['allocatableBalance'] = 0

        #[4]: Update Secondary Position Data
        for symbol, position in positions.items():
            #[4-1]: Instances
            position_def = positions_def[symbol]
            asset        = assets[position_def['quoteAsset']]

            #[4-2]: None Quantity
            if position['quantity'] is None:
                position['commitmentRate']   = None
                position['liquidationPrice'] = None
                position['riskLevel']        = None

            #[4-3]: Valid Quantity
            else:
                #[4-3-1]: Absolute Quantity
                quantity     = position['quantity']
                quantity_abs = abs(quantity)

                #[4-3-2]: Commitment Rate
                if quantity_abs != 0 and position_def['leverage'] is not None and position['allocatedBalance'] != 0:
                    position['commitmentRate'] = round((quantity_abs*position['entryPrice']/position_def['leverage'])/position['allocatedBalance'], 5)
                else:
                    position['commitmentRate'] = None

                #[4-3-3]: Liquidation Price
                if position_def['isolated']: wb = position['isolatedWalletBalance']
                else:                        wb = asset['crossWalletBalance']
                liqPrice = compute_liqPrice(positionSymbol    = symbol,
                                            walletBalance     = wb,
                                            quantity          = position['quantity'],
                                            entryPrice        = position['entryPrice'],
                                            currentPrice      = position['currentPrice'],
                                            maintenanceMargin = position['maintenanceMargin'],
                                            upnl              = position['unrealizedPNL'],
                                            isolated          = position_def['isolated'],
                                            mm_crossTotal     = asset['crossMaintenanceMargin'],
                                            upnl_crossTotal   = asset['crossUnrealizedPNL'])
                position['liquidationPrice'] = None if liqPrice is None else round(liqPrice, position_def['precisions']['price'])

                #[4-3-4]: Risk Level
                ep = position['entryPrice']
                cp = position['currentPrice']
                lp = position['liquidationPrice']
                cr = position['commitmentRate']
                if ep is not None and cp is not None:
                    if lp is None: lp = 0
                    if   0 < quantity: rl = (ep-cp)/(ep-lp)
                    elif quantity < 0: rl = (cp-ep)/(lp-ep)
                    if rl < 0: rl = 0
                    if cr is None: position['riskLevel'] = rl
                    else:          position['riskLevel'] = position['commitmentRate']*rl
                else:
                    position['riskLevel'] = None

        #[5]: Update Secondary Asset Data
        for assetName, asset in assets.items():
            asset_def = assets_def[assetName]

            #[5-1]: Allocated Balance
            allocatedBalanceSum = sum(positions[symbol]['allocatedBalance'] for symbol in asset_def['_positionSymbols'])
            if asset['allocatableBalance'] < allocatedBalanceSum:
                reduction_ratio = asset['allocatableBalance'] / allocatedBalanceSum
                allocatedBalanceSum_new = 0
                for symbol in asset_def['_positionSymbols']:
                    position = positions[symbol]
                    if 0 < position['allocatedBalance']:
                        qPrecision = positions_def[symbol]['precisions']['quote']
                        position['allocatedBalance'] = round(position['allocatedBalance'] * reduction_ratio, qPrecision)
                        allocatedBalanceSum_new += position['allocatedBalance']
                allocatedBalanceSum = allocatedBalanceSum_new
            asset['allocatedBalance'] = allocatedBalanceSum

            #[5-2]: Commitment Rate
            commitmentRate_pSymbols = [symbol for symbol in asset_def['_positionSymbols'] if positions[symbol]['commitmentRate'] is not None]
            if commitmentRate_pSymbols:
                commitmentRate_sum     = sum(positions[symbol]['commitmentRate'] for symbol in commitmentRate_pSymbols)
                commitmentRate_average = round(commitmentRate_sum/len(commitmentRate_pSymbols), 5)
            else:
                commitmentRate_average = None
            asset['commitmentRate'] = commitmentRate_average

            #[5-3]: Risk Level
            riskLevel_pSymbols = [symbol for symbol in asset_def['_positionSymbols'] if (positions[symbol]['riskLevel'] != None)]
            if riskLevel_pSymbols:
                riskLevel_sum     = sum(positions[symbol]['riskLevel'] for symbol in riskLevel_pSymbols)
                riskLevel_average = round(riskLevel_sum/len(riskLevel_pSymbols), 5)
            else:
                riskLevel_average = None
            asset['riskLevel'] = riskLevel_average

    def __checkTrade(self, symbol, quantity_new, entryPrice_new):
        #[1]: Instances
        position     = self.__positions[symbol]
        position_def = self.__positions_def[symbol]
        ocr          = position['_orderCreationRequest']

        #[2]: OCR Handling
        if ocr is not None:
            #[2-1]: OCR Values
            ocr_result = ocr['result']
            if not ocr_result:
                return

            #[2-2]: Save Trade Log
            self.__saveTradeLog(timestamp           = ocr_result['timestamp'],
                                symbol              = symbol,
                                logicSource         = ocr['logicSource'],
                                side                = ocr_result['side'],
                                quantity            = ocr_result['quantity'],
                                price               = ocr_result['price'],
                                profit              = ocr_result['profit'],
                                tradingFee          = ocr_result['tradingFee'],
                                quantity_new        = quantity_new,
                                entryPrice_new      = entryPrice_new,
                                walletBalance       = ocr_result['walletBalance'],
                                tradeControlTracker = trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker']))

            #[2-3]: Update Periodic Report
            self.__updatePeriodicReport_onTrade(timestamp     = ocr_result['timestamp'],
                                                quoteAsset    = position_def['quoteAsset'],
                                                side          = ocr_result['side'],
                                                logicSource   = ocr['logicSource'],
                                                profit        = ocr_result['profit'],
                                                walletBalance = ocr_result['walletBalance'])

            #[2-4]: OCR Termination
            if ocr['orderCode'] in self.__orders:
                ocr['result'] = None
            else:
                self.__orderCreationRequest_terminate(symbol = symbol)

    def __readLiquidationReport(self, symbol):
        #[1]: Instances
        position     = self.__positions[symbol]
        position_def = self.__positions_def[symbol]
        liqReport    = position['_liquidationReport']

        #[2]: Report Check
        if liqReport is None:
            return False

        #[3]: Save Trade Log
        self.__saveTradeLog(timestamp           = liqReport['timestamp'],
                            symbol              = symbol,
                            logicSource         = 'LIQUIDATION',
                            side                = liqReport['side'],
                            quantity            = liqReport['quantity'],
                            price               = liqReport['price'],
                            profit              = liqReport['profit'],
                            tradingFee          = liqReport['tradingFee'],
                            quantity_new        = 0,
                            entryPrice_new      = None,
                            walletBalance       = liqReport['walletBalance'],
                            tradeControlTracker = trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker']))

        #[4]: Update Periodic Report
        self.__updatePeriodicReport_onTrade(timestamp     = liqReport['timestamp'],
                                            quoteAsset    = position_def['quoteAsset'],
                                            side          = liqReport['side'],
                                            logicSource   = 'LIQUIDATION',
                                            profit        = liqReport['profit'],
                                            walletBalance = liqReport['walletBalance'])

        #[5]: Order Canceling
        ocr = position['_orderCreationRequest']
        if ocr is not None and ocr['result'] is None:
            self.__removeOrder(orderCode = ocr['orderCode'])
            position['_orderCreationRequest'] = None

        #[6]: Trade Hanlders & Trade Control Tracker Clearing
        position['_tradeHandlers'].clear()
        position['tradeControlTracker'] = trade_control_tracker.getInitializedTradeControlTracker()

        #[7]: Report Clearing
        position['_liquidationReport'] = None

        #[8]: Return True To Indicate Liquidation Report Read
        return True

    def __allocateBalance(self, symbol, apply):
        #[1]: Instances
        position     = self.__positions[symbol]
        position_def = self.__positions_def[symbol]
        asset        = self.__assets[position_def['quoteAsset']]
        qPrecision   = position_def['precisions']['quote']

        #[2]: Position Check
        if 0 < position['allocatedBalance']:
            return position['allocatedBalance']

        #[3]: Balance Allocation
        allocatable_balance_remaining = asset['allocatableBalance']-asset['allocatedBalance']
        allocated_balance_expected    = asset['allocatableBalance']*position_def['assumedRatio']
        allocated_balance_maximum     = position_def['maxAllocatedBalance']
        allocated_balance = round(max(0.0, min(allocatable_balance_remaining, allocated_balance_expected, allocated_balance_maximum)), qPrecision)

        #[4]: Apply
        if apply:
            asset['allocatedBalance']    = round(asset['allocatedBalance'] + allocated_balance, qPrecision)
            position['allocatedBalance'] = allocated_balance

        #[5]: Return Allocated Balance
        return allocated_balance

    def __releaseAllocatedBalance(self, symbol):
        #[1]: Instances
        position     = self.__positions[symbol]
        position_def = self.__positions_def[symbol]
        asset        = self.__assets[position_def['quoteAsset']]
        qPrecision   = position_def['precisions']['quote']

        #[2]: Allocated Balance Release
        asset['allocatedBalance']    = round(asset['allocatedBalance'] - position['allocatedBalance'], qPrecision)
        position['allocatedBalance'] = 0
