"""Result records and summaries for the Research simulator only.

The class name preserves Simulation's existing private state and method names.
It is inherited by the public Simulation, never constructed independently.
Analysis export remains on the public Simulation with its external IO boundary.
"""
import math
import auxiliaries
import constants
from .parameters import _ASSETPRECISIONS


KLINTERVAL_S = constants.KLINTERVAL_S
PERIODICREPORT_INTERVALID = auxiliaries.KLINE_INTERVAL_ID_1h


class Simulation:
    def __updateWalletBalanceTrendAnalysis(self, timestamp):
        assets = self.__assets
        for asset in assets.values():
            #[5-1]: Instances
            wbta          = asset['WBTA']
            walletBalance = asset['walletBalance']
            #[5-2]: First Balance Update Check
            if wbta['firstUpdatedTS'] is None:
                if walletBalance != wbta['initialWalletBalance']:
                    wbta['firstUpdatedTS'] = timestamp
            #[5-3]: Counter & Sums Update
            if wbta['firstUpdatedTS'] is None: continue
            x = (timestamp - wbta['firstUpdatedTS'])/KLINTERVAL_S
            y = math.log(walletBalance) if 0 < walletBalance else 0.0
            wbta['count']  += 1
            wbta['sum_x']  += x
            wbta['sum_xx'] += x**2
            wbta['sum_y']  += y
            wbta['sum_yy'] += y**2
            wbta['sum_xy'] += x*y
            #[5-4]: Balance History
            wbta['minimumWalletBalance'] = min(wbta['minimumWalletBalance'], walletBalance)
            wbta['maximumWalletBalance'] = max(wbta['maximumWalletBalance'], walletBalance)
            wbta['finalWalletBalance']   = walletBalance

    def __updatePeriodicReport(self, timestamp):
        assets        = self.__assets
        pReports      = self.__periodicReports
        for assetName, asset in assets.items():
            #[6-1]: Instances & Daily Report Formatting (If needed)
            pReport_TS = self.__formatPeriodicReport(timestamp = timestamp)
            pReport    = pReports[pReport_TS][assetName]
            #[6-2]: Wallet Balance
            walletBalance = asset['walletBalance']
            pReport['walletBalance_min'] = min(pReport['walletBalance_min'], walletBalance)
            pReport['walletBalance_max'] = max(pReport['walletBalance_max'], walletBalance)
            pReport['walletBalance_close'] = walletBalance
            #[6-3]: Margin Balance
            marginBalance = asset['marginBalance']
            pReport['marginBalance_min'] = min(pReport['marginBalance_min'], marginBalance)
            pReport['marginBalance_max'] = max(pReport['marginBalance_max'], marginBalance)
            pReport['marginBalance_close'] = marginBalance
            #[6-4]: Commitment Rate
            if asset['commitmentRate'] is None: commitmentRate = 0
            else:                               commitmentRate = asset['commitmentRate']
            pReport['commitmentRate_min'] = min(pReport['commitmentRate_min'], commitmentRate)
            pReport['commitmentRate_max'] = max(pReport['commitmentRate_max'], commitmentRate)
            pReport['commitmentRate_close'] = commitmentRate
            #[6-5]: Risk Level
            if asset['riskLevel'] is None: riskLevel = 0
            else:                          riskLevel = asset['riskLevel']
            pReport['riskLevel_min'] = min(pReport['riskLevel_min'], riskLevel)
            pReport['riskLevel_max'] = max(pReport['riskLevel_max'], riskLevel)
            pReport['riskLevel_close'] = riskLevel

    def __generateSimulationSummary(self):
        #[1]: Instances
        positions_def = self.__positions_def
        assets        = self.__assets
        tradeLogs     = self.__tradeLogs

        #[2]: Entire Summary
        nTrades_total = len(tradeLogs)
        if 0 < nTrades_total:
            dailyTS_firstLog = int(tradeLogs[0]['timestamp']/86400)*86400
            nTradeDays = int((self.__simulationRange[1]-dailyTS_firstLog)/86400)+1
        else:
            nTradeDays = 0
        nTrades_buy         = 0
        nTrades_sell        = 0
        nTrades_entry       = 0
        nTrades_clear       = 0
        nTrades_exit        = 0
        nTrades_fslImmed    = 0
        nTrades_fslClose    = 0
        nTrades_liquidation = 0
        nTrades_gain        = 0
        nTrades_loss        = 0
        for log in tradeLogs:
            side        = log['side']
            logicSource = log['logicSource']
            profit      = log['profit']
            if   side == 'BUY':  nTrades_buy  += 1
            elif side == 'SELL': nTrades_sell += 1
            if   logicSource == 'ENTRY':       nTrades_entry       += 1
            elif logicSource == 'CLEAR':       nTrades_clear       += 1
            elif logicSource == 'EXIT':        nTrades_exit        += 1
            elif logicSource == 'FSLIMMED':    nTrades_fslImmed    += 1
            elif logicSource == 'FSLCLOSE':    nTrades_fslClose    += 1
            elif logicSource == 'LIQUIDATION': nTrades_liquidation += 1
            if   0 < profit: nTrades_gain += 1
            elif profit < 0: nTrades_loss += 1
        simulationSummary = {'total': {'nTradeDays':          nTradeDays,
                                       'nTrades_total':       nTrades_total,
                                       'nTrades_buy':         nTrades_buy,
                                       'nTrades_sell':        nTrades_sell,
                                       'nTrades_entry':       nTrades_entry,
                                       'nTrades_clear':       nTrades_clear,
                                       'nTrades_exit':        nTrades_exit,
                                       'nTrades_fslImmed':    nTrades_fslImmed,
                                       'nTrades_fslClose':    nTrades_fslClose,
                                       'nTrades_liquidation': nTrades_liquidation,
                                       'nTrades_gain':        nTrades_gain,
                                       'nTrades_loss':        nTrades_loss}}

        #[3]: Asset Summary
        #---[3-1]: Trade Logs Collection
        tradeLog_byAssets = dict()
        for assetName in assets: tradeLog_byAssets[assetName] = []
        for log in tradeLogs:    tradeLog_byAssets[positions_def[log['positionSymbol']]['quoteAsset']].append(log)
        #---[3-2]: Asset Summary Generation
        for assetName in assets:
            #[3-2-1]: Instances
            asset              = assets[assetName]
            tradeLog_thisAsset = tradeLog_byAssets[assetName]
            #[3-2-2]: Counts
            if len(tradeLog_thisAsset):
                dailyTS_firstLog = int(tradeLog_thisAsset[0]['timestamp']/86400)*86400
                nTradeDays = int((self.__simulationRange[1]-dailyTS_firstLog)/86400)+1
            else:
                nTradeDays = 0
            nTrades_buy         = 0
            nTrades_sell        = 0
            nTrades_entry       = 0
            nTrades_clear       = 0
            nTrades_exit        = 0
            nTrades_fslImmed    = 0
            nTrades_fslClose    = 0
            nTrades_liquidation = 0
            nTrades_gain        = 0
            nTrades_loss        = 0
            gains_total         = 0
            losses_total        = 0
            tradingFee_total    = 0
            for log in tradeLog_thisAsset:
                side        = log['side']
                logicSource = log['logicSource']
                profit      = log['profit']
                if   side == 'BUY':  nTrades_buy  += 1
                elif side == 'SELL': nTrades_sell += 1
                if   logicSource == 'ENTRY':       nTrades_entry       += 1
                elif logicSource == 'CLEAR':       nTrades_clear       += 1
                elif logicSource == 'EXIT':        nTrades_exit        += 1
                elif logicSource == 'FSLIMMED':    nTrades_fslImmed    += 1
                elif logicSource == 'FSLCLOSE':    nTrades_fslClose    += 1
                elif logicSource == 'LIQUIDATION': nTrades_liquidation += 1
                if   0 < profit: nTrades_gain += 1
                elif profit < 0: nTrades_loss += 1
                profit = log['profit']
                if   profit < 0: losses_total += abs(profit)
                elif 0 < profit: gains_total  += profit
                tradingFee_total += log['tradingFee']
                gains_total      = round(gains_total,      _ASSETPRECISIONS[assetName])
                losses_total     = round(losses_total,     _ASSETPRECISIONS[assetName])
                tradingFee_total = round(tradingFee_total, _ASSETPRECISIONS[assetName])
            #[3-2-3]: Wallet Balance Trend Analysis
            wbta = asset['WBTA']
            walletBalance_initial = wbta['initialWalletBalance']
            walletBalance_min     = wbta['minimumWalletBalance']
            walletBalance_max     = wbta['maximumWalletBalance']
            walletBalance_final   = wbta['finalWalletBalance']
            wbta_growthRate = None
            wbta_volatility = None
            if 1 < wbta['count']:
                numerator   = (wbta['count']*wbta['sum_xy']) - (wbta['sum_x']*wbta['sum_y'])
                denominator = (wbta['count']*wbta['sum_xx']) - (wbta['sum_x']*wbta['sum_x'])
                if 0 < denominator:
                    wbta_growthRate = numerator / denominator
                    mean_x = wbta['sum_x']/wbta['count']
                    mean_y = wbta['sum_y']/wbta['count']
                    var_x = (wbta['sum_xx']/wbta['count']) - (mean_x**2)
                    var_y = (wbta['sum_yy']/wbta['count']) - (mean_y**2)
                    variance_resid = max(var_y - (wbta_growthRate**2 * var_x), 0.0)
                    wbta_volatility = math.sqrt(variance_resid)
            #[3-2-4]: Update Summary
            simulationSummary[assetName] = {#Counts
                                            'nTradeDays':    nTradeDays,
                                            'nTrades_total': len(tradeLog_thisAsset),
                                            'nTrades_buy':   nTrades_buy,
                                            'nTrades_sell':  nTrades_sell,
                                            'nTrades_entry':       nTrades_entry,
                                            'nTrades_clear':       nTrades_clear,
                                            'nTrades_exit':        nTrades_exit,
                                            'nTrades_fslImmed':    nTrades_fslImmed,
                                            'nTrades_fslClose':    nTrades_fslClose,
                                            'nTrades_liquidation': nTrades_liquidation,
                                            'nTrades_gain':        nTrades_gain,
                                            'nTrades_loss':        nTrades_loss,
                                            #Profit
                                            'gains':      gains_total,
                                            'losses':     losses_total,
                                            'tradingFee': tradingFee_total,
                                            #Balance Trend
                                            'walletBalance_initial': walletBalance_initial,
                                            'walletBalance_min':     walletBalance_min,
                                            'walletBalance_max':     walletBalance_max,
                                            'walletBalance_final':   walletBalance_final,
                                            'wbta_growthRate':       wbta_growthRate,
                                            'wbta_volatility':       wbta_volatility,
                                            'wbta_KLINTERVAL_S':     KLINTERVAL_S}

        #[4]: Return The Generated Simulation Summary
        return simulationSummary

    def __formatPeriodicReport(self, timestamp):
        #[1]: Instances
        assets   = self.__assets
        pReports = self.__periodicReports
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp

        #[2]: Report Timestamp Check
        prTS = func_gnitt(intervalID = PERIODICREPORT_INTERVALID, timestamp = timestamp, mrktReg = None, nTicks = 0)
        if prTS in pReports: return prTS

        #[3]: Previous Report
        prTS_prev = func_gnitt(intervalID = PERIODICREPORT_INTERVALID, timestamp = timestamp, mrktReg = None, nTicks = -1)
        prs_prev  = pReports.get(prTS_prev, None)

        #[4]: New Report Formatting
        pReport = dict()
        for assetName, asset in assets.items():
            #[4-1]: Current Values
            mb = asset['marginBalance']
            wb = asset['walletBalance']
            cr = 0 if asset['commitmentRate'] is None else asset['commitmentRate']
            rl = 0 if asset['riskLevel']      is None else asset['riskLevel']
            #[4-2]: Previous Values
            if prs_prev is not None:
                pr_prev = prs_prev[assetName]
                mb_open = pr_prev['marginBalance_close']
                wb_open = pr_prev['walletBalance_close']
                cr_open = pr_prev['commitmentRate_close']
                rl_open = pr_prev['riskLevel_close']
            else:
                mb_open = mb
                wb_open = wb
                cr_open = cr
                rl_open = rl
            #[4-3]: Formatting
            pReport[assetName] = {'nTrades':             0,
                                  'nTrades_buy':         0,
                                  'nTrades_sell':        0,
                                  'nTrades_entry':       0,
                                  'nTrades_clear':       0,
                                  'nTrades_exit':        0,
                                  'nTrades_fslImmed':    0,
                                  'nTrades_fslClose':    0,
                                  'nTrades_liquidation': 0,
                                  'nTrades_forceClear':  0,
                                  'nTrades_unknown':     0,
                                  'nTrades_gain':        0,
                                  'nTrades_loss':        0,
                                  'marginBalance_open':  mb_open, 'marginBalance_min':  mb, 'marginBalance_max':  mb, 'marginBalance_close':  mb,
                                  'walletBalance_open':  wb_open, 'walletBalance_min':  wb, 'walletBalance_max':  wb, 'walletBalance_close':  wb,
                                  'commitmentRate_open': cr_open, 'commitmentRate_min': cr, 'commitmentRate_max': cr, 'commitmentRate_close': cr,
                                  'riskLevel_open':      rl_open, 'riskLevel_min':      rl, 'riskLevel_max':      rl, 'riskLevel_close':      rl,
                                  '_intervalID': PERIODICREPORT_INTERVALID}
        pReports[prTS] = pReport

        #[5]: Return Periodic Report Timestamp
        return prTS

    def __saveTradeLog(self, timestamp, symbol, logicSource, side, quantity, price, profit, tradingFee, quantity_new, entryPrice_new, walletBalance, tradeControlTracker):
        tradeLog = {'timestamp':           timestamp,
                    'positionSymbol':      symbol,
                    'logicSource':         logicSource,
                    'side':                side,
                    'quantity':            quantity,
                    'price':               price,
                    'profit':              profit,
                    'tradingFee':          tradingFee,
                    'totalQuantity':       quantity_new,
                    'entryPrice':          entryPrice_new,
                    'walletBalance':       walletBalance,
                    'tradeControlTracker': tradeControlTracker}
        self.__tradeLogs.append(tradeLog)

    def __updatePeriodicReport_onTrade(self, timestamp, quoteAsset, side, logicSource, profit, walletBalance):
        pReport_TS = self.__formatPeriodicReport(timestamp = timestamp)
        pReport    = self.__periodicReports[pReport_TS][quoteAsset]
        pReport['nTrades'] += 1
        if   side == 'BUY':                pReport['nTrades_buy']         += 1
        elif side == 'SELL':               pReport['nTrades_sell']        += 1
        if   logicSource == 'ENTRY':       pReport['nTrades_entry']       += 1
        elif logicSource == 'CLEAR':       pReport['nTrades_clear']       += 1
        elif logicSource == 'EXIT':        pReport['nTrades_exit']        += 1
        elif logicSource == 'FSLIMMED':    pReport['nTrades_fslImmed']    += 1
        elif logicSource == 'FSLCLOSE':    pReport['nTrades_fslClose']    += 1
        elif logicSource == 'LIQUIDATION': pReport['nTrades_liquidation'] += 1
        if   0 < profit: pReport['nTrades_gain'] += 1
        elif profit < 0: pReport['nTrades_loss'] += 1
        wb = walletBalance
        pReport['walletBalance_min']   = min(pReport['walletBalance_min'], wb)
        pReport['walletBalance_max']   = max(pReport['walletBalance_max'], wb)
        pReport['walletBalance_close'] = wb
