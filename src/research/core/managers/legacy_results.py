"""Read the historical results database without schema creation or writes."""
import json
from common.neural_networks.model_store import quoteIdentifier


def readLegacyDescriptions(sqlConn):
    sqlCursor = sqlConn.cursor()
    tables = {row[0] for row in sqlCursor.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if 'simulationDescriptions' not in tables:
        return {}
    sDescs = {}
    sCodes_byID = {}
    #[3]: Currency Data Identification & Read
    sqlCursor.execute("SELECT * FROM simulationDescriptions")
    sDescs_db = sqlCursor.fetchall()
    for summaryRow in sDescs_db:
        #[3-1]: Read SimulationDescription Line
        dbID                                    = summaryRow[0]
        simulationCode                          = summaryRow[1]
        simulationRange                         = json.loads(summaryRow[2])
        considerSlippage                        = (summaryRow[3] == 1)
        analysisExport                          = (summaryRow[4] == 1)
        creationTime                            = summaryRow[5]
        simulationSummary                       = json.loads(summaryRow[6])
        currencyAnalysisConfigurationsTableName = summaryRow[7]
        tradeConfigurationsTableName            = summaryRow[8]
        assetsTableName                         = summaryRow[9]
        positionsTableName                      = summaryRow[10]
        tradeLogsTableName                      = summaryRow[11]
        periodicReportsTableName                = summaryRow[12]
        if currencyAnalysisConfigurationsTableName not in tables: currencyAnalysisConfigurationsTableName = None
        if tradeConfigurationsTableName            not in tables: tradeConfigurationsTableName            = None
        if assetsTableName                         not in tables: assetsTableName                         = None
        if positionsTableName                      not in tables: positionsTableName                      = None
        if tradeLogsTableName                      not in tables: tradeLogsTableName                      = None
        if periodicReportsTableName                not in tables: periodicReportsTableName                = None

        #[3-2]: Read CurrencyAnalysisConfigurations
        currencyAnalysisConfigurations = dict()
        if currencyAnalysisConfigurationsTableName is not None:
            sqlCursor.execute(f'SELECT * FROM {quoteIdentifier(currencyAnalysisConfigurationsTableName)}')
            fetchedDBData = sqlCursor.fetchall()
            for cactRow in fetchedDBData:
                cacCode = cactRow[1]
                cac_raw = json.loads(cactRow[2])
                cac = {int(iID_str): cac_iID for iID_str, cac_iID in cac_raw.items()}
                currencyAnalysisConfigurations[cacCode] = cac

        #[3-3]: Read TradeConfigurations
        tradeConfigurations = dict()
        if tradeConfigurationsTableName is not None:
            sqlCursor.execute(f'SELECT * FROM {quoteIdentifier(tradeConfigurationsTableName)}')
            fetchedDBData = sqlCursor.fetchall()
            for tctRow in fetchedDBData:
                tcCode = tctRow[1]
                tc     = json.loads(tctRow[2])
                tradeConfigurations[tcCode] = tc

        #[3-4]: Read Assets
        assets = dict()
        if assetsTableName is not None:
            sqlCursor.execute(f'SELECT * FROM {quoteIdentifier(assetsTableName)}')
            fetchedDBData = sqlCursor.fetchall()
            for atRow in fetchedDBData:
                assetName            = atRow[1]
                initialWalletBalance = atRow[2]
                allocatableBalance   = atRow[3]
                allocationRatio      = atRow[4]
                assumedRatio         = atRow[5]
                weightedAssumedRatio = atRow[6]
                maxAllocatedBalance  = json.loads(atRow[7])
                positionSymbols      = set(json.loads(atRow[8]))
                assets[assetName] = {'initialWalletBalance': initialWalletBalance,
                                     'allocatableBalance':   allocatableBalance,
                                     'allocationRatio':      allocationRatio,
                                     'assumedRatio':         assumedRatio,
                                     'weightedAssumedRatio': weightedAssumedRatio,
                                     'maxAllocatedBalance':  maxAllocatedBalance,
                                     '_positionSymbols':     positionSymbols}

        #[3-5]: Read Positions
        positions = dict()
        if positionsTableName is not None:
            sqlCursor.execute(f'SELECT * FROM {quoteIdentifier(positionsTableName)}')
            fetchedDBData = sqlCursor.fetchall()
            for ptRow in fetchedDBData:
                positionSymbol                    = ptRow[1]
                contractType                      = ptRow[2]
                quoteAsset                        = json.loads(ptRow[3])
                precisions                        = json.loads(ptRow[4])
                dataRanges                        = json.loads(ptRow[5])
                currencyAnalysisConfigurationCode = ptRow[6]
                tradeConfigurationCode            = ptRow[7]
                isolated                          = (ptRow[8] == 1)
                leverage                          = ptRow[9]
                assumedRatio                      = ptRow[10]
                weightedAssumedRatio              = ptRow[11]
                maxAllocatedBalance               = json.loads(ptRow[12])
                firstOpenTSs                      = json.loads(ptRow[13])
                positions[positionSymbol] = {'contractType':                      contractType,
                                             'quoteAsset':                        quoteAsset,
                                             'precisions':                        precisions,
                                             'dataRanges':                        dataRanges,
                                             'currencyAnalysisConfigurationCode': currencyAnalysisConfigurationCode,
                                             'tradeConfigurationCode':            tradeConfigurationCode,
                                             'isolated':                          isolated,
                                             'leverage':                          leverage,
                                             'assumedRatio':                      assumedRatio,
                                             'weightedAssumedRatio':              weightedAssumedRatio,
                                             'maxAllocatedBalance':               maxAllocatedBalance,
                                             'firstOpenTSs':                      firstOpenTSs,
                                             'tradable':                          True}

        #[3-6]: Save
        sDescs[simulationCode] = {'simulationRange':                         simulationRange,
                                  'currencyAnalysisConfigurations':          currencyAnalysisConfigurations,
                                  'tradeConfigurations':                     tradeConfigurations,
                                  'considerSlippage':                        considerSlippage,
                                  'analysisExport':                          analysisExport,
                                  'assets':                                  assets,
                                  'positions':                               positions,
                                  'creationTime':                            creationTime,
                                  'simulationSummary':                       simulationSummary,
                                  'currencyAnalysisConfigurationsTableName': currencyAnalysisConfigurationsTableName,
                                  'tradeConfigurationsTableName':            tradeConfigurationsTableName,
                                  'assetsTableName':                         assetsTableName,
                                  'positionsTableName':                      positionsTableName,
                                  'tradeLogsTableName':                      tradeLogsTableName,
                                  'periodicReportsTableName':                periodicReportsTableName}
        sCodes_byID[dbID] = simulationCode

    sqlCursor.close()
    return sDescs


def readLegacyDetail(sqlConn, description, dataName):
    tableName = description['tradeLogsTableName' if dataName == 'tradeLogs' else 'periodicReportsTableName']
    if tableName is None:
        raise ValueError(f'{dataName} table is unavailable')
    rows = sqlConn.execute(f'SELECT * FROM {quoteIdentifier(tableName)} ORDER BY id').fetchall()
    if dataName == 'tradeLogs':
        logs = []
        for row in rows:
            log = json.loads(row[1])
            log['logIndex'] = row[0]
            logs.append(log)
        return logs
    return {row[1]: json.loads(row[2]) for row in rows}
