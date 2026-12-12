from common import auxiliaries
from common.constants import (
    KLINDEX_OPENTIME, KLINDEX_CLOSETIME, KLINDEX_OPENPRICE, KLINDEX_HIGHPRICE, KLINDEX_LOWPRICE,
    KLINDEX_CLOSEPRICE, KLINDEX_NTRADES, KLINDEX_VOLBASE, KLINDEX_VOLQUOTE,
    KLINDEX_VOLBASETAKERBUY, KLINDEX_VOLQUOTETAKERBUY, KLINDEX_CLOSED, KLINDEX_SOURCE,
    DEPTHINDEX_CLOSETIME, DEPTHINDEX_BIDS5, DEPTHINDEX_BIDS4, DEPTHINDEX_BIDS3, DEPTHINDEX_BIDS2,
    DEPTHINDEX_BIDS1, DEPTHINDEX_BIDS0, DEPTHINDEX_ASKS0, DEPTHINDEX_ASKS1, DEPTHINDEX_ASKS2,
    DEPTHINDEX_ASKS3, DEPTHINDEX_ASKS4, DEPTHINDEX_ASKS5, DEPTHINDEX_CLOSED, DEPTHINDEX_SOURCE,
    ATINDEX_CLOSETIME, ATINDEX_QUANTITYBUY, ATINDEX_QUANTITYSELL, ATINDEX_NTRADESBUY,
    ATINDEX_NTRADESSELL, ATINDEX_NOTIONALBUY, ATINDEX_NOTIONALSELL, ATINDEX_CLOSED,
    ATINDEX_SOURCE,
    METRICINDEX_CLOSETIME, METRICINDEX_OPENINTEREST, METRICINDEX_OPENINTERESTVALUE,
    METRICINDEX_LONGSHORTRATIO, METRICINDEX_CLOSED, METRICINDEX_SOURCE,
    FORMATTEDDATATYPE_EMPTY, FORMATTEDDATATYPE_DUMMY,
)

#Aggregation --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def aggregator_kline(dataRaw, dataAgg, lastClosedAggs, rawOpenTS, aggOpenTS, aggIntervalID, precisions):
    #[1]: Instances
    kline_raw = dataRaw[rawOpenTS]
    lcAgg     = lastClosedAggs.get(aggOpenTS, None)
    is_dummy  = kline_raw[KLINDEX_SOURCE] in (FORMATTEDDATATYPE_EMPTY, FORMATTEDDATATYPE_DUMMY)

    #[2]: Initialize Or Base From The Last Closed Aggregation
    if lcAgg is None:
        if is_dummy:
            kline_agg = (aggOpenTS,
                         auxiliaries.getNextIntervalTickTimestamp(intervalID = aggIntervalID, timestamp = aggOpenTS, nTicks = 1)-1,
                         None, None, None, None, None, None, None, None, None,
                         kline_raw[KLINDEX_CLOSED],
                         FORMATTEDDATATYPE_DUMMY)
            dataAgg[aggOpenTS] = kline_agg
            if kline_raw[KLINDEX_CLOSED]:
                lastClosedAggs[aggOpenTS] = kline_agg
            return
        agg_openTime   = aggOpenTS
        agg_closeTime  = auxiliaries.getNextIntervalTickTimestamp(intervalID = aggIntervalID, timestamp = aggOpenTS, nTicks = 1)-1
        agg_openPrice  = kline_raw[KLINDEX_OPENPRICE]
        agg_highPrice  = kline_raw[KLINDEX_HIGHPRICE]
        agg_lowPrice   = kline_raw[KLINDEX_LOWPRICE]
        agg_closePrice = kline_raw[KLINDEX_CLOSEPRICE]
        agg_nTrades    = kline_raw[KLINDEX_NTRADES]
        agg_volBase    = kline_raw[KLINDEX_VOLBASE]
        agg_volQuote   = kline_raw[KLINDEX_VOLQUOTE]
        agg_volBaseTB  = kline_raw[KLINDEX_VOLBASETAKERBUY]
        agg_volQuoteTB = kline_raw[KLINDEX_VOLQUOTETAKERBUY]
        agg_source     = kline_raw[KLINDEX_SOURCE]
    else:
        if is_dummy:
            agg_closed = (lcAgg[KLINDEX_CLOSETIME] == kline_raw[KLINDEX_CLOSETIME] and kline_raw[KLINDEX_CLOSED])
            kline_agg  = lcAgg[:KLINDEX_CLOSED] + (agg_closed,) + (lcAgg[KLINDEX_SOURCE],)
            dataAgg[aggOpenTS] = kline_agg
            if kline_raw[KLINDEX_CLOSED]:
                lastClosedAggs[aggOpenTS] = kline_agg
            return
        agg_openTime   = lcAgg[KLINDEX_OPENTIME]
        agg_closeTime  = lcAgg[KLINDEX_CLOSETIME]
        agg_openPrice  = lcAgg[KLINDEX_OPENPRICE] or kline_raw[KLINDEX_OPENPRICE]
        agg_highPrice  = max(lcAgg[KLINDEX_HIGHPRICE], kline_raw[KLINDEX_HIGHPRICE]) if lcAgg[KLINDEX_HIGHPRICE] is not None else kline_raw[KLINDEX_HIGHPRICE]
        agg_lowPrice   = min(lcAgg[KLINDEX_LOWPRICE],  kline_raw[KLINDEX_LOWPRICE])  if lcAgg[KLINDEX_LOWPRICE]  is not None else kline_raw[KLINDEX_LOWPRICE]
        agg_closePrice = kline_raw[KLINDEX_CLOSEPRICE] or lcAgg[KLINDEX_CLOSEPRICE]
        agg_nTrades    = (lcAgg[KLINDEX_NTRADES]                or 0) + kline_raw[KLINDEX_NTRADES]
        agg_volBase    = round((lcAgg[KLINDEX_VOLBASE]          or 0) + kline_raw[KLINDEX_VOLBASE],          precisions['quantity'])
        agg_volQuote   = round((lcAgg[KLINDEX_VOLQUOTE]         or 0) + kline_raw[KLINDEX_VOLQUOTE],         precisions['quantity'])
        agg_volBaseTB  = round((lcAgg[KLINDEX_VOLBASETAKERBUY]  or 0) + kline_raw[KLINDEX_VOLBASETAKERBUY],  precisions['quote'])
        agg_volQuoteTB = round((lcAgg[KLINDEX_VOLQUOTETAKERBUY] or 0) + kline_raw[KLINDEX_VOLQUOTETAKERBUY], precisions['quote'])
        agg_source     = lcAgg[KLINDEX_SOURCE]

    #[3]: Determine Aggregation Closed
    agg_closed = (agg_closeTime == kline_raw[KLINDEX_CLOSETIME] and kline_raw[KLINDEX_CLOSED])

    #[4]: Build Aggregated Kline Tuple
    kline_agg = (agg_openTime, agg_closeTime, agg_openPrice, agg_highPrice, agg_lowPrice, agg_closePrice,
                 agg_nTrades, agg_volBase, agg_volQuote, agg_volBaseTB, agg_volQuoteTB, agg_closed, agg_source)

    #[5]: Save New Aggregation
    dataAgg[aggOpenTS] = kline_agg
    if kline_raw[KLINDEX_CLOSED]:
        lastClosedAggs[aggOpenTS] = kline_agg

def aggregator_depth(dataRaw, dataAgg, lastClosedAggs, rawOpenTS, aggOpenTS, aggIntervalID, precisions):
    #[1]: Instances
    depth_raw = dataRaw[rawOpenTS]
    is_dummy  = depth_raw[DEPTHINDEX_SOURCE] in (FORMATTEDDATATYPE_EMPTY, FORMATTEDDATATYPE_DUMMY)

    #[2]: Determine Aggregation Closed
    agg_closeTime = auxiliaries.getNextIntervalTickTimestamp(intervalID = aggIntervalID, timestamp = aggOpenTS, nTicks = 1)-1
    agg_closed    = (agg_closeTime == depth_raw[DEPTHINDEX_CLOSETIME] and depth_raw[DEPTHINDEX_CLOSED])

    #[3]: Build Aggregated Depth Tuple (Latest Snapshot)
    if is_dummy:
        existing = dataAgg.get(aggOpenTS, None)
        if existing is None:
            depth_agg = (aggOpenTS, agg_closeTime,
                         None, None, None, None, None, None,
                         None, None, None, None, None, None,
                         agg_closed, FORMATTEDDATATYPE_DUMMY)
        else:
            depth_agg = existing[:DEPTHINDEX_CLOSED] + (agg_closed, existing[DEPTHINDEX_SOURCE])
    else:
        depth_agg = (aggOpenTS, agg_closeTime,
                     depth_raw[DEPTHINDEX_BIDS5],
                     depth_raw[DEPTHINDEX_BIDS4],
                     depth_raw[DEPTHINDEX_BIDS3],
                     depth_raw[DEPTHINDEX_BIDS2],
                     depth_raw[DEPTHINDEX_BIDS1],
                     depth_raw[DEPTHINDEX_BIDS0],
                     depth_raw[DEPTHINDEX_ASKS0],
                     depth_raw[DEPTHINDEX_ASKS1],
                     depth_raw[DEPTHINDEX_ASKS2],
                     depth_raw[DEPTHINDEX_ASKS3],
                     depth_raw[DEPTHINDEX_ASKS4],
                     depth_raw[DEPTHINDEX_ASKS5],
                     agg_closed,
                     depth_raw[DEPTHINDEX_SOURCE])

    #[4]: Save New Aggregation
    dataAgg[aggOpenTS] = depth_agg

def aggregator_aggTrade(dataRaw, dataAgg, lastClosedAggs, rawOpenTS, aggOpenTS, aggIntervalID, precisions):
    #[1]: Instances
    aggTrade_raw = dataRaw[rawOpenTS]
    lcAgg        = lastClosedAggs.get(aggOpenTS, None)
    is_dummy     = aggTrade_raw[ATINDEX_SOURCE] in (FORMATTEDDATATYPE_EMPTY, FORMATTEDDATATYPE_DUMMY)

    #[2]: Initialize Or Base From The Last Closed Aggregation
    if lcAgg is None:
        if is_dummy:
            aggTrade_agg = (aggOpenTS,
                            auxiliaries.getNextIntervalTickTimestamp(intervalID = aggIntervalID, timestamp = aggOpenTS, nTicks = 1)-1,
                            None, None, None, None, None, None,
                            aggTrade_raw[ATINDEX_CLOSED],
                            FORMATTEDDATATYPE_DUMMY)
            dataAgg[aggOpenTS] = aggTrade_agg
            if aggTrade_raw[ATINDEX_CLOSED]:
                lastClosedAggs[aggOpenTS] = aggTrade_agg
            return
        agg_quantityBuy  = aggTrade_raw[ATINDEX_QUANTITYBUY]
        agg_quantitySell = aggTrade_raw[ATINDEX_QUANTITYSELL]
        agg_nTradesBuy   = aggTrade_raw[ATINDEX_NTRADESBUY]
        agg_nTradesSell  = aggTrade_raw[ATINDEX_NTRADESSELL]
        agg_notionalBuy  = aggTrade_raw[ATINDEX_NOTIONALBUY]
        agg_notionalSell = aggTrade_raw[ATINDEX_NOTIONALSELL]
        agg_source       = aggTrade_raw[ATINDEX_SOURCE]
    else:
        if is_dummy:
            agg_closed   = (lcAgg[ATINDEX_CLOSETIME] == aggTrade_raw[ATINDEX_CLOSETIME] and aggTrade_raw[ATINDEX_CLOSED])
            aggTrade_agg = lcAgg[:ATINDEX_CLOSED] + (agg_closed,) + (lcAgg[ATINDEX_SOURCE],)
            dataAgg[aggOpenTS] = aggTrade_agg
            if aggTrade_raw[ATINDEX_CLOSED]:
                lastClosedAggs[aggOpenTS] = aggTrade_agg
            return
        agg_quantityBuy  = round((lcAgg[ATINDEX_QUANTITYBUY]  or 0) + aggTrade_raw[ATINDEX_QUANTITYBUY],  precisions['quantity'])
        agg_quantitySell = round((lcAgg[ATINDEX_QUANTITYSELL] or 0) + aggTrade_raw[ATINDEX_QUANTITYSELL], precisions['quantity'])
        agg_nTradesBuy   = (lcAgg[ATINDEX_NTRADESBUY]  or 0) + aggTrade_raw[ATINDEX_NTRADESBUY]
        agg_nTradesSell  = (lcAgg[ATINDEX_NTRADESSELL] or 0) + aggTrade_raw[ATINDEX_NTRADESSELL]
        agg_notionalBuy  = round((lcAgg[ATINDEX_NOTIONALBUY]  or 0) + aggTrade_raw[ATINDEX_NOTIONALBUY],  precisions['quote'])
        agg_notionalSell = round((lcAgg[ATINDEX_NOTIONALSELL] or 0) + aggTrade_raw[ATINDEX_NOTIONALSELL], precisions['quote'])
        agg_source       = lcAgg[ATINDEX_SOURCE]

    #[3]: Determine Aggregation Closed
    agg_closeTime = auxiliaries.getNextIntervalTickTimestamp(intervalID = aggIntervalID, timestamp = aggOpenTS, nTicks = 1)-1
    agg_closed    = (agg_closeTime == aggTrade_raw[ATINDEX_CLOSETIME] and aggTrade_raw[ATINDEX_CLOSED])

    #[4]: Build Aggregated AggTrade Tuple
    aggTrade_agg = (aggOpenTS, agg_closeTime, agg_quantityBuy, agg_quantitySell,
                    agg_nTradesBuy, agg_nTradesSell, agg_notionalBuy, agg_notionalSell,
                    agg_closed, agg_source)

    #[5]: Save New Aggregation
    dataAgg[aggOpenTS] = aggTrade_agg
    if aggTrade_raw[ATINDEX_CLOSED]:
        lastClosedAggs[aggOpenTS] = aggTrade_agg

def aggregator_metric(dataRaw, dataAgg, lastClosedAggs, rawOpenTS, aggOpenTS, aggIntervalID, precisions):
    #[1]: Instances
    metric_raw = dataRaw.get(rawOpenTS, None)

    #[2]: Aggregation Close Time & Closed
    metric_closeTime = auxiliaries.getNextIntervalTickTimestamp(intervalID = aggIntervalID, timestamp = aggOpenTS, nTicks = 1)-1
    metric_closed    = (metric_raw is None) or (metric_closeTime == metric_raw[METRICINDEX_CLOSETIME] and metric_raw[METRICINDEX_CLOSED])

    #[3]: Build Aggregated Metric Tuple
    #---[3-1]: Raw Metric Check
    if metric_raw is None:
        metric_agg = (aggOpenTS, metric_closeTime,
                      None, None, None,
                      metric_closed, FORMATTEDDATATYPE_DUMMY)
    #---[3-2]: Dummy Check
    elif metric_raw[METRICINDEX_SOURCE] in (FORMATTEDDATATYPE_EMPTY, FORMATTEDDATATYPE_DUMMY):
        existing = dataAgg.get(aggOpenTS, None)
        if existing is None:
            metric_agg = (aggOpenTS, metric_closeTime,
                          None, None, None,
                          metric_closed, FORMATTEDDATATYPE_DUMMY)
        else:
            metric_agg = existing[:METRICINDEX_CLOSED] + (metric_closed, existing[METRICINDEX_SOURCE])
    #---[3-3]: Finally
    else:
        metric_agg = (aggOpenTS, metric_closeTime,
                      metric_raw[METRICINDEX_OPENINTEREST],
                      metric_raw[METRICINDEX_OPENINTERESTVALUE],
                      metric_raw[METRICINDEX_LONGSHORTRATIO],
                      metric_closed,
                      metric_raw[METRICINDEX_SOURCE])

    #[4]: Save New Aggregation
    dataAgg[aggOpenTS] = metric_agg
#Aggregation END ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
