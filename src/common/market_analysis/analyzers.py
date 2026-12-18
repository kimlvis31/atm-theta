from common import constants, auxiliaries
from common.constants import (
    KLINDEX_OPENPRICE, KLINDEX_HIGHPRICE, KLINDEX_LOWPRICE, KLINDEX_CLOSEPRICE, KLINDEX_NTRADES,
    KLINDEX_VOLBASE, KLINDEX_VOLQUOTE, KLINDEX_VOLBASETAKERBUY, KLINDEX_VOLQUOTETAKERBUY,
    KLINDEX_CLOSED,
    DEPTHINDEX_BIDS5, DEPTHINDEX_BIDS4, DEPTHINDEX_BIDS3, DEPTHINDEX_BIDS2, DEPTHINDEX_BIDS1,
    DEPTHINDEX_BIDS0, DEPTHINDEX_ASKS0, DEPTHINDEX_ASKS1, DEPTHINDEX_ASKS2, DEPTHINDEX_ASKS3,
    DEPTHINDEX_ASKS4, DEPTHINDEX_ASKS5, DEPTHINDEX_CLOSED,
    ATINDEX_QUANTITYBUY, ATINDEX_QUANTITYSELL, ATINDEX_NTRADESBUY, ATINDEX_NTRADESSELL,
    ATINDEX_NOTIONALBUY, ATINDEX_NOTIONALSELL, ATINDEX_CLOSED,
    METRICINDEX_OPENINTEREST, METRICINDEX_OPENINTERESTVALUE, METRICINDEX_LONGSHORTRATIO,
    METRICINDEX_CLOSED,
)
import os
import importlib
import traceback
from collections import defaultdict

#Search & Import Analysis Function Files ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
path_PROJECT                = os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
ANALYSES                    = dict()
COMBINED_ANALYSES           = dict()


def registerCombinedAnalysisModule(module):
    """Register a combined plugin without requiring chart or page functions."""
    code = getattr(module, 'ANALYSIS_CODE', None)
    generate = getattr(module, 'generate', None)
    if getattr(module, 'ANALYSIS_SCOPE', None) != 'combined' or not isinstance(code, str) or not code or not callable(generate):
        raise ValueError('Combined analysis modules require ANALYSIS_SCOPE, ANALYSIS_CODE and generate')
    if code in COMBINED_ANALYSES:
        raise ValueError('Duplicate combined analysis code: ' + code)
    COMBINED_ANALYSES[code] = {'CODE': code, 'FN_GENERATE': generate}

def getAnalysisModuleNames(directory):
    """Discover packaged analyses and legacy user supplied Python modules."""
    packages = {name for name in os.listdir(directory)
                if name != 'template' and os.path.isdir(os.path.join(directory, name))
                and os.path.isfile(os.path.join(directory, name, 'analysis.py'))}
    for name in os.listdir(directory):
        if name in packages:
            yield name + '.analysis'
        elif (name.endswith('.py') and name not in ('template.py', '__init__.py')
              and name[:-3] not in packages and os.path.isfile(os.path.join(directory, name))):
            yield name[:-3]


analysis_modules_path = os.path.join(path_PROJECT, 'sys', 'data', 'common', 'market-analysis')
for module_name in getAnalysisModuleNames(analysis_modules_path):

    #File Read
    try:
        module        = importlib.import_module(f"data.common.market-analysis.{module_name}")
        if getattr(module, 'ANALYSIS_SCOPE', None) == 'combined':
            registerCombinedAnalysisModule(module)
            continue
        analysis_code = getattr(module, 'ANALYSIS_CODE')
        ANALYSES[analysis_code] = {#DEFINING PARAMETERS
                                   'CODE':      analysis_code,
                                   'TYPE':      getattr(module, 'ANALYSIS_TYPE'),
                                   'NMAXLINES': getattr(module, 'NMAXLINES'),

                                   #TEXT PACK
                                   'TEXTPACK': getattr(module, 'TEXTPACK'),

                                   #ANALYSIS GENERATION
                                   'FN_GENERATE':     getattr(module, 'generate'),
                                   'FN_CONSTRUCT_AP': getattr(module, 'construct_analysis_parameters'),

                                   #LINEARIZATION
                                   'FN_LINEARIZE': getattr(module, 'linearize'),

                                   #ANALYZER (Maximum Market Data Reference Length)
                                   'FN_GET_MMDRL': getattr(module, 'get_maximum_market_data_reference_length'),

                                   #PAGE & OBJECT CALLS - CHARTDRAWER
                                   'CD_FULL_DRAW_SIGNALS':        getattr(module, 'CD_FULL_DRAW_SIGNALS'),
                                   'CD_VVR_PRECISIONCOMPENSATOR': getattr(module, 'CD_VVR_PRECISIONCOMPENSATOR'),
                                   'CD_VVR_CENTERVALUE':          getattr(module, 'CD_VVR_CENTERVALUE'),
                                   'CD_VVR_DEFAULT':              getattr(module, 'CD_VVR_DEFAULT'),
                                   'FN_CD_GIC':   getattr(module, 'cd_get_initial_configuration'),
                                   'FN_CD_ISSG':  getattr(module, 'cd_initialize_settings_subpage_generate'),
                                   'FN_CD_ISSS':  getattr(module, 'cd_initialize_settings_subpage_setup'),
                                   'FN_CD_MGTC':  getattr(module, 'cd_match_guios_to_config'),
                                   'FN_CD_LAC':   getattr(module, 'cd_load_analysis_configuration'),
                                   'FN_CD_OSCU':  getattr(module, 'cd_on_settings_content_update'),

                                   'FN_CD_PHU':   getattr(module, 'cd_on_position_highlight_update'),
                                   'FN_CD_PSU':   getattr(module, 'cd_on_position_selection_update'),
                                   'FN_CD_CVE':   getattr(module, 'cd_check_vertical_extremas'),
                                   'FN_CD_DRAW':  getattr(module, 'cd_draw'),
                                   'FN_CD_RMVED': getattr(module, 'cd_remove_expired_drawings'),
                                   'FN_CD_RMVD':  getattr(module, 'cd_remove_drawings'),
                                   'FN_CD_GVMA':  getattr(module, 'cd_get_vertical_magnitude_anchor'),

                                   'FN_CD_OGTU':  getattr(module, 'cd_on_GUI_theme_update'),

                                   'FN_USTAC':    getattr(module, 'cd_update_si_type_analysis_codes'),
                                   'FN_TYPEINIT': getattr(module, 'cd_type_init'),

                                   #PAGE & OBJECT CALLS - AUTOTRADE
                                   'FN_PG_AUTOTRADE_GDAC':  getattr(module, 'pg_autotrade_get_default_analysis_configuration'),
                                   'FN_PG_AUTOTRADE_OSCU':  getattr(module, 'pg_autotrade_on_settings_content_update'),
                                   'FN_PG_AUTOTRADE_CFSPG': getattr(module, 'pg_autotrade_configure_subpage_generate'),
                                   'FN_PG_AUTOTRADE_CFSPS': getattr(module, 'pg_autotrade_configure_subpage_setup'),
                                   'FN_PG_AUTOTRADE_LDAC':  getattr(module, 'pg_autotrade_load_analysis_configuration'),
                                   'FN_PG_AUTOTRADE_FACFG': getattr(module, 'pg_autotrade_format_analysis_configuration_from_guios'),

                                   #PAGE & OBJECT CALLS - SIMULATION RESULT
                                   'FN_PG_SIMULATION_RESULT_CFSPG': getattr(module, 'pg_simulation_result_configure_subpage_generate'),
                                   'FN_PG_SIMULATION_RESULT_CFSPS': getattr(module, 'pg_simulation_result_configure_subpage_setup'),
                                   'FN_PG_SIMULATION_RESULT_LDAC':  getattr(module, 'pg_simulation_result_load_analysis_configuration'),
                                   }

    except Exception as e:
        traceback.print_exc()

ANALYSIS_MITYPES         = tuple(amCode for amCode in ANALYSES if ANALYSES[amCode]['TYPE'] == 'MAIN')
ANALYSIS_SITYPES         = tuple(amCode for amCode in ANALYSES if ANALYSES[amCode]['TYPE'] == 'SUB')
ANALYSIS_GENERATIONORDER = ANALYSIS_MITYPES+ANALYSIS_SITYPES
#Search & Import Analysis Function Files END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



#Analysis -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def analysisGenerator(analysisType, **params):
    return ANALYSES[analysisType]['FN_GENERATE'](**params) if analysisType in ANALYSES else None

def constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(currencyAnalysisConfiguration):
    #[1]: Instances & Initialization
    cap          = dict()
    invalidLines = defaultdict(list)

    #[2]: Analysis Parameters Construction
    for am in ANALYSES.values():
        am_cap, am_ils = am['FN_CONSTRUCT_AP'](currencyAnalysisConfiguration)
        cap.update(am_cap)
        invalidLines.update(am_ils)

    #[3]: Return The Constructed Analysis Parameters & Invalid Lines
    if invalidLines:
        cap = None
    return cap, invalidLines
#Analysis END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





#Analysis Result Linearization --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def linearizeAnalysis(dataRaw, dataAggregated, analysisPairs, timestamp):
    #[1]: Instances
    aux        = auxiliaries
    func_gnitt = aux.getNextIntervalTickTimestamp

    #[2]: Base Data Linearization
    kline     = dataRaw['kline'][timestamp]
    depth     = dataRaw['depth'][timestamp]
    aggTrade  = dataRaw['aggTrade'][timestamp]
    metric    = dataRaw['metric'][timestamp]
    closeTime = func_gnitt(intervalID = constants.KLINTERVAL, timestamp = timestamp, nTicks = 1)-1
    closed = (kline[KLINDEX_CLOSED] and depth[DEPTHINDEX_CLOSED] and aggTrade[ATINDEX_CLOSED] and metric[METRICINDEX_CLOSED])
    aLinearized = {'OPENTIME':  timestamp,
                   'CLOSETIME': closeTime,
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_1m}':  closed,
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_3m}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_3m,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_5m}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_5m,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_15m}': (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_15m, timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_30m}': (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_30m, timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_1h}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_1h,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_2h}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_2h,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_4h}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_4h,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_6h}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_6h,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_8h}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_8h,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_12h}': (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_12h, timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_1d}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_1d,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_3d}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_3d,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_1W}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_1W,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   f'CLOSED_{aux.KLINE_INTERVAL_ID_1M}':  (closed and (func_gnitt(intervalID = aux.KLINE_INTERVAL_ID_1M,  timestamp = timestamp, nTicks = 1)-1 == closeTime)),
                   'KLINE_OPENPRICE':          kline[KLINDEX_OPENPRICE],
                   'KLINE_HIGHPRICE':          kline[KLINDEX_HIGHPRICE],
                   'KLINE_LOWPRICE':           kline[KLINDEX_LOWPRICE],
                   'KLINE_CLOSEPRICE':         kline[KLINDEX_CLOSEPRICE],
                   'KLINE_NTRADES':            kline[KLINDEX_NTRADES],
                   'KLINE_VOLBASE':            kline[KLINDEX_VOLBASE],
                   'KLINE_VOLQUOTE':           kline[KLINDEX_VOLQUOTE],
                   'KLINE_VOLBASETAKERBUY':    kline[KLINDEX_VOLBASETAKERBUY],
                   'KLINE_VOLQUOTETAKERBUY':   kline[KLINDEX_VOLQUOTETAKERBUY],
                   'DEPTH_BIDS5':              depth[DEPTHINDEX_BIDS5],
                   'DEPTH_BIDS4':              depth[DEPTHINDEX_BIDS4],
                   'DEPTH_BIDS3':              depth[DEPTHINDEX_BIDS3],
                   'DEPTH_BIDS2':              depth[DEPTHINDEX_BIDS2],
                   'DEPTH_BIDS1':              depth[DEPTHINDEX_BIDS1],
                   'DEPTH_BIDS0':              depth[DEPTHINDEX_BIDS0],
                   'DEPTH_ASKS0':              depth[DEPTHINDEX_ASKS0],
                   'DEPTH_ASKS1':              depth[DEPTHINDEX_ASKS1],
                   'DEPTH_ASKS2':              depth[DEPTHINDEX_ASKS2],
                   'DEPTH_ASKS3':              depth[DEPTHINDEX_ASKS3],
                   'DEPTH_ASKS4':              depth[DEPTHINDEX_ASKS4],
                   'DEPTH_ASKS5':              depth[DEPTHINDEX_ASKS5],
                   'AGGTRADE_QUANTITYBUY':     aggTrade[ATINDEX_QUANTITYBUY],
                   'AGGTRADE_QUANTITYSELL':    aggTrade[ATINDEX_QUANTITYSELL],
                   'AGGTRADE_NTRADESBUY':      aggTrade[ATINDEX_NTRADESBUY],
                   'AGGTRADE_NTRADESSELL':     aggTrade[ATINDEX_NTRADESSELL],
                   'AGGTRADE_NOTIONALBUY':     aggTrade[ATINDEX_NOTIONALBUY],
                   'AGGTRADE_NOTIONALSELL':    aggTrade[ATINDEX_NOTIONALSELL],
                   'METRIC_OPENINTEREST':      metric[METRICINDEX_OPENINTEREST],
                   'METRIC_OPENINTERESTVALUE': metric[METRICINDEX_OPENINTERESTVALUE],
                   'METRIC_LONGSHORTRATIO':    metric[METRICINDEX_LONGSHORTRATIO],
                   }
    
    #[3]: Analysis Linearization
    for iID, ap_iID in analysisPairs.items():
        dAgg_iID = dataAggregated[iID]
        for amType, aCode in ap_iID:
            aggTS = func_gnitt(intervalID = iID, timestamp = timestamp, nTicks = 0)
            aLinearized_this = ANALYSES[amType]['FN_LINEARIZE'](intervalID     = iID,
                                                                analysisCode   = aCode,
                                                                analysisResult = dAgg_iID[aCode][aggTS])
            aLinearized.update(aLinearized_this)

    #[4]: Result Return
    return aLinearized
#Analysis Result Linearization END ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
