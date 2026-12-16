import os
import importlib

#Search Target Exposure Factor Function File
path_PROJECT      = os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
path_tefFunctions = os.path.join(path_PROJECT, 'sys', 'data', 'common', 'trading_strategies', 'tef', 'functions')
files_teffunctions = os.listdir(path_tefFunctions)

#Import Target Exposure Factor Function Files
TEFFUNCTIONS_GET_TEF     = dict()
TEFFUNCTIONS_DESCRIPTORS = dict()
TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES = dict()
for name_file in files_teffunctions:
    if name_file.startswith('teff_') and name_file.endswith('.py'):
        name_module   = name_file[:-3]
        name_function = name_file[5:-3]
        try:
            module = importlib.import_module(f"data.common.trading_strategies.tef.functions.{name_module}")
            func = getattr(module, 'getTEF')
            desc = getattr(module, 'DESCRIPTOR')
            TEFFUNCTIONS_GET_TEF[name_function]     = func
            TEFFUNCTIONS_DESCRIPTORS[name_function] = desc
            TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES[name_function] = getattr(module, 'ANALYSIS_HISTORY_SIZE', None)
        except Exception as e:
            print(e)
