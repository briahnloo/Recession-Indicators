"""
Recession Forecasting Engine

A Python package for forecasting recessions using vintage economic data
from FRED's ALFRED database.
"""

from .data_loader import VintageDataLoader
from .features import FeatureEngineer
from .models import EnsembleRecessionModel
from .backtest import BacktestEngine
from .config import CORE_INDICATORS, INDICATOR_IDS, FRED_API_KEY

__version__ = '0.1.0'
__all__ = [
    'VintageDataLoader', 
    'FeatureEngineer',
    'EnsembleRecessionModel',
    'BacktestEngine',
    'CORE_INDICATORS', 
    'INDICATOR_IDS', 
    'FRED_API_KEY'
]

