"""
Configuration file for Recession Forecasting Engine.
Store your FRED API key here or set it as an environment variable.
"""

import os

# FRED API Key - Set this as an environment variable FRED_API_KEY or replace with your key
FRED_API_KEY = os.getenv('FRED_API_KEY', 'REMOVED_FRED_KEY')

# Core Economic Indicators for recession forecasting
# These are the series IDs used in FRED/ALFRED
CORE_INDICATORS = {
    'T10Y2Y': {
        'name': '10-Year Treasury Minus 2-Year Treasury Constant Maturity',
        'description': 'Yield Curve - Inverted yield curve is a recession indicator'
    },
    'UNRATE': {
        'name': 'Unemployment Rate',
        'description': 'Rising unemployment indicates economic distress'
    },
    'INDPRO': {
        'name': 'Industrial Production Index',
        'description': 'Measures output of manufacturing, mining, and utilities'
    },
    'PAYEMS': {
        'name': 'All Employees, Total Nonfarm',
        'description': 'Nonfarm Payrolls - Employment level indicator'
    },
    'HOUST': {
        'name': 'Housing Starts: Total New Privately Owned Housing Units Started',
        'description': 'Housing market indicator - leading economic indicator'
    },
    'BAMLH0A0HYM2': {
        'name': 'ICE BofA US High Yield Index Option-Adjusted Spread',
        'description': 'High Yield Spreads - Credit risk indicator'
    }
}

# Get list of indicator IDs
INDICATOR_IDS = list(CORE_INDICATORS.keys())

