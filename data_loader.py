"""
Vintage Data Loader for Recession Forecasting Engine.

This module provides functionality to fetch historical economic data as it was
known at specific points in time, using FRED's ALFRED (Archival Federal Reserve
Economic Data) database.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List
from fredapi import Fred
import warnings

from config import FRED_API_KEY, CORE_INDICATORS, INDICATOR_IDS


class VintageDataLoader:
    """
    Loads economic data as it was known at specific historical dates.
    
    Uses FRED's ALFRED database to fetch vintage data, handling the "ragged edge"
    problem where different indicators are released at different times.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Vintage Data Loader.
        
        Parameters
        ----------
        api_key : str, optional
            FRED API key. If not provided, uses FRED_API_KEY from config.py
        """
        self.api_key = api_key or FRED_API_KEY
        if self.api_key == 'YOUR_FRED_API_KEY_HERE':
            raise ValueError(
                "Please set your FRED API key in config.py or pass it to VintageDataLoader"
            )
        
        self.fred = Fred(api_key=self.api_key)
        self.indicators = CORE_INDICATORS
        self.indicator_ids = INDICATOR_IDS
        
    def get_data_as_of_date(
        self, 
        date: str, 
        forward_fill_days: int = 90,
        handle_ragged_edge: bool = True,
        use_fred_fallback: bool = True
    ) -> pd.DataFrame:
        """
        Fetch economic data as it was known on a specific historical date.
        
        Uses ALFRED's realtime_start and realtime_end parameters to get the
        exact vintage of data available on that date.
        
        Parameters
        ----------
        date : str
            Target date in 'YYYY-MM-DD' format
        forward_fill_days : int, default 90
            Maximum number of days to forward-fill missing values for ragged edge
        handle_ragged_edge : bool, default True
            If True, forward-fills missing values within forward_fill_days window
        use_fred_fallback : bool, default True
            If True, fallback to regular FRED (non-vintage) when ALFRED data unavailable
            
        Returns
        -------
        pd.DataFrame
            DataFrame with columns for each indicator, indexed by observation date.
            Values represent what was known on the target date.
        """
        target_date = pd.to_datetime(date)
        realtime_start = target_date.strftime('%Y-%m-%d')
        realtime_end = target_date.strftime('%Y-%m-%d')
        
        data_dict = {}
        data_source_info = {}  # Track which source was used (ALFRED vs FRED)
        
        for indicator_id in self.indicator_ids:
            series_data, is_vintage = self._fetch_with_fallback(
                indicator_id,
                realtime_start,
                realtime_end,
                use_fred_fallback
            )
            
            if series_data is not None and len(series_data) > 0:
                data_dict[indicator_id] = series_data
                data_source_info[indicator_id] = 'ALFRED' if is_vintage else 'FRED'
            else:
                # If no data available, create empty series
                data_dict[indicator_id] = pd.Series(dtype=float, name=indicator_id)
                data_source_info[indicator_id] = None
                warnings.warn(
                    f"No data available for {indicator_id} as of {date}",
                    UserWarning
                )
        
        # Store data source info for transparency
        self.last_data_sources = data_source_info
        
        # Combine all series into a DataFrame
        df = pd.DataFrame(data_dict)
        
        # Sort by date
        df = df.sort_index()
        
        # Handle ragged edge problem
        if handle_ragged_edge:
            df = self._handle_ragged_edge(df, target_date, forward_fill_days)
        
        # Add metadata columns
        df.index.name = 'date'
        
        return df
    
    def _handle_ragged_edge(
        self, 
        df: pd.DataFrame, 
        target_date: pd.Timestamp,
        max_forward_fill_days: int
    ) -> pd.DataFrame:
        """
        Handle the ragged edge problem by forward-filling missing values.
        
        The ragged edge occurs because different indicators are released at
        different times. For example, market data (like yield curves) is
        available daily, while employment data is released monthly with a lag.
        
        This method forward-fills values only within a reasonable window
        (max_forward_fill_days) to simulate what would have been available
        in real-time forecasting.
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with vintage data
        target_date : pd.Timestamp
            The date as of which we're fetching data
        max_forward_fill_days : int
            Maximum days to forward-fill (e.g., 90 days)
            
        Returns
        -------
        pd.DataFrame
            DataFrame with forward-filled values where appropriate
        """
        # Create a date range up to the target date
        date_range = pd.date_range(
            start=df.index.min() if len(df) > 0 else target_date - timedelta(days=365*2),
            end=target_date,
            freq='D'
        )
        
        # Reindex to include all dates
        df_reindexed = df.reindex(date_range)
        
        # Forward fill each column, but only within the max_forward_fill_days window
        for col in df_reindexed.columns:
            series = df_reindexed[col]
            
            # Find the last non-null value
            last_valid_idx = series.last_valid_index()
            
            if last_valid_idx is not None:
                # Calculate days since last valid observation
                days_since_last = (target_date - last_valid_idx).days
                
                # Only forward-fill if within the window
                if days_since_last <= max_forward_fill_days:
                    # Forward fill from last valid value to target date
                    mask = (df_reindexed.index >= last_valid_idx) & (df_reindexed.index <= target_date)
                    df_reindexed.loc[mask, col] = df_reindexed.loc[mask, col].ffill()
        
        return df_reindexed
    
    def get_snapshot(self, date: str, **kwargs) -> pd.DataFrame:
        """
        Convenience method to get a data snapshot as of a specific date.
        
        This is an alias for get_data_as_of_date() for easier usage.
        
        Parameters
        ----------
        date : str
            Target date in 'YYYY-MM-DD' format
        **kwargs
            Additional arguments passed to get_data_as_of_date()
            
        Returns
        -------
        pd.DataFrame
            DataFrame with economic indicators as they were known on the target date
            
        Example
        -------
        >>> loader = VintageDataLoader()
        >>> snapshot = loader.get_snapshot("2008-09-15")
        >>> print(snapshot.head())
        """
        return self.get_data_as_of_date(date, **kwargs)
    
    def get_latest_available_date(self, indicator_id: str) -> Optional[pd.Timestamp]:
        """
        Get the latest date for which data is available for a given indicator.
        
        Parameters
        ----------
        indicator_id : str
            FRED series ID
            
        Returns
        -------
        pd.Timestamp or None
            Latest available date, or None if no data found
        """
        try:
            # Get current vintage (most recent data)
            series = self.fred.get_series(indicator_id)
            if series is not None and len(series) > 0:
                return series.index.max()
        except Exception as e:
            warnings.warn(f"Error fetching latest date for {indicator_id}: {str(e)}")
        
        return None
    
    def _fetch_with_fallback(
        self,
        indicator_id: str,
        realtime_start: str,
        realtime_end: str,
        use_fred_fallback: bool = True
    ) -> tuple:
        """
        Fetch series data with fallback from ALFRED to FRED.
        
        Tries ALFRED first (vintage data), then falls back to regular FRED
        if ALFRED data is unavailable.
        
        Parameters
        ----------
        indicator_id : str
            FRED series ID
        realtime_start : str
            Start date for ALFRED vintage data
        realtime_end : str
            End date for ALFRED vintage data
        use_fred_fallback : bool
            Whether to fallback to FRED when ALFRED fails
            
        Returns
        -------
        tuple
            (series_data, is_vintage: bool)
            series_data: pandas Series or None
            is_vintage: True if from ALFRED, False if from FRED
        """
        # Try ALFRED first (vintage data)
        try:
            series_data = self.fred.get_series(
                indicator_id,
                realtime_start=realtime_start,
                realtime_end=realtime_end
            )
            
            if series_data is not None and len(series_data) > 0:
                return series_data, True  # Successfully got vintage data
                
        except Exception as e:
            error_msg = str(e)
            # Check if this is an ALFRED-specific error
            is_alfred_error = (
                "does not exist in ALFRED" in error_msg or
                "Bad Request" in error_msg and "ALFRED" in error_msg
            )
            
            if is_alfred_error and use_fred_fallback:
                # Try regular FRED (non-vintage) as fallback
                try:
                    series_data = self.fred.get_series(indicator_id)
                    if series_data is not None and len(series_data) > 0:
                        # Filter to data available up to realtime_end
                        end_date = pd.to_datetime(realtime_end)
                        series_data = series_data[series_data.index <= end_date]
                        if len(series_data) > 0:
                            warnings.warn(
                                f"Using FRED (non-vintage) data for {indicator_id} "
                                f"as ALFRED data unavailable",
                                UserWarning
                            )
                            return series_data, False  # FRED fallback
                except Exception as fred_error:
                    warnings.warn(
                        f"Both ALFRED and FRED failed for {indicator_id}: "
                        f"ALFRED: {error_msg}, FRED: {str(fred_error)}",
                        UserWarning
                    )
            else:
                # Not an ALFRED-specific error or fallback disabled
                warnings.warn(
                    f"Error fetching {indicator_id} from ALFRED: {error_msg}",
                    UserWarning
                )
        
        return None, False
    
    def get_indicator_info(self, indicator_id: str) -> Dict:
        """
        Get metadata for a specific indicator.
        
        Parameters
        ----------
        indicator_id : str
            FRED series ID
            
        Returns
        -------
        dict
            Dictionary with indicator metadata
        """
        if indicator_id in self.indicators:
            return self.indicators[indicator_id]
        else:
            return {'name': 'Unknown', 'description': 'Indicator not in core set'}

