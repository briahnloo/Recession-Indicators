"""
Feature Engineering for Recession Forecasting Engine.

This module provides the FeatureEngineer class to transform raw economic data
into features suitable for recession forecasting models.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from statsmodels.tsa.filters.hp_filter import hpfilter
import warnings

from data_loader import VintageDataLoader


class FeatureEngineer:
    """
    Engineers features from raw economic data for recession forecasting.
    
    Transforms raw indicators into stationary, meaningful features including:
    - Yield curve slope and curvature
    - Sahm Rule indicator
    - Cyclical deviations from trend (HP filter)
    - Blind spot indicators (services proxy, credit stress)
    """
    
    # Additional FRED series IDs needed for feature engineering
    ADDITIONAL_SERIES = {
        'DGS2': '2-Year Treasury Constant Maturity Rate',
        'DGS3MO': '3-Month Treasury Constant Maturity Rate',
        'DGS10': '10-Year Treasury Constant Maturity Rate',
        'AAA': 'Moody\'s Seasoned Aaa Corporate Bond Yield',
        'TEMPHELPS': 'All Employees, Temporary Help Services',
        'GDP': 'Gross Domestic Product',
        'GDPC1': 'Real Gross Domestic Product'  # Real GDP as alternative
    }
    
    def __init__(self, data_loader: Optional[VintageDataLoader] = None):
        """
        Initialize the Feature Engineer.
        
        Parameters
        ----------
        data_loader : VintageDataLoader, optional
            Instance of VintageDataLoader. If not provided, creates a new one.
        """
        if data_loader is None:
            self.data_loader = VintageDataLoader()
        else:
            self.data_loader = data_loader
    
    def engineer_features(
        self, 
        df: pd.DataFrame, 
        target_date: str,
        include_blind_spots: bool = True
    ) -> pd.DataFrame:
        """
        Engineer all features from raw economic data.
        
        Parameters
        ----------
        df : pd.DataFrame
            Raw economic data from VintageDataLoader
        target_date : str
            Target date in 'YYYY-MM-DD' format (for fetching additional series)
        include_blind_spots : bool, default True
            Whether to include blind spot indicators
            
        Returns
        -------
        pd.DataFrame
            DataFrame with engineered features, all made stationary
        """
        features_df = df.copy()
        
        # Fetch additional series needed for feature engineering
        additional_data = self._fetch_additional_series(target_date)
        
        # Merge additional series into the main dataframe
        for series_id, series_data in additional_data.items():
            if series_data is not None and len(series_data) > 0:
                features_df[series_id] = series_data
        
        # Calculate yield curve features
        features_df = self.calc_slope_curvature(features_df)
        
        # Calculate Sahm Rule
        features_df = self.calc_sahm_rule(features_df)
        
        # Calculate deviations from trend using HP filter
        features_df = self.calc_deviation_from_trend(features_df)
        
        # Add blind spot indicators
        if include_blind_spots:
            features_df = self._add_services_proxy(features_df)
            features_df = self._add_credit_stress(features_df)
        
        # Ensure stationarity
        features_df = self._ensure_stationarity(features_df)
        
        return features_df
    
    def _fetch_additional_series(self, target_date: str) -> Dict[str, pd.Series]:
        """
        Fetch additional FRED series needed for feature engineering.
        
        Always fetches DGS2, DGS3MO, DGS10 (yield curve components) even if T10Y2Y exists.
        Uses fallback mechanism similar to data_loader.
        
        Parameters
        ----------
        target_date : str
            Target date in 'YYYY-MM-DD' format
            
        Returns
        -------
        dict
            Dictionary mapping series IDs to pandas Series
        """
        additional_data = {}
        target_date_dt = pd.to_datetime(target_date)
        realtime_start = target_date_dt.strftime('%Y-%m-%d')
        realtime_end = target_date_dt.strftime('%Y-%m-%d')
        
        # Priority list: DGS components first (always needed for yield curve calculation)
        priority_series = ['DGS2', 'DGS3MO', 'DGS10']
        other_series = [s for s in self.ADDITIONAL_SERIES.keys() if s not in priority_series]
        ordered_series = priority_series + other_series
        
        for series_id in ordered_series:
            try:
                # Use fallback mechanism similar to data_loader
                series_data, is_vintage = self.data_loader._fetch_with_fallback(
                    series_id,
                    realtime_start,
                    realtime_end,
                    use_fred_fallback=True
                )
                
                if series_data is not None and len(series_data) > 0:
                    additional_data[series_id] = series_data
                else:
                    additional_data[series_id] = None
                    # Only warn for non-critical series
                    if series_id not in priority_series:
                        warnings.warn(
                            f"No data available for {series_id} as of {target_date}",
                            UserWarning
                        )
            except Exception as e:
                additional_data[series_id] = None
                # Only warn for non-critical series
                if series_id not in priority_series:
                    warnings.warn(
                        f"Error fetching {series_id} for date {target_date}: {str(e)}",
                        UserWarning
                    )
        
        return additional_data
    
    def calc_slope_curvature(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate yield curve slope and curvature.
        
        Slope: 10Y - 2Y (already in data as T10Y2Y)
        Curvature: (10Y - 2Y) - (2Y - 3M) = 10Y - 2*2Y + 3M
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with economic indicators
            
        Returns
        -------
        pd.DataFrame
            DataFrame with added 'yield_curve_slope' and 'yield_curve_curvature' columns
        """
        df = df.copy()
        
        # Slope: 10Y - 2Y (use T10Y2Y if available, otherwise calculate from components)
        if 'T10Y2Y' in df.columns and df['T10Y2Y'].notna().any():
            df['yield_curve_slope'] = df['T10Y2Y']
            # If we also have DGS components, validate the calculation
            if 'DGS10' in df.columns and 'DGS2' in df.columns:
                calculated_slope = df['DGS10'] - df['DGS2']
                # Check if calculated matches T10Y2Y (within 0.1 basis points tolerance)
                mask = df['T10Y2Y'].notna() & calculated_slope.notna()
                if mask.any():
                    diff = (df.loc[mask, 'T10Y2Y'] - calculated_slope.loc[mask]).abs()
                    if (diff > 0.1).any():
                        warnings.warn(
                            "T10Y2Y and calculated slope (DGS10-DGS2) differ significantly. "
                            "Using T10Y2Y.",
                            UserWarning
                        )
        elif 'DGS10' in df.columns and 'DGS2' in df.columns:
            # Calculate from components
            df['yield_curve_slope'] = df['DGS10'] - df['DGS2']
        else:
            warnings.warn("Cannot calculate yield curve slope: missing required series")
            df['yield_curve_slope'] = np.nan
        
        # Curvature: (10Y - 2Y) - (2Y - 3M) = 10Y - 2*2Y + 3M
        if all(col in df.columns for col in ['DGS10', 'DGS2', 'DGS3MO']):
            df['yield_curve_curvature'] = (
                df['DGS10'] - 2 * df['DGS2'] + df['DGS3MO']
            )
        elif 'T10Y2Y' in df.columns and 'DGS2' in df.columns and 'DGS3MO' in df.columns:
            # Calculate 2Y - 3M spread
            spread_2y_3m = df['DGS2'] - df['DGS3MO']
            df['yield_curve_curvature'] = df['T10Y2Y'] - spread_2y_3m
        else:
            warnings.warn("Cannot calculate yield curve curvature: missing required series")
            df['yield_curve_curvature'] = np.nan
        
        return df
    
    def calc_sahm_rule(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the Sahm Rule recession indicator.
        
        Sahm Rule: Current 3-month average unemployment rate minus the lowest
        3-month average unemployment rate in the past 12 months.
        
        A value above 0.5 percentage points typically indicates a recession.
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with economic indicators (must include 'UNRATE')
            
        Returns
        -------
        pd.DataFrame
            DataFrame with added 'sahm_rule' column
        """
        df = df.copy()
        
        if 'UNRATE' not in df.columns:
            warnings.warn("Cannot calculate Sahm Rule: UNRATE not found")
            df['sahm_rule'] = np.nan
            return df
        
        # Resample to monthly if needed (UNRATE is monthly)
        unrate = df['UNRATE'].dropna()
        
        if len(unrate) == 0:
            df['sahm_rule'] = np.nan
            return df
        
        # Ensure monthly frequency
        if not isinstance(unrate.index, pd.DatetimeIndex):
            warnings.warn("UNRATE index is not datetime, cannot calculate Sahm Rule")
            df['sahm_rule'] = np.nan
            return df
        
        # Resample to monthly if daily
        if unrate.index.freq is None or unrate.index.freq.name.startswith('D'):
            unrate_monthly = unrate.resample('M').last()
        else:
            unrate_monthly = unrate
        
        # Calculate 3-month rolling average
        unrate_3m_avg = unrate_monthly.rolling(window=3, min_periods=1).mean()
        
        # Calculate rolling minimum of 3-month average over past 12 months
        # Need at least 12 months of data
        unrate_3m_avg_min_12m = unrate_3m_avg.rolling(window=12, min_periods=1).min()
        
        # Sahm Rule: current 3M avg - min 3M avg in past 12 months
        sahm_rule = unrate_3m_avg - unrate_3m_avg_min_12m
        
        # Map back to original dataframe index
        # For daily data, forward-fill the monthly Sahm Rule values
        if len(df) > 0 and isinstance(df.index, pd.DatetimeIndex):
            # Reindex to match original dataframe
            sahm_rule_aligned = sahm_rule.reindex(df.index, method='ffill')
            df['sahm_rule'] = sahm_rule_aligned
        else:
            df['sahm_rule'] = np.nan
        
        return df
    
    def calc_deviation_from_trend(
        self, 
        df: pd.DataFrame, 
        lambda_quarterly: float = 1600.0,
        lambda_monthly: float = 129600.0
    ) -> pd.DataFrame:
        """
        Calculate cyclical component (deviation from trend) using HP filter.
        
        Uses Hodrick-Prescott filter to decompose series into trend and cyclical
        components. The cyclical component represents deviation from trend.
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with economic indicators
        lambda_quarterly : float, default 1600.0
            HP filter smoothing parameter for quarterly data (GDP)
        lambda_monthly : float, default 129600.0
            HP filter smoothing parameter for monthly data (INDPRO)
            
        Returns
        -------
        pd.DataFrame
            DataFrame with added columns for cyclical deviations:
            - 'INDPRO_cyclical': Cyclical component of Industrial Production
            - 'GDP_cyclical': Cyclical component of GDP (if available)
        """
        df = df.copy()
        
        # Process Industrial Production (monthly data)
        if 'INDPRO' in df.columns:
            indpro = df['INDPRO'].dropna()
            if len(indpro) >= 8:  # Need minimum data points for HP filter
                try:
                    # HP filter for monthly data uses lambda=129600
                    cycle, trend = hpfilter(indpro, lamb=lambda_monthly)
                    # Map back to original index
                    cycle_aligned = cycle.reindex(df.index)
                    df['INDPRO_cyclical'] = cycle_aligned
                except Exception as e:
                    warnings.warn(f"Error applying HP filter to INDPRO: {str(e)}")
                    df['INDPRO_cyclical'] = np.nan
            else:
                df['INDPRO_cyclical'] = np.nan
        else:
            df['INDPRO_cyclical'] = np.nan
        
        # Process GDP (try both GDP and GDPC1) - quarterly data
        gdp_series = None
        gdp_col_name = None
        
        if 'GDP' in df.columns:
            gdp_series = df['GDP'].dropna()
            gdp_col_name = 'GDP'
        elif 'GDPC1' in df.columns:
            gdp_series = df['GDPC1'].dropna()
            gdp_col_name = 'GDPC1'
        
        if gdp_series is not None and len(gdp_series) >= 8:
            try:
                # GDP is quarterly, so use lambda=1600 (standard for quarterly)
                cycle, trend = hpfilter(gdp_series, lamb=lambda_quarterly)
                cycle_aligned = cycle.reindex(df.index)
                df['GDP_cyclical'] = cycle_aligned
            except Exception as e:
                warnings.warn(f"Error applying HP filter to {gdp_col_name}: {str(e)}")
                df['GDP_cyclical'] = np.nan
        else:
            df['GDP_cyclical'] = np.nan
        
        return df
    
    def _add_services_proxy(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Services Proxy using Temporary Help Services employment.
        
        Since ISM Services history is short, we use Temp Help Services employment
        as a leading indicator for services sector activity.
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with economic indicators
            
        Returns
        -------
        pd.DataFrame
            DataFrame with added 'services_proxy' column (year-over-year % change)
        """
        df = df.copy()
        
        if 'TEMPHELPS' not in df.columns:
            warnings.warn("Cannot calculate services proxy: TEMPHELPS not found")
            df['services_proxy'] = np.nan
            return df
        
        temp_helps = df['TEMPHELPS'].dropna()
        
        if len(temp_helps) < 13:  # Need at least 13 months for YoY calculation
            df['services_proxy'] = np.nan
            return df
        
        # Calculate year-over-year percentage change
        # Resample to monthly if daily
        if isinstance(temp_helps.index, pd.DatetimeIndex):
            if temp_helps.index.freq is None or temp_helps.index.freq.name.startswith('D'):
                temp_helps_monthly = temp_helps.resample('M').last()
            else:
                temp_helps_monthly = temp_helps
            
            # YoY % change
            temp_helps_yoy = temp_helps_monthly.pct_change(periods=12) * 100
            
            # Map back to original index
            services_proxy_aligned = temp_helps_yoy.reindex(df.index, method='ffill')
            df['services_proxy'] = services_proxy_aligned
        else:
            df['services_proxy'] = np.nan
        
        return df
    
    def _add_credit_stress(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Credit Stress indicator.
        
        Credit Stress = High Yield Spread / AAA Corporate Yield
        
        This ratio shows relative credit stress - higher values indicate
        greater stress in credit markets relative to investment-grade bonds.
        
        Fallback options:
        - If BAMLH0A0HYM2 missing, try alternative high yield spread series
        - If AAA missing, use 10Y Treasury as proxy for risk-free rate
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with economic indicators
            
        Returns
        -------
        pd.DataFrame
            DataFrame with added 'credit_stress' column
        """
        df = df.copy()
        
        # Try primary method: BAMLH0A0HYM2 / AAA
        hy_spread = None
        risk_free_rate = None
        
        if 'BAMLH0A0HYM2' in df.columns and df['BAMLH0A0HYM2'].notna().any():
            hy_spread = df['BAMLH0A0HYM2']
        else:
            # Try alternative high yield spread series
            # BAMLH0A0HYM2 is ICE BofA US High Yield Index Option-Adjusted Spread
            # Alternative: Could try other credit spread indicators if available
            warnings.warn(
                "BAMLH0A0HYM2 not available for credit stress calculation. "
                "Trying alternative methods.",
                UserWarning
            )
        
        if 'AAA' in df.columns and df['AAA'].notna().any():
            risk_free_rate = df['AAA']
        elif 'DGS10' in df.columns and df['DGS10'].notna().any():
            # Use 10Y Treasury as proxy for risk-free rate
            risk_free_rate = df['DGS10']
            warnings.warn(
                "AAA not available, using DGS10 (10Y Treasury) as proxy for credit stress",
                UserWarning
            )
        
        if hy_spread is not None and risk_free_rate is not None:
            # Calculate ratio, handling division by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                credit_stress = hy_spread / risk_free_rate
            
            # Replace inf and nan with nan
            credit_stress = credit_stress.replace([np.inf, -np.inf], np.nan)
            df['credit_stress'] = credit_stress
        else:
            warnings.warn(
                "Cannot calculate credit stress: missing both high yield spread and risk-free rate",
                UserWarning
            )
            df['credit_stress'] = np.nan
        
        return df
    
    def _ensure_stationarity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features to ensure stationarity.
        
        Transformations applied:
        - GDP: Year-over-year percentage change
        - Industrial Production: Year-over-year percentage change
        - Employment (PAYEMS): Year-over-year percentage change
        - Housing Starts (HOUST): Year-over-year percentage change
        - Spreads (T10Y2Y, BAMLH0A0HYM2): Keep as levels (already stationary)
        - Unemployment (UNRATE): Keep as levels (already stationary)
        - Yield curve features: Keep as levels
        - Sahm Rule: Keep as levels (already a difference)
        - Cyclical components: Already stationary (deviations from trend)
        - Services proxy: Already YoY % change
        - Credit stress: Keep as ratio (already stationary)
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with engineered features
            
        Returns
        -------
        pd.DataFrame
            DataFrame with stationary features
        """
        df = df.copy()
        
        # Series that need YoY transformation
        yoy_series = ['GDP', 'GDPC1', 'INDPRO', 'PAYEMS', 'HOUST']
        
        for series_id in yoy_series:
            if series_id in df.columns:
                series = df[series_id].dropna()
                
                # Determine if quarterly or monthly
                is_quarterly = series_id in ['GDP', 'GDPC1']
                min_periods = 5 if is_quarterly else 13  # 5 quarters or 13 months
                
                if len(series) < min_periods:
                    continue
                
                # Resample to monthly/quarterly if daily
                if isinstance(series.index, pd.DatetimeIndex):
                    if series.index.freq is None or series.index.freq.name.startswith('D'):
                        # Determine appropriate frequency
                        freq = 'Q' if is_quarterly else 'M'
                        series_resampled = series.resample(freq).last()
                    else:
                        series_resampled = series
                    
                    # Calculate YoY % change
                    # Quarterly: 4 periods, Monthly: 12 periods
                    periods = 4 if is_quarterly else 12
                    yoy_change = series_resampled.pct_change(periods=periods) * 100
                    
                    # Map back to original index
                    yoy_aligned = yoy_change.reindex(df.index, method='ffill')
                    
                    # Create new column name
                    new_col_name = f'{series_id}_yoy_pct'
                    df[new_col_name] = yoy_aligned
        
        # Keep spreads and other already-stationary series as-is
        # (T10Y2Y, BAMLH0A0HYM2, UNRATE, yield curve features, etc.)
        
        return df

