"""
Modeling Core for Recession Forecasting Engine.

This module provides the EnsembleRecessionModel class that combines three distinct
sub-models to forecast recession risk.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta
import warnings

from sklearn.linear_model import LogisticRegression
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from data_loader import VintageDataLoader
from features import FeatureEngineer


class EnsembleRecessionModel:
    """
    Ensemble model combining three sub-models for recession forecasting:
    
    1. The Economist: Heuristic-based rules
    2. The Statistician: Logistic Regression
    3. The Regime Filter: Markov Switching Model on inflation
    """
    
    def __init__(
        self, 
        data_loader: Optional[VintageDataLoader] = None,
        feature_engineer: Optional[FeatureEngineer] = None
    ):
        """
        Initialize the Ensemble Recession Model.
        
        Parameters
        ----------
        data_loader : VintageDataLoader, optional
            Instance of VintageDataLoader. If not provided, creates a new one.
        feature_engineer : FeatureEngineer, optional
            Instance of FeatureEngineer. If not provided, creates a new one.
        """
        if data_loader is None:
            self.data_loader = VintageDataLoader()
        else:
            self.data_loader = data_loader
        
        if feature_engineer is None:
            self.feature_engineer = FeatureEngineer(self.data_loader)
        else:
            self.feature_engineer = feature_engineer
        
        # Sub-models
        self.logistic_model = None  # Sub-Model B
        self.markov_model = None    # Sub-Model C
        self.markov_regime = None   # Current regime from Markov model
        
        # Training data
        self.training_features = None
        self.training_target = None
        self.is_trained = False
    
    def train(
        self, 
        start_date: str = "1970-01-01",
        end_date: Optional[str] = None,
        target_date: Optional[str] = None,
        use_monthly_data: bool = True
    ):
        """
        Train the ensemble model on historical data.
        
        Parameters
        ----------
        start_date : str, default "1970-01-01"
            Start date for training data
        end_date : str, optional
            End date for training data. If None, uses current date.
        target_date : str, optional
            If provided, uses vintage data as of this date for training
        use_monthly_data : bool, default True
            If True, resample to monthly frequency for increased sample size.
            GDP cyclical is still quarterly but interpolated to monthly.
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        # Use target_date if provided, otherwise use end_date
        vintage_date = target_date or end_date
        
        print(f"Training ensemble model on data from {start_date} to {end_date}")
        print(f"Using vintage data as of: {vintage_date}")
        print(f"Using monthly data aggregation: {use_monthly_data}")
        
        # Fetch USREC (NBER recession indicator) for training target
        print("Fetching USREC (NBER recession indicator)...")
        usrec = self._fetch_usrec(vintage_date, start_date, end_date)
        
        if usrec is None or len(usrec) == 0:
            raise ValueError("Could not fetch USREC data for training")
        
        # Resample USREC to monthly if requested
        if use_monthly_data:
            # USREC is monthly, but ensure it's on month-end
            try:
                usrec = usrec.resample('ME').last()  # pandas >= 2.2.0
            except ValueError:
                usrec = usrec.resample('M').last()  # fallback for older pandas
        
        # Fetch CPI for Markov switching model
        print("Fetching CPI data for regime detection...")
        cpi = self._fetch_cpi(vintage_date, start_date, end_date)
        
        if cpi is None or len(cpi) == 0:
            warnings.warn("Could not fetch CPI data, Markov switching model will not be trained")
        
        # Get features for training period
        print("Fetching and engineering features...")
        features_df = self._get_training_features(
            start_date, 
            end_date, 
            vintage_date,
            use_monthly_data=use_monthly_data
        )
        
        # Align all data to common index
        common_index = features_df.index.intersection(usrec.index)
        if len(common_index) == 0:
            raise ValueError("No overlapping dates between features and USREC")
        
        features_aligned = features_df.loc[common_index]
        usrec_aligned = usrec.loc[common_index]
        
        # Store training data
        self.training_features = features_aligned
        self.training_target = usrec_aligned
        
        # Train Sub-Model B (Logistic Regression)
        print("Training Sub-Model B (Logistic Regression)...")
        self._train_logistic_regression(features_aligned, usrec_aligned)
        
        # Train Sub-Model C (Markov Switching)
        if cpi is not None:
            print("Training Sub-Model C (Markov Switching Model)...")
            cpi_aligned = cpi.reindex(common_index, method='ffill')
            self._train_markov_switching(cpi_aligned)
        
        self.is_trained = True
        print("Training complete!")
    
    def _fetch_usrec(
        self, 
        vintage_date: str, 
        start_date: str, 
        end_date: str
    ) -> Optional[pd.Series]:
        """
        Fetch USREC (NBER recession indicator) from FRED.
        
        Parameters
        ----------
        vintage_date : str
            Vintage date for ALFRED data
        start_date : str
            Start date for data
        end_date : str
            End date for data
            
        Returns
        -------
        pd.Series or None
            USREC series (1 = recession, 0 = expansion)
        """
        try:
            target_date_dt = pd.to_datetime(vintage_date)
            realtime_start = target_date_dt.strftime('%Y-%m-%d')
            realtime_end = target_date_dt.strftime('%Y-%m-%d')
            
            usrec = self.data_loader.fred.get_series(
                'USREC',
                observation_start=start_date,
                observation_end=end_date,
                realtime_start=realtime_start,
                realtime_end=realtime_end
            )
            
            return usrec
        except Exception as e:
            warnings.warn(f"Error fetching USREC: {str(e)}")
            return None
    
    def _fetch_cpi(
        self, 
        vintage_date: str, 
        start_date: str, 
        end_date: str
    ) -> Optional[pd.Series]:
        """
        Fetch CPI (Consumer Price Index) from FRED.
        
        Parameters
        ----------
        vintage_date : str
            Vintage date for ALFRED data
        start_date : str
            Start date for data
        end_date : str
            End date for data
            
        Returns
        -------
        pd.Series or None
            CPI series (will be converted to inflation rate)
        """
        try:
            target_date_dt = pd.to_datetime(vintage_date)
            realtime_start = target_date_dt.strftime('%Y-%m-%d')
            realtime_end = target_date_dt.strftime('%Y-%m-%d')
            
            # Use CPIAUCSL (Consumer Price Index for All Urban Consumers)
            cpi = self.data_loader.fred.get_series(
                'CPIAUCSL',
                observation_start=start_date,
                observation_end=end_date,
                realtime_start=realtime_start,
                realtime_end=realtime_end
            )
            
            if cpi is not None and len(cpi) > 0:
                # Convert to year-over-year inflation rate
                cpi_yoy = cpi.pct_change(periods=12) * 100
                return cpi_yoy
            
            return None
        except Exception as e:
            warnings.warn(f"Error fetching CPI: {str(e)}")
            return None
    
    def _get_training_features(
        self, 
        start_date: str, 
        end_date: str, 
        vintage_date: str,
        use_monthly_data: bool = True
    ) -> pd.DataFrame:
        """
        Get engineered features for training period.
        
        Parameters
        ----------
        start_date : str
            Start date
        end_date : str
            End date
        vintage_date : str
            Vintage date for data
        use_monthly_data : bool, default True
            If True, resample to monthly frequency for increased sample size.
            GDP cyclical is quarterly but interpolated to monthly.
            
        Returns
        -------
        pd.DataFrame
            Engineered features (monthly if use_monthly_data=True, else original frequency)
        """
        # Get raw data snapshot
        raw_data = self.data_loader.get_snapshot(vintage_date)
        
        # Filter to training period
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        raw_data_filtered = raw_data[
            (raw_data.index >= start_dt) & (raw_data.index <= end_dt)
        ]
        
        # Engineer features
        features = self.feature_engineer.engineer_features(
            raw_data_filtered, 
            vintage_date
        )
        
        # Resample to monthly if requested
        if use_monthly_data:
            # Resample all features to monthly (month-end)
            # For quarterly data like GDP, forward-fill to monthly
            # Use 'M' for compatibility, pandas will use month-end
            try:
                features_monthly = features.resample('ME').last()  # pandas >= 2.2.0
            except ValueError:
                features_monthly = features.resample('M').last()  # fallback for older pandas
            
            # Forward-fill quarterly features (GDP_cyclical) to monthly
            # This preserves the quarterly signal while allowing monthly alignment
            quarterly_features = ['GDP_cyclical', 'GDP', 'GDPC1']
            for feat in quarterly_features:
                if feat in features_monthly.columns:
                    # Forward-fill quarterly values to monthly
                    features_monthly[feat] = features_monthly[feat].ffill(limit=2)
            
            features = features_monthly
        
        return features
    
    def _train_logistic_regression(
        self, 
        features: pd.DataFrame, 
        target: pd.Series
    ):
        """
        Train Sub-Model B (Logistic Regression).
        
        Uses tiered feature selection and mean imputation for robustness.
        
        Parameters
        ----------
        features : pd.DataFrame
            Engineered features
        target : pd.Series
            USREC target (1 = recession, 0 = expansion)
        """
        # Tiered feature list: Tier 1 (always needed), Tier 2 (preferred), Tier 3 (optional)
        tier_1_features = [
            'UNRATE',
            'sahm_rule',
            'INDPRO_cyclical'
        ]
        
        tier_2_features = [
            'yield_curve_slope',
            'yield_curve_curvature',
            'GDP_cyclical'
        ]
        
        tier_3_features = [
            'services_proxy',
            'credit_stress',
            'BAMLH0A0HYM2'
        ]
        
        # Add YoY features to tier 2
        yoy_cols = [col for col in features.columns if '_yoy_pct' in col]
        tier_2_features.extend(yoy_cols)
        
        # Select features by tier, ensuring we have at least Tier 1 features
        selected_features = []
        
        # Always try to get Tier 1 features
        tier_1_available = [f for f in tier_1_features if f in features.columns]
        if len(tier_1_available) < 2:  # Require at least 2 Tier 1 features
            raise ValueError(
                f"Insufficient Tier 1 features available. "
                f"Required: {tier_1_features}, Available: {tier_1_available}"
            )
        selected_features.extend(tier_1_available)
        
        # Add Tier 2 features if available
        tier_2_available = [f for f in tier_2_features if f in features.columns]
        selected_features.extend(tier_2_available)
        
        # Add Tier 3 features if available
        tier_3_available = [f for f in tier_3_features if f in features.columns]
        selected_features.extend(tier_3_available)
        
        # Require at least 5 features total
        if len(selected_features) < 5:
            warnings.warn(
                f"Only {len(selected_features)} features available. "
                f"Recommended minimum is 5.",
                UserWarning
            )
        
        # Prepare data with mean imputation
        X = features[selected_features].copy()
        y = target.reindex(X.index)
        
        # Calculate mean values for imputation (from available data)
        feature_means = X.mean()
        self.training_feature_means = feature_means.to_dict()
        
        # Impute missing values with means
        X = X.fillna(feature_means)
        
        # Remove rows where target is missing
        valid_mask = ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        if len(X) == 0:
            raise ValueError("No valid training samples after processing")
        
        # Train logistic regression with balanced class weights
        self.logistic_model = LogisticRegression(
            class_weight='balanced',
            random_state=42,
            max_iter=1000
        )
        
        self.logistic_model.fit(X, y)
        self.logistic_features = selected_features
        
        # Store feature availability metadata
        self.feature_tiers = {
            'tier_1': tier_1_available,
            'tier_2': tier_2_available,
            'tier_3': tier_3_available
        }
        
        print(f"  Trained on {len(X)} samples with {y.sum()} recession periods")
        print(f"  Features used: {len(selected_features)} (Tier 1: {len(tier_1_available)}, "
              f"Tier 2: {len(tier_2_available)}, Tier 3: {len(tier_3_available)})")
    
    def _train_markov_switching(self, cpi_inflation: pd.Series):
        """
        Train Sub-Model C (Markov Switching Model on CPI inflation).
        
        Parameters
        ----------
        cpi_inflation : pd.Series
            Year-over-year CPI inflation rate
        """
        # Remove NaN values
        cpi_clean = cpi_inflation.dropna()
        
        if len(cpi_clean) < 20:  # Need minimum observations
            warnings.warn("Insufficient CPI data for Markov switching model")
            return
        
        try:
            # Fit Markov Autoregression with 2 regimes
            # k_regimes=2: Low Volatility/Inflation vs High Volatility/Inflation
            self.markov_model = MarkovAutoregression(
                cpi_clean,
                k_regimes=2,
                order=1,  # AR(1)
                switching_ar=True
            )
            
            self.markov_model = self.markov_model.fit()
            
            # Get current regime probabilities
            try:
                regime_probs = self.markov_model.smoothed_marginal_probabilities
            except AttributeError:
                # Try alternative attribute name
                regime_probs = getattr(self.markov_model, 'smoothed_marginal_probabilities', None)
            
            # Determine which regime is "High Volatility"
            # Typically, regime with higher variance is high volatility
            try:
                # Try to get regime variances from the model
                if hasattr(self.markov_model, 'regime_variances'):
                    regime_vars = self.markov_model.regime_variances
                    high_vol_regime = np.argmax(regime_vars)
                elif hasattr(self.markov_model, 'sigma2'):
                    # Alternative: use sigma2 (variance) from model
                    sigma2 = self.markov_model.sigma2
                    if isinstance(sigma2, (list, np.ndarray)) and len(sigma2) >= 2:
                        high_vol_regime = np.argmax(sigma2)
                    else:
                        # Fallback: use regime with higher mean inflation
                        regime_means = getattr(self.markov_model, 'regime_means', [0, 0])
                        high_vol_regime = np.argmax(np.abs(regime_means))
                else:
                    # Fallback: use regime with higher mean inflation
                    regime_means = getattr(self.markov_model, 'regime_means', [0, 0])
                    high_vol_regime = np.argmax(np.abs(regime_means))
            except Exception as e:
                warnings.warn(f"Could not determine high volatility regime: {str(e)}")
                high_vol_regime = 1  # Default to regime 1
            
            self.high_vol_regime = high_vol_regime
            
            print(f"  Markov model trained: High volatility regime = {high_vol_regime}")
            
        except Exception as e:
            warnings.warn(f"Error training Markov switching model: {str(e)}")
            self.markov_model = None
    
    def predict(self, date: str) -> Dict:
        """
        Predict recession risk for a specific date.
        
        Parameters
        ----------
        date : str
            Target date in 'YYYY-MM-DD' format
            
        Returns
        -------
        dict
            Dictionary containing:
            - 'model_a_risk': Risk score from Sub-Model A (0-100)
            - 'model_b_risk': Risk score from Sub-Model B (0-100)
            - 'model_c_adjustment': Adjustment factor from Sub-Model C
            - 'composite_risk_score': Final aggregated risk score (0-100)
            - 'regime': Current regime from Markov model ('Low Volatility' or 'High Volatility')
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Get features for the target date
        raw_data = self.data_loader.get_snapshot(date)
        features = self.feature_engineer.engineer_features(raw_data, date)
        
        # Get the most recent available data point
        features_recent = features.iloc[-1:].copy()
        
        # Check feature availability
        available_features = features_recent.columns[features_recent.notna().any()].tolist()
        missing_features = []
        
        # Check Tier 1 features (critical)
        if hasattr(self, 'feature_tiers'):
            tier_1_required = ['UNRATE', 'sahm_rule', 'INDPRO_cyclical']
            tier_1_missing = [f for f in tier_1_required if f not in available_features]
            if tier_1_missing:
                warnings.warn(
                    f"Critical features (Tier 1) missing: {tier_1_missing}. "
                    f"Prediction confidence may be reduced.",
                    UserWarning
                )
                missing_features.extend(tier_1_missing)
        
        # Check logistic regression features
        if hasattr(self, 'logistic_features'):
            logistic_missing = [f for f in self.logistic_features if f not in available_features]
            if logistic_missing:
                missing_features.extend(logistic_missing)
        
        # Calculate confidence based on feature availability
        confidence = 'high'
        if hasattr(self, 'logistic_features'):
            missing_ratio = len(set(missing_features) & set(self.logistic_features)) / len(self.logistic_features)
            if missing_ratio > 0.5:
                confidence = 'low'
            elif missing_ratio > 0.2:
                confidence = 'medium'
        
        # Sub-Model A: The Economist (Heuristic-based)
        model_a_risk = self._predict_economist(features_recent)
        
        # Sub-Model B: The Statistician (Logistic Regression)
        model_b_risk = self._predict_statistician(features_recent)
        
        # Sub-Model C: The Regime Filter (Markov Switching)
        model_c_adjustment, regime = self._predict_regime_filter(date)
        
        # Aggregate all three models
        composite_risk = self._aggregate_models(
            model_a_risk, 
            model_b_risk, 
            model_c_adjustment
        )
        
        return {
            'model_a_risk': model_a_risk,
            'model_b_risk': model_b_risk,
            'model_c_adjustment': model_c_adjustment,
            'composite_risk_score': composite_risk,
            'regime': regime,
            'date': date,
            'confidence': confidence,
            'missing_features': list(set(missing_features))
        }
    
    def _predict_economist(self, features: pd.DataFrame) -> float:
        """
        Sub-Model A: The Economist (Heuristic-based rules).
        
        Rules (with fallbacks):
        - If Yield Curve < 0 AND Sahm Rule > 0.5, Risk = 90%
        - Else if Yield Curve < 0 OR Sahm Rule > 0.5, Risk = 50%
        - Else if only Sahm Rule > 0.5 (yield curve missing), Risk = 50%
        - Else if only yield curve curvature < -0.5 (slope missing), Risk = 40%
        - Else, Risk = 0%
        
        Parameters
        ----------
        features : pd.DataFrame
            Engineered features (single row)
            
        Returns
        -------
        float
            Risk score (0-100)
        """
        # Get yield curve slope, curvature, and Sahm Rule
        yield_curve = features.get('yield_curve_slope', pd.Series([np.nan])).iloc[0]
        yield_curvature = features.get('yield_curve_curvature', pd.Series([np.nan])).iloc[0]
        sahm_rule = features.get('sahm_rule', pd.Series([np.nan])).iloc[0]
        
        # Check availability
        has_yield_curve = not pd.isna(yield_curve)
        has_yield_curvature = not pd.isna(yield_curvature)
        has_sahm_rule = not pd.isna(sahm_rule)
        
        # If both yield curve and sahm rule are missing, return 0%
        if not has_yield_curve and not has_sahm_rule:
            return 0.0
        
        # Apply rules with fallbacks
        yield_curve_negative = has_yield_curve and yield_curve < 0
        sahm_above_threshold = has_sahm_rule and sahm_rule > 0.5
        curvature_negative = has_yield_curvature and yield_curvature < -0.5
        
        # Full rule: both conditions
        if yield_curve_negative and sahm_above_threshold:
            return 90.0
        
        # Partial rules: one condition
        elif yield_curve_negative or sahm_above_threshold:
            return 50.0
        
        # Fallback: only sahm rule available
        elif sahm_above_threshold:
            return 50.0
        
        # Fallback: only curvature available (slope missing)
        elif curvature_negative:
            return 40.0
        
        else:
            return 0.0
    
    def _predict_statistician(self, features: pd.DataFrame) -> float:
        """
        Sub-Model B: The Statistician (Logistic Regression).
        
        Uses mean imputation from training data for missing features.
        
        Parameters
        ----------
        features : pd.DataFrame
            Engineered features (single row)
            
        Returns
        -------
        float
            Risk score (0-100), probability of recession * 100
        """
        if self.logistic_model is None:
            warnings.warn("Logistic regression model not trained, returning 0% risk")
            return 0.0
        
        # Select features used in training
        X = features[self.logistic_features].copy() if hasattr(self, 'logistic_features') else pd.DataFrame()
        
        # Check if we have all required features
        missing_features = set(self.logistic_features) - set(X.columns)
        
        # Use mean imputation from training data
        if missing_features and hasattr(self, 'training_feature_means'):
            for feat in missing_features:
                if feat in self.training_feature_means:
                    X[feat] = self.training_feature_means[feat]
                else:
                    X[feat] = 0.0  # Fallback if mean not available
            warnings.warn(
                f"Missing features for logistic regression: {missing_features}. "
                f"Using mean imputation from training data.",
                UserWarning
            )
        
        # Fill any remaining NaN values with means
        if hasattr(self, 'training_feature_means'):
            X = X.fillna(pd.Series(self.training_feature_means))
        else:
            X = X.fillna(0.0)
        
        # Ensure correct order and all features present
        X = X[self.logistic_features]
        
        # Predict probability
        try:
            prob_recession = self.logistic_model.predict_proba(X)[0, 1]
            return prob_recession * 100.0
        except Exception as e:
            warnings.warn(f"Error in logistic regression prediction: {str(e)}")
            return 0.0
    
    def _predict_regime_filter(self, date: str) -> Tuple[float, str]:
        """
        Sub-Model C: The Regime Filter (Markov Switching).
        
        Identifies current inflation regime and adjusts risk accordingly.
        
        Parameters
        ----------
        date : str
            Target date
            
        Returns
        -------
        tuple
            (adjustment_factor, regime_name)
            adjustment_factor: Multiplier for risk (1.0 = no adjustment)
            regime_name: 'Low Volatility' or 'High Volatility'
        """
        if self.markov_model is None:
            return 1.0, 'Unknown'
        
        try:
            # Fetch CPI data up to target date
            cpi = self._fetch_cpi(date, "1970-01-01", date)
            
            if cpi is None or len(cpi) == 0:
                return 1.0, 'Unknown'
            
            # Get most recent inflation value
            cpi_recent = cpi.dropna()
            if len(cpi_recent) == 0:
                return 1.0, 'Unknown'
            
            # Get smoothed probabilities for the most recent period
            # We need to refit or use the last known regime
            # For simplicity, use the regime probabilities from training
            # In production, you'd want to update the model with new data
            
            # Get the most recent regime probability
            try:
                regime_probs = getattr(self.markov_model, 'smoothed_marginal_probabilities', None)
                if regime_probs is not None and len(regime_probs) > 0:
                    # Handle both DataFrame and array formats
                    if isinstance(regime_probs, pd.DataFrame):
                        last_regime_prob = regime_probs.iloc[-1, self.high_vol_regime]
                    else:
                        # If it's an array, get the last row
                        last_regime_prob = regime_probs[-1, self.high_vol_regime]
                    
                    # If in high volatility regime, increase risk weight
                    # Logic: If in high volatility regime, increase weight of real assets
                    # and decrease weight of bonds (increase overall risk)
                    if last_regime_prob > 0.5:
                        # High volatility regime: increase risk by 20%
                        adjustment = 1.2
                        regime_name = 'High Volatility'
                    else:
                        # Low volatility regime: no adjustment
                        adjustment = 1.0
                        regime_name = 'Low Volatility'
                    
                    return adjustment, regime_name
            except Exception as e:
                warnings.warn(f"Error getting regime probabilities: {str(e)}")
            
            return 1.0, 'Unknown'
            
        except Exception as e:
            warnings.warn(f"Error in regime filter prediction: {str(e)}")
            return 1.0, 'Unknown'
    
    def _aggregate_models(
        self, 
        model_a_risk: float, 
        model_b_risk: float, 
        model_c_adjustment: float
    ) -> float:
        """
        Aggregate all three sub-models into Composite Risk Score.
        
        Parameters
        ----------
        model_a_risk : float
            Risk score from Sub-Model A (0-100)
        model_b_risk : float
            Risk score from Sub-Model B (0-100)
        model_c_adjustment : float
            Adjustment factor from Sub-Model C
            
        Returns
        -------
        float
            Composite Risk Score (0-100)
        """
        # Simple weighted average of A and B, then apply C adjustment
        # Equal weights for A and B
        composite = (model_a_risk + model_b_risk) / 2.0
        
        # Apply regime adjustment
        composite = composite * model_c_adjustment
        
        # Ensure score is between 0 and 100
        composite = max(0.0, min(100.0, composite))
        
        return composite

