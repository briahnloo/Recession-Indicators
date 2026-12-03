"""
Backtesting and Validation Engine for Recession Forecasting.

This module provides walk-forward validation to test the performance of the
EnsembleRecessionModel on historical data.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta
import warnings
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression

from data_loader import VintageDataLoader
from features import FeatureEngineer
from models import EnsembleRecessionModel


class BacktestEngine:
    """
    Backtesting engine for walk-forward validation of recession forecasting models.
    """
    
    def __init__(
        self,
        data_loader: Optional[VintageDataLoader] = None,
        feature_engineer: Optional[FeatureEngineer] = None
    ):
        """
        Initialize the Backtest Engine.
        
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
        
        # Store results
        self.results = []
        self.usrec_data = None
    
    def run_historical_simulation(
        self,
        start_date: str = '1980-01-01',
        end_date: Optional[str] = None,
        forecast_horizon: int = 6,
        retrain_frequency: str = 'monthly',
        use_persistence_filter: bool = False,
        persistence_threshold: float = 60.0,
        persistence_months: int = 2
    ) -> pd.DataFrame:
        """
        Run walk-forward historical simulation.
        
        Iterates month-by-month, retraining the model at each step using only
        data available up to that point, then generating forecasts.
        
        Parameters
        ----------
        start_date : str, default '1980-01-01'
            Start date for simulation
        end_date : str, optional
            End date for simulation. If None, uses current date.
        forecast_horizon : int, default 6
            Number of months ahead to forecast (t+1 through t+forecast_horizon)
        retrain_frequency : str, default 'monthly'
            How often to retrain ('monthly' or 'quarterly')
        use_persistence_filter : bool, default False
            Whether to use persistence filter (requires 2 consecutive months above threshold)
        persistence_threshold : float, default 60.0
            Risk score threshold for persistence filter
        persistence_months : int, default 2
            Number of consecutive months required above threshold
        
        Returns
        -------
        pd.DataFrame
            DataFrame with predictions and actual outcomes for each date
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        print("="*70)
        print("Historical Simulation - Walk-Forward Validation")
        print("="*70)
        print(f"Start Date: {start_date}")
        print(f"End Date: {end_date}")
        print(f"Forecast Horizon: {forecast_horizon} months")
        print(f"Retrain Frequency: {retrain_frequency}")
        print(f"Persistence Filter: {'Enabled' if use_persistence_filter else 'Disabled'}")
        if use_persistence_filter:
            print(f"  Threshold: {persistence_threshold}%")
            print(f"  Required Months: {persistence_months}")
        print("="*70)
        
        # Fetch USREC data for validation
        print("\nFetching USREC (NBER recession indicator) for validation...")
        self.usrec_data = self._fetch_usrec_for_validation(start_date, end_date)
        
        if self.usrec_data is None or len(self.usrec_data) == 0:
            raise ValueError("Could not fetch USREC data for validation")
        
        print(f"USREC data loaded: {len(self.usrec_data)} observations")
        
        # Generate date range for simulation
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        # Create monthly date range
        date_range = pd.date_range(
            start=start_dt,
            end=end_dt,
            freq='MS'  # Month Start
        )
        
        print(f"\nSimulating {len(date_range)} months...")
        
        results = []
        # Track risk scores by month for persistence filter
        # Format: {YYYY-MM: [risk_score1, risk_score2, ...]}
        monthly_risk_scores = {}
        
        for i, current_date in enumerate(date_range):
            if i % 12 == 0:  # Print progress every year
                print(f"  Processing {current_date.strftime('%Y-%m')}...")
            
            # Skip if we don't have enough history
            if i < 12:  # Need at least 12 months of history
                continue
            
            try:
                # Get vintage data as of current_date
                vintage_date_str = current_date.strftime('%Y-%m-%d')
                
                # Retrain Sub-Model B (Logistic Regression) using data up to current_date
                logistic_model = self._retrain_logistic_regression(
                    vintage_date_str,
                    start_date,
                    vintage_date_str
                )
                
                if logistic_model is None:
                    continue
                
                # Generate predictions for t+1 through t+forecast_horizon
                for months_ahead in range(1, forecast_horizon + 1):
                    forecast_date = current_date + pd.DateOffset(months=months_ahead)
                    
                    if forecast_date > end_dt:
                        break
                    
                    # Get features for forecast date (using vintage data as of current_date)
                    # Note: In real walk-forward, we'd use data as of forecast_date,
                    # but for backtesting we use current_date to simulate real-time
                    forecast_date_str = forecast_date.strftime('%Y-%m-%d')
                    
                    # Get prediction
                    prediction = self._get_prediction(
                        forecast_date_str,
                        vintage_date_str,
                        logistic_model
                    )
                    
                    if prediction is None:
                        continue
                    
                    # Get actual outcome
                    actual_recession = self._get_actual_outcome(forecast_date_str)
                    
                    # Apply persistence filter if enabled
                    warning_triggered = False
                    if use_persistence_filter:
                        warning_triggered = self._check_persistence_filter(
                            forecast_date_str,
                            prediction['composite_risk_score'],
                            persistence_threshold,
                            persistence_months,
                            monthly_risk_scores
                        )
                    else:
                        # Without filter, trigger warning if risk >= threshold
                        warning_triggered = prediction['composite_risk_score'] >= persistence_threshold
                    
                    # Store result
                    result = {
                        'simulation_date': current_date,
                        'forecast_date': forecast_date,
                        'months_ahead': months_ahead,
                        'model_a_risk': prediction['model_a_risk'],
                        'model_b_risk': prediction['model_b_risk'],
                        'model_c_adjustment': prediction['model_c_adjustment'],
                        'composite_risk_score': prediction['composite_risk_score'],
                        'warning_triggered': warning_triggered,
                        'actual_recession': actual_recession,
                        'regime': prediction.get('regime', 'Unknown')
                    }
                    
                    results.append(result)
            
            except Exception as e:
                warnings.warn(f"Error processing {current_date}: {str(e)}")
                continue
        
        # Convert to DataFrame
        results_df = pd.DataFrame(results)
        
        if len(results_df) == 0:
            raise ValueError("No results generated from simulation")
        
        self.results = results_df
        
        print(f"\nSimulation complete! Generated {len(results_df)} predictions")
        
        return results_df
    
    def _fetch_usrec_for_validation(
        self,
        start_date: str,
        end_date: str
    ) -> Optional[pd.Series]:
        """
        Fetch USREC data for validation (using current vintage, not historical).
        
        Parameters
        ----------
        start_date : str
            Start date
        end_date : str
            End date
            
        Returns
        -------
        pd.Series or None
            USREC series (1 = recession, 0 = expansion)
        """
        try:
            usrec = self.data_loader.fred.get_series(
                'USREC',
                observation_start=start_date,
                observation_end=end_date
            )
            
            # Resample to monthly (take last value of each month)
            if usrec is not None and len(usrec) > 0:
                usrec_monthly = usrec.resample('M').last()
                return usrec_monthly
            
            return None
        except Exception as e:
            warnings.warn(f"Error fetching USREC: {str(e)}")
            return None
    
    def _retrain_logistic_regression(
        self,
        vintage_date: str,
        start_date: str,
        end_date: str
    ) -> Optional[LogisticRegression]:
        """
        Retrain Sub-Model B (Logistic Regression) using data up to vintage_date.
        
        Parameters
        ----------
        vintage_date : str
            Vintage date (no peeking beyond this date)
        start_date : str
            Start date for training data
        end_date : str
            End date for training data (should be <= vintage_date)
            
        Returns
        -------
        LogisticRegression or None
            Trained logistic regression model
        """
        try:
            # Fetch USREC for training (up to vintage_date)
            usrec = self.data_loader.fred.get_series(
                'USREC',
                observation_start=start_date,
                observation_end=end_date,
                realtime_start=vintage_date,
                realtime_end=vintage_date
            )
            
            if usrec is None or len(usrec) == 0:
                return None
            
            # Get features for training period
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
            
            # Align features and target
            common_index = features.index.intersection(usrec.index)
            if len(common_index) < 20:  # Need minimum observations
                return None
            
            features_aligned = features.loc[common_index]
            usrec_aligned = usrec.loc[common_index]
            
            # Select feature columns
            feature_cols = [
                'yield_curve_slope',
                'yield_curve_curvature',
                'sahm_rule',
                'INDPRO_cyclical',
                'GDP_cyclical',
                'services_proxy',
                'credit_stress',
                'UNRATE',
                'BAMLH0A0HYM2'
            ]
            
            yoy_cols = [col for col in features_aligned.columns if '_yoy_pct' in col]
            feature_cols.extend(yoy_cols)
            
            available_cols = [col for col in feature_cols if col in features_aligned.columns]
            
            if len(available_cols) == 0:
                return None
            
            # Prepare data
            X = features_aligned[available_cols].dropna()
            y = usrec_aligned.reindex(X.index)
            
            valid_mask = ~y.isna()
            X = X[valid_mask]
            y = y[valid_mask]
            
            if len(X) < 20:  # Need minimum samples
                return None
            
            # Train logistic regression
            model = LogisticRegression(
                class_weight='balanced',
                random_state=42,
                max_iter=1000
            )
            
            model.fit(X, y)
            
            # Store feature columns for prediction
            model.feature_cols_ = available_cols
            
            return model
        
        except Exception as e:
            warnings.warn(f"Error retraining logistic regression: {str(e)}")
            return None
    
    def _get_prediction(
        self,
        forecast_date: str,
        vintage_date: str,
        logistic_model: LogisticRegression
    ) -> Optional[Dict]:
        """
        Get prediction for a specific date using the trained logistic model.
        
        Parameters
        ----------
        forecast_date : str
            Date to forecast
        vintage_date : str
            Vintage date for data
        logistic_model : LogisticRegression
            Trained logistic regression model
            
        Returns
        -------
        dict or None
            Prediction dictionary
        """
        try:
            # Get raw data and features
            raw_data = self.data_loader.get_snapshot(vintage_date)
            features = self.feature_engineer.engineer_features(raw_data, vintage_date)
            
            # Get most recent data point
            forecast_dt = pd.to_datetime(forecast_date)
            features_filtered = features[features.index <= forecast_dt]
            
            if len(features_filtered) == 0:
                return None
            
            features_recent = features_filtered.iloc[-1:].copy()
            
            # Sub-Model A: The Economist
            model_a_risk = self._predict_economist(features_recent)
            
            # Sub-Model B: The Statistician (using provided logistic model)
            model_b_risk = self._predict_statistician(features_recent, logistic_model)
            
            # Sub-Model C: The Regime Filter
            model_c_adjustment, regime = self._predict_regime_filter(vintage_date)
            
            # Aggregate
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
                'regime': regime
            }
        
        except Exception as e:
            warnings.warn(f"Error getting prediction for {forecast_date}: {str(e)}")
            return None
    
    def _predict_economist(self, features: pd.DataFrame) -> float:
        """Sub-Model A: The Economist (heuristic rules)."""
        yield_curve = features.get('yield_curve_slope', pd.Series([np.nan])).iloc[0]
        sahm_rule = features.get('sahm_rule', pd.Series([np.nan])).iloc[0]
        
        if pd.isna(yield_curve) or pd.isna(sahm_rule):
            return 0.0
        
        yield_curve_negative = yield_curve < 0
        sahm_above_threshold = sahm_rule > 0.5
        
        if yield_curve_negative and sahm_above_threshold:
            return 90.0
        elif yield_curve_negative or sahm_above_threshold:
            return 50.0
        else:
            return 0.0
    
    def _predict_statistician(
        self,
        features: pd.DataFrame,
        logistic_model: LogisticRegression
    ) -> float:
        """Sub-Model B: The Statistician (logistic regression)."""
        try:
            feature_cols = logistic_model.feature_cols_
            X = features[feature_cols].dropna(axis=1)
            
            missing_features = set(feature_cols) - set(X.columns)
            for feat in missing_features:
                X[feat] = 0.0
            
            X = X[feature_cols]
            prob_recession = logistic_model.predict_proba(X)[0, 1]
            return prob_recession * 100.0
        
        except Exception as e:
            warnings.warn(f"Error in logistic regression prediction: {str(e)}")
            return 0.0
    
    def _predict_regime_filter(self, vintage_date: str) -> Tuple[float, str]:
        """Sub-Model C: The Regime Filter (Markov switching)."""
        # Simplified: return default values
        # In full implementation, would train/update Markov model
        return 1.0, 'Unknown'
    
    def _aggregate_models(
        self,
        model_a_risk: float,
        model_b_risk: float,
        model_c_adjustment: float
    ) -> float:
        """Aggregate models into composite risk score."""
        composite = (model_a_risk + model_b_risk) / 2.0
        composite = composite * model_c_adjustment
        return max(0.0, min(100.0, composite))
    
    def _get_actual_outcome(self, date: str) -> bool:
        """
        Get actual recession outcome for a date.
        
        Parameters
        ----------
        date : str
            Date to check
            
        Returns
        -------
        bool
            True if recession, False otherwise
        """
        if self.usrec_data is None:
            return False
        
        date_dt = pd.to_datetime(date)
        date_month = date_dt.to_period('M')
        
        # Find closest USREC value
        usrec_monthly = self.usrec_data.resample('M').last()
        closest_idx = usrec_monthly.index.get_indexer([date_dt], method='nearest')[0]
        
        if closest_idx >= 0 and closest_idx < len(usrec_monthly):
            return bool(usrec_monthly.iloc[closest_idx] > 0.5)
        
        return False
    
    def _check_persistence_filter(
        self,
        date: str,
        risk_score: float,
        threshold: float,
        required_months: int,
        monthly_risk_scores: Dict
    ) -> bool:
        """
        Check if persistence filter condition is met.
        
        Requires risk score to be above threshold for required_months consecutive months.
        
        Parameters
        ----------
        date : str
            Current date
        risk_score : float
            Current risk score
        threshold : float
            Risk score threshold
        required_months : int
            Number of consecutive months required
        monthly_risk_scores : dict
            Dictionary tracking risk scores by month (keyed by 'YYYY-MM')
        
        Returns
        -------
        bool
            True if warning should be triggered
        """
        date_dt = pd.to_datetime(date)
        date_key = date_dt.strftime('%Y-%m')
        
        # Store current month's risk score
        if date_key not in monthly_risk_scores:
            monthly_risk_scores[date_key] = []
        monthly_risk_scores[date_key].append(risk_score)
        
        # Get the maximum risk score for current month (in case of multiple predictions)
        current_month_max = max(monthly_risk_scores[date_key])
        
        # Check if current month is above threshold
        if current_month_max >= threshold:
            # Check if we have required_months consecutive months above threshold
            # including current month
            months_to_check = []
            for i in range(required_months):
                check_date = date_dt - pd.DateOffset(months=i)
                check_key = check_date.strftime('%Y-%m')
                months_to_check.append(check_key)
            
            # Check if all required months are present
            all_months_present = all(key in monthly_risk_scores for key in months_to_check)
            
            if all_months_present:
                # Check if all months had at least one score above threshold
                all_above = all(
                    max(monthly_risk_scores[key]) >= threshold
                    for key in months_to_check
                )
                return all_above
        
        return False
    
    def calculate_metrics(
        self,
        results_df: Optional[pd.DataFrame] = None,
        threshold: float = 60.0
    ) -> Dict:
        """
        Calculate validation metrics.
        
        Parameters
        ----------
        results_df : pd.DataFrame, optional
            Results DataFrame. If None, uses self.results
        threshold : float, default 60.0
            Risk score threshold for warnings
        
        Returns
        -------
        dict
            Dictionary with metrics
        """
        if results_df is None:
            results_df = self.results
        
        if results_df is None or len(results_df) == 0:
            raise ValueError("No results available for metrics calculation")
        
        # Use warning_triggered column if available, otherwise calculate from threshold
        if 'warning_triggered' in results_df.columns:
            predicted = results_df['warning_triggered'].astype(bool)
        else:
            predicted = results_df['composite_risk_score'] >= threshold
        
        actual = results_df['actual_recession'].astype(bool)
        
        # Calculate confusion matrix
        cm = confusion_matrix(actual, predicted, labels=[False, True])
        
        # Extract components
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        # Calculate metrics
        total = len(results_df)
        false_positives = int(fp)
        missed_signals = int(fn)
        true_positives = int(tp)
        true_negatives = int(tn)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / total if total > 0 else 0.0
        
        metrics = {
            'confusion_matrix': cm,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'true_negatives': true_negatives,
            'missed_signals': missed_signals,
            'total_predictions': total,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': accuracy,
            'threshold': threshold
        }
        
        return metrics
    
    def print_metrics_report(
        self,
        results_df: Optional[pd.DataFrame] = None,
        threshold: float = 60.0
    ):
        """
        Print a formatted metrics report.
        
        Parameters
        ----------
        results_df : pd.DataFrame, optional
            Results DataFrame. If None, uses self.results
        threshold : float, default 60.0
            Risk score threshold for warnings
        """
        metrics = self.calculate_metrics(results_df, threshold)
        
        print("\n" + "="*70)
        print("Backtest Metrics Report")
        print("="*70)
        print(f"\nThreshold: {threshold}%")
        print(f"Total Predictions: {metrics['total_predictions']}")
        
        print("\nConfusion Matrix:")
        print("                 Predicted")
        print("              No Warning  Warning")
        print(f"No Recession      {metrics['true_negatives']:4d}      {metrics['false_positives']:4d}")
        print(f"Recession         {metrics['missed_signals']:4d}      {metrics['true_positives']:4d}")
        
        print("\nKey Metrics:")
        print(f"  False Positives (Predicted recession, but none happened): {metrics['false_positives']}")
        print(f"  Missed Signals (Recession happened, model slept): {metrics['missed_signals']}")
        print(f"  True Positives (Correctly predicted recession): {metrics['true_positives']}")
        print(f"  True Negatives (Correctly predicted no recession): {metrics['true_negatives']}")
        
        print("\nPerformance Metrics:")
        print(f"  Precision: {metrics['precision']:.2%}")
        print(f"  Recall: {metrics['recall']:.2%}")
        print(f"  F1 Score: {metrics['f1_score']:.2%}")
        print(f"  Accuracy: {metrics['accuracy']:.2%}")
        
        print("="*70)
    
    def compare_with_without_filter(
        self,
        start_date: str = '1980-01-01',
        end_date: Optional[str] = None,
        threshold: float = 60.0
    ) -> Dict:
        """
        Compare results with and without persistence filter.
        
        Parameters
        ----------
        start_date : str, default '1980-01-01'
            Start date for simulation
        end_date : str, optional
            End date for simulation
        threshold : float, default 60.0
            Risk score threshold
        
        Returns
        -------
        dict
            Dictionary with comparison results
        """
        print("\n" + "="*70)
        print("Comparing With vs Without Persistence Filter")
        print("="*70)
        
        # Run simulation without filter
        print("\n1. Running simulation WITHOUT persistence filter...")
        results_no_filter = self.run_historical_simulation(
            start_date=start_date,
            end_date=end_date,
            use_persistence_filter=False,
            persistence_threshold=threshold
        )
        
        metrics_no_filter = self.calculate_metrics(results_no_filter, threshold)
        
        # Run simulation with filter
        print("\n2. Running simulation WITH persistence filter...")
        results_with_filter = self.run_historical_simulation(
            start_date=start_date,
            end_date=end_date,
            use_persistence_filter=True,
            persistence_threshold=threshold
        )
        
        metrics_with_filter = self.calculate_metrics(results_with_filter, threshold)
        
        # Compare
        print("\n" + "="*70)
        print("Comparison Results")
        print("="*70)
        
        print("\nWithout Persistence Filter:")
        print(f"  Precision: {metrics_no_filter['precision']:.2%}")
        print(f"  Recall: {metrics_no_filter['recall']:.2%}")
        print(f"  False Positives: {metrics_no_filter['false_positives']}")
        print(f"  Missed Signals: {metrics_no_filter['missed_signals']}")
        
        print("\nWith Persistence Filter:")
        print(f"  Precision: {metrics_with_filter['precision']:.2%}")
        print(f"  Recall: {metrics_with_filter['recall']:.2%}")
        print(f"  False Positives: {metrics_with_filter['false_positives']}")
        print(f"  Missed Signals: {metrics_with_filter['missed_signals']}")
        
        precision_improvement = metrics_with_filter['precision'] - metrics_no_filter['precision']
        fp_reduction = metrics_no_filter['false_positives'] - metrics_with_filter['false_positives']
        
        print("\nImprovement:")
        print(f"  Precision Change: {precision_improvement:+.2%}")
        print(f"  False Positive Reduction: {fp_reduction}")
        
        if precision_improvement > 0:
            print("  ✓ Persistence filter improves precision!")
        else:
            print("  ✗ Persistence filter does not improve precision")
        
        print("="*70)
        
        return {
            'without_filter': metrics_no_filter,
            'with_filter': metrics_with_filter,
            'precision_improvement': precision_improvement,
            'fp_reduction': fp_reduction
        }

