"""
Comprehensive test script to validate all fixes and improvements.

Tests data loading with fallback, feature engineering, model training,
and predictions for known recession dates.
"""

import pandas as pd
import numpy as np
from data_loader import VintageDataLoader
from features import FeatureEngineer
from models import EnsembleRecessionModel
import warnings

def test_data_loading_with_fallback():
    """Test data loading with FRED fallback mechanism."""
    print("="*70)
    print("Test 1: Data Loading with Fallback")
    print("="*70)
    
    loader = VintageDataLoader()
    test_dates = ["2008-09-15", "2010-01-01", "2020-03-15", "2023-12-31"]
    
    results = []
    for date in test_dates:
        print(f"\nTesting {date}...")
        try:
            data = loader.get_snapshot(date, use_fred_fallback=True)
            
            # Check which series are available
            available = []
            missing = []
            for col in data.columns:
                if data[col].notna().any():
                    available.append(col)
                else:
                    missing.append(col)
            
            # Check data source info
            source_info = getattr(loader, 'last_data_sources', {})
            
            results.append({
                'date': date,
                'available_series': len(available),
                'missing_series': len(missing),
                'alfred_count': sum(1 for v in source_info.values() if v == 'ALFRED'),
                'fred_count': sum(1 for v in source_info.values() if v == 'FRED'),
                'available': available,
                'missing': missing
            })
            
            print(f"  Available: {len(available)} series")
            print(f"  Missing: {len(missing)} series")
            print(f"  ALFRED: {results[-1]['alfred_count']}, FRED: {results[-1]['fred_count']}")
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            results.append({'date': date, 'error': str(e)})
    
    return results

def test_yield_curve_calculation():
    """Test yield curve slope calculation from components."""
    print("\n" + "="*70)
    print("Test 2: Yield Curve Slope Calculation")
    print("="*70)
    
    loader = VintageDataLoader()
    engineer = FeatureEngineer(loader)
    
    test_dates = ["2008-09-15", "2020-03-15"]
    
    for date in test_dates:
        print(f"\nTesting {date}...")
        try:
            raw_data = loader.get_snapshot(date, use_fred_fallback=True)
            features = engineer.engineer_features(raw_data, date)
            
            # Check yield curve slope
            if 'yield_curve_slope' in features.columns:
                slope = features['yield_curve_slope'].dropna()
                if len(slope) > 0:
                    last_slope = slope.iloc[-1]
                    is_nan = pd.isna(last_slope)
                    
                    print(f"  Yield curve slope available: {not is_nan}")
                    if not is_nan:
                        print(f"  Last value: {last_slope:.4f}")
                        
                        # Validation: if T10Y2Y exists, check if calculated matches
                        if 'T10Y2Y' in raw_data.columns and raw_data['T10Y2Y'].notna().any():
                            t10y2y = raw_data['T10Y2Y'].dropna().iloc[-1]
                            if 'DGS10' in raw_data.columns and 'DGS2' in raw_data.columns:
                                dgs10 = raw_data['DGS10'].dropna().iloc[-1]
                                dgs2 = raw_data['DGS2'].dropna().iloc[-1]
                                calculated = dgs10 - dgs2
                                diff = abs(last_slope - calculated)
                                print(f"  T10Y2Y: {t10y2y:.4f}, Calculated (DGS10-DGS2): {calculated:.4f}")
                                print(f"  Difference: {diff:.4f}")
                else:
                    print("  WARNING: yield_curve_slope is all NaN")
            else:
                print("  ERROR: yield_curve_slope not created")
                
        except Exception as e:
            print(f"  ERROR: {str(e)}")

def test_model_training():
    """Test model training with monthly data."""
    print("\n" + "="*70)
    print("Test 3: Model Training with Monthly Data")
    print("="*70)
    
    loader = VintageDataLoader()
    engineer = FeatureEngineer(loader)
    model = EnsembleRecessionModel(loader, engineer)
    
    try:
        print("\nTraining model with monthly data...")
        model.train(
            start_date="1970-01-01",
            end_date="2023-12-31",
            target_date="2023-12-31",
            use_monthly_data=True
        )
        
        # Check training results
        if hasattr(model, 'training_features'):
            n_samples = len(model.training_features)
            print(f"\n  Training samples: {n_samples}")
            
            if n_samples > 500:
                print(f"  ✓ Sample size significantly increased (expected >500, got {n_samples})")
            else:
                print(f"  ⚠ Sample size: {n_samples} (expected >500)")
        
        if hasattr(model, 'logistic_features'):
            n_features = len(model.logistic_features)
            print(f"  Features used: {n_features}")
            print(f"  Feature list: {model.logistic_features}")
        
        if hasattr(model, 'training_feature_means'):
            print(f"  ✓ Training feature means stored for imputation")
        
        if hasattr(model, 'feature_tiers'):
            print(f"  Feature tiers:")
            for tier, features in model.feature_tiers.items():
                print(f"    {tier}: {len(features)} features")
        
        return model
        
    except Exception as e:
        print(f"  ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def test_predictions(model):
    """Test predictions for known recession dates."""
    print("\n" + "="*70)
    print("Test 4: Predictions for Known Recession Dates")
    print("="*70)
    
    if model is None:
        print("  SKIPPED: Model not trained")
        return
    
    test_dates = [
        ("2008-09-15", "Lehman Brothers Collapse", True),
        ("2007-12-01", "Great Recession Start", True),
        ("2020-03-15", "COVID-19 Pandemic", True),
        ("2019-12-01", "Pre-COVID Period", False),
    ]
    
    results = []
    
    for date, description, is_recession in test_dates:
        print(f"\nTesting {date} ({description})...")
        try:
            prediction = model.predict(date)
            
            composite = prediction['composite_risk_score']
            model_a = prediction['model_a_risk']
            model_b = prediction['model_b_risk']
            confidence = prediction.get('confidence', 'unknown')
            missing = prediction.get('missing_features', [])
            
            print(f"  Model A: {model_a:.1f}%")
            print(f"  Model B: {model_b:.1f}%")
            print(f"  Composite: {composite:.1f}%")
            print(f"  Confidence: {confidence}")
            if missing:
                print(f"  Missing features: {missing}")
            
            # Validation
            if is_recession:
                if composite > 30:
                    print(f"  ✓ Reasonable risk score for recession period")
                else:
                    print(f"  ⚠ Risk score seems low for recession period")
                
                if model_a > 0:
                    print(f"  ✓ Model A returned non-zero value")
                else:
                    print(f"  ⚠ Model A returned 0%")
            else:
                if composite < 30:
                    print(f"  ✓ Low risk score for non-recession period")
                else:
                    print(f"  ⚠ Risk score seems high for non-recession period")
            
            results.append({
                'date': date,
                'description': description,
                'is_recession': is_recession,
                'composite_risk': composite,
                'model_a_risk': model_a,
                'model_b_risk': model_b,
                'confidence': confidence
            })
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            results.append({'date': date, 'error': str(e)})
    
    return results

def validate_improvements():
    """Validate that improvements are working."""
    print("\n" + "="*70)
    print("Test 5: Validation of Improvements")
    print("="*70)
    
    loader = VintageDataLoader()
    engineer = FeatureEngineer(loader)
    
    # Test 1: Yield curve slope should never be NaN when DGS components available
    print("\n1. Validating yield curve slope calculation...")
    test_date = "2008-09-15"
    raw_data = loader.get_snapshot(test_date, use_fred_fallback=True)
    features = engineer.engineer_features(raw_data, test_date)
    
    has_dgs = 'DGS10' in raw_data.columns and 'DGS2' in raw_data.columns
    has_slope = 'yield_curve_slope' in features.columns
    
    if has_dgs and has_slope:
        slope = features['yield_curve_slope'].dropna()
        if len(slope) > 0:
            print("  ✓ Yield curve slope calculated from DGS components")
        else:
            print("  ✗ Yield curve slope is all NaN despite DGS components")
    else:
        print("  ⚠ Cannot validate: DGS components or slope not available")
    
    # Test 2: Model A should return non-zero for recession periods
    print("\n2. Validating Model A predictions...")
    model = EnsembleRecessionModel(loader, engineer)
    try:
        model.train(
            start_date="1970-01-01",
            end_date="2023-12-31",
            use_monthly_data=True
        )
        
        recession_date = "2008-09-15"
        prediction = model.predict(recession_date)
        model_a_risk = prediction['model_a_risk']
        
        if model_a_risk > 0:
            print(f"  ✓ Model A returned {model_a_risk:.1f}% for recession period")
        else:
            print(f"  ✗ Model A returned 0% for recession period")
    except Exception as e:
        print(f"  ERROR: {str(e)}")
    
    # Test 3: Model B probabilities should be reasonable
    print("\n3. Validating Model B predictions...")
    try:
        prediction = model.predict("2008-09-15")
        model_b_risk = prediction['model_b_risk']
        
        if model_b_risk > 1.0:
            print(f"  ✓ Model B returned {model_b_risk:.1f}% (reasonable)")
        else:
            print(f"  ⚠ Model B returned {model_b_risk:.1f}% (very low)")
    except Exception as e:
        print(f"  ERROR: {str(e)}")
    
    # Test 4: Composite scores should be in reasonable ranges
    print("\n4. Validating composite risk scores...")
    test_cases = [
        ("2008-09-15", True, 30, 100),  # Recession: should be 30-100%
        ("2019-12-01", False, 0, 30),  # Non-recession: should be 0-30%
    ]
    
    for date, is_recession, min_expected, max_expected in test_cases:
        try:
            prediction = model.predict(date)
            composite = prediction['composite_risk_score']
            
            if min_expected <= composite <= max_expected:
                print(f"  ✓ {date}: {composite:.1f}% (expected {min_expected}-{max_expected}%)")
            else:
                print(f"  ⚠ {date}: {composite:.1f}% (expected {min_expected}-{max_expected}%)")
        except Exception as e:
            print(f"  ERROR for {date}: {str(e)}")

def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("COMPREHENSIVE TEST SUITE - Validating All Fixes")
    print("="*70)
    
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore', category=UserWarning)
    
    # Run tests
    data_results = test_data_loading_with_fallback()
    test_yield_curve_calculation()
    model = test_model_training()
    prediction_results = test_predictions(model)
    validate_improvements()
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    print("\nData Loading:")
    for result in data_results:
        if 'error' not in result:
            print(f"  {result['date']}: {result['available_series']} series available "
                  f"(ALFRED: {result['alfred_count']}, FRED: {result['fred_count']})")
    
    if prediction_results:
        print("\nPredictions:")
        for result in prediction_results:
            if 'error' not in result:
                print(f"  {result['date']}: {result['composite_risk']:.1f}% "
                      f"(A: {result['model_a_risk']:.1f}%, B: {result['model_b_risk']:.1f}%)")
    
    print("\n" + "="*70)
    print("Tests complete!")
    print("="*70)

if __name__ == "__main__":
    main()

