"""
Analysis of model results and data availability issues.
"""

import pandas as pd
from data_loader import VintageDataLoader
from features import FeatureEngineer

def analyze_data_availability():
    """Check what data is actually available."""
    print("="*70)
    print("Data Availability Analysis")
    print("="*70)
    
    loader = VintageDataLoader()
    
    # Test dates
    test_dates = ["2008-09-15", "2020-03-15", "2023-12-31"]
    
    for date in test_dates:
        print(f"\nTesting data availability for {date}:")
        print("-" * 70)
        
        try:
            # Try to get data without ALFRED (just FRED)
            raw_data = loader.get_snapshot(date)
            
            print(f"Core Indicators Available:")
            for col in raw_data.columns:
                non_null = raw_data[col].notna().sum()
                if non_null > 0:
                    last_date = raw_data[col].dropna().index[-1] if non_null > 0 else None
                    print(f"  ✓ {col}: {non_null} observations, last: {last_date}")
                else:
                    print(f"  ✗ {col}: No data")
            
            # Try engineering features
            engineer = FeatureEngineer(loader)
            features = engineer.engineer_features(raw_data, date)
            
            print(f"\nEngineered Features Available:")
            key_features = [
                'yield_curve_slope', 'yield_curve_curvature', 'sahm_rule',
                'INDPRO_cyclical', 'GDP_cyclical', 'services_proxy', 'credit_stress'
            ]
            
            for feat in key_features:
                if feat in features.columns:
                    non_null = features[feat].notna().sum()
                    if non_null > 0:
                        print(f"  ✓ {feat}: {non_null} observations")
                    else:
                        print(f"  ✗ {feat}: No data")
                else:
                    print(f"  ✗ {feat}: Not created")
        
        except Exception as e:
            print(f"  Error: {str(e)}")

if __name__ == "__main__":
    analyze_data_availability()

