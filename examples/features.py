"""
Example usage of the FeatureEngineer class.

This script demonstrates how to use the FeatureEngineer to transform
raw economic data into features suitable for recession forecasting.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import VintageDataLoader
from features import FeatureEngineer
import pandas as pd

def main():
    # Initialize the data loader and feature engineer
    print("Initializing VintageDataLoader and FeatureEngineer...")
    loader = VintageDataLoader()
    engineer = FeatureEngineer(loader)
    
    # Example: Engineer features for Lehman Brothers collapse date
    target_date = "2008-09-15"
    print(f"\n{'='*60}")
    print(f"Example: Engineering features for {target_date}")
    print(f"{'='*60}")
    
    # Get raw data snapshot
    print("\n1. Fetching raw data snapshot...")
    raw_data = loader.get_snapshot(target_date)
    print(f"   Raw data shape: {raw_data.shape}")
    print(f"   Raw data columns: {list(raw_data.columns)}")
    
    # Engineer features
    print("\n2. Engineering features...")
    features = engineer.engineer_features(raw_data, target_date)
    print(f"   Features shape: {features.shape}")
    print(f"   Feature columns: {list(features.columns)}")
    
    # Display key engineered features
    print("\n3. Key Engineered Features:")
    print(f"\n   Yield Curve Features:")
    if 'yield_curve_slope' in features.columns:
        print(f"   - Yield Curve Slope (10Y-2Y): {features['yield_curve_slope'].iloc[-1]:.4f}")
    if 'yield_curve_curvature' in features.columns:
        print(f"   - Yield Curve Curvature: {features['yield_curve_curvature'].iloc[-1]:.4f}")
    
    print(f"\n   Sahm Rule:")
    if 'sahm_rule' in features.columns:
        sahm_value = features['sahm_rule'].dropna().iloc[-1] if len(features['sahm_rule'].dropna()) > 0 else None
        if sahm_value is not None:
            print(f"   - Sahm Rule: {sahm_value:.4f} percentage points")
            if sahm_value > 0.5:
                print(f"      Above 0.5 threshold - recession signal")
    
    print(f"\n   Cyclical Deviations (HP Filter):")
    if 'INDPRO_cyclical' in features.columns:
        indpro_cyclical = features['INDPRO_cyclical'].dropna().iloc[-1] if len(features['INDPRO_cyclical'].dropna()) > 0 else None
        if indpro_cyclical is not None:
            print(f"   - Industrial Production Cyclical: {indpro_cyclical:.4f}")
    if 'GDP_cyclical' in features.columns:
        gdp_cyclical = features['GDP_cyclical'].dropna().iloc[-1] if len(features['GDP_cyclical'].dropna()) > 0 else None
        if gdp_cyclical is not None:
            print(f"   - GDP Cyclical: {gdp_cyclical:.4f}")
    
    print(f"\n   Blind Spot Indicators:")
    if 'services_proxy' in features.columns:
        services_proxy = features['services_proxy'].dropna().iloc[-1] if len(features['services_proxy'].dropna()) > 0 else None
        if services_proxy is not None:
            print(f"   - Services Proxy (Temp Help YoY %): {services_proxy:.2f}%")
    if 'credit_stress' in features.columns:
        credit_stress = features['credit_stress'].dropna().iloc[-1] if len(features['credit_stress'].dropna()) > 0 else None
        if credit_stress is not None:
            print(f"   - Credit Stress (HY Spread / AAA): {credit_stress:.4f}")
    
    print(f"\n   Stationary Transformations:")
    yoy_features = [col for col in features.columns if '_yoy_pct' in col]
    if yoy_features:
        print(f"   - Year-over-year % change features: {yoy_features}")
        for col in yoy_features[:3]:  # Show first 3
            value = features[col].dropna().iloc[-1] if len(features[col].dropna()) > 0 else None
            if value is not None:
                print(f"     {col}: {value:.2f}%")
    
    # Show summary statistics
    print(f"\n4. Feature Summary Statistics:")
    print(f"\n   Last available values (as of {target_date}):")
    feature_cols = [
        'yield_curve_slope', 'yield_curve_curvature', 'sahm_rule',
        'INDPRO_cyclical', 'GDP_cyclical', 'services_proxy', 'credit_stress'
    ]
    
    for col in feature_cols:
        if col in features.columns:
            series = features[col].dropna()
            if len(series) > 0:
                last_value = series.iloc[-1]
                last_date = series.index[-1]
                print(f"   {col:25s}: {last_value:10.4f} (as of {last_date.strftime('%Y-%m-%d')})")
    
    print(f"\n{'='*60}")
    print("Example complete!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

