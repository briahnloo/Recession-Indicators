"""
Example usage of the EnsembleRecessionModel.

This script demonstrates how to train and use the ensemble model
for recession forecasting.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import VintageDataLoader
from features import FeatureEngineer
from models import EnsembleRecessionModel
import pandas as pd

def main():
    print("="*70)
    print("Ensemble Recession Model - Example Usage")
    print("="*70)
    
    # Initialize components
    print("\n1. Initializing components...")
    loader = VintageDataLoader()
    engineer = FeatureEngineer(loader)
    model = EnsembleRecessionModel(loader, engineer)
    
    # Train the model
    print("\n2. Training the ensemble model...")
    print("   (This may take a few minutes as it fetches historical data)")
    
    try:
        # Train on historical data
        # Using a recent vintage date to get data as it was known then
        model.train(
            start_date="1970-01-01",
            end_date="2023-12-31",
            target_date="2023-12-31"  # Use data as of end of 2023
        )
    except Exception as e:
        print(f"   Error during training: {str(e)}")
        print("   Make sure you have a valid FRED API key set in config.py")
        return
    
    # Make predictions for key dates
    print("\n3. Making predictions for key historical dates...")
    
    test_dates = [
        ("2008-09-15", "Lehman Brothers Collapse"),
        ("2007-12-01", "Start of Great Recession"),
        ("2020-03-15", "COVID-19 Pandemic"),
        ("2019-12-01", "Pre-COVID Period"),
    ]
    
    results = []
    
    for date, description in test_dates:
        try:
            print(f"\n   Predicting for {date} ({description})...")
            prediction = model.predict(date)
            
            results.append({
                'date': date,
                'description': description,
                **prediction
            })
            
            print(f"      Model A (Economist): {prediction['model_a_risk']:.1f}%")
            print(f"      Model B (Statistician): {prediction['model_b_risk']:.1f}%")
            print(f"      Model C Adjustment: {prediction['model_c_adjustment']:.2f}x")
            print(f"      Regime: {prediction['regime']}")
            print(f"      Composite Risk Score: {prediction['composite_risk_score']:.1f}%")
            
        except Exception as e:
            print(f"      Error predicting for {date}: {str(e)}")
    
    # Summary
    print("\n" + "="*70)
    print("Summary of Predictions")
    print("="*70)
    
    if results:
        df_results = pd.DataFrame(results)
        print("\n" + df_results.to_string(index=False))
        
        print("\n" + "="*70)
        print("Interpretation:")
        print("="*70)
        print("""
        - Model A (Economist): Heuristic-based rules using Yield Curve and Sahm Rule
        - Model B (Statistician): Logistic Regression trained on NBER recession dates
        - Model C (Regime Filter): Markov Switching Model on inflation
        - Composite Risk Score: Aggregated risk (0-100%)
        
        Risk Levels:
        - 0-30%: Low risk
        - 30-60%: Moderate risk
        - 60-80%: High risk
        - 80-100%: Very high risk
        """)
    
    print("\n" + "="*70)
    print("Example complete!")
    print("="*70)

if __name__ == "__main__":
    main()

