"""
Example usage of the Backtest Engine.

This script demonstrates how to run walk-forward validation
and compare results with and without the persistence filter.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import VintageDataLoader
from features import FeatureEngineer
from backtest import BacktestEngine

def main():
    print("="*70)
    print("Backtest Engine - Walk-Forward Validation Example")
    print("="*70)
    
    # Initialize components
    print("\n1. Initializing components...")
    loader = VintageDataLoader()
    engineer = FeatureEngineer(loader)
    backtest = BacktestEngine(loader, engineer)
    
    # Run historical simulation
    print("\n2. Running historical simulation...")
    print("   (This may take several minutes)")
    
    try:
        # Run simulation with persistence filter
        results = backtest.run_historical_simulation(
            start_date='1980-01-01',
            end_date='2023-12-31',
            forecast_horizon=6,  # Predict 1-6 months ahead
            use_persistence_filter=True,
            persistence_threshold=60.0,
            persistence_months=2
        )
        
        print(f"\nSimulation complete! Generated {len(results)} predictions")
        
        # Calculate and print metrics
        print("\n3. Calculating metrics...")
        backtest.print_metrics_report(results, threshold=60.0)
        
        # Compare with and without filter
        print("\n4. Comparing with vs without persistence filter...")
        comparison = backtest.compare_with_without_filter(
            start_date='1980-01-01',
            end_date='2023-12-31',
            threshold=60.0
        )
        
        # Summary statistics
        print("\n5. Summary Statistics:")
        print(f"\n   Total Predictions: {len(results)}")
        print(f"   Average Risk Score: {results['composite_risk_score'].mean():.2f}%")
        print(f"   Max Risk Score: {results['composite_risk_score'].max():.2f}%")
        print(f"   Min Risk Score: {results['composite_risk_score'].min():.2f}%")
        
        # Count warnings by months ahead
        print("\n   Warnings by Forecast Horizon:")
        for months in range(1, 7):
            subset = results[results['months_ahead'] == months]
            warnings = subset['warning_triggered'].sum()
            print(f"     {months} month(s) ahead: {warnings} warnings")
        
        # Recession periods
        recession_periods = results[results['actual_recession'] == True]
        print(f"\n   Actual Recession Periods: {len(recession_periods)}")
        if len(recession_periods) > 0:
            print(f"   Recessions Correctly Predicted: {recession_periods['warning_triggered'].sum()}")
            print(f"   Recessions Missed: {(~recession_periods['warning_triggered']).sum()}")
        
    except Exception as e:
        print(f"\nError during backtesting: {str(e)}")
        print("Make sure you have a valid FRED API key set in config.py")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("Example complete!")
    print("="*70)

if __name__ == "__main__":
    main()

