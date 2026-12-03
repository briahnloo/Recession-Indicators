"""
Example usage of the Recession Forecasting Engine.

This script demonstrates how to use the VintageDataLoader to fetch
historical economic data as it was known on specific dates.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import VintageDataLoader
import pandas as pd

def main():
    # Initialize the loader
    print("Initializing VintageDataLoader...")
    loader = VintageDataLoader()
    
    # Example 1: Get snapshot from Lehman Brothers collapse
    print("\n" + "="*60)
    print("Example 1: Economic snapshot on September 15, 2008")
    print("(Lehman Brothers collapse)")
    print("="*60)
    
    snapshot = loader.get_snapshot("2008-09-15")
    
    print(f"\nData shape: {snapshot.shape}")
    print(f"Date range: {snapshot.index.min()} to {snapshot.index.max()}")
    print("\nLast 10 observations:")
    print(snapshot.tail(10))
    
    # Example 2: Check latest available dates for each indicator
    print("\n" + "="*60)
    print("Example 2: Latest available dates per indicator")
    print("="*60)
    
    target_date = pd.Timestamp("2008-09-15")
    for indicator_id in loader.indicator_ids:
        last_date = snapshot[indicator_id].last_valid_index()
        if last_date:
            days_ago = (target_date - last_date).days
            info = loader.get_indicator_info(indicator_id)
            print(f"\n{indicator_id} ({info['name']}):")
            print(f"  Latest data: {last_date.strftime('%Y-%m-%d')} ({days_ago} days before target date)")
            print(f"  Latest value: {snapshot[indicator_id].iloc[-1]:.4f}")
    
    # Example 3: Compare different dates
    print("\n" + "="*60)
    print("Example 3: Comparing snapshots from different dates")
    print("="*60)
    
    dates_to_compare = ["2008-09-15", "2008-10-15", "2008-11-15"]
    
    for date in dates_to_compare:
        snapshot = loader.get_snapshot(date)
        print(f"\n{date}:")
        # Get the most recent value for each indicator
        for indicator_id in loader.indicator_ids:
            last_value = snapshot[indicator_id].dropna().iloc[-1] if len(snapshot[indicator_id].dropna()) > 0 else None
            if last_value is not None:
                print(f"  {indicator_id}: {last_value:.4f}")
    
    print("\n" + "="*60)
    print("Example complete!")
    print("="*60)

if __name__ == "__main__":
    main()

