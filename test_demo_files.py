#!/usr/bin/env python3
"""
Test script to verify demo H5 files can be read correctly.
"""

import h5py
import numpy as np
import os

def test_demo_files():
    """Test if demo files can be read correctly."""
    demo_dir = "demo_data"
    
    if not os.path.exists(demo_dir):
        print("❌ Demo data directory not found!")
        return
    
    files = [f for f in os.listdir(demo_dir) if f.endswith('.h5')]
    
    if not files:
        print("❌ No H5 files found in demo_data directory!")
        return
    
    print(f"🧪 Testing {len(files)} demo files...")
    print()
    
    for filename in files:
        filepath = os.path.join(demo_dir, filename)
        print(f"📁 Testing: {filename}")
        
        try:
            with h5py.File(filepath, 'r') as hf:
                if 'clip' in hf:
                    data = hf['clip'][()]
                    print(f"   ✅ Shape: {data.shape}")
                    print(f"   ✅ Data type: {data.dtype}")
                    print(f"   ✅ Min/Max: {data.min():.3f} / {data.max():.3f}")
                    print(f"   ✅ Mean/Std: {data.mean():.3f} / {data.std():.3f}")
                    
                    # Test data processing
                    if data.shape == (19, 60, 100):
                        print(f"   ✅ Format: Correct (19, 60, 100)")
                    elif data.shape == (19, 12000):
                        print(f"   ✅ Format: Correct (19, 12000) - needs reshaping")
                    else:
                        print(f"   ⚠️  Format: Unexpected shape {data.shape}")
                        
                else:
                    print(f"   ❌ No 'clip' dataset found!")
                    
        except Exception as e:
            print(f"   ❌ Error reading file: {e}")
        
        print()

if __name__ == "__main__":
    test_demo_files()
