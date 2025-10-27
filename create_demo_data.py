#!/usr/bin/env python3
"""
Create demo EEG data for testing the NeuroGNN frontend.
"""

import numpy as np
import h5py
import os

def create_demo_eeg_data():
    """Create sample EEG data files for testing."""
    
    # Create demo directory
    demo_dir = "demo_data"
    os.makedirs(demo_dir, exist_ok=True)
    
    print("🧠 Creating demo EEG data for frontend testing...")
    
    # Create normal EEG data
    normal_data = create_normal_eeg()
    save_h5_data(normal_data, os.path.join(demo_dir, "normal_eeg.h5"), "Normal EEG")
    
    # Create seizure-like EEG data
    seizure_data = create_seizure_eeg()
    save_h5_data(seizure_data, os.path.join(demo_dir, "seizure_eeg.h5"), "Seizure-like EEG")
    
    # Create borderline EEG data
    borderline_data = create_borderline_eeg()
    save_h5_data(borderline_data, os.path.join(demo_dir, "borderline_eeg.h5"), "Borderline EEG")
    
    print(f"✅ Created 3 demo files in '{demo_dir}/' directory")
    print("📁 Files created:")
    print("   - normal_eeg.h5 (Normal EEG pattern)")
    print("   - seizure_eeg.h5 (Seizure-like pattern)")
    print("   - borderline_eeg.h5 (Uncertain pattern)")
    print("\n🚀 You can now test the frontend by uploading these files!")

def create_normal_eeg():
    """Create normal EEG data with low variance."""
    # 19 channels, 60 seconds, 100 features per second
    data = np.random.normal(0, 0.1, (19, 60, 100))
    
    # Add some realistic EEG characteristics
    for channel in range(19):
        # Add alpha rhythm (8-13 Hz) to some channels
        if channel < 5:
            t = np.linspace(0, 60, 100)
            alpha_wave = 0.05 * np.sin(2 * np.pi * 10 * t)
            data[channel, :, :] += alpha_wave.reshape(1, -1)
        
        # Add beta rhythm (13-30 Hz) to other channels
        elif channel < 10:
            t = np.linspace(0, 60, 100)
            beta_wave = 0.03 * np.sin(2 * np.pi * 20 * t)
            data[channel, :, :] += beta_wave.reshape(1, -1)
    
    return data

def create_seizure_eeg():
    """Create seizure-like EEG data with high variance and rhythmic patterns."""
    # Start with normal data
    data = create_normal_eeg()
    
    # Add seizure characteristics
    for channel in range(19):
        # Add high-frequency rhythmic activity (seizure-like)
        t = np.linspace(0, 60, 100)
        
        # Add sharp waves and spikes
        if channel < 8:
            # Sharp waves every 2 seconds
            for i in range(0, 60, 2):
                start_idx = int(i * 100 / 60)
                end_idx = min(start_idx + 20, 100)
                if start_idx < 100:
                    data[channel, i, start_idx:end_idx] += np.random.normal(0, 0.5, end_idx - start_idx)
        
        # Add rhythmic theta activity (4-7 Hz)
        if channel < 12:
            theta_wave = 0.2 * np.sin(2 * np.pi * 5 * t)
            data[channel, :, :] += theta_wave.reshape(1, -1)
        
        # Add high-amplitude slow waves
        if channel < 6:
            slow_wave = 0.3 * np.sin(2 * np.pi * 2 * t)
            data[channel, :, :] += slow_wave.reshape(1, -1)
    
    # Increase overall variance
    data += np.random.normal(0, 0.3, data.shape)
    
    return data

def create_borderline_eeg():
    """Create borderline EEG data with moderate variance."""
    # Mix of normal and seizure characteristics
    normal_part = create_normal_eeg() * 0.7
    seizure_part = create_seizure_eeg() * 0.3
    
    data = normal_part + seizure_part
    
    # Add some artifacts and noise
    data += np.random.normal(0, 0.15, data.shape)
    
    return data

def save_h5_data(data, filename, description):
    """Save EEG data to HDF5 file."""
    with h5py.File(filename, 'w') as hf:
        # Create the main dataset
        hf.create_dataset('clip', data=data)
        
        # Add metadata
        hf.attrs['description'] = description
        hf.attrs['shape'] = data.shape
        hf.attrs['channels'] = data.shape[0]
        hf.attrs['duration_seconds'] = data.shape[1]
        hf.attrs['features_per_second'] = data.shape[2]
        hf.attrs['created_by'] = 'NeuroGNN Demo Data Generator'
    
    print(f"   💾 Saved {filename}")

if __name__ == "__main__":
    create_demo_eeg_data()
