import os
import sys
import pickle
import numpy as np
import h5py
from tqdm import tqdm
import argparse

def create_chbmit_statistics():
    """Create precomputed statistics for CHB-MIT dataset"""
    
    # Create the required directory structure
    stats_dir = "./data/file_markers_detection"
    os.makedirs(stats_dir, exist_ok=True)
    
    # Load all preprocessed CHB-MIT files
    preprocessed_dir = "./data_chbmit/preprocessed/clipLen60_timeStepSize1"
    
    print("Loading CHB-MIT preprocessed files...")
    all_data = []
    
    for filename in tqdm(os.listdir(preprocessed_dir), desc="Loading data"):
        if filename.endswith('.h5'):
            filepath = os.path.join(preprocessed_dir, filename)
            try:
                with h5py.File(filepath, 'r') as f:
                    clip_data = f['clip'][:]  # Shape: (channels, freq_bins)
                    all_data.append(clip_data)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                continue
    
    if len(all_data) == 0:
        print("No data found! Please run preprocessing first.")
        return
    
    # Stack all data
    all_data = np.array(all_data)  # Shape: (num_samples, channels, freq_bins)
    print(f"Loaded {len(all_data)} samples with shape {all_data.shape}")
    
    # Compute statistics
    print("Computing statistics...")
    
    # Mean and std across all samples
    mean_val = np.mean(all_data)  # Overall mean
    std_val = np.std(all_data)    # Overall std
    
    # Min and max values
    min_val = np.min(all_data)
    max_val = np.max(all_data)
    
    # Channel-wise statistics
    channel_means = np.mean(all_data, axis=(0, 2))  # Mean per channel
    channel_stds = np.std(all_data, axis=(0, 2))    # Std per channel
    
    # Create statistics dictionary
    stats = {
        'mean': mean_val,
        'std': std_val,
        'min': min_val,
        'max': max_val,
        'channel_means': channel_means,
        'channel_stds': channel_stds,
        'num_samples': len(all_data),
        'num_channels': all_data.shape[1],
        'freq_bins': all_data.shape[2]
    }
    
    # Save statistics files
    print("Saving statistics files...")
    
    # Main statistics file
    stats_file = os.path.join(stats_dir, "means_seq2seq_fft_60s_szdetect_single.pkl")
    with open(stats_file, 'wb') as f:
        pickle.dump(stats, f)
    
    # Create additional required files
    additional_files = [
        "means_seq2seq_fft_60s_noszdetect_single.pkl",
        "means_seq2seq_fft_60s_szdetect_multi.pkl", 
        "means_seq2seq_fft_60s_noszdetect_multi.pkl"
    ]
    
    for filename in additional_files:
        filepath = os.path.join(stats_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(stats, f)
    
    print(f"Statistics saved to {stats_dir}")
    print(f"Mean: {mean_val:.4f}, Std: {std_val:.4f}")
    print(f"Range: [{min_val:.4f}, {max_val:.4f}]")
    print(f"Channels: {all_data.shape[1]}, Frequency bins: {all_data.shape[2]}")

def create_chbmit_file_markers():
    """Create file markers for CHB-MIT dataset"""
    
    # Create the required directory structure
    markers_dir = "./data/file_markers_detection"
    os.makedirs(markers_dir, exist_ok=True)
    
    # Load all preprocessed CHB-MIT files
    preprocessed_dir = "./data_chbmit/preprocessed/clipLen60_timeStepSize1"
    
    print("Creating file markers...")
    
    # Get all .h5 files
    h5_files = []
    for filename in os.listdir(preprocessed_dir):
        if filename.endswith('.h5'):
            h5_files.append(filename)
    
    # Split into train/validation/test (80/10/10)
    np.random.shuffle(h5_files)
    n_files = len(h5_files)
    
    train_size = int(0.8 * n_files)
    val_size = int(0.1 * n_files)
    test_size = n_files - train_size - val_size
    
    train_files = h5_files[:train_size]
    val_files = h5_files[train_size:train_size + val_size]
    test_files = h5_files[train_size + val_size:]
    
    print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
    
    # Create file marker content
    def create_marker_content(files, label):
        content = []
        for filename in files:
            # Format: filename,label
            content.append(f"{filename},{label}")
        return content
    
    # Create different marker files for different tasks
    marker_files = {
        "trainSet_seq2seq_60s_sz.txt": create_marker_content(train_files, 1),
        "trainSet_seq2seq_60s_nosz.txt": create_marker_content(train_files, 0),
        "devSet_seq2seq_60s_sz.txt": create_marker_content(val_files, 1),
        "devSet_seq2seq_60s_nosz.txt": create_marker_content(val_files, 0),
        "testSet_seq2seq_60s_sz.txt": create_marker_content(test_files, 1),
        "testSet_seq2seq_60s_nosz.txt": create_marker_content(test_files, 0)
    }
    
    # Save marker files
    for filename, content in marker_files.items():
        filepath = os.path.join(markers_dir, filename)
        with open(filepath, 'w') as f:
            for line in content:
                f.write(line + '\n')
        print(f"Created {filename} with {len(content)} entries")

def main():
    parser = argparse.ArgumentParser(description='Create CHB-MIT statistics and file markers')
    parser.add_argument('--create_stats', action='store_true', default=True,
                       help='Create precomputed statistics')
    parser.add_argument('--create_markers', action='store_true', default=True,
                       help='Create file markers')
    
    args = parser.parse_args()
    
    if args.create_stats:
        print("Creating CHB-MIT statistics...")
        create_chbmit_statistics()
    
    if args.create_markers:
        print("Creating CHB-MIT file markers...")
        create_chbmit_file_markers()
    
    print("CHB-MIT setup completed!")

if __name__ == '__main__':
    main()
