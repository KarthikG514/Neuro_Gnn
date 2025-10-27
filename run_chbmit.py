#!/usr/bin/env python3
"""
CHB-MIT Dataset Runner for NeuroGNN
Specialized runner for CHB-MIT EEG dataset.
"""

import os
import sys
import subprocess

def run_chbmit_preprocessing():
    """Run preprocessing for CHB-MIT dataset."""
    print("Running CHB-MIT preprocessing...")
    
    # Step 1: Resample signals to 200Hz
    print("Step 1: Resampling signals to 200Hz...")
    resample_cmd = [
        'python', '-m', 'data.resample_signals',
        '--raw_edf_dir', './data_chbmit/raw_edf',
        '--save_dir', './data_chbmit/resampled'
    ]
    
    try:
        subprocess.run(resample_cmd, check=True)
        print("Signal resampling completed!")
    except subprocess.CalledProcessError as e:
        print(f"Resampling failed: {e}")
        return False
    
    # Step 2: Preprocess for faster training
    print("Step 2: Preprocessing for faster training...")
    preproc_cmd = [
        'python', '-m', 'data.preprocess_detection',
        '--resampled_dir', './data_chbmit/resampled',
        '--raw_data_dir', './data_chbmit/raw_edf',
        '--output_dir', './data_chbmit/preprocessed',
        '--clip_len', '60',
        '--time_step_size', '1',
        '--is_fft'
    ]
    
    try:
        subprocess.run(preproc_cmd, check=True)
        print("Preprocessing completed!")
    except subprocess.CalledProcessError as e:
        print(f"Preprocessing failed: {e}")
        return False
    
    return True

def run_chbmit_training():
    """Run training on CHB-MIT dataset."""
    print("Starting CHB-MIT training...")
    
    # Detection training
    detection_cmd = [
        'python', 'train.py',
        '--input_dir', './data_chbmit/resampled',
        '--raw_data_dir', './data_chbmit/raw_edf',
        '--save_dir', './results/chbmit_detection',
        '--max_seq_len', '60',
        '--do_train',
        '--num_epochs', '50',
        '--task', 'detection',
        '--metric_name', 'auroc',
        '--use_fft',
        '--lr_init', '1e-4',
        '--num_classes', '1',
        '--data_augment',
        '--model_name', 'neurognn'
    ]
    
    try:
        subprocess.run(detection_cmd, check=True)
        print("CHB-MIT detection training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Training failed: {e}")
        return False

if __name__ == "__main__":
    print("CHB-MIT Dataset Runner for NeuroGNN")
    print("=" * 50)
    
    # Check if preprocessing is needed
    if not os.path.exists('./data_chbmit/resampled') or len(os.listdir('./data_chbmit/resampled')) == 0:
        print("Running preprocessing...")
        if not run_chbmit_preprocessing():
            print("Preprocessing failed. Exiting.")
            sys.exit(1)
    else:
        print("Preprocessed data found, skipping preprocessing.")
    
    # Run training
    print("Starting training...")
    if run_chbmit_training():
        print("CHB-MIT training completed successfully!")
    else:
        print("CHB-MIT training failed.")
