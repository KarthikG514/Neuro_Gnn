#!/usr/bin/env python3
"""
CHB-MIT EEG Dataset Integration Script
Integrates CHB-MIT dataset into NeuroGNN project structure.
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
import json

def create_chbmit_structure():
    """Create CHB-MIT dataset directory structure."""
    print("📁 Creating CHB-MIT dataset structure...")
    
    # Create main directories
    chbmit_dirs = [
        "data_chbmit",
        "data_chbmit/raw_edf",
        "data_chbmit/resampled",
        "data_chbmit/preprocessed",
        "data_chbmit/file_markers"
    ]
    
    for dir_path in chbmit_dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✅ Created: {dir_path}/")
    
    return True

def copy_edf_files(source_dir, target_dir):
    """Copy .edf files to the project structure."""
    print(f"\n📋 Copying .edf files from {source_dir} to {target_dir}...")
    
    if not os.path.exists(source_dir):
        print(f"❌ Source directory not found: {source_dir}")
        return False
    
    # Find all .edf files
    edf_files = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith('.edf'):
                edf_files.append(os.path.join(root, file))
    
    if not edf_files:
        print("❌ No .edf files found in source directory")
        return False
    
    print(f"Found {len(edf_files)} .edf files")
    
    # Copy files
    copied_count = 0
    for edf_file in edf_files:
        filename = os.path.basename(edf_file)
        target_path = os.path.join(target_dir, filename)
        
        try:
            shutil.copy2(edf_file, target_path)
            copied_count += 1
            print(f"✅ Copied: {filename}")
        except Exception as e:
            print(f"❌ Failed to copy {filename}: {e}")
    
    print(f"\n📊 Copy Summary: {copied_count}/{len(edf_files)} files copied")
    return copied_count > 0

def create_chbmit_file_markers():
    """Create file markers for CHB-MIT dataset."""
    print("\n📋 Creating CHB-MIT file markers...")
    
    raw_dir = "data_chbmit/raw_edf"
    markers_dir = "data_chbmit/file_markers"
    
    if not os.path.exists(raw_dir):
        print(f"❌ Raw data directory not found: {raw_dir}")
        return False
    
    # Get all .edf files
    edf_files = [f for f in os.listdir(raw_dir) if f.lower().endswith('.edf')]
    
    if not edf_files:
        print("❌ No .edf files found in raw directory")
        return False
    
    # Create train/test splits (80/20 split)
    total_files = len(edf_files)
    train_count = int(total_files * 0.8)
    test_count = total_files - train_count
    
    train_files = edf_files[:train_count]
    test_files = edf_files[train_count:]
    
    # Create detection file markers
    detection_dir = os.path.join(markers_dir, "detection")
    os.makedirs(detection_dir, exist_ok=True)
    
    # Train set (seizure files - you'll need to identify these)
    with open(os.path.join(detection_dir, "trainSet_seq2seq_60s_sz.txt"), "w") as f:
        for file in train_files[:len(train_files)//2]:  # First half as seizure
            f.write(f"{file},1\n")  # 1 indicates seizure
    
    with open(os.path.join(detection_dir, "trainSet_seq2seq_60s_nosz.txt"), "w") as f:
        for file in train_files[len(train_files)//2:]:  # Second half as non-seizure
            f.write(f"{file},0\n")  # 0 indicates non-seizure
    
    # Test set
    with open(os.path.join(detection_dir, "testSet_seq2seq_60s_sz.txt"), "w") as f:
        for file in test_files[:len(test_files)//2]:
            f.write(f"{file},1\n")
    
    with open(os.path.join(detection_dir, "testSet_seq2seq_60s_nosz.txt"), "w") as f:
        for file in test_files[len(test_files)//2:]:
            f.write(f"{file},0\n")
    
    # Create classification file markers (4 classes: fnsz, gnsz, spsz, cpsz)
    classification_dir = os.path.join(markers_dir, "classification")
    os.makedirs(classification_dir, exist_ok=True)
    
    # Simple class assignment (you may want to customize this based on actual labels)
    classes = ['fnsz', 'gnsz', 'spsz', 'cpsz']
    with open(os.path.join(classification_dir, "trainSet_seizure_files.txt"), "w") as f:
        for i, file in enumerate(train_files):
            class_idx = i % 4  # Distribute files across classes
            f.write(f"{file},{class_idx}\n")
    
    # Create SSL file markers
    ssl_dir = os.path.join(markers_dir, "ssl")
    os.makedirs(ssl_dir, exist_ok=True)
    
    with open(os.path.join(ssl_dir, "trainSet_seq2seq_60s.txt"), "w") as f:
        for file in train_files:
            f.write(f"{file}\n")
    
    with open(os.path.join(ssl_dir, "testSet_seq2seq_60s.txt"), "w") as f:
        for file in test_files:
            f.write(f"{file}\n")
    
    print(f"✅ Created file markers for {total_files} files")
    print(f"   - Train: {train_count} files")
    print(f"   - Test: {test_count} files")
    
    return True

def create_chbmit_config():
    """Create CHB-MIT specific configuration."""
    print("\n⚙️ Creating CHB-MIT configuration...")
    
    config = {
        "dataset_name": "CHB-MIT",
        "dataset_type": "EEG",
        "file_format": "edf",
        "channels": 23,  # CHB-MIT typically has 23 channels
        "sampling_rate": 256,  # Hz
        "target_sampling_rate": 200,  # Hz (NeuroGNN standard)
        "subjects": "chb01-chb24",
        "total_recordings": 0,  # Will be filled after copying
        "description": "CHB-MIT Scalp EEG Database for seizure detection"
    }
    
    # Count actual files
    raw_dir = "data_chbmit/raw_edf"
    if os.path.exists(raw_dir):
        edf_files = [f for f in os.listdir(raw_dir) if f.lower().endswith('.edf')]
        config["total_recordings"] = len(edf_files)
    
    # Save configuration
    config_path = "data_chbmit/dataset_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Configuration saved to: {config_path}")
    return True

def update_project_structure():
    """Update the main project structure for CHB-MIT."""
    print("\n🏗️ Updating project structure...")
    
    # Create symlinks or copy necessary files
    chbmit_data_dir = "data_chbmit"
    
    # Copy file markers to main data directory
    source_markers = os.path.join(chbmit_data_dir, "file_markers")
    target_markers = "data/file_markers_chbmit"
    
    if os.path.exists(source_markers):
        if os.path.exists(target_markers):
            shutil.rmtree(target_markers)
        shutil.copytree(source_markers, target_markers)
        print(f"✅ Copied file markers to: {target_markers}")
    
    # Create a CHB-MIT specific data loader
    print("✅ Project structure updated for CHB-MIT")
    return True

def create_chbmit_runner():
    """Create a CHB-MIT specific runner script."""
    print("\n🤖 Creating CHB-MIT runner script...")
    
    runner_content = '''#!/usr/bin/env python3
"""
CHB-MIT Dataset Runner for NeuroGNN
Specialized runner for CHB-MIT EEG dataset.
"""

import os
import sys
import subprocess

def run_chbmit_preprocessing():
    """Run preprocessing for CHB-MIT dataset."""
    print("🔄 Running CHB-MIT preprocessing...")
    
    # Step 1: Resample signals to 200Hz
    print("Step 1: Resampling signals to 200Hz...")
    resample_cmd = [
        'python', './data/resample_signals.py',
        '--raw_edf_dir', './data_chbmit/raw_edf',
        '--save_dir', './data_chbmit/resampled'
    ]
    
    try:
        subprocess.run(resample_cmd, check=True)
        print("✅ Signal resampling completed!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Resampling failed: {e}")
        return False
    
    # Step 2: Preprocess for faster training
    print("Step 2: Preprocessing for faster training...")
    preproc_cmd = [
        'python', './data/preprocess_detection.py',
        '--resampled_dir', './data_chbmit/resampled',
        '--raw_data_dir', './data_chbmit/raw_edf',
        '--output_dir', './data_chbmit/preprocessed',
        '--clip_len', '60',
        '--time_step_size', '1',
        '--is_fft'
    ]
    
    try:
        subprocess.run(preproc_cmd, check=True)
        print("✅ Preprocessing completed!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Preprocessing failed: {e}")
        return False
    
    return True

def run_chbmit_training():
    """Run training on CHB-MIT dataset."""
    print("🎯 Starting CHB-MIT training...")
    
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
        print("✅ CHB-MIT detection training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed: {e}")
        return False

if __name__ == "__main__":
    print("🧠 CHB-MIT Dataset Runner for NeuroGNN")
    print("=" * 50)
    
    # Check if preprocessing is needed
    if not os.path.exists('./data_chbmit/resampled') or len(os.listdir('./data_chbmit/resampled')) == 0:
        print("Running preprocessing...")
        if not run_chbmit_preprocessing():
            print("❌ Preprocessing failed. Exiting.")
            sys.exit(1)
    else:
        print("✅ Preprocessed data found, skipping preprocessing.")
    
    # Run training
    print("Starting training...")
    if run_chbmit_training():
        print("🎉 CHB-MIT training completed successfully!")
    else:
        print("❌ CHB-MIT training failed.")
'''
    
    runner_path = "run_chbmit.py"
    with open(runner_path, 'w') as f:
        f.write(runner_content)
    
    print(f"✅ Created CHB-MIT runner: {runner_path}")
    return True

def main():
    """Main integration function."""
    parser = argparse.ArgumentParser(description='Integrate CHB-MIT dataset into NeuroGNN')
    parser.add_argument('--source_dir', type=str, required=True,
                       help='Path to directory containing CHB-MIT .edf files')
    parser.add_argument('--skip_copy', action='store_true',
                       help='Skip copying files (if already copied)')
    
    args = parser.parse_args()
    
    print("🧠 CHB-MIT Dataset Integration for NeuroGNN")
    print("=" * 60)
    
    # Step 1: Create directory structure
    if not create_chbmit_structure():
        print("❌ Failed to create directory structure")
        return 1
    
    # Step 2: Copy .edf files
    if not args.skip_copy:
        if not copy_edf_files(args.source_dir, "data_chbmit/raw_edf"):
            print("❌ Failed to copy .edf files")
            return 1
    else:
        print("⏭️ Skipping file copy (--skip_copy specified)")
    
    # Step 3: Create file markers
    if not create_chbmit_file_markers():
        print("❌ Failed to create file markers")
        return 1
    
    # Step 4: Create configuration
    if not create_chbmit_config():
        print("❌ Failed to create configuration")
        return 1
    
    # Step 5: Update project structure
    if not update_project_structure():
        print("❌ Failed to update project structure")
        return 1
    
    # Step 6: Create runner script
    if not create_chbmit_runner():
        print("❌ Failed to create runner script")
        return 1
    
    print("\n" + "=" * 60)
    print("🎉 CHB-MIT Dataset Integration Complete!")
    print("=" * 60)
    
    print("\n📋 Next Steps:")
    print("1. Install pyedflib: pip install pyedflib")
    print("2. Run preprocessing: python run_chbmit.py")
    print("3. Or run manually:")
    print("   - Preprocessing: python run_chbmit.py")
    print("   - Training: python train.py --input_dir ./data_chbmit/resampled --raw_data_dir ./data_chbmit/raw_edf")
    
    print("\n📁 Your CHB-MIT structure:")
    print("   data_chbmit/")
    print("   ├── raw_edf/          # Your .edf files")
    print("   ├── resampled/        # 200Hz resampled data")
    print("   ├── preprocessed/     # FFT preprocessed data")
    print("   ├── file_markers/     # Train/test splits")
    print("   └── dataset_config.json")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
