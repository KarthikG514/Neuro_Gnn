#!/usr/bin/env python3
"""
NeuroGNN Example Runner
Demonstrates how to run different tasks with the NeuroGNN project.
"""

import os
import argparse
import subprocess
import sys
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed."""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'torch', 'torch_geometric', 'numpy', 'pandas', 
        'scipy', 'sklearn', 'sentence_transformers'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            missing.append(package)
            print(f"❌ {package}")
    
    try:
        import pyedflib
        print("✅ pyedflib")
    except ImportError:
        print("⚠️  pyedflib (requires Visual C++ Build Tools on Windows)")
        missing.append('pyedflib')
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install " + ' '.join(missing))
        return False
    
    print("✅ All dependencies available!")
    return True

def check_data_directories(data_dir, resampled_dir):
    """Check if data directories exist."""
    print(f"\n📁 Checking data directories...")
    
    if not os.path.exists(data_dir):
        print(f"❌ Raw data directory not found: {data_dir}")
        print("Please download TUSZ dataset from: https://isip.piconepress.com/projects/nedc/html/tuh_eeg/")
        return False
    
    if not os.path.exists(resampled_dir):
        print(f"⚠️  Resampled data directory not found: {resampled_dir}")
        print("Will need to run preprocessing first.")
        return False
    
    print("✅ Data directories found!")
    return True

def run_preprocessing(data_dir, resampled_dir, preproc_dir=None):
    """Run data preprocessing steps."""
    print(f"\n🔄 Running preprocessing...")
    
    # Create directories
    os.makedirs(resampled_dir, exist_ok=True)
    if preproc_dir:
        os.makedirs(preproc_dir, exist_ok=True)
    
    # Step 1: Resample signals
    print("Step 1: Resampling signals to 200Hz...")
    resample_cmd = [
        'python', '-m', 'data.resample_signals',
        '--raw_edf_dir', data_dir,
        '--save_dir', resampled_dir
    ]
    
    try:
        subprocess.run(resample_cmd, check=True)
        print("✅ Signal resampling completed!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Resampling failed: {e}")
        return False
    
    # Step 2: Optional preprocessing
    if preproc_dir:
        print("Step 2: Preprocessing for faster training...")
        preproc_cmd = [
            'python', '-m', 'data.preprocess_detection',
            '--resampled_dir', resampled_dir,
            '--raw_data_dir', data_dir,
            '--output_dir', preproc_dir,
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

def run_detection_training(input_dir, raw_data_dir, save_dir, **kwargs):
    """Run seizure detection training."""
    print(f"\n🎯 Starting seizure detection training...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    cmd = [
        'python', 'train.py',
        '--input_dir', input_dir,
        '--raw_data_dir', raw_data_dir,
        '--save_dir', save_dir,
        '--max_seq_len', str(kwargs.get('seq_len', 60)),
        '--do_train',
        '--num_epochs', str(kwargs.get('epochs', 100)),
        '--task', 'detection',
        '--metric_name', 'auroc',
        '--use_fft',
        '--lr_init', str(kwargs.get('lr', 1e-4)),
        '--num_classes', '1',
        '--data_augment',
        '--model_name', 'neurognn'
    ]
    
    if kwargs.get('preproc_dir'):
        cmd.extend(['--preproc_dir', kwargs['preproc_dir']])
    
    if kwargs.get('use_wandb'):
        cmd.append('--use_wandb')
    
    try:
        subprocess.run(cmd, check=True)
        print("✅ Detection training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Detection training failed: {e}")
        return False

def run_classification_training(input_dir, raw_data_dir, save_dir, **kwargs):
    """Run seizure classification training."""
    print(f"\n🎯 Starting seizure classification training...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    cmd = [
        'python', 'train.py',
        '--input_dir', input_dir,
        '--raw_data_dir', raw_data_dir,
        '--save_dir', save_dir,
        '--max_seq_len', str(kwargs.get('seq_len', 60)),
        '--do_train',
        '--num_epochs', str(kwargs.get('epochs', 60)),
        '--task', 'classification',
        '--metric_name', 'F1',
        '--use_fft',
        '--lr_init', str(kwargs.get('lr', 2e-4)),
        '--num_classes', '4',
        '--data_augment',
        '--dropout', '0.5',
        '--model_name', 'neurognn'
    ]
    
    if kwargs.get('preproc_dir'):
        cmd.extend(['--preproc_dir', kwargs['preproc_dir']])
    
    if kwargs.get('use_wandb'):
        cmd.append('--use_wandb')
    
    try:
        subprocess.run(cmd, check=True)
        print("✅ Classification training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Classification training failed: {e}")
        return False

def run_ssl_pretraining(input_dir, raw_data_dir, save_dir, **kwargs):
    """Run self-supervised pre-training."""
    print(f"\n🎯 Starting self-supervised pre-training...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    cmd = [
        'python', 'train_ssl.py',
        '--input_dir', input_dir,
        '--raw_data_dir', raw_data_dir,
        '--save_dir', save_dir,
        '--max_seq_len', str(kwargs.get('seq_len', 60)),
        '--output_seq_len', '12',
        '--do_train',
        '--num_epochs', str(kwargs.get('epochs', 350)),
        '--task', 'SS pre-training',
        '--metric_name', 'loss',
        '--use_fft',
        '--lr_init', str(kwargs.get('lr', 5e-4)),
        '--data_augment',
        '--model_name', 'neurognn'
    ]
    
    if kwargs.get('preproc_dir'):
        cmd.extend(['--preproc_dir', kwargs['preproc_dir']])
    
    if kwargs.get('use_wandb'):
        cmd.append('--use_wandb')
    
    try:
        subprocess.run(cmd, check=True)
        print("✅ Self-supervised pre-training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Self-supervised pre-training failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='NeuroGNN Example Runner')
    parser.add_argument('--task', choices=['detection', 'classification', 'ssl', 'preprocess'], 
                       required=True, help='Task to run')
    parser.add_argument('--data_dir', type=str, required=True, 
                       help='Path to TUSZ raw data directory')
    parser.add_argument('--resampled_dir', type=str, default='./resampled_data',
                       help='Path to resampled data directory')
    parser.add_argument('--preproc_dir', type=str, default=None,
                       help='Path to preprocessed data directory')
    parser.add_argument('--save_dir', type=str, default='./results',
                       help='Path to save results')
    parser.add_argument('--seq_len', type=int, default=60, choices=[12, 60],
                       help='Sequence length in seconds')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate')
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use Weights & Biases logging')
    
    args = parser.parse_args()
    
    print("🧠 NeuroGNN Project Runner")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("Please install missing dependencies first.")
        return 1
    
    # Set default epochs and learning rates based on task
    task_defaults = {
        'detection': {'epochs': 100, 'lr': 1e-4},
        'classification': {'epochs': 60, 'lr': 2e-4}, 
        'ssl': {'epochs': 350, 'lr': 5e-4}
    }
    
    if args.task in task_defaults:
        if args.epochs is None:
            args.epochs = task_defaults[args.task]['epochs']
        if args.lr is None:
            args.lr = task_defaults[args.task]['lr']
    
    # Handle preprocessing task
    if args.task == 'preprocess':
        if not os.path.exists(args.data_dir):
            print(f"❌ Data directory not found: {args.data_dir}")
            return 1
        
        success = run_preprocessing(args.data_dir, args.resampled_dir, args.preproc_dir)
        return 0 if success else 1
    
    # Check data directories for training tasks
    if not check_data_directories(args.data_dir, args.resampled_dir):
        print("Run preprocessing first: python run_neurognn_example.py --task preprocess --data_dir <path>")
        return 1
    
    # Prepare training kwargs
    kwargs = {
        'seq_len': args.seq_len,
        'epochs': args.epochs,
        'lr': args.lr,
        'preproc_dir': args.preproc_dir,
        'use_wandb': args.use_wandb
    }
    
    # Run the specified task
    if args.task == 'detection':
        save_dir = os.path.join(args.save_dir, 'detection')
        success = run_detection_training(args.resampled_dir, args.data_dir, save_dir, **kwargs)
    elif args.task == 'classification':
        save_dir = os.path.join(args.save_dir, 'classification')
        success = run_classification_training(args.resampled_dir, args.data_dir, save_dir, **kwargs)
    elif args.task == 'ssl':
        save_dir = os.path.join(args.save_dir, 'ssl_pretraining')
        success = run_ssl_pretraining(args.resampled_dir, args.data_dir, save_dir, **kwargs)
    else:
        print(f"❌ Unknown task: {args.task}")
        return 1
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
