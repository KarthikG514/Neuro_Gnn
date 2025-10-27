import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime
import logging

# Add the project root to path
sys.path.append('.')

from model.model import DCRNNModel_classification
from data.dataloader_chbmit import load_chbmit_dataset
from constants import FREQUENCY

def setup_logging(save_dir):
    """Setup logging"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(save_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def train_epoch(model, dataloader, criterion, optimizer, device, logger):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, (x, y, seq_lengths, supports, adj_mat, filenames) in enumerate(progress_bar):
        x = x.to(device)
        y = y.squeeze().to(device)
        seq_lengths = seq_lengths.to(device)
        
        # Convert supports to device
        supports = [s.to(device) for s in supports]
        
        optimizer.zero_grad()
        
        try:
            # Forward pass
            output, _ = model(x, seq_lengths, supports)
            
            # Handle binary classification
            if output.shape[-1] == 1:
                output = torch.sigmoid(output).squeeze()
                loss = criterion(output, y.float())
                pred = (output > 0.5).long()
            else:
                loss = criterion(output, y.long())
                pred = output.argmax(dim=1)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            correct += pred.eq(y).sum().item()
            total += y.size(0)
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
            
        except Exception as e:
            logger.error(f"Error in batch {batch_idx}: {e}")
            continue
    
    return total_loss / len(dataloader), 100. * correct / total

def validate_epoch(model, dataloader, criterion, device, logger):
    """Validate for one epoch"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for x, y, seq_lengths, supports, adj_mat, filenames in tqdm(dataloader, desc="Validation"):
            x = x.to(device)
            y = y.squeeze().to(device)
            seq_lengths = seq_lengths.to(device)
            
            # Convert supports to device
            supports = [s.to(device) for s in supports]
            
            try:
                # Forward pass
                output, _ = model(x, seq_lengths, supports)
                
                # Handle binary classification
                if output.shape[-1] == 1:
                    output = torch.sigmoid(output).squeeze()
                    loss = criterion(output, y.float())
                    pred = (output > 0.5).long()
                else:
                    loss = criterion(output, y.long())
                    pred = output.argmax(dim=1)
                
                total_loss += loss.item()
                correct += pred.eq(y).sum().item()
                total += y.size(0)
                
            except Exception as e:
                logger.error(f"Error in validation: {e}")
                continue
    
    return total_loss / len(dataloader), 100. * correct / total

def main():
    parser = argparse.ArgumentParser(description='Train NeuroGNN on CHB-MIT dataset')
    parser.add_argument('--input_dir', type=str, 
                       default='./data_chbmit/preprocessed/clipLen60_timeStepSize1',
                       help='Directory with preprocessed CHB-MIT data')
    parser.add_argument('--save_dir', type=str, 
                       default='./results/chbmit_detection',
                       help='Directory to save results')
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--num_classes', type=int, default=1,
                       help='Number of classes (1 for binary detection)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--num_workers', type=int, default=0,
                       help='Number of workers for data loading')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Setup logging
    logger = setup_logging(args.save_dir)
    logger.info(f"Using device: {device}")
    
    # Load dataset
    logger.info("Loading CHB-MIT dataset...")
    dataloaders, datasets, scaler = load_chbmit_dataset(
        input_dir=args.input_dir,
        train_batch_size=args.batch_size,
        test_batch_size=args.batch_size,
        standardize=True,
        num_workers=args.num_workers,
        augmentation=True
    )
    
    train_loader = dataloaders['train']
    dev_loader = dataloaders['dev']
    test_loader = dataloaders['test']
    
    logger.info(f"Train samples: {len(datasets['train'])}")
    logger.info(f"Dev samples: {len(datasets['dev'])}")
    logger.info(f"Test samples: {len(datasets['test'])}")
    
    # Initialize model
    logger.info("Initializing NeuroGNN model...")
    
    # Get input dimensions from first sample
    sample_data, _, _, _, _, _ = datasets['train'][0]
    input_dim = sample_data.shape[2]  # Frequency bins
    num_channels = sample_data.shape[1]  # Number of EEG channels
    
    logger.info(f"Input dimensions: {input_dim} frequency bins, {num_channels} channels")
    
    # Create args object for the model
    class Args:
        def __init__(self):
            self.input_dim = input_dim
            self.output_dim = 100
            self.num_nodes = num_channels
            self.num_rnn_layers = 2
            self.rnn_units = 64
            self.filter_type = 'dual_random_walk'
            self.max_diffusion_step = 2
            self.dcgru_activation = 'tanh'
            self.dropout = 0.0
            self.use_curriculum_learning = False
            self.cl_decay_steps = 3000
            self.max_grad_norm = 5.0
            self.top_k = 3
    
    model_args = Args()
    
    model = DCRNNModel_classification(
        args=model_args,
        num_classes=args.num_classes,
        device=device
    ).to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup training
    if args.num_classes == 1:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    logger.info(f"Starting training for {args.num_epochs} epochs...")
    
    for epoch in range(args.num_epochs):
        logger.info(f"\nEpoch {epoch+1}/{args.num_epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, logger)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, dev_loader, criterion, device, logger)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        logger.info(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, os.path.join(args.save_dir, 'best_model.pth'))
            logger.info("Saved best model!")
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accs': train_accs,
                'val_accs': val_accs,
            }, os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    # Test on test set
    logger.info("Evaluating on test set...")
    test_loss, test_acc = validate_epoch(model, test_loader, criterion, device, logger)
    logger.info(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
    
    # Save final model and training history
    torch.save({
        'epoch': args.num_epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'test_loss': test_loss,
        'test_acc': test_acc,
    }, os.path.join(args.save_dir, 'final_model.pth'))
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'best_val_loss': best_val_loss,
        'final_val_acc': val_accs[-1],
        'training_completed': datetime.now().isoformat()
    }
    
    with open(os.path.join(args.save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info(f"\nTraining completed!")
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Final validation accuracy: {val_accs[-1]:.2f}%")
    logger.info(f"Test accuracy: {test_acc:.2f}%")
    logger.info(f"Results saved to: {args.save_dir}")

if __name__ == '__main__':
    main()
