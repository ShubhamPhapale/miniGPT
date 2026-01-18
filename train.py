"""
Training Script for MiniGPT

This implements the training loop for the GPT model, including:
1. Learning rate scheduling (cosine decay with warmup)
2. Gradient accumulation for larger effective batch sizes
3. Gradient clipping for training stability
4. Checkpointing and logging
5. Validation evaluation

Usage:
    python train.py --data_dir data/ --model_size small --epochs 10
"""

import os
import time
import math
import argparse
from datetime import datetime
from typing import Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import ModelConfig, TrainingConfig, get_model_config
from model import MiniGPT
from dataset import (
    prepare_data,
    create_dataloaders_from_files,
    TextDataset
)
from tokenizer import get_tokenizer


def get_lr(step: int, config: TrainingConfig, total_steps: int) -> float:
    """
    Learning rate schedule with linear warmup and cosine decay
    
    This follows the GPT-3 training procedure:
    1. Linear warmup for `warmup_steps` steps
    2. Cosine decay from peak LR to `min_lr`
    
    Args:
        step: Current training step
        config: Training configuration
        total_steps: Total number of training steps
    
    Returns:
        Learning rate for current step
    """
    # Linear warmup
    if step < config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    
    # Cosine decay
    if step > total_steps:
        return config.min_lr
    
    decay_ratio = (step - config.warmup_steps) / (total_steps - config.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


@torch.no_grad()
def evaluate(model: MiniGPT, val_loader: DataLoader, device: str, max_batches: int = 50) -> float:
    """
    Evaluate model on validation set
    
    Args:
        model: The model to evaluate
        val_loader: Validation DataLoader
        device: Device to use
        max_batches: Maximum batches to evaluate (for speed)
    
    Returns:
        Average validation loss
    """
    model.eval()
    losses = []
    
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    
    model.train()
    return sum(losses) / len(losses) if losses else float('inf')


def save_checkpoint(
    model: MiniGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss: float,
    config: dict,
    path: str
):
    """Save a training checkpoint"""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step,
        'loss': loss,
        'config': config
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(
    path: str,
    model: MiniGPT,
    optimizer: Optional[torch.optim.Optimizer] = None
) -> Tuple[int, float]:
    """
    Load a training checkpoint
    
    Returns:
        (step, loss) from the checkpoint
    """
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint.get('step', 0), checkpoint.get('loss', float('inf'))


def train(
    model_config: ModelConfig,
    train_config: TrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    resume_path: Optional[str] = None
):
    """
    Main training loop
    
    Args:
        model_config: Model configuration
        train_config: Training configuration
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        resume_path: Path to checkpoint to resume from
    """
    # Setup
    device = train_config.get_device()
    print(f"Using device: {device}")
    
    # Create model
    model = MiniGPT(model_config).to(device)
    
    # Optionally compile model (PyTorch 2.0+)
    if train_config.compile and hasattr(torch, 'compile'):
        print("Compiling model...")
        model = torch.compile(model)
    
    # Create optimizer
    optimizer = model.configure_optimizers(
        weight_decay=train_config.weight_decay,
        learning_rate=train_config.learning_rate,
        betas=(train_config.beta1, train_config.beta2),
        device_type=device
    )
    
    # Resume from checkpoint if specified
    start_step = 0
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from {resume_path}")
        start_step, _ = load_checkpoint(resume_path, model, optimizer)
    
    # Calculate total steps
    steps_per_epoch = len(train_loader) // train_config.grad_accum_steps
    total_steps = steps_per_epoch * train_config.max_epochs
    
    if train_config.max_steps:
        total_steps = min(total_steps, train_config.max_steps)
    
    print(f"\nTraining Configuration:")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {total_steps}")
    print(f"  Effective batch size: {train_config.batch_size * train_config.grad_accum_steps}")
    
    # Create checkpoint directory
    os.makedirs(train_config.checkpoint_dir, exist_ok=True)
    
    # Training loop
    model.train()
    step = start_step
    best_val_loss = float('inf')
    
    # For logging
    train_losses = []
    log_interval_losses = []
    
    print("\nStarting training...")
    start_time = time.time()
    
    data_iter = iter(train_loader)
    
    pbar = tqdm(range(start_step, total_steps), desc="Training", initial=start_step, total=total_steps)
    
    for step in pbar:
        # Get learning rate for this step
        lr = get_lr(step, train_config, total_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Gradient accumulation
        optimizer.zero_grad()
        accum_loss = 0.0
        
        for micro_step in range(train_config.grad_accum_steps):
            # Get batch
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x, y = next(data_iter)
            
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            _, loss = model(x, y)
            
            # Scale loss for gradient accumulation
            loss = loss / train_config.grad_accum_steps
            accum_loss += loss.item()
            
            # Backward pass
            loss.backward()
        
        # Gradient clipping
        if train_config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        
        # Optimizer step
        optimizer.step()
        
        # Logging
        train_losses.append(accum_loss)
        log_interval_losses.append(accum_loss)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{accum_loss:.4f}',
            'lr': f'{lr:.2e}'
        })
        
        # Periodic logging
        if (step + 1) % train_config.log_every == 0:
            avg_loss = sum(log_interval_losses) / len(log_interval_losses)
            elapsed = time.time() - start_time
            tokens_per_sec = (step + 1 - start_step) * train_config.batch_size * train_config.grad_accum_steps * model_config.max_seq_len / elapsed
            
            print(f"\nStep {step + 1}/{total_steps} | Loss: {avg_loss:.4f} | LR: {lr:.2e} | {tokens_per_sec:.0f} tok/s")
            log_interval_losses = []
        
        # Validation
        if (step + 1) % train_config.eval_every == 0:
            val_loss = evaluate(model, val_loader, device)
            print(f"\nValidation loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model, optimizer, step + 1, val_loss,
                    {'model': model_config.__dict__, 'train': train_config.__dict__},
                    os.path.join(train_config.checkpoint_dir, 'best_model.pt')
                )
        
        # Regular checkpointing
        if (step + 1) % train_config.save_every == 0:
            save_checkpoint(
                model, optimizer, step + 1, accum_loss,
                {'model': model_config.__dict__, 'train': train_config.__dict__},
                os.path.join(train_config.checkpoint_dir, f'checkpoint_{step + 1}.pt')
            )
        
        # Check if we've reached max steps
        if train_config.max_steps and step + 1 >= train_config.max_steps:
            break
    
    # Final save
    save_checkpoint(
        model, optimizer, step + 1, train_losses[-1] if train_losses else float('inf'),
        {'model': model_config.__dict__, 'train': train_config.__dict__},
        os.path.join(train_config.checkpoint_dir, 'final_model.pt')
    )
    
    total_time = time.time() - start_time
    print(f"\nTraining complete!")
    print(f"Total time: {total_time / 3600:.2f} hours")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Final model saved to: {train_config.checkpoint_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train MiniGPT")
    
    # Data arguments
    parser.add_argument("--data_dir", type=str, default="data/", help="Directory with text files")
    parser.add_argument("--processed_dir", type=str, default="processed/", help="Directory for processed data")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer.json", help="Tokenizer path")
    
    # Model arguments
    parser.add_argument("--model_size", type=str, default="small", 
                        choices=["tiny", "small", "medium", "large"],
                        help="Model size preset")
    parser.add_argument("--vocab_size", type=int, default=10000, help="Vocabulary size")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (8 for 8GB RAM)")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/", help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    
    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile")
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Get model config
    model_config = get_model_config(args.model_size)
    model_config.vocab_size = args.vocab_size
    
    # Create training config
    train_config = TrainingConfig(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_epochs=args.epochs,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        compile=args.compile
    )
    
    # Prepare data (or load if already prepared)
    train_path = os.path.join(args.processed_dir, "train.bin")
    val_path = os.path.join(args.processed_dir, "val.bin")
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print("Preparing data...")
        train_path, val_path, vocab_size = prepare_data(
            data_dir=args.data_dir,
            tokenizer_path=args.tokenizer_path,
            output_dir=args.processed_dir,
            seq_len=model_config.max_seq_len,
            vocab_size=args.vocab_size
        )
        model_config.vocab_size = vocab_size
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_dataloaders_from_files(
        train_path=train_path,
        val_path=val_path,
        seq_len=model_config.max_seq_len,
        batch_size=train_config.batch_size
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Train
    train(
        model_config=model_config,
        train_config=train_config,
        train_loader=train_loader,
        val_loader=val_loader,
        resume_path=args.resume
    )


if __name__ == "__main__":
    main()
