"""
Dataset Loading and Processing for MiniGPT

This module handles:
1. Loading text data from files
2. Tokenization
3. Creating training examples (sequences)
4. PyTorch Dataset and DataLoader creation

For training, we use the standard language modeling objective:
given a sequence of tokens, predict the next token at each position.

NOTE: Optimized for 8GB RAM systems - uses chunked processing and memory mapping.
"""

import os
import gc
import random
from typing import List, Optional, Tuple, Iterator
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from tokenizer import BPETokenizer, get_tokenizer


class TextDataset(Dataset):
    """
    Dataset for language modeling
    
    Takes tokenized text and creates overlapping sequences of fixed length.
    Each example is (input_ids, target_ids) where target is input shifted by 1.
    """
    
    def __init__(
        self,
        data: List[int],
        seq_len: int,
        stride: Optional[int] = None
    ):
        """
        Args:
            data: List of token IDs
            seq_len: Length of each sequence
            stride: Step between sequences (default: seq_len for no overlap)
        """
        self.data = data
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len
        
        # Calculate number of sequences
        self.n_sequences = max(0, (len(data) - seq_len) // self.stride + 1)
    
    def __len__(self) -> int:
        return self.n_sequences
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a training example
        
        Returns:
            input_ids: Token IDs for input, shape (seq_len,)
            target_ids: Token IDs for target (shifted by 1), shape (seq_len,)
        """
        start = idx * self.stride
        end = start + self.seq_len + 1  # +1 for target
        
        chunk = self.data[start:end]
        
        # Input is all tokens except last
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        # Target is all tokens except first (shifted by 1)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        
        return x, y


class StreamingTextDataset(Dataset):
    """
    Memory-efficient dataset that reads from disk on demand.
    Better for very large datasets that don't fit in memory.
    """
    
    def __init__(
        self,
        data_path: str,
        tokenizer,
        seq_len: int,
        cache_size: int = 10000
    ):
        """
        Args:
            data_path: Path to tokenized data file (.bin)
            tokenizer: Tokenizer instance
            seq_len: Sequence length
            cache_size: Number of sequences to cache in memory
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        
        # Memory-map the data file for efficient access
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')
        self.n_sequences = len(self.data) // seq_len
    
    def __len__(self) -> int:
        return self.n_sequences
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        
        chunk = self.data[start:end].astype(np.int64)
        
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        
        return x, y


def load_text_files(data_dir: str, encoding: str = 'utf-8') -> str:
    """
    Load all text files from a directory
    
    Args:
        data_dir: Directory containing .txt files
        encoding: File encoding
    
    Returns:
        Concatenated text from all files
    """
    all_text = []
    
    if os.path.isfile(data_dir):
        # Single file
        with open(data_dir, 'r', encoding=encoding, errors='ignore') as f:
            return f.read()
    
    # Directory of files
    txt_files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
    
    if not txt_files:
        raise ValueError(f"No .txt files found in {data_dir}")
    
    print(f"Loading {len(txt_files)} text files...")
    
    for filename in tqdm(txt_files):
        filepath = os.path.join(data_dir, filename)
        try:
            with open(filepath, 'r', encoding=encoding, errors='ignore') as f:
                all_text.append(f.read())
        except Exception as e:
            print(f"Warning: Could not read {filename}: {e}")
    
    return '\n\n'.join(all_text)


def load_text_files_chunked(
    data_dir: str,
    max_bytes: int = 50 * 1024 * 1024,  # 50MB default for 8GB RAM
    encoding: str = 'utf-8'
) -> str:
    """
    Memory-efficient text loading with size limit
    
    For 8GB RAM systems, we limit how much text we load at once.
    
    Args:
        data_dir: Directory containing .txt files
        max_bytes: Maximum bytes to load (default 50MB)
        encoding: File encoding
    
    Returns:
        Concatenated text (up to max_bytes)
    """
    chunks = []
    total_bytes = 0
    
    if os.path.isfile(data_dir):
        # Single file
        with open(data_dir, 'r', encoding=encoding, errors='ignore') as f:
            while total_bytes < max_bytes:
                chunk = f.read(1024 * 1024)  # Read 1MB at a time
                if not chunk:
                    break
                chunks.append(chunk)
                total_bytes += len(chunk.encode('utf-8'))
        return ''.join(chunks)
    
    # Directory of files
    txt_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.txt')])
    
    if not txt_files:
        raise ValueError(f"No .txt files found in {data_dir}")
    
    print(f"Found {len(txt_files)} text files, loading up to {max_bytes / 1_000_000:.0f}MB...")
    
    for filename in txt_files:
        if total_bytes >= max_bytes:
            print(f"Reached {max_bytes / 1_000_000:.0f}MB limit, stopping load")
            break
            
        filepath = os.path.join(data_dir, filename)
        try:
            with open(filepath, 'r', encoding=encoding, errors='ignore') as f:
                while total_bytes < max_bytes:
                    chunk = f.read(512 * 1024)  # Read 512KB at a time
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total_bytes += len(chunk.encode('utf-8'))
            chunks.append('\n\n')  # Separator between files
        except Exception as e:
            print(f"Warning: Could not read {filename}: {e}")
    
    result = ''.join(chunks)
    del chunks
    gc.collect()
    
    return result


def prepare_data(
    data_dir: str,
    tokenizer_path: str,
    output_dir: str = "processed/",
    seq_len: int = 256,
    train_split: float = 0.9,
    vocab_size: int = 5000,
    tokenizer_type: str = "bpe",
    max_text_mb: int = 50  # Limit text loading for 8GB RAM
) -> Tuple[str, str, int]:
    """
    Prepare data for training (memory-efficient for 8GB RAM)
    
    1. Load text files in chunks
    2. Train or load tokenizer
    3. Tokenize in chunks
    4. Save as binary files for efficient loading
    
    Args:
        data_dir: Directory with text files
        tokenizer_path: Path to save/load tokenizer
        output_dir: Directory for processed data
        seq_len: Sequence length for training
        train_split: Fraction of data for training
        vocab_size: Vocabulary size for tokenizer
        tokenizer_type: Type of tokenizer to use
        max_text_mb: Maximum MB of text to load (for memory safety)
    
    Returns:
        (train_path, val_path, vocab_size)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load text with memory limit
    print(f"Loading text data (max {max_text_mb}MB for memory safety)...")
    text = load_text_files_chunked(data_dir, max_bytes=max_text_mb * 1024 * 1024)
    print(f"Loaded {len(text):,} characters ({len(text) / 1_000_000:.1f}MB)")
    
    # Train or load tokenizer
    if os.path.exists(tokenizer_path):
        print(f"Loading tokenizer from {tokenizer_path}")
        tokenizer = get_tokenizer(tokenizer_type, vocab_size=vocab_size)
        tokenizer.load(tokenizer_path)
    else:
        print(f"Training {tokenizer_type} tokenizer with vocab_size={vocab_size}...")
        tokenizer = get_tokenizer(tokenizer_type, vocab_size=vocab_size)
        tokenizer.train(text)
        tokenizer.save(tokenizer_path)
    
    # Tokenize
    print("Tokenizing...")
    tokens = tokenizer.encode(text)
    print(f"Total tokens: {len(tokens):,}")
    print(f"Compression ratio: {len(text) / len(tokens):.2f} chars/token")
    
    # Split into train/val
    n_train = int(len(tokens) * train_split)
    train_tokens = tokens[:n_train]
    val_tokens = tokens[n_train:]
    
    print(f"Train tokens: {len(train_tokens):,}")
    print(f"Val tokens: {len(val_tokens):,}")
    
    # Save as binary files (uint16 is enough for vocab < 65536)
    train_path = os.path.join(output_dir, "train.bin")
    val_path = os.path.join(output_dir, "val.bin")
    
    train_arr = np.array(train_tokens, dtype=np.uint16)
    val_arr = np.array(val_tokens, dtype=np.uint16)
    
    train_arr.tofile(train_path)
    val_arr.tofile(val_path)
    
    print(f"Saved processed data to {output_dir}")
    
    return train_path, val_path, tokenizer.vocab_size


def create_dataloaders(
    train_data: List[int],
    val_data: List[int],
    seq_len: int,
    batch_size: int,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for training and validation
    
    Args:
        train_data: Training token IDs
        val_data: Validation token IDs
        seq_len: Sequence length
        batch_size: Batch size
        num_workers: Number of data loading workers
    
    Returns:
        (train_loader, val_loader)
    """
    train_dataset = TextDataset(train_data, seq_len)
    val_dataset = TextDataset(val_data, seq_len)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def create_dataloaders_from_files(
    train_path: str,
    val_path: str,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """
    Create DataLoaders from binary token files
    """
    # Load data from binary files
    train_data = np.fromfile(train_path, dtype=np.uint16).tolist()
    val_data = np.fromfile(val_path, dtype=np.uint16).tolist()
    
    return create_dataloaders(train_data, val_data, seq_len, batch_size, num_workers)


class ConversationDataset(Dataset):
    """
    Dataset for fine-tuning on conversational data
    
    Expects data in the format:
    User: <user message>
    Assistant: <assistant response>
    
    Or JSON format with "prompt" and "response" fields.
    """
    
    def __init__(
        self,
        conversations: List[dict],
        tokenizer,
        max_len: int = 512
    ):
        """
        Args:
            conversations: List of {"prompt": ..., "response": ...} dicts
            tokenizer: Tokenizer instance
            max_len: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.examples = []
        
        # Process conversations into training examples
        for conv in conversations:
            prompt = conv.get("prompt", conv.get("input", ""))
            response = conv.get("response", conv.get("output", ""))
            
            # Format as conversation
            text = f"User: {prompt}\nAssistant: {response}"
            
            # Tokenize
            tokens = tokenizer.encode(text)
            
            # Truncate if too long
            if len(tokens) > max_len:
                tokens = tokens[:max_len]
            
            self.examples.append(tokens)
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.examples[idx]
        
        # Pad if necessary
        if len(tokens) < self.max_len:
            padding = [self.tokenizer.pad_token_id] * (self.max_len - len(tokens))
            tokens = tokens + padding
        
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        
        return x, y


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare data for training")
    parser.add_argument("--data_dir", type=str, default="data/", help="Data directory")
    parser.add_argument("--output_dir", type=str, default="processed/", help="Output directory")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer.json", help="Tokenizer path")
    parser.add_argument("--vocab_size", type=int, default=10000, help="Vocabulary size")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length")
    parser.add_argument("--train_split", type=float, default=0.9, help="Train/val split")
    
    args = parser.parse_args()
    
    # Prepare data
    train_path, val_path, vocab_size = prepare_data(
        data_dir=args.data_dir,
        tokenizer_path=args.tokenizer_path,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        train_split=args.train_split,
        vocab_size=args.vocab_size
    )
    
    print(f"\nData preparation complete!")
    print(f"Train data: {train_path}")
    print(f"Val data: {val_path}")
    print(f"Vocab size: {vocab_size}")
