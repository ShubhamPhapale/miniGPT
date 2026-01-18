"""
Memory-Efficient BPE Tokenizer for MiniGPT

Optimized for systems with limited RAM (8GB or less).
Uses chunked processing and sampling to avoid loading entire dataset into memory.
"""

import os
import json
import gc
from collections import Counter
from typing import List, Dict, Tuple, Iterator
from tqdm import tqdm

# Try to import regex, fall back to re
try:
    import regex as re
except ImportError:
    import re


class SimpleTokenizer:
    """
    A simple character-level tokenizer for educational purposes.
    Fast to train but produces longer sequences than BPE.
    """
    
    def __init__(self):
        self.char_to_id: Dict[str, int] = {}
        self.id_to_char: Dict[int, str] = {}
        self.vocab_size: int = 0
        
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        
    def train(self, text: str):
        """Build vocabulary from text"""
        chars = sorted(set(text))
        special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
        self.char_to_id = {token: i for i, token in enumerate(special_tokens)}
        offset = len(special_tokens)
        
        for i, char in enumerate(chars):
            self.char_to_id[char] = i + offset
        
        self.id_to_char = {i: char for char, i in self.char_to_id.items()}
        self.vocab_size = len(self.char_to_id)
        print(f"Vocabulary size: {self.vocab_size}")
    
    def encode(self, text: str) -> List[int]:
        return [self.char_to_id.get(char, self.char_to_id[self.unk_token]) for char in text]
    
    def decode(self, ids: List[int]) -> str:
        return ''.join(self.id_to_char.get(i, self.unk_token) for i in ids)
    
    def save(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'char_to_id': self.char_to_id, 'vocab_size': self.vocab_size}, f, ensure_ascii=False, indent=2)
    
    def load(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.char_to_id = data['char_to_id']
            self.id_to_char = {int(i): char for char, i in self.char_to_id.items()}
            self.vocab_size = data['vocab_size']


class BPETokenizer:
    """
    Memory-Efficient Byte-Pair Encoding Tokenizer
    
    Optimized for low-RAM systems (8GB or less):
    - Uses sampling instead of full dataset for pair statistics
    - Processes data in chunks
    - Explicitly manages memory with garbage collection
    """
    
    def __init__(self, vocab_size: int = 5000):
        self.vocab_size = vocab_size
        self.merges: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {}
        self.inverse_vocab: Dict[bytes, int] = {}
        
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3,
        }
    
    def _get_stats_from_chunk(self, ids: List[int], stats: Counter):
        """Update pair statistics from a chunk of IDs"""
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            stats[pair] += 1
    
    def _merge(self, ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        """Merge all occurrences of pair into new_id"""
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids
    
    def _read_file_in_chunks(self, filepath: str, chunk_size: int = 512 * 1024) -> Iterator[str]:
        """Read file in chunks to save memory"""
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                yield chunk
    
    def train_from_files(
        self,
        file_paths: List[str],
        sample_size: int = 5_000_000,  # 5MB sample for pair statistics (reduced for 8GB RAM)
        verbose: bool = True
    ):
        """
        Memory-efficient training from files
        
        Instead of loading entire dataset, we sample a portion for learning merges.
        """
        num_base_tokens = 256
        num_special = len(self.special_tokens)
        
        # Initialize vocabulary with bytes
        self.vocab = {i + num_special: bytes([i]) for i in range(num_base_tokens)}
        for token, idx in self.special_tokens.items():
            self.vocab[idx] = token.encode('utf-8')
        
        if verbose:
            print(f"Sampling up to {sample_size / 1_000_000:.1f}MB of text for training...")
            print("(This keeps memory usage low on 8GB systems)")
        
        sampled_text = []
        total_sampled = 0
        
        for filepath in file_paths:
            if total_sampled >= sample_size:
                break
            
            for chunk in self._read_file_in_chunks(filepath, chunk_size=256 * 1024):
                sampled_text.append(chunk)
                total_sampled += len(chunk.encode('utf-8'))
                
                if total_sampled >= sample_size:
                    break
        
        # Combine sampled text
        text = ''.join(sampled_text)
        del sampled_text
        gc.collect()
        
        if verbose:
            print(f"Sampled {len(text):,} characters ({total_sampled / 1_000_000:.1f}MB)")
        
        # Convert to bytes and IDs
        text_bytes = text.encode('utf-8')
        del text
        gc.collect()
        
        ids = [b + num_special for b in text_bytes]
        original_len = len(text_bytes)
        del text_bytes
        gc.collect()
        
        # Number of merges to perform
        num_merges = self.vocab_size - num_base_tokens - num_special
        
        if verbose:
            print(f"Training BPE with {num_merges} merges on {len(ids):,} tokens...")
            print(f"Estimated memory: ~{len(ids) * 8 / 1_000_000:.1f}MB for token list")
            pbar = tqdm(total=num_merges, desc="BPE Training")
        
        for i in range(num_merges):
            # Find most frequent pair
            stats = Counter()
            self._get_stats_from_chunk(ids, stats)
            
            if not stats:
                if verbose:
                    print(f"No more pairs to merge at iteration {i}")
                break
            
            pair = max(stats, key=stats.get)
            del stats
            
            # Create new token
            new_id = num_base_tokens + num_special + i
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            
            # Apply merge
            ids = self._merge(ids, pair, new_id)
            
            if verbose:
                pbar.update(1)
                if (i + 1) % 200 == 0:
                    compression = original_len / len(ids) if len(ids) > 0 else 0
                    pbar.set_postfix({
                        "vocab": len(self.vocab),
                        "tokens": len(ids),
                        "ratio": f"{compression:.2f}x"
                    })
                    gc.collect()
        
        if verbose:
            pbar.close()
            compression = original_len / len(ids) if len(ids) > 0 else 0
            print(f"Final vocabulary size: {len(self.vocab)}")
            print(f"Compression ratio: {compression:.2f}x")
        
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        del ids
        gc.collect()
    
    def train(self, text: str, verbose: bool = True):
        """
        Train BPE on text string (for smaller datasets)
        """
        # Limit text size for memory safety on 8GB systems
        max_chars = 5_000_000  # 5M chars max
        if len(text) > max_chars:
            if verbose:
                print(f"Text too large ({len(text):,} chars), sampling {max_chars:,} chars...")
            chunk_size = max_chars // 10
            indices = [i * len(text) // 10 for i in range(10)]
            text = ''.join(text[i:i+chunk_size] for i in indices)
        
        num_base_tokens = 256
        num_special = len(self.special_tokens)
        
        self.vocab = {i + num_special: bytes([i]) for i in range(num_base_tokens)}
        for token, idx in self.special_tokens.items():
            self.vocab[idx] = token.encode('utf-8')
        
        text_bytes = text.encode('utf-8')
        ids = [b + num_special for b in text_bytes]
        original_len = len(text_bytes)
        
        del text_bytes
        gc.collect()
        
        num_merges = self.vocab_size - num_base_tokens - num_special
        
        if verbose:
            print(f"Training BPE with {num_merges} merges on {len(ids):,} tokens...")
            pbar = tqdm(total=num_merges, desc="BPE Training")
        
        for i in range(num_merges):
            stats = Counter()
            self._get_stats_from_chunk(ids, stats)
            
            if not stats:
                break
            
            pair = max(stats, key=stats.get)
            del stats
            
            new_id = num_base_tokens + num_special + i
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            ids = self._merge(ids, pair, new_id)
            
            if verbose:
                pbar.update(1)
                if (i + 1) % 200 == 0:
                    compression = original_len / len(ids) if len(ids) > 0 else 0
                    pbar.set_postfix({"vocab_size": len(self.vocab), "compression": f"{compression:.2f}x"})
                    gc.collect()
        
        if verbose:
            pbar.close()
            compression = original_len / len(ids) if len(ids) > 0 else 0
            print(f"Final vocabulary size: {len(self.vocab)}")
            print(f"Compression ratio: {compression:.2f}x")
        
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        gc.collect()
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs"""
        text_bytes = text.encode('utf-8')
        ids = [b + len(self.special_tokens) for b in text_bytes]
        
        while len(ids) >= 2:
            pairs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
            merge_pair = None
            merge_idx = float('inf')
            
            for pair in pairs:
                if pair in self.merges:
                    idx = self.merges[pair]
                    if idx < merge_idx:
                        merge_idx = idx
                        merge_pair = pair
            
            if merge_pair is None:
                break
            
            ids = self._merge(ids, merge_pair, self.merges[merge_pair])
        
        return ids
    
    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to text"""
        text_bytes = b''.join(self.vocab.get(i, b'') for i in ids)
        return text_bytes.decode('utf-8', errors='replace')
    
    def save(self, path: str):
        merges_serializable = {f"{k[0]},{k[1]}": v for k, v in self.merges.items()}
        vocab_serializable = {k: list(v) for k, v in self.vocab.items()}
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab_size': self.vocab_size,
                'merges': merges_serializable,
                'vocab': vocab_serializable,
                'special_tokens': self.special_tokens
            }, f)
        print(f"Tokenizer saved to {path}")
    
    def load(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab_size = data['vocab_size']
        self.special_tokens = data['special_tokens']
        self.merges = {tuple(map(int, k.split(','))): v for k, v in data['merges'].items()}
        self.vocab = {int(k): bytes(v) for k, v in data['vocab'].items()}
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"Tokenizer loaded from {path}")
    
    @property
    def bos_token_id(self) -> int:
        return self.special_tokens["<BOS>"]
    
    @property
    def eos_token_id(self) -> int:
        return self.special_tokens["<EOS>"]
    
    @property
    def pad_token_id(self) -> int:
        return self.special_tokens["<PAD>"]
    
    @property
    def unk_token_id(self) -> int:
        return self.special_tokens["<UNK>"]


class TiktokenWrapper:
    """
    Wrapper around tiktoken - most memory efficient option.
    Uses pre-trained GPT-2 vocabulary, no training needed.
    """
    
    def __init__(self, encoding_name: str = "gpt2"):
        try:
            import tiktoken
            self.enc = tiktoken.get_encoding(encoding_name)
            self.vocab_size = self.enc.n_vocab
            print(f"Loaded tiktoken '{encoding_name}' with vocab size {self.vocab_size}")
        except ImportError:
            raise ImportError("Please install tiktoken: pip install tiktoken")
    
    def encode(self, text: str) -> List[int]:
        return self.enc.encode(text)
    
    def decode(self, ids: List[int]) -> str:
        return self.enc.decode(ids)
    
    def save(self, path: str):
        # Save a marker file so we know to use tiktoken
        with open(path, 'w') as f:
            json.dump({'type': 'tiktoken', 'encoding': 'gpt2', 'vocab_size': self.vocab_size}, f)
        print(f"Tiktoken config saved to {path}")
    
    def load(self, path: str):
        print("Tiktoken uses pre-trained vocabularies - no load needed")
    
    @property
    def bos_token_id(self) -> int:
        return 50256
    
    @property
    def eos_token_id(self) -> int:
        return 50256
    
    @property
    def pad_token_id(self) -> int:
        return 50256
    
    @property
    def unk_token_id(self) -> int:
        return 50256


def get_tokenizer(tokenizer_type: str = "bpe", vocab_size: int = 5000, **kwargs):
    """Factory function to get a tokenizer"""
    if tokenizer_type == "simple":
        return SimpleTokenizer()
    elif tokenizer_type == "bpe":
        return BPETokenizer(vocab_size=vocab_size)
    elif tokenizer_type == "tiktoken":
        return TiktokenWrapper(**kwargs)
    else:
        raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train or test tokenizer (optimized for 8GB RAM)")
    parser.add_argument("--train", action="store_true", help="Train tokenizer")
    parser.add_argument("--data_dir", type=str, default="data/", help="Directory with text files")
    parser.add_argument("--vocab_size", type=int, default=5000, help="Vocabulary size (default: 5000 for low memory)")
    parser.add_argument("--output", type=str, default="tokenizer.json", help="Output file")
    parser.add_argument("--type", type=str, default="bpe", choices=["simple", "bpe", "tiktoken"], help="Tokenizer type")
    parser.add_argument("--sample_mb", type=int, default=5, help="MB of text to sample for training (default: 5)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("MiniGPT Tokenizer - Optimized for 8GB RAM")
    print("=" * 60)
    
    if args.type == "tiktoken":
        print("\nUsing pre-trained tiktoken tokenizer (most memory efficient)")
        print("No training needed - uses GPT-2 vocabulary")
        tokenizer = TiktokenWrapper("gpt2")
        tokenizer.save(args.output)
        
    elif args.train:
        print(f"\nFinding text files in {args.data_dir}...")
        
        file_paths = []
        total_size = 0
        
        if os.path.isdir(args.data_dir):
            for filename in os.listdir(args.data_dir):
                if filename.endswith('.txt'):
                    filepath = os.path.join(args.data_dir, filename)
                    file_size = os.path.getsize(filepath) / (1024 * 1024)
                    total_size += file_size
                    file_paths.append(filepath)
                    print(f"  Found: {filename} ({file_size:.1f} MB)")
        else:
            file_paths = [args.data_dir]
            total_size = os.path.getsize(args.data_dir) / (1024 * 1024)
        
        if not file_paths:
            print(f"No .txt files found in {args.data_dir}")
            exit(1)
        
        print(f"\nTotal data size: {total_size:.1f} MB")
        print(f"Will sample: {args.sample_mb} MB for training")
        print(f"Target vocab size: {args.vocab_size}")
        print()
        
        tokenizer = BPETokenizer(vocab_size=args.vocab_size)
        tokenizer.train_from_files(
            file_paths,
            sample_size=args.sample_mb * 1024 * 1024
        )
        tokenizer.save(args.output)
        
        # Test
        test_text = "Hello, world! This is a test."
        encoded = tokenizer.encode(test_text)
        decoded = tokenizer.decode(encoded)
        
        print(f"\nTest:")
        print(f"  Original: {test_text}")
        print(f"  Encoded:  {encoded}")
        print(f"  Decoded:  {decoded}")
        print(f"  Match:    {test_text == decoded}")
    else:
        print("\nUsage:")
        print("  Train BPE:     python tokenizer.py --train --data_dir data/ --vocab_size 5000")
        print("  Use tiktoken:  python tokenizer.py --type tiktoken")
