"""
MiniGPT Model Architecture

Implementation of the GPT (Generative Pre-trained Transformer) architecture
following the design principles from GPT-2 and GPT-3.

Key Components:
1. Token + Positional Embeddings
2. Transformer Decoder Blocks (N layers)
   - Multi-Head Causal Self-Attention
   - Position-wise Feed-Forward Network
   - Layer Normalization (Pre-LN)
   - Residual Connections
3. Output projection to vocabulary

Reference: "Language Models are Few-Shot Learners" (GPT-3 paper)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention
    
    This is the core mechanism that allows each token to attend to all
    previous tokens in the sequence (but not future tokens - that's the "causal" part).
    
    The attention mechanism computes:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    
    Multi-head means we do this multiple times in parallel with different
    learned projections, then concatenate the results.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.n_embd % config.n_heads == 0
        
        self.n_heads = config.n_heads
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_heads
        self.dropout = config.dropout
        
        # Key, Query, Value projections for all heads combined
        # This is more efficient than separate projections per head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        
        # Regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        # Causal mask to ensure attention only looks at previous tokens
        # This is a lower triangular matrix
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
            .view(1, 1, config.max_seq_len, config.max_seq_len)
        )
    
    def forward(self, x):
        """
        Forward pass for self-attention
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, n_embd)
        
        Returns:
            Output tensor of shape (batch_size, seq_len, n_embd)
        """
        B, T, C = x.size()  # batch, sequence length, embedding dim
        
        # Calculate Q, K, V for all heads in batch
        # Shape: (B, T, 3 * n_embd) -> 3 x (B, T, n_embd)
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        
        # Reshape for multi-head attention: (B, T, n_embd) -> (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores: (B, n_heads, T, T)
        # Scale by sqrt(head_dim) for stable gradients
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        # Apply causal mask: prevent attending to future tokens
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax to get attention weights
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        # Apply attention to values
        y = att @ v  # (B, n_heads, T, head_dim)
        
        # Reshape back: (B, n_heads, T, head_dim) -> (B, T, n_embd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        
        return y


class MLP(nn.Module):
    """
    Position-wise Feed-Forward Network (MLP)
    
    A simple two-layer neural network applied to each position independently.
    This allows the model to process information after the attention step.
    
    Architecture: Linear -> GELU -> Linear -> Dropout
    
    The hidden dimension is typically 4x the embedding dimension (following GPT-2/3).
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        
        # Expand to 4x, then project back (standard GPT architecture)
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        
        # GELU activation (used in GPT-2/3 instead of ReLU)
        self.act = nn.GELU()
    
    def forward(self, x):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer Decoder Block
    
    This is the core building block of GPT, repeated N times.
    
    Architecture (Pre-LN variant for better training stability):
    x -> LayerNorm -> Attention -> + -> LayerNorm -> MLP -> +
    |__________________________|   |_______________________|
         (residual connection)         (residual connection)
    
    Pre-LN (used here) puts LayerNorm before attention/MLP,
    which helps with gradient flow in deep networks.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        
        # Layer normalization (Pre-LN variant)
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        
        # Attention and MLP
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
    
    def forward(self, x):
        # Attention block with residual connection
        x = x + self.attn(self.ln_1(x))
        
        # MLP block with residual connection
        x = x + self.mlp(self.ln_2(x))
        
        return x


class MiniGPT(nn.Module):
    """
    MiniGPT: A minimal GPT implementation
    
    Architecture:
    1. Token Embedding: Maps token IDs to vectors
    2. Position Embedding: Adds positional information
    3. Transformer Blocks: N decoder layers
    4. Final LayerNorm
    5. Output Projection: Maps to vocabulary logits
    
    Training objective: Next-token prediction (causal language modeling)
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Token embeddings: vocab_size -> n_embd
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        
        # Positional embeddings: learnable (not sinusoidal like original Transformer)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.n_embd)
        
        # Dropout after embeddings
        self.drop = nn.Dropout(config.dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # Final layer normalization
        self.ln_f = nn.LayerNorm(config.n_embd)
        
        # Output projection (language model head)
        # Maps from n_embd back to vocab_size for next-token prediction
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Weight tying: share weights between token embedding and output projection
        # This is a common technique that improves performance and reduces parameters
        self.tok_emb.weight = self.lm_head.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Apply special scaled init to residual projections (GPT-2 technique)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))
        
        # Report number of parameters
        print(f"MiniGPT initialized with {self.get_num_params()/1e6:.2f}M parameters")
    
    def _init_weights(self, module):
        """
        Initialize weights following GPT-2 paper
        
        - Linear layers: Normal distribution with std=0.02
        - Embeddings: Normal distribution with std=0.02
        - LayerNorm: bias=0, weight=1
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        
        Args:
            non_embedding: If True, exclude position embeddings from count
                          (since they're not trained during fine-tuning)
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.pos_emb.weight.numel()
        return n_params
    
    def forward(self, idx, targets=None):
        """
        Forward pass
        
        Args:
            idx: Input token indices, shape (batch_size, seq_len)
            targets: Target token indices for loss computation (optional)
        
        Returns:
            logits: Output logits, shape (batch_size, seq_len, vocab_size)
            loss: Cross-entropy loss (if targets provided)
        """
        device = idx.device
        B, T = idx.size()
        
        assert T <= self.config.max_seq_len, \
            f"Sequence length {T} exceeds maximum {self.config.max_seq_len}"
        
        # Create position indices: [0, 1, 2, ..., T-1]
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        
        # Get embeddings
        tok_emb = self.tok_emb(idx)      # (B, T, n_embd)
        pos_emb = self.pos_emb(pos)      # (T, n_embd)
        
        # Combine token and position embeddings
        x = self.drop(tok_emb + pos_emb)
        
        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Project to vocabulary
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy: (B*T, vocab_size) and (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1  # Ignore padding tokens
            )
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        """
        Generate new tokens autoregressively
        
        Args:
            idx: Starting token indices, shape (batch_size, seq_len)
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k most likely tokens
            top_p: If set, use nucleus sampling with this threshold
        
        Returns:
            Generated token indices, shape (batch_size, seq_len + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop sequence if it exceeds max length
            idx_cond = idx if idx.size(1) <= self.config.max_seq_len else idx[:, -self.config.max_seq_len:]
            
            # Forward pass
            logits, _ = self(idx_cond)
            
            # Get logits for last position only
            logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Apply nucleus (top-p) sampling
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx
    
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        Configure AdamW optimizer with weight decay
        
        Following GPT-3, we apply weight decay only to weight matrices,
        not to biases, LayerNorm parameters, or embeddings.
        """
        # Separate parameters into those that should and shouldn't have weight decay
        decay = set()
        no_decay = set()
        
        whitelist_weight_modules = (nn.Linear,)
        blacklist_weight_modules = (nn.LayerNorm, nn.Embedding)
        
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = f'{mn}.{pn}' if mn else pn
                
                if pn.endswith('bias'):
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
        
        # Handle weight tying: lm_head.weight is tied to tok_emb.weight
        # So lm_head.weight won't appear in named_parameters()
        # Remove it from decay set if present
        decay.discard('lm_head.weight')
        
        # Validate that we've covered all parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        
        assert len(inter_params) == 0, f"Parameters in both decay/no_decay: {inter_params}"
        
        # Check for uncovered params (but allow for tied weights)
        uncovered = param_dict.keys() - union_params
        if uncovered:
            print(f"Warning: Parameters not in either set (may be tied): {uncovered}")
        
        # Create optimizer groups - only include params that exist
        decay_params = [param_dict[pn] for pn in sorted(decay) if pn in param_dict]
        no_decay_params = [param_dict[pn] for pn in sorted(no_decay) if pn in param_dict]
        
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        # Use fused AdamW if available (faster on CUDA)
        use_fused = device_type == 'cuda' and 'fused' in torch.optim.AdamW.__init__.__code__.co_varnames
        
        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=learning_rate,
            betas=betas,
            fused=use_fused if use_fused else False
        )
        
        return optimizer


if __name__ == "__main__":
    # Test the model
    from config import get_model_config
    
    config = get_model_config("small")
    model = MiniGPT(config)
    
    # Test forward pass
    x = torch.randint(0, config.vocab_size, (2, 64))  # batch=2, seq_len=64
    logits, loss = model(x, x)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test generation
    generated = model.generate(x[:, :10], max_new_tokens=20, temperature=0.8, top_k=50)
    print(f"Generated shape: {generated.shape}")
