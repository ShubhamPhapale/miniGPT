"""
Text Generation Utilities for MiniGPT

This module provides functions for generating text from trained models,
including different sampling strategies:
1. Greedy decoding (always pick most likely token)
2. Temperature sampling (adjust randomness)
3. Top-k sampling (only sample from top k tokens)
4. Top-p (nucleus) sampling (sample from tokens covering p probability mass)
"""

import torch
import torch.nn.functional as F
from typing import Optional, List
from config import ModelConfig, GenerationConfig
from model import MiniGPT
from tokenizer import BPETokenizer, get_tokenizer


def load_model(
    checkpoint_path: str,
    device: str = "auto"
) -> tuple:
    """
    Load a trained model from checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        (model, model_config)
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract config
    model_config_dict = checkpoint['config']['model']
    model_config = ModelConfig(**model_config_dict)
    
    # Create and load model
    model = MiniGPT(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, model_config, device


def generate_text(
    model: MiniGPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: str = "cpu",
    stop_tokens: Optional[List[str]] = None
) -> str:
    """
    Generate text from a prompt
    
    Args:
        model: Trained MiniGPT model
        tokenizer: Tokenizer instance
        prompt: Input prompt text
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (1.0 = neutral)
        top_k: Number of top tokens to consider (0 = disabled)
        top_p: Nucleus sampling threshold (1.0 = disabled)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty)
        device: Device to run on
        stop_tokens: List of strings that stop generation
    
    Returns:
        Generated text (including prompt)
    """
    model.eval()
    
    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    
    # Track generated tokens for repetition penalty
    generated_ids = list(input_ids)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop input if too long
            idx_cond = input_tensor if input_tensor.size(1) <= model.config.max_seq_len else input_tensor[:, -model.config.max_seq_len:]
            
            # Forward pass
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]  # Get last position
            
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated_ids):
                    logits[:, token_id] /= repetition_penalty
            
            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature
            
            # Apply top-k filtering
            if top_k > 0:
                indices_to_remove = logits < torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_tensor = torch.cat([input_tensor, next_token], dim=1)
            generated_ids.append(next_token.item())
            
            # Check for stop tokens
            if stop_tokens:
                current_text = tokenizer.decode(generated_ids)
                for stop_token in stop_tokens:
                    if stop_token in current_text[len(prompt):]:
                        # Remove everything after stop token
                        stop_idx = current_text.find(stop_token, len(prompt))
                        return current_text[:stop_idx]
            
            # Check for EOS token
            if hasattr(tokenizer, 'eos_token_id') and next_token.item() == tokenizer.eos_token_id:
                break
    
    # Decode and return
    return tokenizer.decode(generated_ids)


def generate_greedy(
    model: MiniGPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    device: str = "cpu"
) -> str:
    """
    Generate text using greedy decoding (always pick most likely token)
    
    This is deterministic and usually produces less diverse output.
    """
    return generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,  # Greedy
        top_k=1,
        top_p=1.0,
        repetition_penalty=1.0,
        device=device
    )


def generate_beam_search(
    model: MiniGPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    num_beams: int = 5,
    device: str = "cpu"
) -> str:
    """
    Generate text using beam search
    
    Maintains multiple hypotheses and returns the most likely sequence.
    Generally produces higher quality but less diverse output.
    """
    model.eval()
    
    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    
    # Initialize beams: list of (sequence, score)
    beams = [(input_ids, 0.0)]
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            all_candidates = []
            
            for seq, score in beams:
                # Create input tensor
                input_tensor = torch.tensor([seq], dtype=torch.long, device=device)
                
                # Crop if needed
                if input_tensor.size(1) > model.config.max_seq_len:
                    input_tensor = input_tensor[:, -model.config.max_seq_len:]
                
                # Get logits
                logits, _ = model(input_tensor)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                
                # Get top-k next tokens
                top_log_probs, top_indices = torch.topk(log_probs, num_beams)
                
                # Add candidates
                for i in range(num_beams):
                    token_id = top_indices[0, i].item()
                    token_score = top_log_probs[0, i].item()
                    new_seq = seq + [token_id]
                    new_score = score + token_score
                    all_candidates.append((new_seq, new_score))
            
            # Select top beams
            beams = sorted(all_candidates, key=lambda x: x[1], reverse=True)[:num_beams]
            
            # Check if best beam ends with EOS
            if hasattr(tokenizer, 'eos_token_id'):
                if beams[0][0][-1] == tokenizer.eos_token_id:
                    break
    
    # Return best sequence
    best_seq = beams[0][0]
    return tokenizer.decode(best_seq)


class TextGenerator:
    """
    Convenient wrapper class for text generation
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path: str,
        device: str = "auto"
    ):
        """
        Initialize the generator
        
        Args:
            checkpoint_path: Path to model checkpoint
            tokenizer_path: Path to tokenizer file
            device: Device to use
        """
        # Load model
        self.model, self.model_config, self.device = load_model(checkpoint_path, device)
        
        # Load tokenizer
        self.tokenizer = BPETokenizer(vocab_size=self.model_config.vocab_size)
        self.tokenizer.load(tokenizer_path)
        
        print(f"Generator initialized on {self.device}")
        print(f"Model: {self.model_config.n_layers} layers, {self.model_config.n_embd} dim")
    
    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        **kwargs
    ) -> str:
        """
        Generate text from prompt
        
        Args:
            prompt: Input text
            config: Generation configuration (optional)
            **kwargs: Override specific config options
        
        Returns:
            Generated text
        """
        if config is None:
            config = GenerationConfig()
        
        return generate_text(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_new_tokens=kwargs.get('max_new_tokens', config.max_new_tokens),
            temperature=kwargs.get('temperature', config.temperature),
            top_k=kwargs.get('top_k', config.top_k),
            top_p=kwargs.get('top_p', config.top_p),
            repetition_penalty=kwargs.get('repetition_penalty', config.repetition_penalty),
            device=self.device,
            stop_tokens=kwargs.get('stop_tokens', None)
        )
    
    def chat_response(
        self,
        user_message: str,
        conversation_history: str = "",
        **kwargs
    ) -> str:
        """
        Generate a chat-style response
        
        Args:
            user_message: User's input
            conversation_history: Previous conversation context
            **kwargs: Generation options
        
        Returns:
            Assistant's response
        """
        # Format prompt
        if conversation_history:
            prompt = f"{conversation_history}\nUser: {user_message}\nAssistant:"
        else:
            prompt = f"User: {user_message}\nAssistant:"
        
        # Generate with stop token
        full_response = self.generate(
            prompt=prompt,
            stop_tokens=["\nUser:", "\n\nUser:"],
            **kwargs
        )
        
        # Extract just the response
        if "Assistant:" in full_response:
            response = full_response.split("Assistant:")[-1].strip()
        else:
            response = full_response[len(prompt):].strip()
        
        return response


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate text with MiniGPT")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json", help="Path to tokenizer")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="Input prompt")
    parser.add_argument("--max_tokens", type=int, default=200, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p (nucleus) sampling")
    
    args = parser.parse_args()
    
    # Create generator
    generator = TextGenerator(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer
    )
    
    # Generate
    print(f"\nPrompt: {args.prompt}")
    print("-" * 50)
    
    output = generator.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p
    )
    
    print(output)
