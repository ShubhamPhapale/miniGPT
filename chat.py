"""
Interactive Chat Interface for MiniGPT

This provides a simple command-line interface for chatting with your trained model,
similar to early versions of ChatGPT.

Features:
- Conversation history management
- Adjustable generation parameters
- System prompt support
- Save/load conversations
"""

import os
import json
import argparse
from datetime import datetime
from typing import Optional, List
import torch

from config import GenerationConfig
from generate import TextGenerator


class ChatSession:
    """
    Manages a chat session with the model
    """
    
    def __init__(
        self,
        generator: TextGenerator,
        system_prompt: Optional[str] = None,
        max_history: int = 10
    ):
        """
        Initialize chat session
        
        Args:
            generator: TextGenerator instance
            system_prompt: Optional system prompt to set behavior
            max_history: Maximum conversation turns to keep
        """
        self.generator = generator
        self.system_prompt = system_prompt or "You are a helpful AI assistant."
        self.max_history = max_history
        self.history: List[dict] = []
        self.generation_config = GenerationConfig()
    
    def _format_conversation(self) -> str:
        """Format conversation history into a prompt"""
        parts = []
        
        # Add system prompt
        parts.append(f"System: {self.system_prompt}")
        
        # Add conversation history
        for turn in self.history[-self.max_history:]:
            parts.append(f"User: {turn['user']}")
            parts.append(f"Assistant: {turn['assistant']}")
        
        return "\n\n".join(parts)
    
    def chat(self, user_message: str, **kwargs) -> str:
        """
        Send a message and get a response
        
        Args:
            user_message: User's input
            **kwargs: Override generation parameters
        
        Returns:
            Assistant's response
        """
        # Build full prompt with history
        history_text = self._format_conversation()
        
        if history_text:
            prompt = f"{history_text}\n\nUser: {user_message}\n\nAssistant:"
        else:
            prompt = f"System: {self.system_prompt}\n\nUser: {user_message}\n\nAssistant:"
        
        # Generate response
        full_output = self.generator.generate(
            prompt=prompt,
            max_new_tokens=kwargs.get('max_new_tokens', self.generation_config.max_new_tokens),
            temperature=kwargs.get('temperature', self.generation_config.temperature),
            top_k=kwargs.get('top_k', self.generation_config.top_k),
            top_p=kwargs.get('top_p', self.generation_config.top_p),
            repetition_penalty=kwargs.get('repetition_penalty', self.generation_config.repetition_penalty),
            stop_tokens=["\n\nUser:", "\nUser:", "User:"]
        )
        
        # Extract response
        if "Assistant:" in full_output:
            response = full_output.split("Assistant:")[-1].strip()
        else:
            response = full_output[len(prompt):].strip()
        
        # Clean up response
        response = response.strip()
        if response.endswith("User:"):
            response = response[:-5].strip()
        
        # Add to history
        self.history.append({
            "user": user_message,
            "assistant": response,
            "timestamp": datetime.now().isoformat()
        })
        
        return response
    
    def reset(self):
        """Clear conversation history"""
        self.history = []
        print("Conversation history cleared.")
    
    def set_system_prompt(self, prompt: str):
        """Update system prompt"""
        self.system_prompt = prompt
        print(f"System prompt updated.")
    
    def save_conversation(self, path: str):
        """Save conversation to file"""
        data = {
            "system_prompt": self.system_prompt,
            "history": self.history,
            "saved_at": datetime.now().isoformat()
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Conversation saved to {path}")
    
    def load_conversation(self, path: str):
        """Load conversation from file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.system_prompt = data.get("system_prompt", self.system_prompt)
        self.history = data.get("history", [])
        print(f"Loaded conversation with {len(self.history)} turns.")


def print_banner():
    """Print welcome banner"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║                     MiniGPT Chat                             ║
║           Educational GPT Implementation                      ║
╠══════════════════════════════════════════════════════════════╣
║  Commands:                                                    ║
║    /reset     - Clear conversation history                    ║
║    /system    - Set system prompt                             ║
║    /save      - Save conversation                             ║
║    /load      - Load conversation                             ║
║    /config    - Show/set generation parameters                ║
║    /help      - Show this help                                ║
║    /quit      - Exit chat                                     ║
╚══════════════════════════════════════════════════════════════╝
    """)


def main():
    parser = argparse.ArgumentParser(description="Chat with MiniGPT")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json",
                        help="Path to tokenizer")
    parser.add_argument("--system_prompt", type=str,
                        default="You are a helpful AI assistant. You provide clear and concise answers.",
                        help="System prompt")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=200,
                        help="Maximum tokens to generate")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device to use (auto, cuda, mps, cpu)")
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        print("\nPlease train a model first:")
        print("  1. Add training data to the data/ directory")
        print("  2. Run: python train.py --data_dir data/ --epochs 10")
        return
    
    if not os.path.exists(args.tokenizer):
        print(f"Error: Tokenizer not found: {args.tokenizer}")
        print("\nPlease train a tokenizer first:")
        print("  python tokenizer.py --train --data_dir data/")
        return
    
    # Initialize
    print("Loading model...")
    generator = TextGenerator(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device
    )
    
    session = ChatSession(
        generator=generator,
        system_prompt=args.system_prompt
    )
    
    # Set initial generation config
    session.generation_config.temperature = args.temperature
    session.generation_config.max_new_tokens = args.max_tokens
    
    print_banner()
    
    # Chat loop
    while True:
        try:
            user_input = input("\n\033[94mYou:\033[0m ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.startswith("/"):
                cmd = user_input.lower().split()[0]
                
                if cmd == "/quit" or cmd == "/exit":
                    print("Goodbye!")
                    break
                
                elif cmd == "/reset":
                    session.reset()
                
                elif cmd == "/help":
                    print_banner()
                
                elif cmd == "/system":
                    if len(user_input.split(maxsplit=1)) > 1:
                        new_prompt = user_input.split(maxsplit=1)[1]
                        session.set_system_prompt(new_prompt)
                    else:
                        print(f"Current system prompt: {session.system_prompt}")
                        new_prompt = input("Enter new system prompt (or press Enter to keep): ").strip()
                        if new_prompt:
                            session.set_system_prompt(new_prompt)
                
                elif cmd == "/save":
                    if len(user_input.split()) > 1:
                        path = user_input.split()[1]
                    else:
                        path = f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    session.save_conversation(path)
                
                elif cmd == "/load":
                    if len(user_input.split()) > 1:
                        path = user_input.split()[1]
                        if os.path.exists(path):
                            session.load_conversation(path)
                        else:
                            print(f"File not found: {path}")
                    else:
                        print("Usage: /load <path>")
                
                elif cmd == "/config":
                    parts = user_input.split()
                    if len(parts) == 1:
                        print(f"Temperature: {session.generation_config.temperature}")
                        print(f"Max tokens: {session.generation_config.max_new_tokens}")
                        print(f"Top-k: {session.generation_config.top_k}")
                        print(f"Top-p: {session.generation_config.top_p}")
                        print(f"Repetition penalty: {session.generation_config.repetition_penalty}")
                    elif len(parts) == 3:
                        param, value = parts[1], parts[2]
                        if param == "temperature":
                            session.generation_config.temperature = float(value)
                        elif param == "max_tokens":
                            session.generation_config.max_new_tokens = int(value)
                        elif param == "top_k":
                            session.generation_config.top_k = int(value)
                        elif param == "top_p":
                            session.generation_config.top_p = float(value)
                        elif param == "repetition_penalty":
                            session.generation_config.repetition_penalty = float(value)
                        else:
                            print(f"Unknown parameter: {param}")
                        print(f"Set {param} = {value}")
                    else:
                        print("Usage: /config [param value]")
                
                else:
                    print(f"Unknown command: {cmd}")
                
                continue
            
            # Generate response
            print("\n\033[92mAssistant:\033[0m ", end="", flush=True)
            response = session.chat(user_input)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Type /quit to exit.")
        
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
