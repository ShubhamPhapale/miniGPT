# MiniGPT - Educational GPT Implementation

A minimal, educational implementation of GPT (Generative Pre-trained Transformer) following the principles from the original GPT-3 paper "Language Models are Few-Shot Learners".

**Optimized for 8GB RAM systems (M1 MacBook Air)**

## Architecture Overview

This implementation includes:
- **Transformer Decoder** with causal (autoregressive) attention
- **Multi-Head Self-Attention** mechanism
- **Position-wise Feed-Forward Networks**
- **Learnable Positional Embeddings**
- **Layer Normalization** (Pre-LN variant for better training stability)
- **Byte-Pair Encoding (BPE)** tokenizer

## Project Structure

```
miniGPT/
├── config.py          # Model and training configuration
├── model.py           # GPT model architecture
├── tokenizer.py       # Memory-efficient BPE tokenizer
├── dataset.py         # Dataset loading and processing
├── train.py           # Training script
├── chat.py            # Interactive chat interface
├── generate.py        # Text generation utilities
├── download_data.py   # Download training datasets
└── requirements.txt   # Python dependencies
```

## Quick Start (8GB RAM)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Place your training text file(s) in a `data/` directory, or download a dataset:
```bash
# Create sample data for testing
python download_data.py --dataset sample

# OR download TinyStories (~500MB, good for learning)
python download_data.py --dataset tinystories
```

### 3. Train the Tokenizer (Memory-Efficient)

```bash
# For 8GB RAM: samples 5MB of text, vocab size 5000
python tokenizer.py --train --data_dir data/ --vocab_size 5000 --sample_mb 5
```

### 4. Train the Model

```bash
# For 8GB RAM: tiny model, batch size 8
python train.py --data_dir data/ --model_size tiny --batch_size 8 --epochs 5
```

### 5. Chat with Your Model

```bash
python chat.py --checkpoint checkpoints/best_model.pt
```

## Memory Usage Guide (8GB RAM)

| Component | Setting | Memory |
|-----------|---------|--------|
| Tokenizer | 5MB sample, vocab 5000 | ~200MB |
| Tiny Model | 4 layers, 256 dim | ~500MB |
| Training | batch 8, seq 256 | ~2-3GB |
| **Total** | | **~3-4GB** |

## Model Sizes

| Size | Layers | Heads | Dim | Params | 8GB RAM? |
|------|--------|-------|-----|--------|----------|
| Tiny | 4 | 4 | 256 | ~3M | ✅ Recommended |
| Small | 6 | 6 | 384 | ~10M | ✅ OK |
| Medium | 6 | 6 | 512 | ~30M | ⚠️ Tight |
| Large | 8 | 8 | 768 | ~85M | ❌ Not recommended |

## Key Concepts Explained

### 1. Attention Mechanism
The core of the transformer. Each token attends to all previous tokens (causal attention) to build contextual representations.

### 2. Multi-Head Attention
Multiple attention heads allow the model to focus on different aspects of the input simultaneously.

### 3. Autoregressive Generation
The model predicts one token at a time, conditioning on all previously generated tokens.

### 4. Pre-training Objective
Next-token prediction: given a sequence of tokens, predict the next token.

## Training Tips

- Start with a smaller model for faster iteration
- Use gradient accumulation for larger effective batch sizes
- Monitor training loss - it should decrease smoothly
- Save checkpoints regularly
- For ~1GB datasets, a medium-sized model works well

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer architecture
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) - GPT-3 paper
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) - GPT-1 paper

## License

MIT License - Free for educational use
