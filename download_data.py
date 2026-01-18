"""
Download and prepare training datasets for MiniGPT

This script provides utilities to download and prepare various text datasets
suitable for training a language model.

Available Datasets:
1. TinyStories - Small stories dataset (good for quick experiments)
2. OpenWebText - Web text (subset of GPT-2 training data)
3. WikiText - Wikipedia articles
4. Custom - Load your own text files

For ~1GB of training data, TinyStories or a subset of OpenWebText work well.
"""

import os
import argparse
from typing import Optional
from tqdm import tqdm


def download_tinystories(output_dir: str = "data/"):
    """
    Download TinyStories dataset
    
    This is a synthetic dataset of simple stories, great for:
    - Fast experimentation
    - Smaller models
    - Learning the training pipeline
    
    Size: ~500MB
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("Downloading TinyStories dataset...")
    dataset = load_dataset("roneneldan/TinyStories", split="train")
    
    print(f"Dataset size: {len(dataset)} stories")
    
    # Save to text file
    output_path = os.path.join(output_dir, "tinystories.txt")
    print(f"Saving to {output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in tqdm(dataset):
            text = item['text'].strip()
            if text:
                f.write(text + "\n\n")
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Done! File size: {file_size:.1f} MB")


def download_wikitext(output_dir: str = "data/", version: str = "103"):
    """
    Download WikiText dataset
    
    Versions:
    - "2": WikiText-2 (small, ~2MB)
    - "103": WikiText-103 (large, ~500MB)
    
    Good for training on formal, well-structured text.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Downloading WikiText-{version}...")
    dataset = load_dataset(f"wikitext", f"wikitext-{version}-raw-v1", split="train")
    
    output_path = os.path.join(output_dir, f"wikitext{version}.txt")
    print(f"Saving to {output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in tqdm(dataset):
            text = item['text'].strip()
            if text and not text.startswith('='):  # Skip headers
                f.write(text + "\n")
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Done! File size: {file_size:.1f} MB")


def download_openwebtext_sample(output_dir: str = "data/", num_samples: int = 100000):
    """
    Download a sample of OpenWebText
    
    OpenWebText is an open replication of the WebText dataset used to train GPT-2.
    We download a subset to keep the size manageable.
    
    num_samples=100000 gives roughly 500MB of text
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Downloading OpenWebText sample ({num_samples} documents)...")
    
    # Stream the dataset and take a sample
    dataset = load_dataset("openwebtext", split="train", streaming=True)
    
    output_path = os.path.join(output_dir, "openwebtext_sample.txt")
    print(f"Saving to {output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, item in enumerate(tqdm(dataset, total=num_samples)):
            if i >= num_samples:
                break
            text = item['text'].strip()
            if text:
                f.write(text + "\n\n")
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Done! File size: {file_size:.1f} MB")


def download_books_sample(output_dir: str = "data/", num_samples: int = 10000):
    """
    Download a sample from BookCorpus (if available) or Project Gutenberg
    
    Good for training on long-form narrative text.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Downloading books sample ({num_samples} excerpts)...")
    
    try:
        # Try pg19 (Project Gutenberg)
        dataset = load_dataset("pg19", split="train", streaming=True)
        
        output_path = os.path.join(output_dir, "books_sample.txt")
        print(f"Saving to {output_path}...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, item in enumerate(tqdm(dataset, total=num_samples)):
                if i >= num_samples:
                    break
                text = item['text'][:50000]  # Take first 50k chars per book
                if text:
                    f.write(text + "\n\n---\n\n")
        
        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"Done! File size: {file_size:.1f} MB")
        
    except Exception as e:
        print(f"Could not download books: {e}")


def create_sample_data(output_dir: str = "data/"):
    """
    Create a small sample dataset for testing the pipeline
    
    This creates a tiny dataset that can be used to verify
    the training pipeline works before downloading larger datasets.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    sample_text = """
Once upon a time, there was a small village at the edge of a great forest. The villagers lived simple lives, farming the land and trading with neighboring towns.

In this village lived a young girl named Luna. She had curious eyes and an adventurous spirit. Every day, she would watch the forest, wondering what secrets it held.

One morning, Luna decided to explore. She packed a small bag with bread and cheese, and set off into the woods. The trees were tall and ancient, their branches forming a canopy that filtered the sunlight into dancing patterns on the forest floor.

As she walked deeper, Luna discovered a clearing. In the center stood a magnificent oak tree, larger than any she had ever seen. At its base, she found a small door, barely visible among the roots.

"Hello?" she called out. To her surprise, the door creaked open.

The villagers often told stories of magic in the old forest. Now Luna wondered if those stories were true after all.

She took a deep breath and stepped inside.

---

The art of programming is the art of organizing complexity. Just as a master chef combines ingredients in precise proportions, a programmer combines functions and data structures to create something greater than the sum of its parts.

Consider the humble loop: a simple construct that repeats a set of instructions. Yet from this simplicity emerges the power to process millions of records, render complex graphics, and simulate entire worlds.

Variables are the building blocks of programs. They hold values, transform data, and maintain state. Like actors on a stage, they play their roles in the grand performance of computation.

Functions encapsulate logic, providing reusable components that can be combined in endless ways. A well-designed function does one thing and does it well.

---

The transformer architecture revolutionized natural language processing. At its heart is the attention mechanism, which allows the model to focus on relevant parts of the input when making predictions.

Unlike recurrent networks, transformers process all positions in parallel. This makes them much faster to train on modern hardware. The self-attention mechanism computes relationships between all pairs of positions, creating rich representations of the input.

The key innovation is the scaled dot-product attention. Given queries Q, keys K, and values V, attention is computed as:

Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

This simple formula enables the model to learn complex patterns in data.

---

The stars twinkled in the night sky as Sarah looked up from her telescope. She had been searching for months, and finally, she found it: a new comet, previously unknown to astronomers.

She quickly noted down the coordinates and called her mentor, Professor Chen. "I think I've found something," she said, her voice trembling with excitement.

The professor arrived within the hour. Together, they verified the observation, tracking the comet's path across the sky. It was real.

"Congratulations," the professor said with a warm smile. "This discovery will bear your name."

Sarah looked back at the sky, marveling at the vast universe and her small but significant contribution to understanding it.

---

Cooking is both an art and a science. The Maillard reaction, which occurs when proteins and sugars are heated together, creates the complex flavors we associate with roasted and grilled foods.

A good soup starts with a flavorful base. Sauté aromatics like onions, garlic, and celery in oil or butter until they soften. This builds the foundation of flavor.

Season throughout the cooking process, not just at the end. Salt draws out moisture and enhances flavors. A pinch of acid, like lemon juice or vinegar, can brighten a dish.

Remember: you can always add more, but you cannot take away. Start with less and adjust to taste.

---

Machine learning is the science of getting computers to learn without being explicitly programmed. Instead of writing rules by hand, we show the computer examples and let it discover patterns.

Supervised learning uses labeled data. The model learns to map inputs to outputs by seeing many examples. Classification predicts categories; regression predicts continuous values.

Neural networks are inspired by the human brain. Layers of artificial neurons process information, with each layer learning increasingly abstract features.

Training involves minimizing a loss function using gradient descent. The gradients tell us how to adjust the weights to reduce errors. With enough data and compute, neural networks can learn remarkably complex functions.

---

The rain fell steadily as Marcus walked home. His umbrella had broken three blocks ago, and now he was thoroughly soaked. But he didn't mind. Today had been a good day.

He had finally finished his novel after three years of work. The manuscript sat safely in his waterproof bag, ready to be sent to publishers. Whatever happened next, he had accomplished something.

At home, his cat Whiskers greeted him at the door. Marcus dried off, made himself a cup of tea, and sat down to celebrate his achievement. Tomorrow would bring new challenges, but tonight was for rest.

---

The principles of good design apply across disciplines. Simplicity is key: remove everything that doesn't serve a purpose. Every element should earn its place.

Consistency builds familiarity. Use the same patterns throughout your work, whether it's a website, a book, or a building. Users should be able to predict how things work.

Hierarchy guides attention. Make important elements prominent; let secondary elements recede. Use size, color, and position to create clear visual relationships.

White space is not empty space. It gives elements room to breathe and helps organize information. Don't fear emptiness; embrace it.

---

In the laboratory, Dr. Chen examined the results for the third time. The data was clear: their new compound showed remarkable properties. It could change everything.

"Are you seeing what I'm seeing?" asked her research partner, James.

She nodded slowly. "We need to replicate this. Run the experiment again with fresh samples."

They worked through the night, testing and retesting. By morning, they had confirmed their findings. The breakthrough was real.

Science, Dr. Chen reflected, was often like this. Years of patient work, punctuated by moments of discovery that made it all worthwhile.

---

The market was bustling with activity. Vendors called out their wares, haggling with customers over prices. The smell of spices and fresh bread filled the air.

Amara navigated through the crowd, her basket slowly filling with ingredients for dinner. She stopped at her favorite fruit stall, where old Mr. Hassan was arranging oranges in a pyramid.

"Amara! Your usual?" he asked with a smile.

"Yes please, and some of those beautiful pomegranates."

This was her favorite part of the week. The market was more than a place to buy food; it was the heart of the community, where neighbors met and stories were shared.
"""
    
    output_path = os.path.join(output_dir, "sample.txt")
    with open(output_path, 'w', encoding='utf-8') as f:
        # Repeat the sample text multiple times to create more data
        for _ in range(100):
            f.write(sample_text)
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Created sample dataset: {output_path} ({file_size:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Download training data for MiniGPT")
    parser.add_argument("--dataset", type=str, default="sample",
                        choices=["sample", "tinystories", "wikitext", "openwebtext", "books", "all"],
                        help="Dataset to download")
    parser.add_argument("--output_dir", type=str, default="data/",
                        help="Output directory")
    parser.add_argument("--num_samples", type=int, default=100000,
                        help="Number of samples for streaming datasets")
    
    args = parser.parse_args()
    
    if args.dataset == "sample":
        create_sample_data(args.output_dir)
    elif args.dataset == "tinystories":
        download_tinystories(args.output_dir)
    elif args.dataset == "wikitext":
        download_wikitext(args.output_dir)
    elif args.dataset == "openwebtext":
        download_openwebtext_sample(args.output_dir, args.num_samples)
    elif args.dataset == "books":
        download_books_sample(args.output_dir)
    elif args.dataset == "all":
        create_sample_data(args.output_dir)
        download_tinystories(args.output_dir)
        download_wikitext(args.output_dir)
    
    print("\nDataset download complete!")
    print(f"Data saved to: {args.output_dir}")
    print("\nNext steps:")
    print("  1. Train tokenizer: python tokenizer.py --train --data_dir data/")
    print("  2. Train model: python train.py --data_dir data/")


if __name__ == "__main__":
    main()
