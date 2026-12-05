# Transformer from Scratch

A decoder-only GPT-style language model implemented from scratch using **PyTorch** and trained on the Tiny Shakespeare dataset.

This repo explores the internal working of a Transformer by building its components step by step — from token embeddings and self-attention to complete Transformer blocks, training, and text generation.

The goal is not just to use a pre-built Transformer, but to understand how one actually works.

---

## Project Overview

I build a character-level language model that learns patterns from Shakespeare's writings and generates new text based on those patterns.

**Key highlights:**
- Implemented a decoder-only GPT architecture using PyTorch.
- Built causal self-attention using Query, Key, and Value projections.
- Implemented Multi-Head Attention from individual attention heads.
- Built Transformer blocks with residual connections and LayerNorm.
- Trained the model using AdamW and cross-entropy loss.
- Generated Shakespeare-style text using autoregressive sampling.

## Architecture

The overall model follows this architecture:

```mermaid
flowchart TD
    A["Input Text"] --> B["Character Tokenization"]
    B --> C["Token Embeddings"]
    C --> D["Positional Embeddings"]
    D --> E["Combine Embeddings"]
    E --> F["Transformer Block 1"]
    F --> G["Transformer Block 2"]
    G --> H["Transformer Block 3"]
    H --> I["Transformer Block 4"]
    I --> J["Final LayerNorm"]
    J --> K["Linear Vocabulary Projection"]
    K --> L["Next Character Logits"]
    L --> M["Softmax and Sampling"]
    M --> N["Generated Text"]
```

## Understanding the Components

### 1. Token and Positional Embeddings

Each character is converted into a numerical representation using a learnable embedding table.

Positional embeddings provide information about the position of each character in the sequence.

The two embeddings are added together:

$$
X = E_{\text{token}} + E_{\text{position}}
$$

### 2. Self-Attention

Self-attention allows each token to gather relevant information from previous tokens.

It uses three learned projections:

- **Query (Q):** What information is a token looking for?
- **Key (K):** What information does a token offer for matching?
- **Value (V):** What information does a token contribute?

The attention operation is:

```math
\operatorname{Attention}(Q,K,V)
=
\operatorname{Softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+\text{Mask}
\right)V
```


The causal mask prevents a token from accessing future positions.

```mermaid
flowchart TD
    A["Input X"] --> B["Query Projection"]
    A --> C["Key Projection"]
    A --> D["Value Projection"]
    B --> E["Q × K Transpose"]
    C --> E
    E --> F["Scale and Causal Mask"]
    F --> G["Softmax"]
    G --> H["Attention Weights × V"]
    D --> H
    H --> I["Context-Aware Output"]
```

### 3. Multi-Head Attention

Instead of using a single attention mechanism, multiple independent heads operate in parallel.

Each head learns its own Query, Key, and Value projections.

Their outputs are concatenated and passed through a final linear projection.

```mermaid
flowchart TD
    A["Input X"] --> B["Attention Head 1"]
    A --> C["Attention Head 2"]
    A --> D["Attention Head 3"]
    A --> E["Attention Head 4"]
    B --> F["Concatenate"]
    C --> F
    D --> F
    E --> F
    F --> G["Output Projection"]
    G --> H["Dropout"]
    H --> I["Multi-Head Attention Output"]
```

### 4. Transformer Block

Each Transformer block consists of two main sublayers:

1. Multi-Head Self-Attention
2. Feed-Forward Network

Residual connections and Layer Normalization are used around these sublayers.

This implementation follows the Pre-LayerNorm arrangement.

```mermaid
flowchart TD
    A["Input X"] --> B["LayerNorm"]
    B --> C["Multi-Head Attention"]
    C --> D["Residual Addition"]
    A --> D
    D --> E["LayerNorm"]
    E --> F["Feed-Forward Network"]
    F --> G["Residual Addition"]
    D --> G
    G --> H["Block Output"]
```

### 5. Feed-Forward Network

The Feed-Forward Network processes each token independently.

It expands the embedding dimension, applies a GELU activation, and projects the representation back to its original dimension.

$$
32 \rightarrow 128 \rightarrow 32
$$

### 6. Language Model Head

After passing through the Transformer blocks, the representations are normalized and projected into the vocabulary dimension.

The resulting logits represent the model's scores for every possible next character.

Softmax converts these scores into probabilities, and sampling selects the next character.

---

## Model Configuration

The initial implementation uses the following configuration:

| Parameter | Value |
|---|---:|
| Tokenization | Character-level |
| Vocabulary size | 65 |
| Batch size | 32 |
| Context length (`block_size`) | 8 |
| Embedding dimension | 32 |
| Number of attention heads | 4 |
| Head dimension | 8 |
| Number of Transformer blocks | 4 |
| Feed-forward dimension | 128 |
| Dropout | 0.2 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Training iterations | 5,000 |

## Training Results

The model was trained on the Tiny Shakespeare dataset using cross-entropy loss.

| Step | Training Loss | Validation Loss |
|---:|---:|---:|
| 0 | 4.2432 | 4.2469 |
| 500 | 2.4294 | 2.4153 |
| 1,000 | 2.3094 | 2.3037 |
| 1,500 | 2.2162 | 2.2237 |
| 2,000 | 2.1844 | 2.2065 |
| 2,500 | 2.1422 | 2.1635 |
| 3,000 | 2.1101 | 2.1428 |
| 3,500 | 2.0844 | 2.1272 |
| 4,000 | 2.0719 | 2.1197 |
| 4,500 | 2.0553 | 2.1004 |

The model showed a consistent decrease in both training and validation loss, indicating that it learned useful patterns from the dataset.

## Sample Generated Text

A sample from the trained model:

```text
Ho, Effefer the shrief a love with let bliumblous Rad!

And, for the reanous go meck

Houngen best's; lonst the kis is crire.

What ther'd tost, of a lich of manlake:
```

The generated text demonstrates that the model has started learning character combinations, punctuation, capitalization, and dialogue-like formatting.

The output is still imperfect, which is expected for a small model trained with a context length of only 8 characters.

## Project Structure

```text
transformer-from-scratch/
│
├── notebooks/
│   └── Building_a_Transformer_From_Scratch.ipynb
│
├── data/
│   └── input.txt
│
├── outputs/
│   └── generated_text.txt
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/transformer-from-scratch.git

cd transformer-from-scratch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the Jupyter notebook:

```bash
jupyter notebook
```

Run the notebook cells sequentially to prepare the dataset, build the model, train it, and generate text.

A CUDA-enabled GPU is recommended for faster training, although CPU execution is also possible.

## Future Improvements

The current implementation is an initial baseline. Planned experiments include:

- Increasing the context length from 8 to 128 or more characters.
- Increasing the embedding dimension and model capacity.
- Training for more iterations and monitoring validation loss.
- Introducing learning-rate scheduling and gradient clipping.
- Experimenting with different sampling temperatures.
- Comparing model performance across different configurations.

These experiments will help explore how model capacity, context length, and training strategies affect language generation.

## Learning Resources

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original Transformer paper.
- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Andrej Karpathy.
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

---

**Built as a learning project to understand and implement the fundamentals of GPT-style Transformers from scratch.**
