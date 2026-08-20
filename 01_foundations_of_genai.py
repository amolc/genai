"""
Module 01: Foundations of Generative AI
=========================================

What is Generative AI?
----------------------
Generative AI refers to machine learning models that generate new content —
text, images, code, audio, video — rather than just classifying or predicting.
Unlike discriminative models that learn decision boundaries (e.g., "is this a
cat or dog?"), generative models learn the underlying distribution of the
training data so they can sample novel outputs that resemble it.

Key Concepts
------------
- **Token**: The basic unit LLMs process. A token can be a word, part of a word,
  or a character. Tokenization splits text into tokens.
- **Context Window**: Maximum number of tokens the model can consider at once
  (e.g., 4K, 8K, 128K). Limits how much conversation history or document text
  fits in a single prompt.
- **Temperature**: Controls randomness of output. Low (0.0-0.3) → deterministic,
  high (0.7-1.5) → creative, varied.
- **Top-p (Nucleus Sampling)**: Cuts off the least probable tokens whose
  cumulative probability exceeds p. Alternative to temperature.
- **Logits**: Raw scores from the model's final layer before softmax converts
  them to probabilities.
- **Autoregressive Generation**: LLMs predict one token at a time, feeding the
  previously generated token back as input.

Architecture: Transformers
--------------------------
The Transformer (Vaswani et al., 2017) is the backbone of modern LLMs.
Key components:
1.  **Token Embedding**: Maps each token to a dense vector.
2.  **Positional Encoding**: Injects position information since self-attention
    is permutation-invariant.
3.  **Self-Attention**: Each token "attends" to every other token. Scaled
    dot-product attention: softmax(Q @ K^T / sqrt(d_k)) @ V.
4.  **Multi-Head Attention**: Runs multiple attention heads in parallel,
    capturing different relationships.
5.  **Feed-Forward Network (FFN)**: Two linear layers with a non-linearity
    (typically ReLU or GELU) applied per token independently.
6.  **Layer Normalization & Residual Connections**: Stabilize training.

LLM Training Pipeline
---------------------
1.  **Pre-training (Self-Supervised)**: Next-token prediction on internet-scale
    text. Produces a "base model" that knows language but is not instruction-
    following.
2.  **Supervised Fine-Tuning (SFT)**: Train on (instruction, response) pairs
    so the model learns to follow directions.
3.  **RLHF / Preference Optimization**: Align model behaviour with human
    preferences (covered in Module 08).

Types of Generative Models (Beyond Text)
----------------------------------------
- **VAEs (Variational Autoencoders)**: Learn a latent distribution; used for
  image generation.
- **GANs (Generative Adversarial Networks)**: Generator vs. discriminator;
  popular for image synthesis.
- **Diffusion Models**: Gradually add noise then learn to denoise; used in
  DALL-E, Stable Diffusion, Sora.
- **Autoregressive Models**: GPT family, LLaMA, Claude — predict next token.

"""


def tokenize(text: str) -> list[str]:
    """Simple whitespace-and-punctuation tokenizer for illustration.

    In practice, use a subword tokenizer like BPE, WordPiece, or SentencePiece.
    """
    import re
    return re.findall(r"\w+|[^\w\s]", text)


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Convert logits to probabilities with temperature scaling.

    Higher temperature → more uniform distribution (more randomness).
    Temperature of 0 is equivalent to argmax (greedy).
    """
    import math
    if temperature <= 0:
        # greedy: all probability mass on the max logit
        probs = [0.0] * len(logits)
        probs[logits.index(max(logits))] = 1.0
        return probs

    scaled = [l / temperature for l in logits]
    exp_vals = [math.exp(l) for l in scaled]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def top_p_filtering(probs: list[float], p: float = 0.9) -> list[float]:
    """Zero out tokens whose cumulative probability exceeds p, then renormalize.

    This keeps only the most likely tokens that sum to at most p.
    """
    import numpy as np

    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = np.array(probs)[sorted_indices]

    cumulative = np.cumsum(sorted_probs)
    mask = cumulative <= p

    # Keep at least one token
    if not any(mask):
        mask[0] = True

    filtered = np.zeros_like(sorted_probs)
    filtered[mask] = sorted_probs[mask]
    filtered = filtered / filtered.sum()

    # Restore original order
    result = np.zeros_like(probs)
    result[sorted_indices] = filtered
    return result.tolist()


def generate_next_token(
    logits: list[float],
    temperature: float = 1.0,
    top_p: float | None = 0.9,
) -> tuple[int, list[float]]:
    """Sample the next token index from logits with temperature + top-p.

    Returns (token_index, probabilities_after_filtering).
    """
    import numpy as np

    probs = softmax(logits, temperature)
    if top_p is not None:
        probs = top_p_filtering(probs, top_p)
    token_idx = int(np.random.choice(len(probs), p=probs))
    return token_idx, probs


# ---------------------------------------------------------------------------
# Example: Simulating a tiny "autoregressive" generation loop
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Module 01: Foundations of Generative AI")
    print("=" * 60)

    text = "Hello, world! This is a test."
    tokens = tokenize(text)
    print(f"\nTokens: {tokens}")

    # Simulate logits for a 5-token vocabulary
    vocab = ["<unk>", "hello", "world", "genai", "<eos>"]
    fake_logits = [0.5, 2.0, 1.8, 1.2, 0.1]

    print(f"\nVocabulary: {vocab}")
    print(f"Logits:      {fake_logits}")

    for temp in [0.0, 0.5, 1.0, 1.5]:
        probs = softmax(fake_logits, temp)
        print(f"\nTemperature {temp}: {[round(p, 3) for p in probs]}")

    # Demonstrate top-p filtering
    probs = softmax(fake_logits, 1.0)
    filtered = top_p_filtering(probs, 0.9)
    print(f"\nTop-p (p=0.9):  {[round(p, 3) for p in filtered]}")

    # Autoregressive sampling (3 steps)
    print("\nAutoregressive generation (3 steps, temp=1.0, top-p=0.9):")
    generated = []
    for _ in range(3):
        idx, _ = generate_next_token(fake_logits, 1.0, 0.9)
        generated.append(vocab[idx])
        print(f"  Sampled: {vocab[idx]}")
    print(f"Generated sequence: {generated}")