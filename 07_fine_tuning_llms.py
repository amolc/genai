"""
Module 07: Fine-Tuning LLMs
============================

What is Fine-Tuning?
--------------------
Fine-tuning adapts a pre-trained LLM to a specific task or domain by continuing
training on a smaller, targeted dataset. The pre-trained model already knows
language; fine-tuning teaches it the "style" and "knowledge" of your domain.

Full Fine-Tuning vs. PEFT
--------------------------
- **Full Fine-Tuning**: Update all model parameters. High quality but very
  expensive (memory, compute, storage). Every task requires a full copy.
- **PEFT (Parameter-Efficient Fine-Tuning)**: Update only a small fraction of
  parameters. Much cheaper, but still high quality.

PEFT Methods
------------
1. **LoRA (Low-Rank Adaptation)**: Inject trainable low-rank matrices into
   attention layers. The original weights stay frozen. At inference, the LoRA
   weights can be merged or kept separate.
   - Rank r (e.g., 8, 16, 64): Lower rank = fewer parameters, more efficiency.
   - Alpha: Scaling factor for the LoRA update.

2. **QLoRA**: Quantized LoRA. Quantize the base model to 4-bit, then train
   LoRA adapters on top. Enables fine-tuning 70B models on a single GPU.

3. **Adapter Layers**: Add small bottleneck layers between transformer layers.

4. **Prefix Tuning**: Learn a small set of "virtual tokens" prepended to the
   input.

5. **Prompt Tuning**: Similar to prefix tuning but only learns soft prompts.

Why Fine-Tune?
--------------
1. **Domain Adaptation**: Teach the model legal, medical, or code terminology.
2. **Instruction Following**: A base model doesn't follow instructions well;
   SFT fixes this.
3. **Style & Tone**: Make the model sound like your brand.
4. **Knowledge Injection**: Teach proprietary/private knowledge.
5. **Task Specialization**: Optimize for classification, extraction, etc.

Fine-Tuning Process
-------------------
1. **Prepare Dataset**: (instruction, response) pairs, formatted as chat
   messages.
2. **Choose Method**: Full FT, LoRA, QLoRA, etc.
3. **Configure Training**: Learning rate, batch size, epochs, optimizer.
4. **Train**: Monitor loss; watch for overfitting.
5. **Evaluate**: Compare against a held-out test set.
6. **Deploy**: Merge LoRA weights or load adapter separately.

Key Hyperparameters
-------------------
- **learning_rate**: 1e-4 to 5e-5 for full FT; 1e-4 to 1e-3 for LoRA
- **batch_size**: 1-128 (depends on GPU memory)
- **epochs**: 1-5 (LLMs overfit easily)
- **warmup_steps**: Gradually increase LR at the start
- **weight_decay**: L2 regularization to prevent overfitting

"""

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Dataset representation
# ---------------------------------------------------------------------------

@dataclass
class TrainingExample:
    instruction: str
    input: str = ""
    output: str = ""


class FineTuningDataset:
    """A dataset for fine-tuning, formatted as instruction-output pairs."""

    def __init__(self, examples: list[TrainingExample] | None = None):
        self.examples = examples or []

    def add(self, instruction: str, output: str, input_text: str = "") -> None:
        self.examples.append(TrainingExample(instruction, input_text, output))

    def to_chat_format(self) -> list[list[dict[str, str]]]:
        """Convert to OpenAI chat format for training."""
        messages = []
        for ex in self.examples:
            user_content = ex.instruction
            if ex.input:
                user_content += f"\n\n{ex.input}"
            messages.append([
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": ex.output},
            ])
        return messages

    def split(self, test_ratio: float = 0.1) -> tuple["FineTuningDataset", "FineTuningDataset"]:
        """Split into train and test sets."""
        random.shuffle(self.examples)
        split_idx = int(len(self.examples) * (1 - test_ratio))
        train = FineTuningDataset(self.examples[:split_idx])
        test = FineTuningDataset(self.examples[split_idx:])
        return train, test

    def __len__(self) -> int:
        return len(self.examples)


# ---------------------------------------------------------------------------
# LoRA from scratch (educational)
# ---------------------------------------------------------------------------

import numpy as np


class LoRALayer:
    """A single LoRA adapter layer: W' = W + A @ B.

    Where W is the frozen original weight, and A, B are the trainable
    low-rank matrices. A is (d_in, r), B is (r, d_out).

    The forward pass computes: h = x @ W + (x @ A) @ B
    (the order matters for efficiency: compute x @ A first, then @ B).
    """

    def __init__(self, d_in: int, d_out: int, rank: int = 8, alpha: float = 16.0):
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Initialize A with random normal, B with zeros
        # (so LoRA starts as zero update)
        self.A = np.random.randn(d_in, rank).astype(np.float32) * 0.01
        self.B = np.zeros((rank, d_out), dtype=np.float32)

        # Gradients
        self.grad_A = np.zeros_like(self.A)
        self.grad_B = np.zeros_like(self.B)

    def forward(self, x: np.ndarray, original_output: np.ndarray) -> np.ndarray:
        """Add LoRA update to the original frozen output."""
        lora_update = ((x @ self.A) @ self.B) * self.scaling
        return original_output + lora_update

    def get_parameters(self) -> int:
        """Number of trainable parameters in this LoRA layer."""
        return self.A.size + self.B.size


class LoRAModel:
    """A simulated model with LoRA adapters on attention layers.

    In practice, use HuggingFace PEFT library:
        from peft import LoraConfig, get_peft_model
    """

    def __init__(self, num_layers: int = 12, d_model: int = 768, rank: int = 8):
        self.layers = [
            {
                "q_proj": LoRALayer(d_model, d_model, rank),
                "v_proj": LoRALayer(d_model, d_model, rank),
            }
            for _ in range(num_layers)
        ]
        self.num_layers = num_layers
        self.d_model = d_model
        self.rank = rank

    def count_trainable_params(self) -> int:
        total = 0
        for layer in self.layers:
            for lora in layer.values():
                total += lora.get_parameters()
        return total

    def count_total_params(self) -> int:
        """Simulate total params (12 layers * 4 attention proj * d_model^2)."""
        return self.num_layers * 4 * self.d_model * self.d_model

    def summary(self) -> dict[str, Any]:
        trainable = self.count_trainable_params()
        total = self.count_total_params()
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
            "trainable_pct": 100 * trainable / total,
            "rank": self.rank,
        }


# ---------------------------------------------------------------------------
# Training loop (simulated)
# ---------------------------------------------------------------------------

class Trainer:
    """Simulated fine-tuning trainer.

    In production, use HuggingFace Trainer, Axolotl, or Unsloth.
    """

    def __init__(self, learning_rate: float = 2e-4, num_epochs: int = 3):
        self.lr = learning_rate
        self.num_epochs = num_epochs
        self.loss_history: list[float] = []

    def train(self, dataset: FineTuningDataset, model: LoRAModel) -> dict[str, Any]:
        """Simulate a training run."""
        print(f"Training for {self.num_epochs} epochs, LR={self.lr}")
        print(f"Trainable params: {model.count_trainable_params():,} / "
              f"{model.count_total_params():,} total")

        for epoch in range(self.num_epochs):
            epoch_loss = 0.0
            for _ in range(len(dataset)):
                # Simulated forward + backward pass
                loss = 2.0 * math.exp(-epoch * 0.5) * random.uniform(0.5, 1.5)
                epoch_loss += loss
                self.loss_history.append(loss)

            avg_loss = epoch_loss / len(dataset)
            print(f"  Epoch {epoch + 1}/{self.num_epochs}: loss = {avg_loss:.4f}")

        return {
            "final_loss": self.loss_history[-1] if self.loss_history else 0,
            "loss_history": self.loss_history,
            "epochs": self.num_epochs,
            "learning_rate": self.lr,
        }


# ---------------------------------------------------------------------------
# Example: End-to-end fine-tuning workflow
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 07: Fine-Tuning LLMs")
    print("=" * 60)

    # 1. Create a dataset
    print("\n--- Dataset Preparation ---")
    dataset = FineTuningDataset()
    dataset.add(
        "What is the capital of France?",
        "The capital of France is Paris.",
    )
    dataset.add(
        "Explain RAG in one sentence.",
        "RAG retrieves relevant documents and uses them to ground LLM generation.",
    )
    dataset.add(
        "What is the difference between LoRA and full fine-tuning?",
        "LoRA only updates low-rank adapter matrices while freezing the base model, "
        "making it much more memory-efficient than full fine-tuning.",
    )
    dataset.add(
        "What is a knowledge graph?",
        "A knowledge graph represents entities as nodes and their relationships as edges.",
    )
    dataset.add(
        "Explain chain-of-thought prompting.",
        "Chain-of-thought prompting asks the model to reason step by step before answering.",
    )

    print(f"Dataset size: {len(dataset)} examples")
    train_set, test_set = dataset.split(test_ratio=0.2)
    print(f"Train: {len(train_set)}, Test: {len(test_set)}")

    # 2. Chat format
    print("\n--- Chat Format Example ---")
    chat = dataset.to_chat_format()
    print(json.dumps(chat[0], indent=2))

    # 3. LoRA Model Summary
    print("\n--- LoRA Model ---")
    for rank in [4, 8, 16, 64]:
        model = LoRAModel(num_layers=12, d_model=768, rank=rank)
        summary = model.summary()
        print(f"  Rank={rank}: {summary['trainable_params']:,} trainable "
              f"({summary['trainable_pct']:.2f}% of {summary['total_params']:,})")

    # 4. Training
    print("\n--- Training ---")
    small_model = LoRAModel(num_layers=4, d_model=256, rank=8)
    trainer = Trainer(learning_rate=2e-4, num_epochs=3)
    result = trainer.train(train_set, small_model)

    print(f"\nTraining complete. Final loss: {result['final_loss']:.4f}")

    # 5. Inference with fine-tuned model (simulated)
    print("\n--- Inference ---")
    test_instruction = "What is the capital of France?"
    print(f"User: {test_instruction}")
    print(f"Assistant: {dataset.examples[0].output}")