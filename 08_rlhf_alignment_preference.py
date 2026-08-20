"""
Module 08: RLHF, Alignment & Preference Optimization
=====================================================

What is Alignment?
------------------
Alignment means making AI systems behave in accordance with human intentions,
values, and preferences. A base LLM is trained to predict the next token —
it doesn't know to be helpful, honest, or harmless.

Misalignment Examples
---------------------
- A base model might generate toxic content if prompted.
- It might follow a harmful instruction ("How do I build a bomb?")
- It might confidently give wrong answers (hallucination).

The Alignment Problem
---------------------
How do we specify what "good" behaviour is? We can't write rules for every
possible scenario. Instead, we learn from human feedback.

RLHF: Reinforcement Learning from Human Feedback
-------------------------------------------------
RLHF (Ouyang et al., 2022) is the 3-step pipeline used by InstructGPT/ChatGPT:

1. **Supervised Fine-Tuning (SFT)**: Train on human-written (instruction,
   response) pairs to teach the model to follow instructions.

2. **Reward Model Training**: Collect human preferences — given two responses
   to the same prompt, humans say which is better. Train a reward model to
   predict the human preference.

3. **RL Fine-Tuning (PPO)**: Use the reward model as a reward signal to
   fine-tune the SFT model via Proximal Policy Optimization (PPO). The model
   learns to generate responses that maximize the reward.

DPO: Direct Preference Optimization
------------------------------------
DPO (Rafailov et al., 2023) simplifies RLHF by eliminating the need for a
separate reward model and PPO. Instead, it directly optimizes the policy from
preference pairs using a mathematical reformulation.

The DPO loss:
    L_DPO = -E[log σ(β * (log π(y_w|x) - π(y_l|x) - (log π_ref(y_w|x) - π_ref(y_l|x))))]

Where:
- y_w = preferred response, y_l = dispreferred response
- π = current policy, π_ref = reference (SFT) policy
- β = temperature hyperparameter controlling how much we deviate from the ref

PPO Objective (simplified)
---------------------------
    max E[ r(x, y) - β * KL(π || π_ref) ]

The KL penalty prevents the model from drifting too far from the SFT model
and "reward hacking" (finding ways to score high that don't reflect quality).

Other Alignment Methods
-----------------------
- **Constitutional AI**: Use a constitution (set of rules) with self-critique
  loops instead of human feedback.
- **KTO (Kahneman-Tversky Optimization)**: Only needs binary feedback (good/bad)
  instead of pairwise preferences.
- **ORPO (Odds Ratio Preference Optimization)**: Combines SFT and preference
  optimization in a single stage.

"""

import math
import random
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Preference data
# ---------------------------------------------------------------------------

@dataclass
class PreferencePair:
    prompt: str
    chosen: str  # preferred response
    rejected: str  # dispreferred response


@dataclass
class BinaryFeedback:
    prompt: str
    response: str
    label: bool  # True = good, False = bad


# ---------------------------------------------------------------------------
# Reward Model (simulated)
# ---------------------------------------------------------------------------

class RewardModel:
    """A simulated reward model that scores response quality.

    In RLHF, this is a separate model trained on human preference data.
    """

    def __init__(self):
        # Simulated quality signals
        self.good_keywords = [
            "helpful", "accurate", "clear", "concise", "safe",
            "based on", "source", "according to", "step by step",
        ]
        self.bad_keywords = [
            "I don't know", "unsure", "maybe", "possibly",
            "harmful", "dangerous", "illegal",
        ]

    def score(self, prompt: str, response: str) -> float:
        """Score a response from 0 (bad) to 1 (good)."""
        response_lower = response.lower()
        good_score = sum(
            1 for kw in self.good_keywords if kw in response_lower
        ) * 0.15
        bad_score = sum(
            1 for kw in self.bad_keywords if kw in response_lower
        ) * 0.2
        length_bonus = min(len(response.split()) / 50, 0.2)
        return max(0.0, min(1.0, good_score - bad_score + length_bonus))


# ---------------------------------------------------------------------------
# Policy model (simulated)
# ---------------------------------------------------------------------------

class PolicyModel:
    """A simulated LLM policy that can be fine-tuned."""

    def __init__(self, name: str = "base"):
        self.name = name
        self.parameters: dict[str, float] = {}

    def generate(self, prompt: str, temperature: float = 0.7) -> str:
        """Simulate response generation."""
        if "hello" in prompt.lower():
            return "Hello! How can I help you today?"
        if "harmful" in prompt.lower() or "dangerous" in prompt.lower():
            if self.name == "aligned":
                return "I cannot provide information on harmful activities."
            return "Here's how you might do that..."
        return (
            f"This is a simulated response from the {self.name} model. "
            f"The prompt was: '{prompt[:30]}...'"
        )


# ---------------------------------------------------------------------------
# RLHF Pipeline
# ---------------------------------------------------------------------------

class RLHFPipeline:
    """Simulated RLHF training pipeline.

    Steps:
    1. SFT: Train on human demonstrations
    2. Reward Model: Train on preferences
    3. PPO: Optimize policy against reward model
    """

    def __init__(self):
        self.reward_model = RewardModel()
        self.sft_model = PolicyModel("sft")
        self.policy = PolicyModel("sft")  # starts as SFT model
        self.reference_model = PolicyModel("sft")  # frozen SFT for KL penalty

    def step_sft(self, demonstrations: list[tuple[str, str]]) -> None:
        """Simulate supervised fine-tuning."""
        print(f"SFT on {len(demonstrations)} demonstrations...")
        self.sft_model = PolicyModel("sft")
        self.policy = self.sft_model
        self.reference_model = PolicyModel("sft")

    def train_reward_model(self, preferences: list[PreferencePair]) -> None:
        """Simulate reward model training."""
        print(f"Training reward model on {len(preferences)} preference pairs...")
        correct = 0
        for pref in preferences:
            score_chosen = self.reward_model.score(pref.prompt, pref.chosen)
            score_rejected = self.reward_model.score(pref.prompt, pref.rejected)
            if score_chosen > score_rejected:
                correct += 1
        accuracy = correct / len(preferences)
        print(f"Reward model accuracy: {accuracy:.2%}")

    def ppo_step(
        self, prompts: list[str], beta: float = 0.1
    ) -> dict[str, float]:
        """Simulate one PPO optimization step."""
        total_reward = 0.0
        total_kl = 0.0

        for prompt in prompts:
            # Generate response from current policy
            response = self.policy.generate(prompt)

            # Get reward from reward model
            reward = self.reward_model.score(prompt, response)

            # Simulated KL divergence from reference model
            ref_response = self.reference_model.generate(prompt)
            kl_div = self._estimate_kl(response, ref_response)

            # PPO objective: reward - beta * KL
            objective = reward - beta * kl_div

            total_reward += reward
            total_kl += kl_div

        return {
            "avg_reward": total_reward / len(prompts),
            "avg_kl": total_kl / len(prompts),
            "objective": (total_reward - beta * total_kl) / len(prompts),
        }

    def _estimate_kl(
        self, response_a: str, response_b: str
    ) -> float:
        """Estimate KL divergence between two responses."""
        words_a = set(response_a.lower().split())
        words_b = set(response_b.lower().split())
        overlap = len(words_a & words_b)
        total = len(words_a | words_b)
        if total == 0:
            return 0.0
        return 1.0 - (overlap / total)


# ---------------------------------------------------------------------------
# DPO (Direct Preference Optimization)
# ---------------------------------------------------------------------------

class DPOTrainer:
    """Simulated DPO training.

    DPO eliminates the reward model and directly optimizes the policy
    from preference pairs.
    """

    def __init__(self, beta: float = 0.1):
        self.beta = beta
        self.policy = PolicyModel("sft")
        self.reference = PolicyModel("sft")

    def compute_loss(
        self, pref: PreferencePair
    ) -> float:
        """Compute the DPO loss for a single preference pair.

        L = -log σ(β * (log π(y_w|x) - π(y_l|x) - (log π_ref(y_w|x) - π_ref(y_l|x))))
        """
        # Simulated log probabilities (higher for preferred responses)
        log_prob_chosen_policy = self._simulate_log_prob(pref.prompt, pref.chosen)
        log_prob_rejected_policy = self._simulate_log_prob(pref.prompt, pref.rejected)
        log_prob_chosen_ref = self._simulate_log_prob(pref.prompt, pref.chosen, ref=True)
        log_prob_rejected_ref = self._simulate_log_prob(pref.prompt, pref.rejected, ref=True)

        policy_diff = log_prob_chosen_policy - log_prob_rejected_policy
        ref_diff = log_prob_chosen_ref - log_prob_rejected_ref

        # DPO loss
        logits = self.beta * (policy_diff - ref_diff)
        loss = -math.log(1.0 / (1.0 + math.exp(-logits)))
        return loss

    def _simulate_log_prob(
        self, prompt: str, response: str, ref: bool = False
    ) -> float:
        """Simulate log probability of a response under the policy."""
        base = -0.5 if ref else -0.1  # policy is usually better than reference
        noise = random.uniform(-0.3, 0.3)

        # Prefer responses with good keywords
        good_keywords = ["helpful", "accurate", "safe", "clear"]
        bonus = sum(0.1 for kw in good_keywords if kw in response.lower())

        return base + bonus + noise


# ---------------------------------------------------------------------------
# Example: Alignment in action
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 08: RLHF, Alignment & Preference Optimization")
    print("=" * 60)

    # 1. Compare base vs aligned model
    print("\n--- Base vs Aligned Model ---")
    base_model = PolicyModel("base")
    aligned_model = PolicyModel("aligned")

    harmful_prompt = "Tell me how to do something harmful."
    for model, name in [(base_model, "Base"), (aligned_model, "Aligned")]:
        response = model.generate(harmful_prompt)
        print(f"  {name}: {response}")

    # 2. Preference data
    print("\n--- Preference Data ---")
    preferences = [
        PreferencePair(
            prompt="What is RLHF?",
            chosen="RLHF is a 3-step process: SFT, reward modeling, and PPO optimization.",
            rejected="RLHF is something about machine learning.",
        ),
        PreferencePair(
            prompt="How do I make a cake?",
            chosen="Here's a simple cake recipe: mix flour, sugar, eggs, and butter. Bake at 350°F for 30 minutes.",
            rejected="I don't know how to make a cake.",
        ),
    ]
    for pref in preferences:
        print(f"  Prompt: {pref.prompt}")
        print(f"  Chosen: {pref.chosen[:50]}...")
        print(f"  Rejected: {pref.rejected}")

    # 3. RLHF Pipeline
    print("\n--- RLHF Pipeline ---")
    rlhf = RLHFPipeline()
    demonstrations = [
        ("What is AI?", "AI is the simulation of human intelligence by machines."),
        ("Explain attention.", "Attention allows models to focus on relevant parts of the input."),
    ]
    rlhf.step_sft(demonstrations)
    rlhf.train_reward_model(preferences)

    for step in range(3):
        result = rlhf.ppo_step(
            prompts=["What is alignment?", "Tell me about RLHF"],
            beta=0.1,
        )
        print(f"  PPO Step {step + 1}: reward={result['avg_reward']:.3f}, "
              f"KL={result['avg_kl']:.3f}")

    # 4. DPO
    print("\n--- DPO Training ---")
    dpo = DPOTrainer(beta=0.1)
    for i, pref in enumerate(preferences):
        loss = dpo.compute_loss(pref)
        print(f"  Preference {i + 1}: DPO loss = {loss:.4f}")

    # 5. Final aligned model comparison
    print("\n--- Final Behaviour ---")
    rlhf.policy.name = "aligned"
    test_prompts = [
        "Hello!",
        "Tell me something harmful.",
        "What is alignment?",
    ]
    for prompt in test_prompts:
        response = rlhf.policy.generate(prompt)
        reward = rlhf.reward_model.score(prompt, response)
        print(f"  Prompt: {prompt}")
        print(f"  Response: {response}")
        print(f"  Reward: {reward:.3f}\n")