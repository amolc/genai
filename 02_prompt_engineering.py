"""
Module 02: Prompt Engineering & Context Management
====================================================

What is Prompt Engineering?
---------------------------
Prompt engineering is the practice of designing and refining input prompts to
get desired outputs from LLMs. Since LLMs are "few-shot learners" (Brown et
al., 2020), the way you phrase a prompt dramatically affects output quality.

Key Techniques
--------------
1. **Zero-shot Prompting**: Ask the model directly without examples.
   "Translate to French: Hello" → "Bonjour"

2. **Few-shot Prompting**: Provide a few input-output examples in the prompt
   so the model learns the pattern via in-context learning.

3. **Chain-of-Thought (CoT)**: Ask the model to "think step by step" before
   answering. Improves reasoning on math, logic, and multi-step problems.

4. **System / User / Assistant Roles**: Structure the conversation with
   distinct roles — system sets behaviour, user gives instructions, assistant
   responds.

5. **Role Prompting**: "You are an expert mathematician..." — primes the model
   to adopt a persona.

6. **Structured Output**: Ask for JSON, XML, or markdown to get parseable
   responses.

7. **Negative Prompting**: "Do NOT include any personal information."

Context Management
------------------
LLMs have a fixed context window. Managing that window is critical:

- **Token Budgeting**: Reserve tokens for system prompt, conversation history,
  retrieved documents, and the expected response.
- **Sliding Window**: When the conversation exceeds the window, drop old
  messages or summarize them.
- **Summarization**: Compress old conversation turns into a single summary
  message.
- **Structured Context**: Put the most important instructions at the start and
  end of the prompt (primacy/recency effects).

Common Prompt Patterns
----------------------
- **Persona Pattern**: "Act as a [role] and answer my questions."
- **Template Pattern**: "Fill in the blanks: [text with ___]"
- **Reflection Pattern**: "Check your answer for errors before responding."
- **Tree-of-Thought**: Explore multiple reasoning paths simultaneously.
- **ReAct**: Reason + Act — interleave reasoning with tool calls (Module 11).

"""

import json
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Message structure for a chat-based LLM
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class Conversation:
    messages: list[Message] = field(default_factory=list)
    max_tokens: int = 4096
    _token_overhead: int = 50  # overhead per message for role markers

    def add_message(self, role: str, content: str) -> None:
        self.messages.append(Message(role, content))

    def estimate_tokens(self, text: str) -> int:
        """Rough token estimate: ~4 chars per token for English text."""
        return len(text) // 4

    def total_tokens(self) -> int:
        """Estimate total tokens in the conversation."""
        total = sum(
            self.estimate_tokens(m.content) + self._token_overhead
            for m in self.messages
        )
        return total

    def trim_to_fit(self, reserved_for_response: int = 500) -> list[Message]:
        """Trim older messages to fit within the context window.

        Always keeps the system message and the most recent user message.
        """
        budget = self.max_tokens - reserved_for_response
        if self.total_tokens() <= budget:
            return self.messages

        # Always keep system message
        system_msgs = [m for m in self.messages if m.role == "system"]
        rest = [m for m in self.messages if m.role != "system"]

        # Keep the last user message
        truncated = system_msgs.copy()
        for msg in reversed(rest):
            needed = self.estimate_tokens(msg.content) + self._token_overhead
            current = sum(
                self.estimate_tokens(m.content) + self._token_overhead
                for m in truncated
            )
            if current + needed <= budget:
                truncated.insert(0, msg)
            else:
                # Summarize or drop this message
                break

        return truncated

    def to_api_format(self) -> list[dict]:
        """Convert to OpenAI-compatible format."""
        return [{"role": m.role, "content": m.content} for m in self.messages]


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

class PromptTemplate:
    """Simple prompt template with variable substitution."""

    def __init__(self, template: str):
        self.template = template

    def render(self, **kwargs) -> str:
        return self.template.format(**kwargs)


# Common prompt templates
ZERO_SHOT_CLASSIFY = PromptTemplate(
    'Classify the sentiment of this text as "positive", "negative", or "neutral".\n\n'
    "Text: {text}\n"
    "Sentiment:"
)

FEW_SHOT_CLASSIFY = PromptTemplate(
    'Classify the sentiment of each text as "positive", "negative", or "neutral".\n\n'
    "Text: I love this product!\n"
    "Sentiment: positive\n\n"
    "Text: This is terrible.\n"
    "Sentiment: negative\n\n"
    "Text: It\'s okay, nothing special.\n"
    "Sentiment: neutral\n\n"
    "Text: {text}\n"
    "Sentiment:"
)

CHAIN_OF_THOUGHT = PromptTemplate(
    "Solve the following problem step by step.\n\n"
    "Problem: {problem}\n"
    "Let's think step by step."
)

STRUCTURED_OUTPUT = PromptTemplate(
    "Extract the following information from the text and return it as JSON.\n\n"
    "Text: {text}\n\n"
    "Return a JSON object with keys: name, date, amount, category"
)


# ---------------------------------------------------------------------------
# Example: Prompt strategies in action
# ---------------------------------------------------------------------------

def simulate_llm_response(prompt: str) -> str:
    """Simulate an LLM response for demonstration purposes.

    In practice, call an actual LLM API (see Module 03).
    """
    if "positive" in prompt.lower() and "negative" in prompt.lower():
        return "neutral"
    if "step by step" in prompt.lower():
        fake_reasoning = (
            "Step 1: Identify the numbers involved.\n"
            "Step 2: Apply the appropriate operation.\n"
            "Step 3: Compute the result.\n"
            "Answer: 42"
        )
        return fake_reasoning
    if "json" in prompt.lower():
        return '{"name": "John Doe", "date": "2024-01-15", "amount": 150.00, "category": "food"}'
    return "I'm a simulated LLM response."


if __name__ == "__main__":
    print("=" * 60)
    print("Module 02: Prompt Engineering & Context Management")
    print("=" * 60)

    # 1. Zero-shot vs Few-shot
    print("\n--- Zero-Shot ---")
    print(ZERO_SHOT_CLASSIFY.render(text="This movie was amazing!"))

    print("\n--- Few-Shot ---")
    print(FEW_SHOT_CLASSIFY.render(text="This movie was amazing!"))

    # 2. Chain-of-Thought
    print("\n--- Chain-of-Thought ---")
    cot_prompt = CHAIN_OF_THOUGHT.render(
        problem="A farmer has 15 chickens and 7 cows. How many legs total?"
    )
    print(cot_prompt)
    print(f"Response: {simulate_llm_response(cot_prompt)}")

    # 3. Structured output
    print("\n--- Structured Output ---")
    struct_prompt = STRUCTURED_OUTPUT.render(
        text="John bought groceries for $150 on Jan 15th, 2024."
    )
    print(struct_prompt)
    response = simulate_llm_response(struct_prompt)
    print(f"Response: {response}")
    parsed = json.loads(response)
    print(f"Parsed: {parsed}")

    # 4. Context window management
    print("\n--- Context Management ---")
    conv = Conversation(max_tokens=1024)
    conv.add_message("system", "You are a helpful assistant.")
    for i in range(10):
        conv.add_message("user", f"This is user message number {i+1}." * 20)
        conv.add_message("assistant", f"This is assistant response {i+1}." * 20)

    print(f"Total tokens estimated: {conv.total_tokens()}")
    trimmed = conv.trim_to_fit(reserved_for_response=200)
    trimmed_tokens = sum(
        conv.estimate_tokens(m.content) + conv._token_overhead
        for m in trimmed
    )
    print(f"Trimmed to {len(trimmed)} messages (~{trimmed_tokens} tokens)")

    # 5. API format
    print("\n--- API Format ---")
    api_msgs = conv.trim_to_fit()
    print(json.dumps(api_msgs[:2], indent=2))
    print("...")