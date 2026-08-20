"""
Module 03: Working with LLM APIs & Applications
================================================

Now uses your OpenRouter API key (from .env) for real LLM calls.

API Request Format
------------------
All major LLM APIs follow the OpenAI-compatible chat completions format:

    POST /v1/chat/completions
    {
      "model": "openai/gpt-4o-mini",
      "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
      ],
      "temperature": 0.7,
      "max_tokens": 200
    }

Key API Parameters
------------------
- **model**: Which model to use (openai/gpt-4o-mini, anthropic/claude-3-haiku, etc.)
- **messages**: Array of {role, content} — system, user, assistant
- **temperature**: Controls randomness (0.0 = deterministic)
- **max_tokens**: Maximum tokens in the response
- **top_p**: Nucleus sampling threshold
- **stop**: Stop sequences that terminate generation
- **stream**: If true, tokens are returned one-by-one (SSE)
- **tools**: Function/tool definitions the model can call (Module 11)

Streaming vs Non-Streaming
--------------------------
- **Non-streaming**: Wait for the full response. Simpler, but user sees latency.
- **Streaming**: Receive tokens as they're generated (Server-Sent Events).
  Provides a better UX (real-time text appearance).

Tool Use (Function Calling)
---------------------------
Many LLM APIs support "tool calling": the model can request calling a function
you define, and returns structured arguments for that function. You execute the
function and send the result back to the model.

"""

import json
import time
from typing import Callable, Any

from shared import chat, requires_api


# ---------------------------------------------------------------------------
# Tool / Function Calling helpers
# ---------------------------------------------------------------------------

def register_tool(name: str, description: str, parameters: dict) -> dict:
    """Create a tool definition in OpenAI-compatible format."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": list(parameters.keys()),
            },
        },
    }


def execute_tool_call(tool_call: dict, tool_registry: dict[str, Callable]) -> str:
    """Execute a tool call and return the result."""
    func_name = tool_call["function"]["name"]
    arguments = json.loads(tool_call["function"]["arguments"])
    func = tool_registry.get(func_name)
    if func:
        return func(**arguments)
    return f"Error: tool '{func_name}' not found."


# ---------------------------------------------------------------------------
# Example tools (these run locally, not via the API)
# ---------------------------------------------------------------------------

def get_current_time(query: str = "") -> str:
    return f"The current time is {time.strftime('%H:%M:%S')}."


def get_weather(city: str) -> str:
    """Simulated weather lookup."""
    data = {"london": "15°C, cloudy", "tokyo": "22°C, sunny", "paris": "18°C, rainy"}
    return data.get(city.lower(), f"Weather data not available for {city}.")


# ---------------------------------------------------------------------------
# Example: Real API interaction flow
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 03: Working with LLM APIs & Applications")
    print("=" * 60)

    # 1. Basic chat completion (real API call)
    print("\n--- 1. Basic Chat Completion (real API) ---")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain generative AI in one sentence."},
    ]
    try:
        response = chat(messages, model="openai/gpt-4o-mini")
        print(f"Response: {response}")
    except Exception as e:
        print(f"API call failed: {e}")

    # 2. Streaming (real API)
    print("\n--- 2. Streaming Chat Completion (real API) ---")
    try:
        stream_text = chat(messages, model="openai/gpt-4o-mini", stream=True)
        print(f"Streamed response: {stream_text}")
    except Exception as e:
        print(f"Streaming failed: {e}")

    # 3. Tool calling with real API
    print("\n--- 3. Tool Calling (real API decides when to call tools) ---")
    weather_tool = register_tool(
        "get_weather",
        "Get the current weather for a city.",
        {"city": {"type": "string", "description": "The city name"}},
    )
    time_tool = register_tool(
        "get_current_time",
        "Get the current time.",
        {"query": {"type": "string", "description": "The time query"}},
    )

    tool_registry: dict[str, Callable] = {
        "get_weather": get_weather,
        "get_current_time": get_current_time,
    }

    tool_messages = [
        {"role": "system", "content": "You are a helpful assistant with access to tools. Use get_weather to check weather and get_current_time to check time."},
        {"role": "user", "content": "What is the weather in London?"},
    ]

    try:
        from openai import OpenAI
        from shared import get_client

        client = get_client()
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=tool_messages,
            tools=[weather_tool, time_tool],
            tool_choice="auto",
        )
        msg = response.choices[0].message
        if msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"Tool called: {tc.function.name}")
                tc_dict = {"function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                result = execute_tool_call(tc_dict, tool_registry)
                print(f"Tool result: {result}")
        else:
            print(f"Direct response: {msg.content}")
    except Exception as e:
        print(f"Tool calling failed: {e}")

    # 4. Different models comparison
    print("\n--- 4. Model Comparison (real API) ---")
    models_to_try = ["openai/gpt-4o-mini", "anthropic/claude-3-haiku"]
    for model in models_to_try:
        try:
            resp = chat(
                [{"role": "user", "content": "Say hello in 5 words."}],
                model=model,
            )
            print(f"  {model}: {resp}")
        except Exception as e:
            print(f"  {model}: Error — {e}")

    # 5. Error handling
    print("\n--- 5. Error Handling ---")
    print("Always wrap API calls in try/except. Common errors:")
    print("  401 — Invalid or missing API key")
    print("  429 — Rate limited (use exponential backoff)")
    print("  400 — Invalid request (check model name, message format)")