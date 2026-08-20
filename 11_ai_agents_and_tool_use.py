"""
Module 11: AI Agents & Tool Use
================================

What is an AI Agent?
--------------------
An AI agent is an LLM-powered system that can perceive its environment, reason
about it, take actions (via tools), and observe the results. Unlike a simple
chatbot that responds once, agents operate in a loop: think → act → observe
→ think again.

Agent Architecture
------------------
1. **LLM Brain**: The core reasoning engine (e.g., GPT-4, Claude)
2. **Tools**: Functions the agent can call (APIs, search, calculators, etc.)
3. **Memory**: Short-term (conversation history) and long-term (vector DB)
4. **Planning**: The agent decides what to do next based on the current state

The ReAct Pattern (Reason + Act)
---------------------------------
Yao et al. (2022) introduced ReAct, which interleaves reasoning traces with
action steps:

    Thought: I need to find the weather in Tokyo.
    Action: call get_weather(city="Tokyo")
    Observation: 22°C, sunny
    Thought: The user asked about Tokyo weather. It's 22°C and sunny.
    Final Answer: The weather in Tokyo is 22°C and sunny.

Key Concepts
------------
- **Tool Calling**: The LLM outputs a structured request to call a function
- **Function Registry**: A map of tool names to their implementations
- **Tool Descriptions**: Each tool has a name, description, and parameter schema
- **Max Iterations**: Prevent infinite loops with a step limit
- **Error Handling**: What happens when a tool fails

Agent Types
-----------
1. **Simple ReAct Agent**: One-step reasoning + tool call per loop
2. **Plan-and-Execute**: Plan all steps first, then execute
3. **Multi-Agent**: Multiple agents with different roles coordinate
4. **Reflexion**: Agent reflects on past failures to improve
5. **Tree-of-Thoughts Agent**: Explores multiple reasoning paths

Tool Categories
---------------
- **Information Retrieval**: Web search, vector DB, Wikipedia
- **Computation**: Calculator, code interpreter, SQL queries
- **APIs**: Weather, stocks, email, calendars
- **File Operations**: Read, write, edit files
- **Communication**: Send email, Slack messages

"""

import json
import math
import random
import time
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    data = {
        "london": "15°C, cloudy",
        "tokyo": "22°C, sunny",
        "paris": "18°C, rainy",
        "new york": "20°C, partly cloudy",
        "sydney": "26°C, clear",
    }
    return data.get(city.lower(), f"Weather data not available for {city}.")


def calculate(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        # Safe evaluation
        allowed = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


def search_wikipedia(query: str) -> str:
    """Search Wikipedia for a topic."""
    data = {
        "generative ai": "Generative AI refers to AI models that generate new content.",
        "transformer": "A transformer is a deep learning architecture introduced in 2017.",
        "rag": "Retrieval-Augmented Generation combines retrieval with text generation.",
        "lora": "LoRA is a parameter-efficient fine-tuning method.",
    }
    return data.get(query.lower(), f"No Wikipedia entry found for '{query}'.")


def get_current_time() -> str:
    """Get the current time."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Registry of available tools with descriptions and schemas."""

    def __init__(self):
        self.tools: dict[str, Callable] = {}
        self.descriptions: dict[str, str] = {}
        self.schemas: dict[str, dict] = {}

    def register(
        self,
        name: str,
        func: Callable,
        description: str,
        parameters: dict,
    ) -> None:
        self.tools[name] = func
        self.descriptions[name] = description
        self.schemas[name] = {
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

    def execute(self, name: str, **kwargs) -> str:
        """Execute a tool by name with given arguments."""
        if name not in self.tools:
            return f"Error: tool '{name}' not found."
        try:
            result = self.tools[name](**kwargs)
            return str(result)
        except Exception as e:
            return f"Error executing {name}: {e}"

    def get_openai_tools(self) -> list[dict]:
        """Get tool definitions in OpenAI-compatible format."""
        return [schema for schema in self.schemas.values()]


# ---------------------------------------------------------------------------
# The Agent
# ---------------------------------------------------------------------------

class Agent:
    """A ReAct-style agent that reasons and uses tools.

    Architecture:
    1. Receive user input
    2. Think: decide what to do
    3. Act: call a tool or respond
    4. Observe: get tool result
    5. Repeat until final answer
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        max_iterations: int = 10,
        model_name: str = "gpt-4o",
    ):
        self.registry = tool_registry
        self.max_iterations = max_iterations
        self.model_name = model_name
        self.memory: list[dict[str, str]] = []

    def add_to_memory(self, role: str, content: str) -> None:
        self.memory.append({"role": role, "content": content})

    def think(self, user_input: str) -> str:
        """Simulate the LLM reasoning step.

        In production, this calls the actual LLM with the full conversation.
        """
        # Simulate deciding whether to call a tool or respond
        input_lower = user_input.lower()

        if "weather" in input_lower:
            return json.dumps({
                "thought": "The user wants weather information. I need to call get_weather.",
                "action": "get_weather",
                "action_input": {"city": self._extract_city(user_input)},
            })
        elif "calculate" in input_lower or any(op in input_lower for op in ["+", "-", "*", "/"]):
            return json.dumps({
                "thought": "The user wants a calculation. I should use the calculator.",
                "action": "calculate",
                "action_input": {"expression": self._extract_expression(user_input)},
            })
        elif "wikipedia" in input_lower or "what is" in input_lower or "explain" in input_lower:
            query = input_lower.replace("what is", "").replace("explain", "").strip()
            return json.dumps({
                "thought": "The user wants information. I should search Wikipedia.",
                "action": "search_wikipedia",
                "action_input": {"query": query},
            })
        elif "time" in input_lower:
            return json.dumps({
                "thought": "The user wants the current time.",
                "action": "get_current_time",
                "action_input": {},
            })
        else:
            return json.dumps({
                "thought": "I can answer this directly.",
                "action": "respond",
                "action_input": {"message": f"I understand your question about '{user_input}'. Let me help you with that."},
            })

    def _extract_city(self, text: str) -> str:
        """Simple city extraction heuristic."""
        # In practice, the LLM handles this
        cities = ["london", "tokyo", "paris", "new york", "sydney", "berlin"]
        for city in cities:
            if city in text.lower():
                return city
        return "unknown"

    def _extract_expression(self, text: str) -> str:
        """Extract a math expression from text."""
        import re
        # Find patterns like "2 + 2", "15 * 3", etc.
        patterns = re.findall(r"[\d+\-*/().\s]+", text)
        for p in patterns:
            cleaned = p.strip()
            if cleaned and any(op in cleaned for op in ["+", "-", "*", "/"]):
                return cleaned
        return text

    def run(self, user_input: str) -> str:
        """Run the agent loop: think → act → observe → repeat."""
        print(f"\nUser: {user_input}")
        self.add_to_memory("user", user_input)

        for iteration in range(self.max_iterations):
            print(f"\n--- Iteration {iteration + 1} ---")

            # Think
            thinking = json.loads(self.think(user_input))
            thought = thinking["thought"]
            action = thinking["action"]
            action_input = thinking["action_input"]

            print(f"Thought: {thought}")
            print(f"Action: {action}({action_input})")

            if action == "respond":
                response = action_input["message"]
                self.add_to_memory("assistant", response)
                return response

            # Act
            if action in self.registry.tools:
                observation = self.registry.execute(action, **action_input)
            else:
                observation = f"Error: tool '{action}' not available."

            print(f"Observation: {observation}")
            self.add_to_memory("assistant", f"Tool result: {observation}")

            # Update user input for next iteration with the observation
            user_input = f"I got: {observation}. Now I need to answer the original question."

        return "I've reached the maximum number of iterations. Please try again."


# ---------------------------------------------------------------------------
# Multi-agent system
# ---------------------------------------------------------------------------

class SpecialistAgent:
    """A specialist agent with a focused role."""

    def __init__(self, role: str, expertise: str, registry: ToolRegistry):
        self.role = role
        self.expertise = expertise
        self.registry = registry

    def handle(self, query: str) -> str:
        """Handle a query within the agent's expertise."""
        return f"[{self.role}] Processing: {query}"


class OrchestratorAgent:
    """Coordinates multiple specialist agents."""

    def __init__(self, agents: list[SpecialistAgent]):
        self.agents = agents

    def route(self, query: str) -> str:
        """Route a query to the appropriate specialist."""
        query_lower = query.lower()
        for agent in self.agents:
            if any(kw in query_lower for kw in agent.expertise.lower().split()):
                return agent.handle(query)
        return f"[Orchestrator] No specialist found. Handling directly: {query}"


# ---------------------------------------------------------------------------
# Example: Agent in action
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 11: AI Agents & Tool Use")
    print("=" * 60)

    # 1. Register tools
    print("\n--- Setting up Tools ---")
    registry = ToolRegistry()
    registry.register(
        "get_weather", get_weather,
        "Get the current weather for a city",
        {"city": {"type": "string", "description": "The city name"}},
    )
    registry.register(
        "calculate", calculate,
        "Evaluate a mathematical expression",
        {"expression": {"type": "string", "description": "Math expression to evaluate"}},
    )
    registry.register(
        "search_wikipedia", search_wikipedia,
        "Search Wikipedia for information",
        {"query": {"type": "string", "description": "Search query"}},
    )
    registry.register(
        "get_current_time", get_current_time,
        "Get the current time",
        {},
    )

    print("Registered tools:", list(registry.tools.keys()))

    # 2. Create and run agent
    print("\n--- Agent Run ---")
    agent = Agent(registry, max_iterations=5)

    queries = [
        "What is the weather in Tokyo?",
        "Calculate 25 * 4 + 10",
        "What is RAG?",
        "What time is it?",
    ]

    for query in queries:
        result = agent.run(query)
        print(f"Final: {result}")
        print("-" * 40)

    # 3. Tool descriptions (OpenAI format)
    print("\n--- Tool Descriptions ---")
    tools_json = registry.get_openai_tools()
    print(json.dumps(tools_json, indent=2))

    # 4. Multi-agent orchestration
    print("\n--- Multi-Agent Orchestration ---")
    weather_agent = SpecialistAgent("WeatherBot", "weather climate temperature", registry)
    math_agent = SpecialistAgent("MathBot", "calculate compute math", registry)
    search_agent = SpecialistAgent("SearchBot", "what is explain search wikipedia", registry)

    orchestrator = OrchestratorAgent([weather_agent, math_agent, search_agent])

    for query in ["What is the weather?", "Calculate 2+2", "What is AI?"]:
        result = orchestrator.route(query)
        print(f"  Query: '{query}' -> {result}")