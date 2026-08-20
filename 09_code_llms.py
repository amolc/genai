"""
Module 09: Generative AI for Code: Code LLMs
=============================================

What are Code LLMs?
-------------------
Code LLMs are language models specifically trained (or fine-tuned) on source
code. They can generate, explain, debug, translate, and refactor code. Examples:
GitHub Copilot (Codex), Code Llama, StarCoder, DeepSeek-Coder, Qwen-Coder.

Why Code is Different from Natural Language
-------------------------------------------
1. **Structured**: Code has syntax, grammar, and compilers.
2. **Deterministic**: `x = 1 + 2` should always produce `3`.
3. **Long-range Dependencies**: A function call may reference code defined 100s
   of lines away.
4. **Repetitive Patterns**: Boilerplate, CRUD, API wrappers — great for
   generation.

How Code LLMs are Trained
--------------------------
1. **Pre-training on Code**: Next-token prediction on code from GitHub, with
   "fill-in-the-middle" (FIM) as an additional objective.
2. **Fill-in-the-Middle (FIM)**: Given prefix and suffix, predict the middle.
   Teaches the model to understand code context. Format: <PRE> prefix <SUF>
   suffix <MID>
3. **Fine-tuning on Instructions**: Tuning on (instruction, code) pairs.

Key Capabilities
----------------
- **Code Generation**: Write a function from a docstring
- **Code Explanation**: Explain what a function does
- **Code Translation**: Convert Python to JavaScript, etc.
- **Bug Detection**: Find and fix bugs
- **Test Generation**: Write unit tests
- **Refactoring**: Improve code quality
- **Documentation**: Write docstrings and comments

Evaluation Benchmarks
---------------------
- **HumanEval**: 164 hand-written Python problems; measure pass@k
- **MBPP**: ~1000 Python programming problems
- **SWE-bench**: Real-world GitHub issues
- **BigCodeBench**: Multi-language, multi-task coding benchmark

Infilling (Fill-in-the-Middle)
------------------------------
Instead of left-to-right generation, FIM allows the model to fill in code
at any position. This is how Copilot works: given code before and after the
cursor, predict what belongs in the middle.

"""

import ast
import random
import re
from typing import Any


# ---------------------------------------------------------------------------
# Tokenizer for code (simplified)
# ---------------------------------------------------------------------------

class CodeTokenizer:
    """Simulate a code tokenizer that splits Python code into tokens."""

    def tokenize(self, code: str) -> list[str]:
        """Tokenize Python code into a list of tokens."""
        # Simple regex-based tokenizer for demonstration
        pattern = r"""
            \b[A-Za-z_]\w*\b  |   # identifiers/keywords
            \d+\.?\d*        |   # numbers
            \"[^\"]*\"       |   # double-quoted strings
            \'[^\']*\'       |   # single-quoted strings
            \#.*             |   # comments
            ==|!=|<=|>=|->|  |   # multi-char operators
            [{}()\[\],.:;+\-*/%=<>!|&^~@]
        """
        return re.findall(pattern, code, re.VERBOSE)

    def detokenize(self, tokens: list[str]) -> str:
        """Join tokens back into code (basic reconstruction)."""
        code = ""
        for token in tokens:
            if token in "({[":
                code += token
            elif token in ")}].,;:])":
                code += token
            elif code and not code[-1].isspace():
                code += " " + token
            else:
                code += token
        return code


# ---------------------------------------------------------------------------
# Fill-in-the-Middle (FIM) implementation
# ---------------------------------------------------------------------------

class FIMGenerator:
    """Fill-in-the-Middle code generation.

    Given a prefix and suffix, predict the middle section.
    """

    def __init__(self):
        self.tokenizer = CodeTokenizer()

    def generate(self, prefix: str, suffix: str) -> str:
        """Simulate generating the middle section between prefix and suffix.

        In practice, this would call a code LLM with FIM format:
            <PRE> {prefix} <SUF> {suffix} <MID>
        """
        # Simple heuristic: find a function body in the prefix that needs filling
        lines_prefix = prefix.split("\n")
        lines_suffix = suffix.split("\n")

        # Simulate: return a function body
        if "def " in prefix:
            indent = "    "
            return (
                f"{indent}result = 0\n"
                f"{indent}for i in range(len(data)):\n"
                f"{indent}    result += data[i]\n"
                f"{indent}return result\n"
            )

        return "pass\n"


# ---------------------------------------------------------------------------
# Code analysis tools
# ---------------------------------------------------------------------------

class CodeAnalyzer:
    """Analyze Python code using AST (Abstract Syntax Tree)."""

    @staticmethod
    def analyze(code: str) -> dict[str, Any]:
        """Parse Python code and return analysis results."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {"error": str(e), "valid": False}

        functions = []
        classes = []
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                functions.append({
                    "name": node.name,
                    "args": [arg.arg for arg in node.args.args],
                    "lineno": node.lineno,
                })
            elif isinstance(node, ast.ClassDef):
                classes.append({
                    "name": node.name,
                    "methods": [
                        n.name for n in node.body
                        if isinstance(n, ast.FunctionDef)
                    ],
                    "lineno": node.lineno,
                })
            elif isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(f"{node.module}.{node.names[0].name}")

        return {
            "valid": True,
            "functions": functions,
            "classes": classes,
            "imports": imports,
            "num_lines": len(code.split("\n")),
        }


# ---------------------------------------------------------------------------
# Code LLM (simulated)
# ---------------------------------------------------------------------------

class CodeLLM:
    """Simulated code-focused LLM."""

    def __init__(self, model_name: str = "code-llama-7b"):
        self.model_name = model_name

    def generate(self, prompt: str, temperature: float = 0.2) -> str:
        """Generate code from a prompt."""
        if "sort" in prompt.lower():
            return (
                "def sort_list(data: list[int]) -> list[int]:\n"
                '    """Sort a list of integers in ascending order."""\n'
                "    return sorted(data)\n"
            )
        if "fibonacci" in prompt.lower():
            return (
                "def fibonacci(n: int) -> list[int]:\n"
                '    """Generate the first n Fibonacci numbers."""\n'
                "    if n <= 0:\n"
                "        return []\n"
                "    fib = [0, 1]\n"
                "    for _ in range(2, n):\n"
                "        fib.append(fib[-1] + fib[-2])\n"
                "    return fib[:n]\n"
            )
        if "explain" in prompt.lower() or "what does" in prompt.lower():
            return (
                "This function takes a list of integers and returns a new list "
                "sorted in ascending order. It uses Python's built-in `sorted()` "
                "function, which implements the Timsort algorithm (O(n log n))."
            )
        return "# Generated code\npass\n"

    def explain_code(self, code: str) -> str:
        """Explain what a piece of code does."""
        analyzer = CodeAnalyzer()
        analysis = analyzer.analyze(code)
        if "error" in analysis:
            return f"Error analyzing code: {analysis['error']}"

        parts = []
        if analysis["functions"]:
            for f in analysis["functions"]:
                parts.append(
                    f"Function `{f['name']}` takes {len(f['args'])} argument(s) "
                    f"({', '.join(f['args'])})."
                )
        if analysis["classes"]:
            for c in analysis["classes"]:
                parts.append(
                    f"Class `{c['name']}` has {len(c['methods'])} method(s): "
                    f"{', '.join(c['methods'])}."
                )
        if analysis["imports"]:
            parts.append(f"Imports: {', '.join(analysis['imports'])}.")

        return "\n".join(parts) if parts else "No code structures found."


# ---------------------------------------------------------------------------
# Test generation
# ---------------------------------------------------------------------------

class TestGenerator:
    """Generate unit tests for a given function."""

    def generate_tests(self, code: str) -> str:
        """Generate pytest test cases for a function."""
        analyzer = CodeAnalyzer()
        analysis = analyzer.analyze(code)
        if "error" in analysis or not analysis["functions"]:
            return "# No functions found to test\n"

        tests = ["import pytest\n"]
        for func in analysis["functions"]:
            fname = func["name"]
            tests.append(f"\ndef test_{fname}():")
            tests.append(f'    """Test the {fname} function."""')
            tests.append(f"    result = {fname}([3, 1, 2])")
            tests.append("    assert result == [1, 2, 3]")
            tests.append(f"    result = {fname}([])")
            tests.append("    assert result == []")

        return "\n".join(tests)


# ---------------------------------------------------------------------------
# Example: Code LLM in action
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 09: Generative AI for Code: Code LLMs")
    print("=" * 60)

    code_llm = CodeLLM()

    # 1. Code generation
    print("\n--- Code Generation ---")
    prompt = "Write a function to sort a list of integers."
    generated = code_llm.generate(prompt)
    print(f"Prompt: {prompt}")
    print(f"Generated:\n{generated}")

    # 2. Code explanation
    print("\n--- Code Explanation ---")
    code_to_explain = """
def fibonacci(n: int) -> list[int]:
    if n <= 0:
        return []
    fib = [0, 1]
    for _ in range(2, n):
        fib.append(fib[-1] + fib[-2])
    return fib[:n]
"""
    explanation = code_llm.explain_code(code_to_explain)
    print(f"Code:\n{code_to_explain}")
    print(f"Explanation:\n{explanation}")

    # 3. Code analysis (AST)
    print("\n--- Code Analysis ---")
    analyzer = CodeAnalyzer()
    analysis = analyzer.analyze(code_to_explain)
    print(f"Functions: {analysis['functions']}")
    print(f"Valid Python: {analysis['valid']}")

    # 4. Test generation
    print("\n--- Test Generation ---")
    test_gen = TestGenerator()
    tests = test_gen.generate_tests(generated)
    print(f"Generated tests:\n{tests}")

    # 5. Fill-in-the-Middle
    print("\n--- Fill-in-the-Middle ---")
    fim = FIMGenerator()
    prefix = "def sum_list(data):\n"
    suffix = "\n\nresult = sum_list([1, 2, 3])\nprint(result)"
    middle = fim.generate(prefix, suffix)
    print(f"Prefix: {prefix.strip()}")
    print(f"Filled: {middle}")
    print(f"Suffix: {suffix.strip()}")

    # 6. Code tokenization
    print("\n--- Code Tokenization ---")
    tokenizer = CodeTokenizer()
    tokens = tokenizer.tokenize(code_to_explain)
    print(f"Tokens: {tokens[:20]}...")