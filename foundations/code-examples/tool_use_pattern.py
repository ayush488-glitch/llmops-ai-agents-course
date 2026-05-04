"""
Tool Use Pattern Demonstration

This module demonstrates how agents use tools:
1. Define tool schemas (name, description, parameters)
2. Parse tool calls from LLM output
3. Execute tools
4. Format results back to LLM

Includes three example tools: calculator, weather lookup, and database query.

In production, tool definitions would be sent to the LLM (e.g., via OpenAI's function_calling,
Anthropic's tool_use, or Claude's Xray), and the LLM would generate structured tool calls.

How to run:
    python tool_use_pattern.py

Expected output:
    Demonstrations of defining, parsing, executing, and returning results from three tools.
"""

import json
from typing import Any, Callable
from dataclasses import dataclass


@dataclass
class ToolDefinition:
    """Schema for a tool that an LLM can call."""
    name: str
    description: str
    parameters: dict  # JSON Schema for parameters


@dataclass
class ToolCall:
    """A parsed tool invocation."""
    tool_name: str
    arguments: dict


class ToolRegistry:
    """Registry of available tools and their definitions."""

    def __init__(self):
        self.tools: dict[str, Callable] = {}
        self.definitions: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition, handler: Callable) -> None:
        """Register a tool with its definition and handler."""
        self.tools[definition.name] = handler
        self.definitions[definition.name] = definition

    def get_definitions(self) -> list[ToolDefinition]:
        """Get all tool definitions (to send to LLM)."""
        return list(self.definitions.values())

    def execute(self, tool_call: ToolCall) -> Any:
        """Execute a tool by name with the given arguments."""
        tool = self.tools.get(tool_call.tool_name)
        if not tool:
            raise ValueError(f"Unknown tool: {tool_call.tool_name}")

        # In production, add error handling, timeouts, validation, etc.
        return tool(**tool_call.arguments)


class ToolCallParser:
    """
    Parses tool calls from LLM output.
    In production, this would parse actual LLM output (e.g., XML, JSON, markdown).
    For demo, we assume the LLM returns JSON with tool calls.
    """

    @staticmethod
    def parse(llm_output: str) -> list[ToolCall]:
        """Parse tool calls from LLM output."""
        try:
            data = json.loads(llm_output)
        except json.JSONDecodeError:
            return []

        if isinstance(data, dict) and "tool_calls" in data:
            calls = []
            for call_data in data["tool_calls"]:
                calls.append(ToolCall(
                    tool_name=call_data["name"],
                    arguments=call_data.get("arguments", {})
                ))
            return calls
        return []


# ============================================================================
# Example Tools
# ============================================================================

def calculator_tool(operation: str, a: float, b: float) -> float:
    """Perform basic arithmetic."""
    if operation == "add":
        return a + b
    elif operation == "multiply":
        return a * b
    elif operation == "subtract":
        return a - b
    elif operation == "divide":
        if b == 0:
            raise ValueError("Division by zero")
        return a / b
    else:
        raise ValueError(f"Unknown operation: {operation}")


def weather_tool(city: str) -> dict:
    """Mock weather lookup (in production, call a real weather API)."""
    # Simulate a weather API response
    weather_data = {
        "New York": {"temperature": 72, "condition": "Sunny", "humidity": 65},
        "London": {"temperature": 60, "condition": "Cloudy", "humidity": 75},
        "Tokyo": {"temperature": 68, "condition": "Rainy", "humidity": 80},
    }
    if city in weather_data:
        return weather_data[city]
    else:
        return {"error": f"Weather data not available for {city}"}


def database_query_tool(query: str) -> list[dict]:
    """Mock database query (in production, query a real database)."""
    # Simulate query results
    mock_database = {
        "SELECT * FROM users WHERE age > 18": [
            {"id": 1, "name": "Alice", "age": 25},
            {"id": 2, "name": "Bob", "age": 30},
        ],
        "SELECT * FROM products WHERE category = 'electronics'": [
            {"id": 101, "name": "Laptop", "price": 999.99},
            {"id": 102, "name": "Mouse", "price": 29.99},
        ],
    }
    return mock_database.get(query, [])


# ============================================================================
# Register Tools
# ============================================================================

def create_tool_registry() -> ToolRegistry:
    """Create and populate a tool registry."""
    registry = ToolRegistry()

    # Register calculator
    registry.register(
        ToolDefinition(
            name="calculator",
            description="Performs basic arithmetic operations",
            parameters={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"],
                        "description": "The operation to perform"
                    },
                    "a": {"type": "number", "description": "First operand"},
                    "b": {"type": "number", "description": "Second operand"},
                },
                "required": ["operation", "a", "b"]
            }
        ),
        calculator_tool
    )

    # Register weather lookup
    registry.register(
        ToolDefinition(
            name="weather",
            description="Get current weather for a city",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"]
            }
        ),
        weather_tool
    )

    # Register database query
    registry.register(
        ToolDefinition(
            name="database_query",
            description="Execute a SQL query against the database",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "SQL query to execute"},
                },
                "required": ["query"]
            }
        ),
        database_query_tool
    )

    return registry


# ============================================================================
# Demo
# ============================================================================

def main():
    """Demonstrate the tool use pattern."""
    print("Tool Use Pattern Demonstration")
    print("=" * 70)

    # Create registry and show definitions
    registry = create_tool_registry()
    print("\nAvailable Tools:")
    for definition in registry.get_definitions():
        print(f"  - {definition.name}: {definition.description}")

    # Simulate LLM output with tool calls
    print("\n" + "=" * 70)
    print("Step 1: LLM generates tool calls (JSON format)")
    print("=" * 70)

    llm_output = json.dumps({
        "tool_calls": [
            {
                "name": "calculator",
                "arguments": {"operation": "multiply", "a": 5, "b": 3}
            },
            {
                "name": "weather",
                "arguments": {"city": "London"}
            },
            {
                "name": "database_query",
                "arguments": {"query": "SELECT * FROM users WHERE age > 18"}
            }
        ]
    })

    print(f"\nLLM Output:\n{llm_output}")

    # Parse tool calls
    print("\n" + "=" * 70)
    print("Step 2: Parse tool calls from LLM output")
    print("=" * 70)

    parser = ToolCallParser()
    tool_calls = parser.parse(llm_output)
    print(f"\nParsed {len(tool_calls)} tool calls:")
    for i, call in enumerate(tool_calls, 1):
        print(f"  {i}. {call.tool_name}({call.arguments})")

    # Execute tool calls
    print("\n" + "=" * 70)
    print("Step 3: Execute tool calls")
    print("=" * 70)

    results = []
    for call in tool_calls:
        print(f"\nExecuting: {call.tool_name}({call.arguments})")
        try:
            result = registry.execute(call)
            results.append(result)
            print(f"  Result: {result}")
        except Exception as e:
            print(f"  Error: {e}")
            results.append(None)

    # Format results for LLM
    print("\n" + "=" * 70)
    print("Step 4: Format results back to LLM")
    print("=" * 70)

    tool_results = []
    for call, result in zip(tool_calls, results):
        tool_results.append({
            "tool": call.tool_name,
            "arguments": call.arguments,
            "result": result
        })

    formatted_output = json.dumps({"tool_results": tool_results}, indent=2)
    print(f"\n{formatted_output}")

    print("\n" + "=" * 70)
    print("Tool Use Pattern Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
