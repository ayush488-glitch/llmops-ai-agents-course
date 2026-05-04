"""
Agent Loop Demonstration

This module demonstrates the core agent loop: perceive -> reason -> act -> observe -> repeat.
The agent is a simulated math problem solver that uses a mock LLM to generate tool calls
(calculator operations) and iteratively solves problems step by step.

In production, you'd replace the mock LLM with an actual API call (e.g., OpenAI's GPT-4,
Anthropic's Claude via API, or open-source models like Llama via ollama/vLLM).

How to run:
    python agent_loop.py

Expected output:
    A trace of the agent loop solving a math problem, showing each iteration
    of perceive, reason, act, and observe phases.
"""

import json
from dataclasses import dataclass
from typing import Optional


@dataclass
class Message:
    """Represents a message in the agent's reasoning process."""
    role: str  # 'user', 'assistant', 'tool'
    content: str


class MockLLM:
    """Mock LLM that returns predefined tool calls for demo purposes."""

    def __init__(self):
        # Predefined responses for a math problem
        self.responses = [
            {
                "type": "tool_use",
                "tool": "calculator",
                "args": {"operation": "multiply", "a": 5, "b": 3},
                "reasoning": "First, I'll multiply 5 * 3"
            },
            {
                "type": "tool_use",
                "tool": "calculator",
                "args": {"operation": "add", "a": 15, "b": 7},
                "reasoning": "Now I'll add 7 to the result"
            },
            {
                "type": "final_answer",
                "answer": "22",
                "reasoning": "The final answer is 22"
            }
        ]
        self.step = 0

    def generate(self, messages: list[Message]) -> dict:
        """Simulate LLM generating the next action."""
        if self.step >= len(self.responses):
            return {
                "type": "final_answer",
                "answer": "Unable to solve",
                "reasoning": "Ran out of steps"
            }
        response = self.responses[self.step]
        self.step += 1
        return response


class Calculator:
    """Simple calculator tool for the agent to use."""

    def execute(self, operation: str, a: float, b: float) -> float:
        """Execute a calculator operation."""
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


class AgentLoop:
    """Implements the core agent loop."""

    def __init__(self, llm: MockLLM, tools: dict):
        self.llm = llm
        self.tools = tools
        self.messages = []  # Conversation history
        self.iteration = 0
        self.max_iterations = 10

    def perceive(self, user_input: str) -> None:
        """
        PERCEIVE: Receive user input and add it to context.
        In production, this might also involve retrieving relevant documents,
        checking system state, fetching real-time data, etc.
        """
        print(f"\n[PERCEIVE] User input: {user_input}")
        self.messages.append(Message(role="user", content=user_input))

    def reason(self) -> dict:
        """
        REASON: Call the LLM to decide what to do next.
        The LLM sees the conversation history and decides whether to:
        - Call a tool
        - Return a final answer
        - Ask for clarification
        """
        print(f"\n[REASON] Calling LLM with {len(self.messages)} messages in context")
        decision = self.llm.generate(self.messages)
        print(f"  -> LLM decision: {decision['reasoning']}")
        return decision

    def act(self, decision: dict) -> Optional[str]:
        """
        ACT: Execute the decision (call a tool or prepare final answer).
        Returns the tool result or None if this is the final answer.
        """
        if decision["type"] == "tool_use":
            tool_name = decision["tool"]
            args = decision["args"]
            print(f"\n[ACT] Executing tool: {tool_name}({args})")

            tool = self.tools.get(tool_name)
            if not tool:
                raise ValueError(f"Unknown tool: {tool_name}")

            result = tool.execute(**args)
            print(f"  -> Result: {result}")
            return str(result)

        elif decision["type"] == "final_answer":
            print(f"\n[ACT] Final answer: {decision['answer']}")
            return None

        else:
            raise ValueError(f"Unknown decision type: {decision['type']}")

    def observe(self, decision: dict, tool_result: Optional[str]) -> None:
        """
        OBSERVE: Record the outcome and add it to conversation history.
        This becomes part of the context for the next reasoning step.
        """
        print(f"\n[OBSERVE] Recording decision and result in context")

        # Add assistant's decision to history
        self.messages.append(Message(
            role="assistant",
            content=json.dumps(decision)
        ))

        # If there was a tool call, add the result
        if tool_result is not None:
            self.messages.append(Message(
                role="tool",
                content=f"Tool result: {tool_result}"
            ))

    def run(self, user_input: str) -> str:
        """Run the agent loop until it produces a final answer."""
        self.perceive(user_input)

        while self.iteration < self.max_iterations:
            self.iteration += 1
            print(f"\n{'='*60}")
            print(f"ITERATION {self.iteration}")
            print(f"{'='*60}")

            decision = self.reason()
            tool_result = self.act(decision)
            self.observe(decision, tool_result)

            # If no tool result, we're done
            if tool_result is None:
                return decision.get("answer", "No answer provided")

        return "Max iterations reached"


def main():
    """Demonstrate the agent loop solving a math problem."""
    print("Agent Loop Demonstration")
    print("=" * 60)

    # Set up the agent with tools
    llm = MockLLM()
    tools = {"calculator": Calculator()}
    agent = AgentLoop(llm, tools)

    # Run the agent
    user_question = "What is 5 times 3 plus 7?"
    final_answer = agent.run(user_question)

    print(f"\n{'='*60}")
    print(f"FINAL ANSWER: {final_answer}")
    print(f"Total iterations: {agent.iteration}")
    print(f"Conversation history length: {len(agent.messages)} messages")


if __name__ == "__main__":
    main()
