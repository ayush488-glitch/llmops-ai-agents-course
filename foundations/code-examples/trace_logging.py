"""
Trace Logging Demonstration

This module demonstrates how to instrument agents with tracing:
1. Record spans for each operation (with timing, tokens, costs)
2. Track hierarchical relationships (nested spans)
3. Compute aggregate metrics (total time, total tokens, total cost)
4. Format and display trace summaries

In production, you'd:
- Send traces to a backend (Langsmith, Honeycomb, Datadog, etc.)
- Use distributed tracing with span IDs for multi-service systems
- Track actual token counts from LLM APIs
- Calculate real costs based on pricing models

How to run:
    python trace_logging.py

Expected output:
    A formatted trace showing nested operations with timing and costs.
"""

import time
from dataclasses import dataclass, field
from typing import Optional, Any, Set
from contextlib import contextmanager


@dataclass
class Span:
    """Represents a traced operation."""
    name: str
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    parent_span_id: Optional[int] = None
    span_id: int = field(default_factory=lambda: id(object()))

    # Metrics
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: Optional[int] = None
    model_name: Optional[str] = None
    cost_usd: float = 0.0

    # Status and metadata
    status: str = "running"  # running, completed, failed
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def complete(self, end_time: float) -> None:
        """Mark span as complete."""
        self.end_time = end_time
        self.duration_ms = (end_time - self.start_time) * 1000
        self.status = "completed"
        if self.input_tokens and self.output_tokens:
            self.total_tokens = self.input_tokens + self.output_tokens

    def fail(self, error: str, end_time: float) -> None:
        """Mark span as failed."""
        self.error = error
        self.status = "failed"
        self.end_time = end_time
        self.duration_ms = (end_time - self.start_time) * 1000


class Tracer:
    """Manages trace spans and context."""

    def __init__(self, name: str):
        self.name = name
        self.spans: list[Span] = []
        self.current_span: Optional[Span] = None
        self.root_spans: list[Span] = []

    @contextmanager
    def span(self, name: str, **metadata):
        """Context manager for creating spans."""
        start_time = time.time()
        parent_id = self.current_span.span_id if self.current_span else None

        span = Span(
            name=name,
            start_time=start_time,
            parent_span_id=parent_id,
            metadata=metadata
        )

        previous_span = self.current_span
        self.current_span = span

        try:
            yield span
        except Exception as e:
            span.fail(str(e), time.time())
            raise
        finally:
            end_time = time.time()
            span.complete(end_time)
            self.spans.append(span)

            if parent_id is None:
                self.root_spans.append(span)

            self.current_span = previous_span

    def set_span_metrics(
        self,
        span: Span,
        input_tokens: int = 0,
        output_tokens: int = 0,
        model: str = "gpt-4",
    ) -> None:
        """Set token and cost metrics for a span."""
        span.input_tokens = input_tokens
        span.output_tokens = output_tokens
        span.model_name = model

        # Mock pricing (dollars per 1k tokens)
        pricing = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-3.5": {"input": 0.0015, "output": 0.002},
            "claude": {"input": 0.008, "output": 0.024},
        }

        if model in pricing:
            rates = pricing[model]
            input_cost = (input_tokens / 1000) * rates["input"]
            output_cost = (output_tokens / 1000) * rates["output"]
            span.cost_usd = input_cost + output_cost

    def get_statistics(self) -> dict:
        """Compute aggregate statistics across all spans."""
        if not self.spans:
            return {}

        total_duration = sum(s.duration_ms for s in self.spans if s.duration_ms)
        total_tokens = sum(s.total_tokens for s in self.spans if s.total_tokens)
        total_cost = sum(s.cost_usd for s in self.spans)
        completed = sum(1 for s in self.spans if s.status == "completed")
        failed = sum(1 for s in self.spans if s.status == "failed")

        return {
            "total_spans": len(self.spans),
            "completed_spans": completed,
            "failed_spans": failed,
            "total_duration_ms": total_duration,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "average_duration_per_span": total_duration / len(self.spans) if self.spans else 0,
        }

    def print_trace(self, indent: int = 0) -> None:
        """Print a formatted trace tree."""
        print(f"\nTrace: {self.name}")
        print("=" * 80)

        for root_span in self.root_spans:
            self._print_span_tree(root_span, indent=0)

        # Print statistics
        stats = self.get_statistics()
        print("\n" + "-" * 80)
        print("Trace Statistics:")
        print("-" * 80)
        print(f"Total Spans: {stats.get('total_spans', 0)}")
        print(f"  Completed: {stats.get('completed_spans', 0)}")
        print(f"  Failed: {stats.get('failed_spans', 0)}")
        print(f"Total Duration: {stats.get('total_duration_ms', 0):.2f}ms")
        print(f"Total Tokens: {stats.get('total_tokens', 0)}")
        print(f"Total Cost: ${stats.get('total_cost_usd', 0):.4f}")
        if stats.get('average_duration_per_span'):
            print(f"Avg Duration per Span: {stats['average_duration_per_span']:.2f}ms")
        print("=" * 80)

    def _print_span_tree(self, span: Span, indent: int = 0, visited: Optional[Set[int]] = None) -> None:
        """Recursively print span tree with children."""
        if visited is None:
            visited = set()

        # Prevent infinite recursion
        if span.span_id in visited:
            return
        visited.add(span.span_id)

        prefix = "  " * indent + "├─ "
        duration = f"{span.duration_ms:.1f}ms" if span.duration_ms else "pending"
        tokens = f" | {span.total_tokens} tokens" if span.total_tokens else ""
        cost = f" | ${span.cost_usd:.4f}" if span.cost_usd > 0 else ""

        status_icon = {
            "completed": "✓",
            "failed": "✗",
            "running": "⏳"
        }.get(span.status, "?")

        print(f"{prefix}[{status_icon}] {span.name} ({duration}{tokens}{cost})")

        if span.error:
            print(f"{'  ' * (indent+1)}Error: {span.error}")

        # Print child spans (only direct children)
        child_spans = [s for s in self.spans if s.parent_span_id == span.span_id and s.span_id != span.span_id]
        for child in child_spans:
            self._print_span_tree(child, indent + 1, visited)


def simulate_llm_call(tracer: Tracer, prompt: str, model: str = "gpt-4") -> str:
    """Simulate an LLM API call with tracing."""
    with tracer.span("llm_call", model=model, prompt_length=len(prompt)) as span:
        # Simulate API latency
        time.sleep(0.1)

        # Estimate token counts (rough approximation)
        input_tokens = len(prompt.split()) * 1.3
        output_tokens = 150  # Typical response

        tracer.set_span_metrics(
            span,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            model=model
        )

        return "The answer is 42."


def simulate_retrieval(tracer: Tracer) -> list[str]:
    """Simulate document retrieval with tracing."""
    with tracer.span("retrieval", query="What is AI?") as span:
        time.sleep(0.05)
        span.metadata["documents_retrieved"] = 3
        return [
            "Document 1 about AI",
            "Document 2 about machine learning",
            "Document 3 about neural networks"
        ]


def main():
    """Demonstrate trace logging."""
    print("Trace Logging Demonstration")

    tracer = Tracer("Agent Query")

    # Simulate an agent workflow
    with tracer.span("agent_loop", task="answer question"):
        # Retrieval step
        documents = simulate_retrieval(tracer)
        time.sleep(0.02)

        # Context assembly
        with tracer.span("context_assembly", doc_count=len(documents)):
            time.sleep(0.01)

        # LLM call
        prompt = "Based on these documents, what is AI? " + " ".join(documents)
        answer = simulate_llm_call(tracer, prompt, model="gpt-4")

        # Post-processing
        with tracer.span("post_process"):
            time.sleep(0.02)

    # Print trace
    tracer.print_trace()

    # Show detailed span information
    print("\nDetailed Span Information:")
    print("-" * 80)
    for span in tracer.spans:
        print(f"\nSpan: {span.name}")
        print(f"  ID: {span.span_id}")
        if span.parent_span_id:
            print(f"  Parent ID: {span.parent_span_id}")
        print(f"  Duration: {span.duration_ms:.2f}ms")
        print(f"  Status: {span.status}")
        if span.total_tokens:
            print(f"  Tokens: {span.total_tokens} (input: {span.input_tokens}, output: {span.output_tokens})")
        if span.cost_usd > 0:
            print(f"  Cost: ${span.cost_usd:.6f}")
        if span.metadata:
            print(f"  Metadata: {span.metadata}")


if __name__ == "__main__":
    main()
