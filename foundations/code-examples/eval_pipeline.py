"""
Evaluation Pipeline Demonstration

This module demonstrates how to build a simple evaluation harness for agents:
1. Define test cases with inputs and expected outputs
2. Run test cases through an agent
3. Score results using a mock LLM-as-judge
4. Generate a pass/fail report with metrics

In production, you'd:
- Use real evaluation metrics (BLEU, ROUGE, F1, etc.)
- Run LLM-as-judge via an actual API (GPT-4, Claude, etc.)
- Track metrics over time (regression detection)
- Compare different model versions

How to run:
    python eval_pipeline.py

Expected output:
    An evaluation report showing pass/fail results and aggregate metrics.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class EvalResult(Enum):
    """Result of an evaluation."""
    PASS = "PASS"
    FAIL = "FAIL"
    PARTIAL = "PARTIAL"


@dataclass
class TestCase:
    """A test case for evaluation."""
    id: str
    input: str
    expected_output: str
    description: str = ""


@dataclass
class EvalScore:
    """Score assigned by evaluator."""
    test_case_id: str
    result: EvalResult
    score: float  # 0.0 to 1.0
    explanation: str


class SimpleAgent:
    """A simple agent that answers questions."""

    def __call__(self, question: str) -> str:
        """Generate an answer to a question (mock implementation)."""
        # In production, this would call an actual LLM
        # For demo, we have hardcoded responses
        answers = {
            "What is 2+2?": "2+2 equals 4",
            "What is the capital of France?": "The capital of France is Paris",
            "What is machine learning?": "Machine learning is a subset of AI that learns from data",
            "What are neural networks?": "Neural networks are inspired by biological neurons and process information",
            "What is Python?": "Python is a popular programming language for AI and data science",
        }

        # Try exact match first
        if question in answers:
            return answers[question]

        # Return a generic answer
        return "I don't have information about that topic"


class LLMAsJudge:
    """Mock LLM-as-judge for evaluating agent responses."""

    def score(self, test_case: TestCase, agent_output: str) -> EvalScore:
        """Score agent output against expected output."""
        # Mock scoring logic
        is_correct = agent_output.lower() in test_case.expected_output.lower() or \
                     test_case.expected_output.lower() in agent_output.lower()

        if is_correct:
            result = EvalResult.PASS
            score = 1.0
            explanation = "Output matches expected answer"
        else:
            # Check for partial correctness (word overlap)
            expected_words = set(test_case.expected_output.lower().split())
            output_words = set(agent_output.lower().split())
            overlap = len(expected_words & output_words) / max(len(expected_words), 1)

            if overlap > 0.5:
                result = EvalResult.PARTIAL
                score = overlap
                explanation = f"Partial match ({overlap*100:.0f}% word overlap)"
            else:
                result = EvalResult.FAIL
                score = 0.0
                explanation = "Output does not match expected answer"

        return EvalScore(
            test_case_id=test_case.id,
            result=result,
            score=score,
            explanation=explanation
        )


class EvalPipeline:
    """Evaluation pipeline for agents."""

    def __init__(self, agent: SimpleAgent, judge: LLMAsJudge):
        self.agent = agent
        self.judge = judge
        self.test_cases: list[TestCase] = []
        self.scores: list[EvalScore] = []

    def add_test_case(self, test_case: TestCase) -> None:
        """Add a test case."""
        self.test_cases.append(test_case)

    def add_test_cases(self, test_cases: list[TestCase]) -> None:
        """Add multiple test cases."""
        self.test_cases.extend(test_cases)

    def run(self) -> list[EvalScore]:
        """Run evaluation on all test cases."""
        print(f"Running evaluation on {len(self.test_cases)} test cases...")
        self.scores = []

        for i, test_case in enumerate(self.test_cases, 1):
            print(f"\n[{i}/{len(self.test_cases)}] {test_case.id}")
            print(f"  Input: {test_case.input}")

            # Run agent
            agent_output = self.agent(test_case.input)
            print(f"  Agent output: {agent_output}")
            print(f"  Expected: {test_case.expected_output}")

            # Score with judge
            score = self.judge.score(test_case, agent_output)
            self.scores.append(score)

            print(f"  Result: {score.result.value} ({score.score*100:.0f}%)")
            print(f"  Explanation: {score.explanation}")

        return self.scores

    def get_metrics(self) -> dict:
        """Compute aggregate metrics."""
        if not self.scores:
            return {}

        total = len(self.scores)
        passed = sum(1 for s in self.scores if s.result == EvalResult.PASS)
        failed = sum(1 for s in self.scores if s.result == EvalResult.FAIL)
        partial = sum(1 for s in self.scores if s.result == EvalResult.PARTIAL)
        avg_score = sum(s.score for s in self.scores) / total if total > 0 else 0

        return {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "partial": partial,
            "pass_rate": passed / total if total > 0 else 0,
            "average_score": avg_score,
        }

    def print_report(self) -> None:
        """Print evaluation report."""
        print("\n" + "=" * 70)
        print("EVALUATION REPORT")
        print("=" * 70)

        # Test results
        print("\nTest Results:")
        print("-" * 70)
        for score in self.scores:
            status_icon = {
                EvalResult.PASS: "✓",
                EvalResult.FAIL: "✗",
                EvalResult.PARTIAL: "~"
            }[score.result]
            print(f"{status_icon} {score.test_case_id}: {score.result.value} ({score.score*100:.0f}%)")
            print(f"  {score.explanation}")

        # Metrics
        metrics = self.get_metrics()
        print("\n" + "-" * 70)
        print("Aggregate Metrics:")
        print("-" * 70)
        print(f"Total Tests: {metrics['total_tests']}")
        print(f"Passed: {metrics['passed']}")
        print(f"Failed: {metrics['failed']}")
        print(f"Partial: {metrics['partial']}")
        print(f"Pass Rate: {metrics['pass_rate']*100:.1f}%")
        print(f"Average Score: {metrics['average_score']:.2f}/1.0")

        # Summary
        print("\n" + "-" * 70)
        if metrics["pass_rate"] >= 0.8:
            summary = "PASS: Agent performs well on test suite"
        elif metrics["pass_rate"] >= 0.5:
            summary = "PARTIAL: Agent has room for improvement"
        else:
            summary = "FAIL: Agent needs significant work"
        print(f"Summary: {summary}")
        print("=" * 70)


def main():
    """Demonstrate the evaluation pipeline."""
    print("Evaluation Pipeline Demonstration")
    print("=" * 70)

    # Create components
    agent = SimpleAgent()
    judge = LLMAsJudge()
    pipeline = EvalPipeline(agent, judge)

    # Create test cases
    test_cases = [
        TestCase(
            id="test_math_1",
            input="What is 2+2?",
            expected_output="4",
            description="Basic arithmetic"
        ),
        TestCase(
            id="test_geography_1",
            input="What is the capital of France?",
            expected_output="Paris",
            description="Geography knowledge"
        ),
        TestCase(
            id="test_ml_1",
            input="What is machine learning?",
            expected_output="learning from data",
            description="Machine learning definition"
        ),
        TestCase(
            id="test_nn_1",
            input="What are neural networks?",
            expected_output="inspired by neurons",
            description="Neural networks concept"
        ),
        TestCase(
            id="test_python_1",
            input="What is Python?",
            expected_output="programming language",
            description="Python programming language"
        ),
        TestCase(
            id="test_unknown_1",
            input="What is XYZ?",
            expected_output="XYZ information",
            description="Unknown topic (should fail)"
        ),
    ]

    # Add test cases
    pipeline.add_test_cases(test_cases)

    # Run evaluation
    print("\nRunning evaluation pipeline...\n")
    scores = pipeline.run()

    # Print report
    pipeline.print_report()


if __name__ == "__main__":
    main()
