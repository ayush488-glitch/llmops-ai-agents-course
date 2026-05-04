"""
Orchestrator-Worker Pattern Demonstration

This module demonstrates how to decompose complex tasks into subtasks
and coordinate their execution with dependency resolution.

Scenario: A research assistant that:
1. Fetches data from multiple sources (data fetcher worker)
2. Analyzes the data (analyzer worker)
3. Writes a report (report writer worker)

The orchestrator coordinates these workers, handles dependencies, and synthesizes results.

In production, workers might be:
- Separate processes/threads or distributed tasks (Celery, Ray, etc.)
- Specialized LLM calls with different prompts
- Calls to different APIs or services

How to run:
    python orchestrator_worker.py

Expected output:
    A trace of task decomposition, worker execution, and result synthesis.
"""

from dataclasses import dataclass
from typing import Optional, Any
from enum import Enum


class TaskStatus(Enum):
    """Status of a task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    """Represents a task to be executed by a worker."""
    id: str
    name: str
    worker_type: str
    inputs: dict
    dependencies: list[str]  # Task IDs this task depends on
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None

    def is_ready(self, completed_tasks: set[str]) -> bool:
        """Check if all dependencies are completed."""
        return all(dep in completed_tasks for dep in self.dependencies)


# ============================================================================
# Workers
# ============================================================================

class DataFetcher:
    """Worker that fetches data from mock sources."""

    def execute(self, task: Task) -> dict:
        """Simulate fetching data from multiple sources."""
        print(f"  [DataFetcher] Fetching data...")

        sources = task.inputs.get("sources", [])
        data = {}

        for source in sources:
            # Simulate fetching from different sources
            if source == "web":
                data["web"] = {
                    "articles": 42,
                    "mentions": 1230,
                    "sentiment": 0.72
                }
            elif source == "database":
                data["database"] = {
                    "records": 5000,
                    "relevant": 230,
                    "date_range": "2023-2026"
                }
            elif source == "api":
                data["api"] = {
                    "endpoints_called": 3,
                    "total_requests": 150,
                    "success_rate": 0.99
                }

        print(f"    -> Fetched data from {len(sources)} sources")
        return data


class Analyzer:
    """Worker that analyzes data."""

    def execute(self, task: Task) -> dict:
        """Simulate analyzing data."""
        print(f"  [Analyzer] Analyzing data...")

        data = task.inputs.get("data", {})
        analysis = {
            "trends": [],
            "insights": [],
            "metrics": {}
        }

        # Simple mock analysis
        if "web" in data:
            web_data = data["web"]
            if web_data["sentiment"] > 0.7:
                analysis["trends"].append("Positive sentiment in web sources")
            analysis["metrics"]["web_reach"] = web_data["mentions"]

        if "database" in data:
            db_data = data["database"]
            relevance_pct = (db_data["relevant"] / db_data["records"]) * 100
            analysis["metrics"]["data_relevance"] = f"{relevance_pct:.1f}%"
            analysis["insights"].append(
                f"Found {db_data['relevant']} relevant records out of {db_data['records']}"
            )

        print(f"    -> Generated {len(analysis['insights'])} insights")
        return analysis


class ReportWriter:
    """Worker that generates a report."""

    def execute(self, task: Task) -> str:
        """Simulate writing a report."""
        print(f"  [ReportWriter] Writing report...")

        analysis = task.inputs.get("analysis", {})
        title = task.inputs.get("title", "Research Report")

        report = f"""
{title}
{'='*60}

TRENDS:
{chr(10).join(f'  - {t}' for t in analysis.get('trends', []))}

INSIGHTS:
{chr(10).join(f'  - {i}' for i in analysis.get('insights', []))}

METRICS:
{chr(10).join(f'  - {k}: {v}' for k, v in analysis.get('metrics', {}).items())}

Report generated successfully.
{'='*60}
"""

        print(f"    -> Report generated ({len(report)} chars)")
        return report.strip()


# ============================================================================
# Orchestrator
# ============================================================================

class Orchestrator:
    """Coordinates task execution with dependency resolution."""

    def __init__(self):
        self.tasks: dict[str, Task] = {}
        self.completed_tasks: set[str] = set()
        self.workers = {
            "data_fetcher": DataFetcher(),
            "analyzer": Analyzer(),
            "report_writer": ReportWriter()
        }

    def add_task(self, task: Task) -> None:
        """Add a task to the orchestrator."""
        self.tasks[task.id] = task

    def find_ready_tasks(self) -> list[Task]:
        """Find all tasks that are ready to execute."""
        ready = []
        for task in self.tasks.values():
            if task.status == TaskStatus.PENDING and task.is_ready(self.completed_tasks):
                ready.append(task)
        return ready

    def execute_task(self, task: Task) -> None:
        """Execute a single task."""
        print(f"\n[Orchestrator] Executing task: {task.name}")
        task.status = TaskStatus.RUNNING

        try:
            worker = self.workers.get(task.worker_type)
            if not worker:
                raise ValueError(f"Unknown worker type: {task.worker_type}")

            result = worker.execute(task)
            task.result = result
            task.status = TaskStatus.COMPLETED
            self.completed_tasks.add(task.id)
            print(f"  ✓ Task completed: {task.name}")

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            print(f"  ✗ Task failed: {task.name} - {e}")

    def run(self) -> None:
        """Execute all tasks respecting dependencies."""
        print("Starting orchestration...")
        iteration = 0
        max_iterations = 100

        while len(self.completed_tasks) < len(self.tasks) and iteration < max_iterations:
            iteration += 1

            # Find tasks ready to execute
            ready_tasks = self.find_ready_tasks()

            if not ready_tasks:
                # Check if there are pending tasks (could indicate a cycle)
                pending = [t for t in self.tasks.values() if t.status == TaskStatus.PENDING]
                if pending:
                    print(f"Error: {len(pending)} tasks are pending but have unmet dependencies")
                break

            # Execute ready tasks
            for task in ready_tasks:
                self.execute_task(task)

        print(f"\n[Orchestrator] Orchestration complete ({iteration} iterations)")
        print(f"  Completed: {len(self.completed_tasks)}/{len(self.tasks)} tasks")

    def get_results(self) -> dict:
        """Get results from all completed tasks."""
        results = {}
        for task_id, task in self.tasks.items():
            if task.status == TaskStatus.COMPLETED:
                results[task_id] = task.result
        return results


# ============================================================================
# Demo
# ============================================================================

def main():
    """Demonstrate the orchestrator-worker pattern."""
    print("Orchestrator-Worker Pattern Demonstration")
    print("=" * 70)

    orchestrator = Orchestrator()

    # Define tasks
    fetch_task = Task(
        id="fetch_data",
        name="Fetch Research Data",
        worker_type="data_fetcher",
        inputs={"sources": ["web", "database", "api"]},
        dependencies=[]  # No dependencies
    )

    analyze_task = Task(
        id="analyze_data",
        name="Analyze Data",
        worker_type="analyzer",
        inputs={"data": {}},  # Will be filled after fetch completes
        dependencies=["fetch_data"]  # Depends on fetch
    )

    report_task = Task(
        id="write_report",
        name="Write Report",
        worker_type="report_writer",
        inputs={
            "analysis": {},  # Will be filled after analysis completes
            "title": "AI & LLMs Research Report"
        },
        dependencies=["analyze_data"]  # Depends on analysis
    )

    # Add tasks to orchestrator
    orchestrator.add_task(fetch_task)
    orchestrator.add_task(analyze_task)
    orchestrator.add_task(report_task)

    print("\nTasks defined:")
    print("  1. Fetch Data (no dependencies)")
    print("  2. Analyze Data (depends on Fetch Data)")
    print("  3. Write Report (depends on Analyze Data)")

    print("\nTask dependency graph:")
    print("  Fetch Data")
    print("    ↓")
    print("  Analyze Data")
    print("    ↓")
    print("  Write Report")

    print("\n" + "=" * 70)

    # Run orchestrator
    orchestrator.run()

    # Show results
    print("\n" + "=" * 70)
    print("Results:")
    print("=" * 70)

    results = orchestrator.get_results()

    if "fetch_data" in results:
        print("\n[Fetch Data Result]")
        print(results["fetch_data"])

    if "analyze_data" in results:
        print("\n[Analyze Data Result]")
        for key, value in results["analyze_data"].items():
            print(f"  {key}: {value}")

    if "write_report" in results:
        print("\n[Write Report Result]")
        print(results["write_report"])

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
