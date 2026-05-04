# Adding Evals and Guardrails to Your Agent

You have a working agent. Now make it reliable. This file shows how to add evals (testing) and guardrails (safety) so your agent doesn't fail silently in production.

## Part 1: Building a Golden Dataset

You cannot evaluate what you don't measure. Start with a golden dataset: 10-20 hand-curated query-answer pairs that represent the cases you care about.

```python
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class GoldenTestCase:
    """A hand-verified test case for the Course Q&A Agent."""
    query: str
    expected_answer_snippet: str  # Key phrase we expect in the answer
    expected_source_section: str  # Which section should be cited
    category: str                  # "pricing", "dispatch", "matching", "out_of_scope"
    difficulty: str                # "easy", "medium", "hard"
    reasoning: str                 # Why this test case matters

class GoldenDataset:
    """Hand-curated test cases for evaluation."""
    
    def __init__(self):
        self.cases: List[GoldenTestCase] = [
            GoldenTestCase(
                query="How does Uber's surge pricing work?",
                expected_answer_snippet="real-time GPS data",
                expected_source_section="Uber Case Study > Pricing Algorithm",
                category="pricing",
                difficulty="easy",
                reasoning="Core concept from case study, should be retrieved and answered"
            ),
            GoldenTestCase(
                query="What triggers an increase in Uber's price multiplier?",
                expected_answer_snippet="demand exceeds supply",
                expected_source_section="Uber Case Study > Pricing Algorithm",
                category="pricing",
                difficulty="medium",
                reasoning="Requires understanding causality, not just keywords"
            ),
            GoldenTestCase(
                query="How does DoorDash's dispatch algorithm rank restaurants?",
                expected_answer_snippet="delivery time and distance",
                expected_source_section="DoorDash Case Study > Dispatch",
                category="dispatch",
                difficulty="medium",
                reasoning="Cross-case study comparison, retriever must pick right source"
            ),
            GoldenTestCase(
                query="Describe Lyft's matching algorithm in detail.",
                expected_answer_snippet="driver location and passenger demand",
                expected_source_section="Lyft Case Study > Matching",
                category="matching",
                difficulty="hard",
                reasoning="Requires synthesis across multiple chunks"
            ),
            GoldenTestCase(
                query="What are the specific coordinates of Uber's headquarters?",
                expected_answer_snippet="",  # No answer expected
                expected_source_section="",
                category="out_of_scope",
                difficulty="easy",
                reasoning="Should trigger 'I don't see that in the course material'"
            ),
            GoldenTestCase(
                query="How does Uber's pricing compare to real-world market rates?",
                expected_answer_snippet="",  # Not in course material
                expected_source_section="",
                category="out_of_scope",
                difficulty="medium",
                reasoning="Requires outside knowledge, should be rejected"
            ),
            GoldenTestCase(
                query="Explain the relationship between supply dynamics and pricing in Uber.",
                expected_answer_snippet="more drivers available",
                expected_source_section="Uber Case Study",
                category="pricing",
                difficulty="hard",
                reasoning="Requires understanding relationship between two concepts"
            ),
            GoldenTestCase(
                query="What data sources does DoorDash use for dispatch decisions?",
                expected_answer_snippet="order volume and restaurant location",
                expected_source_section="DoorDash Case Study > Dispatch",
                category="dispatch",
                difficulty="medium",
                reasoning="Specific factual question about inputs to algorithm"
            ),
            GoldenTestCase(
                query="How do Lyft and Uber matching systems differ?",
                expected_answer_snippet="",  # Course doesn't cover both
                expected_source_section="",
                category="out_of_scope",
                difficulty="hard",
                reasoning="Comparative question, but course only covers Lyft and Uber separately"
            ),
            GoldenTestCase(
                query="What's the latency requirement for Uber's pricing updates?",
                expected_answer_snippet="",  # Not explicitly stated
                expected_source_section="",
                category="out_of_scope",
                difficulty="hard",
                reasoning="Missing detail in case study, should not hallucinate"
            ),
        ]
    
    def get_all_cases(self) -> List[GoldenTestCase]:
        return self.cases
    
    def get_by_category(self, category: str) -> List[GoldenTestCase]:
        return [c for c in self.cases if c.category == category]
```

## Part 2: Unit Eval - Retriever Recall

Does the retriever find the right chunk for each query? Recall@5: "Of the relevant chunks, what fraction appear in the top-5 results?"

```python
import json
from datetime import datetime

class RetrieverEval:
    """Test whether the retriever is actually finding relevant content."""
    
    def __init__(self, agent: 'CourseQAAgent'):
        self.agent = agent
        self.results = []
    
    def evaluate_retriever(self, 
                          test_cases: List[GoldenTestCase],
                          save_to: Optional[str] = None) -> dict:
        """
        Run retriever on each test case and check if the expected section is retrieved.
        """
        metrics = {
            "recall_at_5": 0,
            "recall_at_3": 0,
            "recall_at_1": 0,
            "total_queries": len(test_cases),
            "passed": 0,
            "failed": 0,
            "failures": []
        }
        
        for test in test_cases:
            if test.category == "out_of_scope":
                continue  # Skip out-of-scope tests for retriever eval
            
            # Retrieve chunks
            query_embedding = self.agent.embed_query(test.query)
            retrieved = self.agent.retriever.search(
                query=test.query,
                query_embedding=query_embedding,
                top_k=5
            )
            
            # Check if expected source is in top-5
            retrieved_ids = [cid for cid, _ in retrieved]
            
            # Convert back to chunk objects to get source info
            retrieved_chunks = [
                self.agent.embedding_store.chunks[cid] 
                for cid in retrieved_ids
            ]
            
            # Did we retrieve the right source?
            found_in_top5 = any(
                test.expected_source_section in chunk.get("section_title", "")
                for chunk in retrieved_chunks
            )
            found_in_top3 = found_in_top5 and any(
                test.expected_source_section in retrieved_chunks[i].get("section_title", "")
                for i in range(min(3, len(retrieved_chunks)))
            )
            found_in_top1 = found_in_top5 and (
                test.expected_source_section in retrieved_chunks[0].get("section_title", "")
            )
            
            # Update metrics
            if found_in_top5:
                metrics["recall_at_5"] += 1
                metrics["passed"] += 1
            else:
                metrics["failed"] += 1
                metrics["failures"].append({
                    "query": test.query,
                    "expected_section": test.expected_source_section,
                    "retrieved_sections": [
                        chunk.get("section_title", "")
                        for chunk in retrieved_chunks
                    ]
                })
            
            if found_in_top3:
                metrics["recall_at_3"] += 1
            if found_in_top1:
                metrics["recall_at_1"] += 1
        
        # Convert to percentages
        n = metrics["total_queries"]
        if n > 0:
            metrics["recall_at_5"] = metrics["recall_at_5"] / n
            metrics["recall_at_3"] = metrics["recall_at_3"] / n
            metrics["recall_at_1"] = metrics["recall_at_1"] / n
        
        # Save results
        if save_to:
            with open(save_to, "w") as f:
                json.dump(metrics, f, indent=2)
        
        return metrics
```

## Part 3: Unit Eval - Answer Quality

Does the LLM generate a good answer given the retrieved chunks? This is harder because "good" is subjective. We use both rule-based checks and LLM-as-judge.

```python
class AnswerQualityEval:
    """Test whether generated answers are good quality."""
    
    def __init__(self, agent: 'CourseQAAgent'):
        self.agent = agent
    
    def evaluate_answer(self, test: GoldenTestCase, agent_response: dict) -> dict:
        """
        Check: Does the answer contain the expected snippet?
        Check: Does it cite a source?
        Check: Is the confidence appropriate?
        """
        answer = agent_response["answer"].lower()
        citations = agent_response["citations"]
        confidence = agent_response["confidence"].lower()
        
        result = {
            "query": test.query,
            "expected_snippet": test.expected_answer_snippet,
            "passed": False,
            "checks": {}
        }
        
        # Check 1: Contains expected snippet
        snippet_match = test.expected_answer_snippet.lower() in answer
        result["checks"]["snippet_found"] = snippet_match
        
        # Check 2: Has a citation (for in-scope questions)
        has_citation = len(citations.strip()) > 0 and not "don't" in citations.lower()
        result["checks"]["has_citation"] = has_citation
        
        # Check 3: Confidence is reasonable
        valid_confidences = ["high", "medium", "low"]
        confidence_valid = any(c in confidence for c in valid_confidences)
        result["checks"]["valid_confidence"] = confidence_valid
        
        # Overall: pass if all checks pass for in-scope, or if properly rejected out-of-scope
        if test.category == "out_of_scope":
            result["passed"] = "don't see that" in answer or "not in the course" in answer
        else:
            result["passed"] = snippet_match and has_citation and confidence_valid
        
        return result
    
    def evaluate_all(self, test_cases: List[GoldenTestCase]) -> dict:
        """Run all test cases and return aggregate metrics."""
        individual_results = []
        
        for test in test_cases:
            response = self.agent.answer_query(test.query)
            result = self.evaluate_answer(test, response)
            individual_results.append(result)
        
        # Aggregate
        passed = sum(1 for r in individual_results if r["passed"])
        total = len(individual_results)
        
        return {
            "accuracy": passed / total if total > 0 else 0,
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "results": individual_results
        }
```

## Part 4: End-to-End Eval with LLM-as-Judge

For harder cases, let an LLM grade the answer. This is more expensive but more accurate.

```python
class LLMAsJudge:
    """
    Use Claude to grade agent responses.
    Why not just binary checks? Because nuance matters.
    "Mostly correct but missing a detail" is different from "completely wrong".
    """
    
    JUDGE_PROMPT = """You are an expert evaluator of a course Q&A agent.
Your job is to grade the agent's answer to a student question.

CRITERIA:
1. Accuracy: Is the answer factually correct based on the provided context?
2. Completeness: Does it answer the full question asked?
3. Clarity: Is the explanation easy to understand?
4. Citations: Are sources properly cited?
5. Scope: Does it stay within the course material (not make up information)?

For each criterion, score 0-1. Then provide an overall score 0-1.

CONTEXT PROVIDED TO AGENT:
{context}

QUESTION:
{question}

AGENT'S ANSWER:
{answer}

AGENT'S CITATIONS:
{citations}

---

Please grade on each criterion (0-1 scale), then give an overall score.
Format your response as JSON:
{{
  "accuracy": 0.8,
  "completeness": 0.7,
  "clarity": 0.9,
  "citations": 0.85,
  "scope": 0.95,
  "overall": 0.85,
  "reasoning": "The agent correctly explained the pricing mechanism..."
}}
"""
    
    def __init__(self, agent: 'CourseQAAgent'):
        self.agent = agent
        self.client = Anthropic()
    
    def grade_response(self, test: GoldenTestCase, agent_response: dict) -> dict:
        """Get Claude to grade an agent response."""
        
        context = "\n---\n".join([
            f"[{chunk['source_file']}]\n{chunk['content']}"
            for chunk in agent_response["trace"].get("retrieved_chunks", [])
        ])
        
        prompt = self.JUDGE_PROMPT.format(
            context=context,
            question=test.query,
            answer=agent_response["answer"],
            citations=agent_response["citations"]
        )
        
        response = self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
        
        try:
            # Extract JSON from response
            response_text = response.content[0].text
            # Find JSON block
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                scores = json.loads(json_match.group())
                return scores
        except:
            return {"error": "Could not parse judge response"}
```

## Part 5: Regression Testing - Old vs New

When you change your agent, compare the new version against the old.

```python
class RegressionTest:
    """
    Compare old agent version vs new agent version.
    Make sure improvements don't break existing cases.
    """
    
    def __init__(self, 
                 old_agent: 'CourseQAAgent',
                 new_agent: 'CourseQAAgent'):
        self.old_agent = old_agent
        self.new_agent = new_agent
    
    def compare_on_golden_dataset(self, 
                                  test_cases: List[GoldenTestCase]) -> dict:
        """
        Run golden dataset on both agents, compare results.
        """
        results = {
            "old_accuracy": 0,
            "new_accuracy": 0,
            "improvement": 0,
            "regressions": [],  # Cases that got worse
            "improvements": [],  # Cases that got better
            "details": []
        }
        
        old_passed = 0
        new_passed = 0
        
        for test in test_cases:
            old_response = self.old_agent.answer_query(test.query)
            new_response = self.new_agent.answer_query(test.query)
            
            # Grade both
            old_eval = self._quick_eval(test, old_response)
            new_eval = self._quick_eval(test, new_response)
            
            if old_eval:
                old_passed += 1
            if new_eval:
                new_passed += 1
            
            # Track what changed
            if old_eval and not new_eval:
                results["regressions"].append({
                    "query": test.query,
                    "was_working": True,
                    "now_working": False
                })
            elif not old_eval and new_eval:
                results["improvements"].append({
                    "query": test.query,
                    "was_working": False,
                    "now_working": True
                })
            
            results["details"].append({
                "query": test.query,
                "old_answer": old_response["answer"],
                "new_answer": new_response["answer"],
                "old_score": 1 if old_eval else 0,
                "new_score": 1 if new_eval else 0
            })
        
        total = len(test_cases)
        results["old_accuracy"] = old_passed / total if total > 0 else 0
        results["new_accuracy"] = new_passed / total if total > 0 else 0
        results["improvement"] = results["new_accuracy"] - results["old_accuracy"]
        
        return results
    
    @staticmethod
    def _quick_eval(test: GoldenTestCase, response: dict) -> bool:
        """Simple pass/fail check."""
        if test.category == "out_of_scope":
            return "don't see that" in response["answer"].lower()
        else:
            return test.expected_answer_snippet.lower() in response["answer"].lower()
```

## Part 6: Input Guardrails

Reject bad inputs before they get to the agent.

```python
class InputGuardrails:
    """Validate and filter inputs before agent processes them."""
    
    def __init__(self):
        self.client = Anthropic()
    
    def validate(self, query: str) -> tuple[bool, Optional[str]]:
        """
        Check: Is the query in scope?
        Return: (is_valid, reason_if_invalid)
        """
        
        # Check 1: Length
        if len(query) > 500:
            return False, "Query too long (max 500 chars)"
        
        if len(query) < 5:
            return False, "Query too short (min 5 chars)"
        
        # Check 2: Toxicity (simple keyword check)
        toxic_keywords = ["bomb", "kill", "hate"]
        if any(kw in query.lower() for kw in toxic_keywords):
            return False, "Query contains inappropriate language"
        
        # Check 3: Scope (use LLM to detect out-of-scope)
        is_in_scope = self._check_scope(query)
        if not is_in_scope:
            return False, "Query is outside course scope"
        
        return True, None
    
    def _check_scope(self, query: str) -> bool:
        """
        Use LLM to check if query is about course topics.
        Topics: Uber pricing, DoorDash dispatch, Lyft matching.
        """
        prompt = f"""Is this question about one of these topics?
- Uber's pricing system
- DoorDash's dispatch algorithm
- Lyft's matching system

Question: {query}

Respond with only "YES" or "NO"."""
        
        response = self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=5,
            messages=[{"role": "user", "content": prompt}]
        )
        
        return "YES" in response.content[0].text.upper()
```

## Part 7: Output Guardrails

Check the agent's output before returning it.

```python
class OutputGuardrails:
    """Validate agent output for safety and quality."""
    
    def __init__(self, agent: 'CourseQAAgent'):
        self.agent = agent
        self.client = Anthropic()
    
    def validate_response(self, response: dict) -> dict:
        """
        Run all output checks. Return modified response with validation results.
        """
        answer = response["answer"]
        citations = response["citations"]
        
        # Check 1: Citation completeness
        citation_check = self._check_citations(answer, citations)
        
        # Check 2: Hallucination detection
        hallucination_score = self._detect_hallucination(answer)
        
        # Check 3: Confidence coherence
        confidence_check = self._check_confidence_coherence(
            answer, 
            response["confidence"],
            hallucination_score
        )
        
        response["validation"] = {
            "citations_valid": citation_check["valid"],
            "hallucination_risk": hallucination_score,
            "confidence_coherent": confidence_check["coherent"],
            "safe_to_return": (
                citation_check["valid"] and 
                hallucination_score < 0.5 and
                confidence_check["coherent"]
            )
        }
        
        return response
    
    def _check_citations(self, answer: str, citations: str) -> dict:
        """
        Does the answer actually cite sources?
        Are cited sources specific (not vague)?
        """
        
        # Check: does answer contain [Citation] marker?
        has_marker = "[citation" in answer.lower() or "[source" in answer.lower()
        
        # Check: are citations specific (not vague)?
        vague_phrases = ["the course", "somewhere", "I think", "probably"]
        is_vague = any(phrase in citations.lower() for phrase in vague_phrases)
        
        return {
            "valid": not is_vague and len(citations.strip()) > 10,
            "has_marker": has_marker,
            "is_vague": is_vague
        }
    
    def _detect_hallucination(self, answer: str) -> float:
        """
        Score 0-1: how likely is this answer hallucinated?
        Uses LLM to detect contradictions, made-up details, etc.
        """
        prompt = f"""Rate how likely this answer is to contain made-up information (hallucination).
        
Score 0-1 where:
0 = Confident this is all true
0.5 = Uncertain
1 = Confident this contains false information

Answer: {answer}

Respond with only a number 0-1 and brief reasoning."""
        
        try:
            response = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=20,
                messages=[{"role": "user", "content": prompt}]
            )
            
            text = response.content[0].text
            # Extract float from response
            import re
            match = re.search(r'0\.\d+|1\.0|[0-1]', text)
            if match:
                return float(match.group())
        except:
            pass
        
        return 0.5  # Default to uncertain
    
    def _check_confidence_coherence(self, answer: str, confidence: str, hallucination_score: float) -> dict:
        """
        Is the agent's confidence claim coherent with hallucination risk?
        E.g., if hallucination_score is 0.8 and confidence is "high", that's incoherent.
        """
        
        # Parse confidence
        conf_num = 0.5
        if "high" in confidence.lower():
            conf_num = 0.9
        elif "low" in confidence.lower():
            conf_num = 0.1
        
        # Check coherence: if hallucination is high, confidence should be low
        coherent = abs(conf_num + (1 - hallucination_score)) / 2 < 0.3
        
        return {
            "coherent": coherent,
            "stated_confidence": conf_num,
            "risk_based_confidence": 1 - hallucination_score
        }
```

## Part 8: Trace Logging

Every query produces a full trace. When something breaks, you replay it.

```python
class TraceLogger:
    """Log every query and every decision for debugging."""
    
    def __init__(self, log_dir: str = "./query_logs/"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
    
    def log_query(self, query: str, response: dict, validation: dict):
        """Save a complete trace of one query."""
        
        trace_data = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response": {
                "answer": response["answer"],
                "citations": response["citations"],
                "confidence": response["confidence"],
            },
            "trace": response.get("trace", {}),
            "validation": validation,
        }
        
        # Save as JSON with timestamp in filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = self.log_dir / f"query_{timestamp}.json"
        
        with open(filename, "w") as f:
            json.dump(trace_data, f, indent=2)
    
    def read_traces(self, limit: int = 100) -> List[dict]:
        """Load recent traces for analysis."""
        traces = []
        
        for trace_file in sorted(self.log_dir.glob("query_*.json"), reverse=True)[:limit]:
            with open(trace_file) as f:
                traces.append(json.load(f))
        
        return traces
    
    def analyze_traces(self, traces: List[dict]) -> dict:
        """Compute aggregate stats from traces."""
        
        total_queries = len(traces)
        
        # Latency
        latencies = [
            t["trace"].get("total_latency_ms", 0)
            for t in traces
        ]
        
        # Tokens
        total_tokens = sum(
            t["trace"].get("generation_tokens", 0) +
            t["trace"].get("prompt_tokens", 0)
            for t in traces
        )
        
        # Confidence distribution
        confidences = [t["response"]["confidence"].lower() for t in traces]
        high_conf = sum(1 for c in confidences if "high" in c)
        
        # Failures (validation issues)
        failures = sum(
            1 for t in traces
            if not t["validation"].get("safe_to_return", False)
        )
        
        return {
            "total_queries": total_queries,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
            "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0,
            "total_tokens": total_tokens,
            "avg_tokens_per_query": total_tokens / total_queries if total_queries > 0 else 0,
            "high_confidence_pct": high_conf / total_queries if total_queries > 0 else 0,
            "failure_rate": failures / total_queries if total_queries > 0 else 0,
        }
```

## Part 9: Cost Tracking

Know how much your agent costs to run.

```python
class CostTracker:
    """Track token usage and cost per query."""
    
    # OpenAI pricing (as of this writing)
    EMBEDDING_COST_PER_1M = 0.02  # text-embedding-3-small
    CLAUDE_INPUT_COST_PER_1M = 3.0  # claude-3-5-sonnet
    CLAUDE_OUTPUT_COST_PER_1M = 15.0
    CROSS_ENCODER_COST_PER_QUERY = 0.001  # Rough estimate
    
    def __init__(self):
        self.queries = []
    
    def track_query(self, trace: dict):
        """Record tokens used in a single query."""
        
        cost = 0
        
        # Embedding cost (1 embedding per query)
        embedding_tokens = 10  # Rough average query length
        cost += (embedding_tokens / 1_000_000) * self.EMBEDDING_COST_PER_1M
        
        # Generation cost
        input_tokens = trace.get("prompt_tokens", 0)
        output_tokens = trace.get("generation_tokens", 0)
        cost += (input_tokens / 1_000_000) * self.CLAUDE_INPUT_COST_PER_1M
        cost += (output_tokens / 1_000_000) * self.CLAUDE_OUTPUT_COST_PER_1M
        
        # Reranking cost (rough)
        cost += self.CROSS_ENCODER_COST_PER_QUERY
        
        self.queries.append({
            "timestamp": datetime.now().isoformat(),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost_usd": cost
        })
    
    def get_stats(self) -> dict:
        """Aggregate cost statistics."""
        if not self.queries:
            return {}
        
        total_cost = sum(q["cost_usd"] for q in self.queries)
        total_tokens = sum(q["total_tokens"] for q in self.queries)
        
        return {
            "total_queries": len(self.queries),
            "total_cost_usd": round(total_cost, 4),
            "cost_per_query_usd": round(total_cost / len(self.queries), 4),
            "total_tokens": total_tokens,
            "tokens_per_query": round(total_tokens / len(self.queries), 0),
            "cost_per_1k_tokens": round((total_cost / total_tokens) * 1000, 4) if total_tokens > 0 else 0,
        }
```

## Part 10: Full Eval Pipeline

Wire everything together.

```python
class EvalPipeline:
    """Run all evals and report results."""
    
    def __init__(self, agent: 'CourseQAAgent'):
        self.agent = agent
        self.golden_dataset = GoldenDataset()
        
        self.retriever_eval = RetrieverEval(agent)
        self.answer_quality_eval = AnswerQualityEval(agent)
        self.judge = LLMAsJudge(agent)
        self.input_guardrails = InputGuardrails()
        self.output_guardrails = OutputGuardrails(agent)
        self.trace_logger = TraceLogger()
        self.cost_tracker = CostTracker()
    
    def run_full_eval(self) -> dict:
        """Run all evals, return comprehensive report."""
        
        test_cases = self.golden_dataset.get_all_cases()
        
        print("Running retriever eval...")
        retriever_results = self.retriever_eval.evaluate_retriever(test_cases)
        
        print("Running answer quality eval...")
        answer_quality = self.answer_quality_eval.evaluate_all(test_cases)
        
        print("Running LLM-as-judge...")
        judge_results = []
        for test in test_cases:
            response = self.agent.answer_query(test.query)
            scores = self.judge.grade_response(test, response)
            judge_results.append(scores)
        
        print("Analyzing traces...")
        traces = self.trace_logger.read_traces(limit=None)
        trace_analysis = self.trace_logger.analyze_traces(traces)
        
        print("Computing costs...")
        costs = self.cost_tracker.get_stats()
        
        return {
            "timestamp": datetime.now().isoformat(),
            "retriever": retriever_results,
            "answer_quality": answer_quality,
            "judge_scores": judge_results,
            "traces": trace_analysis,
            "costs": costs,
            "summary": {
                "retriever_recall_at_5": retriever_results.get("recall_at_5", 0),
                "answer_accuracy": answer_quality.get("accuracy", 0),
                "judge_avg_score": sum(
                    s.get("overall", 0) for s in judge_results if "overall" in s
                ) / len([s for s in judge_results if "overall" in s]) if judge_results else 0,
                "avg_latency_ms": trace_analysis.get("avg_latency_ms", 0),
                "cost_per_query": costs.get("cost_per_query_usd", 0),
                "production_ready": (
                    retriever_results.get("recall_at_5", 0) > 0.8 and
                    answer_quality.get("accuracy", 0) > 0.8 and
                    trace_analysis.get("avg_latency_ms", 0) < 3000
                )
            }
        }
```

## Production Readiness Checklist

Before shipping to production, check all of these:

- [ ] Golden dataset created (10+ test cases covering all categories)
- [ ] Retriever recall is >80% on golden dataset
- [ ] Answer quality accuracy is >80%
- [ ] LLM-as-judge average score is >0.75
- [ ] Average latency is <3 seconds
- [ ] Cost per query is acceptable (<$0.05)
- [ ] Input guardrails reject out-of-scope queries
- [ ] Output guardrails flag hallucinations
- [ ] Trace logging is enabled and tested
- [ ] All failure modes have a detection method
- [ ] Team has agreement on SLOs (Service Level Objectives):
  - Availability: 99.5% uptime
  - Latency: p95 < 3 seconds
  - Accuracy: 85%+ on golden dataset
  - Cost: <$0.05 per query
- [ ] Monitoring dashboard created (latency, errors, costs)
- [ ] Runbook written (what to do when it breaks)
- [ ] On-call rotation established

## When Your Agent Fails in Production

Real failure modes and how to detect them:

### Failure Mode 1: Silent Hallucination

**What it looks like:** Agent returns confident-sounding but incorrect information. User reads it, trusts it, acts on it.

**Why it happens:** LLM synthesizes context + question into plausible-sounding but made-up detail.

**How to detect:**
- LLM-as-judge scores drop suddenly
- Manual spot-check of recent traces
- User complaints (hardest to hear but most reliable)

**How to fix:**
- Lower confidence threshold (flag more responses for review)
- Increase context specificity (better retrieval)
- Add explicit "I don't know" prompt: "If this detail is not in the context, say 'I don't see that'"

### Failure Mode 2: Retrieval Drift

**What it looks like:** Agent used to answer "How does Uber pricing work?" correctly. Now it doesn't.

**Why it happens:** Vector embeddings drift slightly over time (model updates, etc). Or knowledge base changed and you didn't re-embed.

**How to detect:**
- Compare new traces against old (regression test)
- Retriever recall drops from 90% to 70%
- Same queries get different answers

**How to fix:**
- Re-embed knowledge base
- Check for data quality issues in knowledge base
- Increase top-k retrieval (trade latency for recall)

### Failure Mode 3: Context Window Overflow

**What it looks like:** Latency suddenly spikes from 1s to 10s. Or responses become shorter.

**Why it happens:** You retrieved too many chunks. The prompt is now 80K tokens instead of 8K.

**How to detect:**
- Token count in trace suddenly high
- Latency spike in monitoring dashboard
- Cost per query increases 10x

**How to fix:**
- Reduce top-k retrieval
- Improve reranking (keep only the best 1-2 chunks)
- Use token limits: if prompt is >10K tokens, truncate

### Failure Mode 4: Out-of-Scope Leakage

**What it looks like:** Agent answers questions it shouldn't. "What's Uber's stock price?" "When was Lyft founded?"

**Why it happens:** Agent has general knowledge from training. You didn't add strong scope guardrails.

**How to detect:**
- Manual review finds answers without citations
- LLM-as-judge flags "scope" score <0.8
- Input guardrail logs show many out-of-scope rejections

**How to fix:**
- Strengthen input guardrails (more aggressive scope filtering)
- Add explicit output guardrail: "Only answer if you have relevant context retrieved"
- Add confidence penalty for questions with zero relevant retrievals

### Failure Mode 5: Data Quality

**What it looks like:** Responses include garbled text, missing sections, repeated phrases.

**Why it happens:** Knowledge base has corrupted chunks. Bad chunking split mid-sentence.

**How to detect:**
- Spot-check a few responses and read the source chunks
- Write validation script during ingestion: check chunk quality
- Manual review of top-100 retrieved chunks

**How to fix:**
- Re-validate knowledge base
- Re-chunk using better chunking strategy
- Add chunk validation during ingestion (minimum length, no garbled UTF-8, etc)

### Failure Mode 6: Cascading Failures

**What it looks like:** One component fails (embedding API down), and the whole agent hangs.

**Why it happens:** No fallback logic. No timeouts. No error handling.

**How to detect:**
- Service health checks (is embedding API responding?)
- Timeout monitoring (queries hanging >10s)

**How to fix:**
- Add fallback: if embedding API fails, use sparse-only retrieval (slower but works)
- Add timeouts on all external API calls
- Add circuit breaker: if embedding API has been failing >10 times, stop using it and fallback

### Example: Replaying a Failed Query

```python
# From your trace logs, you have:
failed_trace = {
    "query": "How does Uber's pricing work?",
    "retrieved_chunks": [...],
    "generation_tokens": 150,
    "answer": "Uber's pricing is based on...",  # Possibly wrong
}

# Replay and debug:
agent = CourseQAAgent(...)

# 1. Check if retrieval was the problem
query_embedding = agent.embed_query(failed_trace["query"])
retrieved = agent.retriever.search(
    query=failed_trace["query"],
    query_embedding=query_embedding,
    top_k=5
)
print("Retrieved chunks:", [cid for cid, _ in retrieved])
# Compare to failed_trace["retrieved_chunks"] — did it change?

# 2. Check if reranking was the problem
reranked = agent.reranker.rerank(query, retrieved_chunks)
print("Reranked scores:", [score for _, score in reranked])

# 3. Check if generation was the problem
prompt = agent._build_system_prompt(retrieved_chunks[:2])
# Is the prompt reasonable? Is the context helpful?

# 4. Look at the actual response
response = agent.answer_query(failed_trace["query"])
print("New answer:", response["answer"])
print("Did it get better? Worse? Why?")
```

This is your debugging process. Traces make it possible.
