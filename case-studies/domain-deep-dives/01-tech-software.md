# Tech / Software Engineering: Building Agent Systems for Code, Trust, and Scale

## Domain Constraints

Software engineering is uniquely hostile to agent error. You're not just delivering wrong information — you're shipping broken code, corrupting git history, breaking CI/CD pipelines, or introducing security vulnerabilities that hit production in minutes.

**The core constraints:**
- **Code correctness is non-negotiable.** A 99% correct code change is 100% broken. This forces us toward deterministic output, heavy test coverage integration, and bounded autonomy.
- **Developer trust is earned through observability.** Engineers don't blindly trust AI. They need to see the reasoning chain, understand why a refactor happened, and manually review every step.
- **Security moves at every layer.** Dependencies, secrets, supply chain vulnerabilities. An agent that deploys code without checking for exposed API keys is a liability.
- **Platform economics matter.** 200-person teams can't afford per-dev-per-month costs for agentic infrastructure. The platform needs amortization.

---

## Architecture Focus

The pattern across successful tech companies isn't monolithic agents. It's **hierarchical orchestration with human-in-the-loop checkpoints**.

```
┌─────────────────────────────────────────────────┐
│  Agentic Task Router (classifies intent)        │
│  "refactor this function" → lightweight flow    │
│  "audit all S3 bucket configs" → deep audit     │
└──────────────┬──────────────────────────────────┘
               │
        ┌──────┴──────┬──────────┬────────────┐
        │             │          │            │
   ┌────▼───┐  ┌─────▼──┐  ┌──▼─────┐  ┌──▼──────┐
   │ Refactor│  │ Audit  │  │ Generate│  │ Patch  │
   │ Agent   │  │ Agent  │  │ Test    │  │ Agent  │
   └────┬───┘  └────┬───┘  └───┬────┘  └───┬─────┘
        │           │           │            │
        └─────────────────┬──────────────────┘
                          │
                  ┌───────▼────────┐
                  │ Human Approval │
                  │ (IDE or Web)   │
                  └────────────────┘
                          │
                  ┌───────▼────────┐
                  │  Git + Tests   │
                  │  (Auto-run)    │
                  └────────────────┘
```

**Key design principle:** Push observability into every agent. Each agent emits structured spans (via OpenTelemetry or Traces) that show:
- What the agent decided to change
- Why it made that decision
- Test results before human review
- Roll-back plans if something breaks

---

## Case Studies: Architecture + Design Decisions

### 1. Notion — Hierarchical Orchestration with 4-5 Rebuilds

**The Problem:** Notion's AI assistance needed to understand user intent in a deeply nested information architecture (databases → properties → rollups → formulas). A single "refactor workspace" instruction could affect thousands of blocks.

**Architecture Decision:**

```typescript
// Notion's orchestration pattern
interface NotionAgentic {
  intent: {
    type: "refactor" | "migrate" | "optimize-performance"
    scope: "block" | "database" | "workspace"
    constraints: {
      preserveViews: boolean
      backupFirst: boolean
      rollbackWindow: 60000 // 1 min window to undo
    }
  }
  
  pipeline: [
    { stage: "parse", agent: "intent-classifier" },
    { stage: "build", agent: "schema-analyzer", output: "change-graph" },
    { stage: "rebuild", iterations: 4, agent: "diff-validator" },
    { stage: "test", agent: "workspace-simulator" },
    { stage: "approval", type: "human-review" },
    { stage: "deploy", agent: "transactional-applier" }
  ]
}

// The "4-5 rebuilds" pattern: test the change multiple times
// before asking humans to approve it
async function hierarchicalApply(intent: NotionAgentic) {
  let changeGraph = await parseAndBuild(intent)
  
  // Rebuild #1: Detect breaking changes
  let breaking = await detectBreaking(changeGraph)
  if (breaking.length > 0) {
    changeGraph = await suggestMigration(breaking)
  }
  
  // Rebuild #2: Check referential integrity
  let orphans = await findOrphanedReferences(changeGraph)
  changeGraph = await relink(orphans)
  
  // Rebuild #3: Test on copy
  let testResult = await simulateOnTestCopy(changeGraph)
  if (testResult.failures > 0) {
    changeGraph = await fixFailures(testResult)
  }
  
  // Rebuild #4-5: Optimize performance, check permissions
  changeGraph = await optimizeIndexes(changeGraph)
  changeGraph = await addMissingPermissions(changeGraph)
  
  // NOW ask human
  return await presentForApproval(changeGraph)
}
```

**Why This Works:**
- The 4-5 rebuild cycle isn't overengineering. Each rebuild catches a different class of error.
- The "change graph" is immutable and fully traceable. You can see exactly what will change before execution.
- Rollback window is explicit: 60 seconds to undo. Beyond that, you need a more complex recovery.

**What to Learn:** Don't ship refactoring agents that skip the rebuild loop. The cost of rebuilds is cheap (simulator runs in memory). The cost of breaking a user's workspace is infinite.

---

### 2. Union / Flyte — Observable Agentic Systems with Traces and Spans

**The Problem:** ML workflow orchestration requires understanding agent decisions across distributed systems. You need to know: Which agent decided to retry? Why? What data did it see?

**Architecture Decision:**

```python
# Union's observable agent pattern
from dataclasses import dataclass
from opentelemetry import trace, metrics

@dataclass
class AgentDecision:
    agent_id: str
    decision_type: str  # "retry", "fallback", "escalate"
    confidence: float
    evidence: list[str]
    metadata: dict

class ObservableAgent:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.tracer = trace.get_tracer(__name__)
        self.meter = metrics.get_meter(__name__)
    
    def decide(self, state: WorkflowState) -> AgentDecision:
        with self.tracer.start_as_current_span(
            f"{self.agent_id}.decide"
        ) as span:
            # Span automatically captures:
            # - start time, end time
            # - exceptions
            # - custom attributes
            
            span.set_attribute("state.id", state.workflow_id)
            span.set_attribute("state.stage", state.current_stage)
            
            decision = self._evaluate(state)
            
            # Log evidence as structured attributes
            for i, evidence in enumerate(decision.evidence):
                span.set_attribute(f"evidence.{i}", evidence)
            
            span.set_attribute("decision.type", decision.decision_type)
            span.set_attribute("decision.confidence", decision.confidence)
            
            # Metric: agent decision distribution
            self.meter.create_counter("agent.decisions").add(
                1,
                {
                    "agent": self.agent_id,
                    "type": decision.decision_type,
                    "confidence": "high" if decision.confidence > 0.8 else "low"
                }
            )
            
            return decision
    
    def _evaluate(self, state: WorkflowState) -> AgentDecision:
        # Actual decision logic
        if state.retry_count > 3:
            return AgentDecision(
                agent_id=self.agent_id,
                decision_type="escalate",
                confidence=0.99,
                evidence=[
                    f"Retried {state.retry_count} times",
                    f"Last error: {state.last_error}",
                    "Threshold exceeded"
                ],
                metadata={"error_pattern": "timeout"}
            )
        return AgentDecision(...)

# Usage: Wire agents into orchestration
class WorkflowOrchestrator:
    def execute(self, workflow: Workflow):
        retry_agent = ObservableAgent("retry-policy")
        fallback_agent = ObservableAgent("fallback-route")
        
        state = initialize_workflow(workflow)
        
        while not state.is_complete():
            stage_result = self.run_stage(state)
            
            if stage_result.failed:
                # Agents make decisions, not humans
                retry_decision = retry_agent.decide(state)
                if retry_decision.decision_type == "escalate":
                    fallback_decision = fallback_agent.decide(state)
                    state = await fallback_decision.execute()
                else:
                    state.retry_count += 1
                    state = await self.run_stage(state)
            else:
                state.advance()
        
        # At the end: full trace available to engineers
        # "Show me why this workflow took 4 retries"
        # Trace shows: agent decisions, confidence, evidence
        return state
```

**Why This Works:**
- Every agent decision is a span. You can query: "Show all decisions where confidence < 0.7"
- Distributed tracing means multi-service workflows show the full decision tree.
- Metrics are automatically aggregated: "retry agent escalates in 2% of cases" — that's actionable.

**What to Learn:** Observable agents > smarter agents. You'll spend 80% of your time debugging. Make that 80% faster by shipping observability from day one.

---

### 3. Slack — Scaling AI Dev Tools to 100K+ Teams

**The Problem:** Building AI assistance that works for a 5-person startup AND a 5000-person enterprise. Cost explodes. Latency explodes. Trust issues multiply.

**Architecture Decision:**

```python
# Slack's cost + latency optimization pattern

class ContextWindowing:
    """Different agents, different window sizes"""
    
    LIGHTWEIGHT = {
        "name": "slash-command-responder",
        "context_window": 4096,  # Fast, cheap
        "cost_per_token": 0.003,
        "p99_latency_ms": 250,
        "use_cases": [
            "Summarize thread",
            "Fix markdown in message",
            "Suggest emoji reaction"
        ]
    }
    
    STANDARD = {
        "name": "code-reviewer",
        "context_window": 16384,
        "cost_per_token": 0.01,
        "p99_latency_ms": 800,
        "use_cases": [
            "Review PR snippet",
            "Explain test failure",
            "Debug error log"
        ]
    }
    
    DEEP = {
        "name": "codebase-architect",
        "context_window": 100000,
        "cost_per_token": 0.05,
        "p99_latency_ms": 5000,
        "use_cases": [
            "Analyze full migration plan",
            "Cross-service refactoring",
            "Architectural decisions"
        ]
    }

class ContextSelector:
    """Route requests to right tier"""
    
    async def select(self, request: SlashCommand) -> str:
        """Classify → pick tier"""
        
        # Tier 1: Can this be answered with lightweight context?
        if self.is_low_complexity(request):
            return "LIGHTWEIGHT"
        
        # Tier 2: Does it need recent conversation?
        if self.needs_thread_context(request):
            return "STANDARD"
        
        # Tier 3: Does it need codebase knowledge?
        if self.needs_repo_context(request):
            return "DEEP"
        
        return "STANDARD"  # default
    
    def is_low_complexity(self, req: SlashCommand) -> bool:
        """Heuristics for routing"""
        complexity_signals = [
            len(req.text) < 100,  # Short request
            not req.mentions_code,
            not req.links_to_issue,
        ]
        return sum(complexity_signals) >= 2

# Cost model: Slack can't afford $0.05/request for 100M requests/day
# Solution: 80% of requests hit lightweight tier
# 19% hit standard tier
# 1% hit deep tier

# Monthly cost calculation
class SlackEconomics:
    def monthly_cost(self, requests_per_day: int):
        lightweight = requests_per_day * 0.80 * 0.003 * 30
        standard = requests_per_day * 0.19 * 0.01 * 30
        deep = requests_per_day * 0.01 * 0.05 * 30
        
        return lightweight + standard + deep

# 100M requests/day example
# Lightweight: 80M * 0.003 = $240K/month
# Standard: 19M * 0.01 = $190K/month
# Deep: 1M * 0.05 = $50K/month
# TOTAL: ~$480K/month
# Per team (500K teams): $1/month = customer acquisition cost

class AdaptiveAgent:
    """Agent that knows its constraints"""
    
    def __init__(self, tier: str):
        self.tier = tier
        self.context_limit = TIERS[tier]["context_window"]
        self.max_latency_ms = TIERS[tier]["p99_latency_ms"]
    
    async def respond(self, message: str, context: list[Message]):
        # Lightweight tier: just answer, no explanation
        if self.tier == "LIGHTWEIGHT":
            return await self.quick_answer(message)
        
        # Standard tier: answer + one follow-up question
        if self.tier == "STANDARD":
            answer = await self.thoughtful_answer(message, context[:10])
            return answer + self.suggest_follow_up(answer)
        
        # Deep tier: full analysis
        if self.tier == "DEEP":
            return await self.comprehensive_analysis(message, context)
```

**Why This Works:**
- Tier system is explicit. Engineers know what they're getting.
- Cost scales sublinearly: most requests are cheap, rare requests are expensive.
- Users don't experience weird behavior ("Why is this sometimes slow?"). They chose the tier.

**What to Learn:** Don't try to build one agent for all use cases. Build a routing layer that maps intent → tier, and let agents be honest about their constraints.

---

### 4. LangChain — Production LLM Engineering Principles

**The Problem:** Framework for building agents that go to production. Not research, not Jupyter notebooks. Real users, real failure modes.

**Architecture Decision:**

```python
# LangChain's "runnable" pattern for production agents

from langchain.schema import Runnable
from typing import Any, Iterator

class ProducibleAgent(Runnable):
    """Agent that can be deployed without rewrites"""
    
    def __init__(self, name: str, version: str):
        self.name = name
        self.version = version
        self._validators = []
        self._metrics = {}
    
    def add_input_validator(self, fn: Callable) -> "ProducibleAgent":
        """Input validation is PRODUCTION requirement"""
        self._validators.append(fn)
        return self
    
    def invoke(self, input: dict) -> dict:
        """Single invocation, sync"""
        # Validation BEFORE the agent runs
        for validator in self._validators:
            input = validator(input)
        
        result = self._execute(input)
        
        # Validation AFTER
        result = self._validate_output(result)
        
        return result
    
    def stream(self, input: dict) -> Iterator[dict]:
        """Streaming: agents emit thinking steps"""
        for step in self._execute_streaming(input):
            yield step
    
    def batch(self, inputs: list[dict]) -> list[dict]:
        """Batch: for high-throughput scenarios"""
        return [self.invoke(inp) for inp in inputs]
    
    def _execute(self, input: dict) -> dict:
        """Core agent logic"""
        raise NotImplementedError
    
    def _validate_output(self, result: dict) -> dict:
        """Catch agent hallucinations"""
        if result.get("type") == "code":
            # Security check: no shell exec
            if "subprocess" in result.get("code", ""):
                raise ValueError("Subprocess not allowed")
        
        return result

# Example: Code review agent
class CodeReviewAgent(ProducibleAgent):
    def __init__(self):
        super().__init__("code-reviewer", "1.0")
        
        # Add validators
        self.add_input_validator(self._validate_pr)
        self.add_input_validator(self._validate_diff_size)
    
    def _validate_pr(self, input: dict) -> dict:
        if "pr_id" not in input:
            raise ValueError("pr_id required")
        if "repo" not in input:
            raise ValueError("repo required")
        return input
    
    def _validate_diff_size(self, input: dict) -> dict:
        diff = input.get("diff", "")
        if len(diff) > 50000:
            # Too large: agent might lose context
            raise ValueError("Diff too large (>50KB)")
        return input
    
    def _execute(self, input: dict) -> dict:
        pr_id = input["pr_id"]
        diff = input["diff"]
        
        # Step 1: Parse diff
        files_changed = self._parse_diff(diff)
        
        # Step 2: Identify risky patterns
        concerns = []
        for file in files_changed:
            if "schema.sql" in file.name:
                concerns.append(f"Database migration: {file.name}")
            if file.has_security_concern():
                concerns.append(f"Security risk in {file.name}")
        
        # Step 3: Generate review
        review = {
            "pr_id": pr_id,
            "decision": "request_changes" if concerns else "approve",
            "concerns": concerns,
            "checklist": [
                {"item": "Tests added", "status": self._has_tests(diff)},
                {"item": "No hardcoded secrets", "status": self._no_secrets(diff)},
                {"item": "Backward compatible", "status": self._is_compatible(diff)},
            ]
        }
        
        return review

# Production deployment
def deploy_agent(agent: ProducibleAgent):
    """Agents can move between sync/async/batch without rewrites"""
    
    # As FastAPI endpoint
    app.post(f"/agents/{agent.name}")
    async def endpoint(input: dict):
        return await asyncio.to_thread(agent.invoke, input)
    
    # As background job
    celery.task(name=f"agent.{agent.name}")
    def background_job(input: dict):
        return agent.invoke(input)
    
    # As streaming endpoint
    app.post(f"/agents/{agent.name}/stream")
    async def stream_endpoint(input: dict):
        for step in agent.stream(input):
            yield json.dumps(step) + "\n"
```

**Why This Works:**
- The Runnable interface is the contract. Agents don't know if they're being called via HTTP, Celery, or directly.
- Validators are explicit. You can't forget to validate input because it's part of the interface.
- Streaming matters for UX. Users see the agent thinking instead of waiting 10 seconds.

**What to Learn:** A production agent is not a prompt. It's a validated, composable, multi-deployment interface. Build that from day 1.

---

### 5. Opendev — Terminal-Native Agent with 54% Context Reduction

**The Problem:** Developers live in terminals. Asking them to switch to a web UI to interact with an agent is friction. Also: LLM context is expensive. How do you run an agent on limited context?

**Architecture Decision:**

```bash
# Opendev's terminal-native pattern
# Installation: brew install opendev (or npm install -g opendev)

# Usage: agent is part of your shell
$ opendev "add error handling to this file"

# Agent runs in terminal, asks clarifying questions
# > Which function needs error handling? (multiple choice)
# > Should we use try-catch or Result type? (radio buttons)
# > Generate tests too? (y/n)

# Then: agent shows diff, asks approval, runs git add + commit

# Architecture: Context reduction through staged reasoning

class TerminalAgent:
    """Low-context agent that asks clarifying questions"""
    
    def __init__(self):
        self.max_context_tokens = 4096  # Cheap, fast
        self.stages = [
            "clarify",      # Ask questions to narrow scope
            "analyze",      # Read only relevant files
            "plan",         # Show plan before execution
            "execute",      # Apply changes
            "test",         # Run tests
            "commit",       # Ask user before committing
        ]
    
    async def handle(self, command: str):
        # Stage 1: Clarify intent with minimal context
        clarifications = await self.clarify(command)
        
        # User answers: "add error handling to auth.ts"
        # Now we KNOW the scope
        
        # Stage 2: Read only auth.ts (not whole codebase)
        relevant_files = await self.find_relevant(clarifications)
        
        # Still under token budget: auth.ts (200 lines) + imports
        
        # Stage 3: Show plan
        plan = await self.plan(relevant_files, clarifications)
        print("Plan:")
        for step in plan:
            print(f"  [ ] {step}")
        
        approved = await self.confirm("Proceed? (y/n)")
        if not approved:
            return
        
        # Stage 4-6: Execute with full context (now we know we need it)
        changes = await self.execute(relevant_files, plan)
        test_result = await self.test(changes)
        
        await self.commit(changes, test_result)
    
    async def clarify(self, command: str) -> dict:
        """Use minimal tokens to ask questions"""
        
        # Classify intent: add_feature, fix_bug, refactor, optimize
        intent = await self.classify(command)
        
        # Ask targeted questions
        if intent == "add_feature":
            questions = [
                "What's the feature name?",
                "Which module does it belong in?",
                "Add tests?",
            ]
        elif intent == "fix_bug":
            questions = [
                "What's broken?",
                "Where is the bug?",
                "Do you have a reproduction?",
            ]
        
        # Show UI: interactive prompts
        answers = await self.interactive_prompt(questions)
        
        return {
            "intent": intent,
            "answers": answers,
            "tokens_used": 150,  # Clarification is cheap
        }
    
    async def find_relevant(self, clarifications: dict) -> list[str]:
        """Smart file selection to stay under token budget"""
        
        answers = clarifications["answers"]
        intent = clarifications["intent"]
        
        # Heuristic: find files mentioned in answers
        files = await self.grep_in_repo(answers["target_module"])
        
        # Also find imports
        imports = await self.follow_imports(files)
        
        # Token estimate
        total_tokens = sum(
            len(f) // 4  # rough estimate: 4 chars per token
            for f in files + imports
        )
        
        if total_tokens > 3500:
            # Too many! Narrow further
            files = files[:5]  # Keep only most relevant
        
        return files
```

**Why This Works:**
- Terminal is the developer's native context. Minimize friction.
- Staged reasoning: cheap clarification reduces expensive analysis.
- 54% context reduction comes from "not analyzing the whole repo". Ask what you need first.

**What to Learn:** Context is a finite resource. Use it wisely: clarify intent cheap, then spend context tokens on what matters.

---

### 6. Forward-Deployed Engineering (OpenAI) + Zero-Code Harness Pattern

**The Problem:** Enterprise customers want custom agents, but don't want to pay for custom software engineers to build them. How do you make agents customizable without engineering?

**Architecture Decision:**

```python
# Zero-code agent harness pattern
# Inspired by OpenAI's forward-deployed engineering practice

@dataclass
class AgentHarness:
    """No code needed: configuration only"""
    
    name: str
    system_prompt: str  # The entire agent logic
    tools: list[str]    # Which actions can the agent take?
    constraints: dict   # Guardrails
    data_sources: list[str]  # Where does it read from?

# Example: Customer success agent
CUSTOMER_SUCCESS_AGENT = AgentHarness(
    name="customer-success",
    
    system_prompt="""
You are a customer success agent. Your job is to:
1. Respond to customer emails within 30 minutes
2. Route complex issues to humans
3. Suggest upsells based on usage

CONSTRAINTS:
- You can NEVER promise features not in our roadmap
- You can NEVER offer discounts > 10%
- You can NEVER commit to timeline without checking team availability

ROUTING RULES:
- If customer is angry (tone analysis): escalate to manager
- If problem is in 'known_issues.md': follow the fix
- If problem is not in knowledge base: escalate
    """,
    
    tools=[
        "read_email",
        "send_email",
        "query_customer_db",
        "check_roadmap",
        "escalate_to_human",
    ],
    
    constraints={
        "max_discount_percent": 10,
        "max_response_time_minutes": 30,
        "escalation_keywords": [
            "lawsuit",
            "regulatory",
            "security breach",
        ],
        "knowledge_base": "docs/known_issues.md",
    },
    
    data_sources=[
        "customer_db",
        "email_inbox",
        "roadmap.yaml",
    ],
)

# Deployment: zero custom code
class ZeroCodeDeployment:
    """Harness deploys without engineer involvement"""
    
    def deploy(self, harness: AgentHarness):
        # Generate agent from config
        agent = self.generate_agent(harness)
        
        # Wire up tools to data sources
        for tool_name in harness.tools:
            tool_config = self.load_tool_config(tool_name, harness)
            agent.register_tool(tool_name, tool_config)
        
        # Add guardrails
        agent.add_guardrail(
            name="discount_check",
            rule=f"discount <= {harness.constraints['max_discount_percent']}"
        )
        
        agent.add_guardrail(
            name="escalation_check",
            rule=f"escalate if message contains: {harness.constraints['escalation_keywords']}"
        )
        
        # Deploy
        return self.deploy_to_production(agent)

# What a customer changes without engineering:
# 1. System prompt: "Be more friendly" vs "Be direct"
# 2. Tools: Add/remove actions
# 3. Constraints: "max_discount_percent": 15
# 4. Data sources: "Connect to Salesforce instead of customer_db"

# What requires engineering:
# 1. Adding a NEW tool type (beyond the library)
# 2. Custom business logic beyond config
# 3. New guardrails beyond standard rules

# Result: Forward-deployed engineer spends 5 hours on setup
# Customer spends 20 minutes on configuration
# Updates happen daily, not quarterly
```

**Why This Works:**
- Config-first architecture means customers control their agent without engineering bottleneck.
- Constraints are explicit and checked before the agent even runs.
- Tools are composable: mix and match from a library.

**What to Learn:** Enterprise agents need to be customizable but safe. Build a harness that lets customers change behavior without touching code, then make guardrails part of the deployment contract.

---

## Key Design Question

**If you were designing agent infrastructure for a 200-person eng team, what would the shared platform look like?**

My answer:

```python
class EngineeringTeamPlatform:
    """Shared infrastructure for 200-person eng team"""
    
    def __init__(self):
        self.components = {
            # 1. Intent classification layer
            # Maps user command → lightweight/standard/deep tier
            "router": IntentRouter(),
            
            # 2. Agent library (pre-built, tested, audited)
            "agents": {
                "code_reviewer": CodeReviewAgent(),
                "test_generator": TestAgent(),
                "refactorer": RefactorAgent(),
                "security_auditor": SecurityAgent(),
                "documentation": DocAgent(),
            },
            
            # 3. Shared tools (secure, cached, fast)
            "tools": {
                "git": GitTool(cache=True),
                "codebase": CodebaseTool(index=True),
                "ci_cd": CICDTool(),
                "security_db": SecurityTooling(),
            },
            
            # 4. Observability (not an afterthought)
            "tracing": TracingBackend(),  # All decisions logged
            "metrics": MetricsBackend(),  # Agents tracked
            "alerting": AlertingBackend(),  # Failures trigger pages
            
            # 5. Guardrails (per team, per agent)
            "guardrails": GuardrailEngine(),
            
            # 6. Human-in-the-loop UI
            "approval": ApprovalUI(),  # Web + IDE plugin
        }
    
    def provision_team(self, team: Team):
        """Set up agents for a team"""
        
        # 1. Pick which agents they need
        team.agents = [
            self.agents["code_reviewer"],
            self.agents["test_generator"],
        ]
        
        # 2. Configure guardrails
        team.guardrails = {
            "can_commit_to_main": False,  # PR only
            "max_files_per_change": 10,
            "must_have_tests": True,
        }
        
        # 3. Set approval thresholds
        team.approval_thresholds = {
            "refactor_up_to_5_files": "auto",  # Self-approve
            "refactor_5_plus_files": "tech_lead",
            "schema_changes": "architect",
            "security_changes": "security_team",
        }
        
        # 4. Wire to tools
        team.tools = self.tools  # Shared cache, shared cost
        
        # 5. Enable observability
        team.traces = self.tracing.create_workspace(team.id)
        
        return team
```

**The platform's value:**

1. **Amortized cost:** Tools cached and shared. 200 people × cost reduction = sustainable.
2. **Trust through transparency:** All decisions traced. Engineers trust what they can see.
3. **Guardrails prevent catastrophe:** Wrong agents can't run on main branch.
4. **Human approval is fast:** Not blocking anything, but visible when needed.
5. **Learning:** Each team learns from other teams' traces.

---

## Cross-Domain Lessons

1. **Observability is non-negotiable in software.**
   - Every agent decision is a span.
   - Every span is queryable.
   - You debug by tracing, not by guessing.

2. **Context is a finite resource.**
   - Classify intent early and narrow the context window.
   - Don't analyze the whole repo. Ask what's relevant first.

3. **Deterministic > smart.**
   - A dumb agent that follows guardrails is more valuable than a smart agent that hallucinates.
   - Make guardrails part of the agent's DNA, not a wrapper.

4. **Humans aren't slow; friction is slow.**
   - Approval that takes 3 seconds is better than 3 minutes.
   - Terminal UI > web UI for developers.
   - Show diffs before asking for approval.

5. **Cost scales superlinearly with capability.**
   - Lightweight agents are 10x cheaper than deep analysis.
   - Route intelligently or go broke.

