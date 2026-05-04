# LLMOps & AI Agents: A Practitioner's Course

Production AI agent systems — from first principles to enterprise architecture. 85 real-world case studies from companies like Spotify, Meta, AstraZeneca, DoorDash, LinkedIn, and Stripe.

This is not a framework tutorial. This is a course in **how to think about, design, and operate AI agent systems in production.**

---

## Who This Is For

Engineers, ML practitioners, and technical PMs who want to design production AI systems. You should already know what an LLM is, what a prompt looks like, and what an API call does. Everything else is taught here.

---

## How This Repository Works

Every chapter is a self-contained `.md` file with:

- Clear explanations written like a senior engineer talking to a colleague
- Architecture diagrams (ASCII and visual)
- Python pseudo code showing how concepts translate to real structure
- Runnable code snippets in `code-examples/` folders
- Real company case studies showing how these patterns work at scale
- Design decision callouts — the "why," not just the "what"

You do not need to watch any video. The repository is the course.

---

## Learning Path

The course has **19 steps across 5 phases**. Foundations are sequential — do them in order. After that, you can explore case studies and domain dives based on your interest.

### Phase 1 — Foundations (Weeks 1–2)

Read these four chapters in order. Each one builds vocabulary and mental models you will need for everything that follows.

| Step | Chapter | What You Learn | File |
|------|---------|----------------|------|
| 1 | What Are AI Agents | Agent anatomy, 7 agent types, the agent loop, when to use agents vs. plain LLM calls | `foundations/01-what-are-ai-agents.md` |
| 2 | Agentic Design Patterns | The 4 core patterns — tool use, RAG, planning, reflection — with code for each | `foundations/02-agentic-design-patterns.md` |
| 3 | Multi-Agent Orchestration | 5 orchestration patterns, agent communication, coordination, failure handling | `foundations/03-multi-agent-orchestration.md` |
| 4 | LLMOps Essentials | Context engineering, memory architecture, evaluation, observability, guardrails | `foundations/04-llmops-essentials.md` |

After each chapter, run the matching scripts in `foundations/code-examples/` to cement the concepts with real Python code.

### Phase 2 — Build Your First Agent (Week 3)

A hands-on walkthrough. By the end you will have designed, built, and evaluated a working RAG agent.

| Step | Chapter | What You Build | File |
|------|---------|----------------|------|
| 5 | Design Walkthrough | Define the job, environment, agent type, and architecture from scratch | `first-agent/01-design-walkthrough.md` |
| 6 | Build a Simple RAG Agent | A complete RAG agent with chunking, retrieval, citations, and fallback logic | `first-agent/02-simple-rag-agent.md` |
| 7 | Add Evals and Guardrails | Evaluation sets, guardrail layers, trace logging, and monitoring | `first-agent/03-adding-evals-and-guardrails.md` |

### Phase 3 — Case Studies by Pattern (Weeks 4–7)

Each file covers one architectural pattern using 3 real company case studies. Read them in order (simple → complex) or jump to the pattern you need.

| Step | Pattern | Companies | File |
|------|---------|-----------|------|
| 8 | Simple RAG Agents | Rio Tinto, Core Marine, eSpark | `case-studies/pattern-based/01-simple-rag-agents.md` |
| 9 | Conversational Agents | Booking.com, Anthology, Alan | `case-studies/pattern-based/02-conversational-agents.md` |
| 10 | Autonomous Action Agents | Spotify, Manchester Airports, Wipro PARI | `case-studies/pattern-based/03-autonomous-action-agents.md` |
| 11 | Orchestrator-Worker | Yahoo Finance, City of Buenos Aires, Prudential | `case-studies/pattern-based/04-orchestrator-worker.md` |
| 12 | Parallel Fan-Out / Fan-In | Meta, Amazon, Bloomberg Media | `case-studies/pattern-based/05-parallel-agents.md` |
| 13 | Sequential Pipeline | Deloitte, DoorDash, Gardenia Technologies | `case-studies/pattern-based/06-sequential-pipeline.md` |
| 14 | Hierarchical Agent Systems | Notion, AstraZeneca, PwC | `case-studies/pattern-based/07-hierarchical-agents.md` |
| 15 | Metacognitive & Self-Improving | Factory, Anthropic, Goodfire | `case-studies/pattern-based/08-metacognitive-agents.md` |

### Phase 4 — Domain Deep Dives (Weeks 8–10)

Pick the industries relevant to you. Each file shows how the same architectural patterns look different when domain constraints change.

| Step | Domain | Key Constraints | File |
|------|--------|-----------------|------|
| 16a | Tech / Software Engineering | Code correctness, developer trust, platform scale | `case-studies/domain-deep-dives/01-tech-software.md` |
| 16b | Finance / FinTech | Regulatory compliance, audit trails, fraud, real-time | `case-studies/domain-deep-dives/02-finance-fintech.md` |
| 16c | Healthcare / Pharma | Patient safety, HIPAA, FDA, clinical validation | `case-studies/domain-deep-dives/03-healthcare-pharma.md` |
| 16d | E-commerce / Retail | Latency, personalization, catalog scale, revenue impact | `case-studies/domain-deep-dives/04-ecommerce-retail.md` |
| 16e | Legal / Compliance | Jurisdiction rules, document confidentiality, precision | `case-studies/domain-deep-dives/05-legal-compliance.md` |
| 16f | HR / Recruiting | Bias mitigation, employment law, candidate privacy | `case-studies/domain-deep-dives/06-hr-recruiting.md` |
| 16g | Media & Entertainment | Real-time processing, content policy, multimodality | `case-studies/domain-deep-dives/07-media-entertainment.md` |
| 16h | Telecom / Infrastructure | Zero-downtime, network complexity, legacy systems | `case-studies/domain-deep-dives/08-telecom-infrastructure.md` |
| 16i | Government / Public Sector | Accountability, accessibility, multilingual, security | `case-studies/domain-deep-dives/09-government-public-sector.md` |
| 16j | Industrial (Auto, Energy, Mfg, Insurance) | Safety-critical, IoT, physical consequences | `case-studies/domain-deep-dives/10-industrial-systems.md` |

### Phase 5 — LLMOps in Production (Weeks 11–12)

The production layer. How to evaluate, observe, and harden agent systems for real users.

| Step | Chapter | What You Learn | File |
|------|---------|----------------|------|
| 17 | Evaluation Frameworks | Eval pipelines, golden datasets, LLM-as-judge, regression testing | `llmops/01-evaluation-frameworks.md` |
| 18 | Observability & Cost Control | Traces, spans, model routing, semantic caching, drift detection | `llmops/02-observability-and-cost.md` |
| 19 | Production Hardening | Guardrails, circuit breakers, shadow mode, canary deploys, rollback | `llmops/03-production-hardening.md` |

---

## Repository Structure

```
llmops-ai-agents-course/
├── README.md
├── foundations/
│   ├── 01-what-are-ai-agents.md
│   ├── 02-agentic-design-patterns.md
│   ├── 03-multi-agent-orchestration.md
│   ├── 04-llmops-essentials.md
│   └── code-examples/
│       ├── agent_loop.py
│       ├── tool_use_pattern.py
│       ├── rag_pipeline.py
│       ├── orchestrator_worker.py
│       ├── eval_pipeline.py
│       └── trace_logging.py
├── first-agent/
│   ├── 01-design-walkthrough.md
│   ├── 02-simple-rag-agent.md
│   └── 03-adding-evals-and-guardrails.md
├── case-studies/
│   ├── pattern-based/
│   │   ├── 01-simple-rag-agents.md
│   │   ├── 02-conversational-agents.md
│   │   ├── 03-autonomous-action-agents.md
│   │   ├── 04-orchestrator-worker.md
│   │   ├── 05-parallel-agents.md
│   │   ├── 06-sequential-pipeline.md
│   │   ├── 07-hierarchical-agents.md
│   │   └── 08-metacognitive-agents.md
│   └── domain-deep-dives/
│       ├── 01-tech-software.md
│       ├── 02-finance-fintech.md
│       ├── 03-healthcare-pharma.md
│       ├── 04-ecommerce-retail.md
│       ├── 05-legal-compliance.md
│       ├── 06-hr-recruiting.md
│       ├── 07-media-entertainment.md
│       ├── 08-telecom-infrastructure.md
│       ├── 09-government-public-sector.md
│       └── 10-industrial-systems.md
├── llmops/
│   ├── 01-evaluation-frameworks.md
│   └── 02-observability-and-cost.md
│   └── 03-production-hardening.md
└── assets/
    └── diagrams/
```

---

## Case Study Sources

All 85 case studies are sourced from the [ZenML LLMOps Database](https://llmops.zenml.io/) — a curated collection of production LLM and agent system deployments from real companies. Each case study in this repository cites its original source.

---

## How to Use This Repository

**If you are a beginner:** Start at Step 1, read every chapter in order, and run every code example. Do not skip foundations.

**If you are experienced with LLMs but new to agents:** Skim foundations (you may already know some of this), then spend your time on the first-agent walkthrough and the pattern-based case studies.

**If you are building a production agent system right now:** Go straight to the pattern that matches your architecture (Phase 3), then read the domain deep dive for your industry (Phase 4), then read the LLMOps chapters (Phase 5).

**If you want a quick reference:** Each chapter's architecture diagrams and code snippets are designed to be scannable. You can skim the diagrams and code blocks without reading every paragraph.

---

## Prerequisites

- Basic understanding of LLMs (what a prompt is, what an API call looks like)
- Familiarity with Python (for code examples)
- No framework-specific knowledge required — patterns are taught framework-agnostic

---

*Based on 85 curated case studies from the ZenML LLMOps Database (1,522 total entries). Last updated April 2026.*
