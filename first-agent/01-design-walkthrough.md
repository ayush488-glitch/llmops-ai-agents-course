# Designing Your First Agent

## Start With the Job, Not the Framework

The biggest mistake engineers make when building their first agent is picking a framework first and shoehorning a problem into it. You see LangChain docs, or you hear about ReAct or tool-calling, and you think "I should build that." Then you end up with a system that's over-engineered, fragile, and solves the wrong problem.

Start here instead: **What is the job the user is actually asking the agent to do?**

The job is not "use Claude to answer questions." The job is something specific: "Help course students understand LLMOps case studies without having to re-read the entire textbook" or "Route support tickets to the right team" or "Execute database migrations safely." Everything else — the architecture, the tools, the guardrails, the evals — flows from that.

## Step 1: Define the Job To Be Done (JTBD)

Write it in plain English. Be specific about:
- Who is using the agent?
- What are they trying to accomplish?
- What would success look like?
- What does failure cost them?

**Good JTBD:** "A student asks a question about how Uber's ML system handles driver pricing. The agent retrieves the relevant case study section, identifies that the question is about the pricing algorithm, and returns a concise answer with citations. The student doesn't have to search through 10 pages of text."

**Bad JTBD:** "Build an LLM agent that answers questions."

**Bad JTBD:** "Create a RAG system." (This is a technology choice, not a job.)

For this walkthrough, we'll use the **Course Q&A Agent**:

> Students in the LLMOps course have questions about specific topics covered in the case studies (Uber's ML system, DoorDash's dispatch algorithm, etc.). They want fast, accurate answers pulled directly from the course material, with citations so they can verify the answer. The agent should refuse to answer questions outside the course scope. Success is: relevant answer in under 3 seconds, with citations. Failure is: hallucinated answers, answers to out-of-scope questions, or inability to cite sources.

## Step 2: Define the Environment

What can your agent observe? What can it do? What is it forbidden from doing?

This is the real constraint surface. You'll write your agent code dozens of times. Your environment definition should almost never change.

For the Course Q&A Agent:

```
OBSERVATIONS:
- Student question (text, max 500 chars)
- Course material (markdown files, ~200KB total)
  - Uber case study: pricing, driver ML, surge dynamics
  - DoorDash case study: dispatch algorithm, ML ranking
  - Lyft case study: matching and supply prediction
- Query metadata (timestamp, student ID if available)

ACTIONS:
- Retrieve relevant sections from course material
- Rank/rerank retrieved sections
- Generate response text
- Emit citation (which page, which section)
- Return confidence score (0-1)

FORBIDDEN:
- No external API calls (we're not Googling)
- No making assumptions about real-time data
- No creative extrapolation beyond what's in the course
- No multi-turn stateful conversation (each query is independent)
- No tool use / function calling (first agent, keep it simple)
```

This is not a design spec yet. This is a constraint surface. It says: "Given these inputs and these capabilities, design an agent."

## Step 3: Choose the Agent Type

There are three main patterns for first agents:

### Pattern 1: Single-Agent RAG (What We're Building)
- Retrieves context from a fixed knowledge base
- Generates a response using that context
- No tool use, no planning, no looping
- Use when: knowledge base is relatively static and complete

### Pattern 2: Conversational Router
- Maintains conversation history
- Routes to different handlers based on intent
- Each handler is specialized (like a fallback tree)
- Use when: you need multi-turn state and different response modes

### Pattern 3: Narrow Action Agent
- Can call 1-3 tools in sequence
- Sees the result of each tool call
- Makes a decision about the next step
- Use when: the job requires simple branching logic

For the Course Q&A Agent, **Pattern 1 (Single-Agent RAG)** is the right choice:
- The knowledge base is static (course material doesn't change)
- Each question is independent (no state across queries)
- We don't need planning or tool branching
- We need speed (retrieve + generate, done)

## Step 4: Architecture Sketch

Before writing code, draw it:

```
┌─────────────────────────────────────────────────────────────────────┐
│                         COURSE Q&A AGENT                            │
└─────────────────────────────────────────────────────────────────────┘

                            STUDENT QUERY
                                 │
                                 ▼
                    ┌──────────────────────┐
                    │  INPUT VALIDATION    │
                    │  - Length check      │
                    │  - Toxicity filter   │
                    │  - Scope filter      │
                    └──────────────────────┘
                                 │
                                 ▼
                    ┌──────────────────────┐
                    │  RETRIEVAL LAYER     │
                    │  - BM25 (sparse)     │
                    │  - Dense (embedding) │
                    │  - Hybrid RRF        │
                    │  - Top-K = 5         │
                    └──────────────────────┘
                                 │
                                 ▼
                    ┌──────────────────────┐
                    │  RERANKING LAYER     │
                    │  - Cross-encoder     │
                    │  - Filter by score   │
                    │  - Keep top-2        │
                    └──────────────────────┘
                                 │
                                 ▼
                    ┌──────────────────────┐
                    │  GENERATION LAYER    │
                    │  - System prompt     │
                    │  - Context + query   │
                    │  - Generate response │
                    └──────────────────────┘
                                 │
                                 ▼
                    ┌──────────────────────┐
                    │  OUTPUT LAYER        │
                    │  - Citation check    │
                    │  - Confidence score  │
                    │  - Format response   │
                    └──────────────────────┘
                                 │
                                 ▼
                           RESPONSE + CITATIONS
```

Data flow:

```
Knowledge Base (Course Material)
    ├─ Split into chunks (256 tokens)
    ├─ Create dense embeddings (OpenAI text-embedding-3-small)
    ├─ Create sparse (BM25) index
    └─ Store in: {vector_db + BM25_index}
        
Query Pipeline:
    1. Sparse retrieval (BM25) → top-k=10 chunks
    2. Dense retrieval (vector sim) → top-k=10 chunks
    3. Reciprocal Rank Fusion → top-5 unique chunks
    4. Rerank with cross-encoder → top-2 chunks
    5. Inject into prompt context
    6. Generate response with Claude
    7. Extract citations from retrieved chunks
    8. Score confidence based on reranker scores
```

## Step 5: Define the Tool Schema

"Tools" in this context means the retriever interface. What does your agent ask the retriever for, and what does it get back?

```python
# What the agent needs to request
class RetrieverQuery:
    question: str          # The student's question
    top_k: int = 5        # How many chunks to return
    min_score: float = 0.3  # Confidence threshold

# What the retriever returns
class RetrievedChunk:
    content: str           # The actual text
    source: str            # Which case study (uber, doordash, lyft)
    section: str           # Which section within the case study
    relevance_score: float # 0-1, higher is more relevant
    chunk_id: str         # For linking back to source

class RetrieverResult:
    chunks: List[RetrievedChunk]
    query_embedding: np.ndarray  # For debugging
    retrieval_time_ms: float
    total_candidates: int  # How many chunks we scored

# What the agent generates
class AgentResponse:
    answer: str                      # The actual answer text
    citations: List[CitationRef]     # Sources
    confidence: float                # 0-1
    fallback_triggered: bool         # Did we hit "I don't know"?
    reasoning_trace: Dict[str, Any]  # For debugging
```

## Step 6: Define the Memory Strategy

For a single-query agent like the Course Q&A system, memory is simple:

- **No conversation history** (each query is independent)
- **No user context** (we don't remember past students)
- **No state** (no "currently helping with topic X")

But we DO want:
- **Trace logging** (what retrieval scored what)
- **Observation logging** (timestamps, query length, etc.)
- **Error logging** (when fallback triggered, why)

```python
class QueryTrace:
    query_id: str
    timestamp: datetime
    student_id: Optional[str]
    
    # Retrieval step
    retrieved_chunks: List[RetrievedChunk]
    retrieval_scores: Dict[str, float]  # chunk_id -> relevance score
    
    # Reranking step
    reranked_chunks: List[RetrievedChunk]
    reranking_scores: Dict[str, float]  # chunk_id -> reranker score
    
    # Generation step
    prompt_tokens: int
    completion_tokens: int
    model: str
    latency_ms: float
    
    # Output step
    response: str
    citations: List[CitationRef]
    confidence: float
    fallback_used: bool
    
    # Metadata
    input_length: int
    output_length: int
    total_latency_ms: float
```

Store this in a JSON log or database. Every single query. When something goes wrong, you replay it.

## Step 7: Define Failure Modes

What can go wrong? Write them down. Rank them by:
1. Likelihood (how often)
2. Cost (how bad when it happens)
3. Detectability (can we catch it?)

For the Course Q&A Agent:

| Failure Mode | Likelihood | Cost | Detectability | Example |
|---|---|---|---|---|
| Hallucinated answer | Low | Very High | Medium | Agent says "Uber uses algorithm X" but course doesn't mention it |
| Out-of-scope answer | Low | High | High | Student asks "What's Uber's real pricing?" and agent answers from web knowledge, not course |
| Missing citation | Medium | High | Very High | Agent answers correctly but can't cite the source |
| Empty retrieval | Low | Medium | Very High | No chunks match the query (student asked something not in course) |
| Slow retrieval | Low | Medium | Very High | Retrieval takes >2 seconds (probably BM25 index corrupt) |
| Wrong case study | Medium | Medium | High | Student asks about Uber, gets DoorDash answer |
| Broken chunk | Low | Medium | Very High | Retrieved text is corrupted, incomplete, or out of order |

**How to detect each:**
- Hallucination: LLM-as-judge + human spot-checks
- Out-of-scope: LLM-as-judge + input filtering
- Missing citation: Regex on output
- Empty retrieval: Log the query
- Slow retrieval: Latency tracking
- Wrong case study: Check chunk source against query intent
- Broken chunk: Validation during ingestion

## Step 8: Define the Evaluation Plan

You will measure your agent on three levels:

### Level 1: Component evals (does each piece work?)
- **Retriever recall:** "For queries we care about, does the correct chunk appear in top-5?"
- **Reranker accuracy:** "Does the cross-encoder rank the right chunk first?"
- **Generation quality:** "Is the response grammatically correct and complete?"

### Level 2: Unit evals (does each step produce sane output?)
- **Response has citation:** Every answer includes source reference
- **Citation is correct:** The cited section actually contains the content
- **Confidence reflects reality:** High-confidence answers are more accurate than low-confidence ones

### Level 3: End-to-end eval (does the whole thing work?)
- **Golden dataset:** 10-20 curated queries with known good answers
- **Accuracy:** Does agent output match expected answer?
- **Latency:** Under 3 seconds?
- **Cost:** Reasonable token usage?

We'll build all three in the next files. For now, just commit to doing them.

## Minimum Viable Agent Checklist

Before you write production code, you have everything on this list:

- [ ] JTBD written in one paragraph
- [ ] Environment defined (observations, actions, forbidden)
- [ ] Agent type chosen (and rationale)
- [ ] Architecture diagram (ASCII acceptable)
- [ ] Tool schema defined (input/output types)
- [ ] Memory strategy written (what we log, how we store it)
- [ ] Failure modes listed (likelihood, cost, detection method)
- [ ] Evaluation plan sketched (L1, L2, L3 evals)
- [ ] Golden dataset started (at least 5 example queries)
- [ ] Team agreement on definition of success (what does "working" mean?)

If you're missing any of these, you will rewrite the agent 3x. If you have all of these, you might only rewrite it once.

## Running Example: The Course Q&A Agent

Throughout the next two files, we build this agent from scratch. Here's what it looks like in action:

**Input:**
```
Student: "How does Uber's surge pricing work?"
```

**Agent thinks:**
```
1. Retrieve chunks about Uber pricing
2. Rerank to find most relevant
3. Inject into prompt: "Here's our course material on Uber pricing: [chunk]"
4. Generate response
5. Find citation: "See Uber case study, section 3.2"
6. Compute confidence: 0.92
```

**Output:**
```
Uber's surge pricing dynamically adjusts fares based on real-time supply and demand. 
When supply is low relative to demand, the multiplier increases, which incentivizes 
more drivers to come online. The algorithm updates every few minutes based on GPS data 
from active drivers and order volume in each region.

[Citation: Uber Case Study, Section 3.2: "Dynamic Pricing Strategy"]
[Confidence: 0.92]
```

**What We'll Build:**
1. **File 2:** The agent itself (retrieval → reranking → generation)
2. **File 3:** Evals and guardrails (making sure it doesn't hallucinate, goes out of scope, etc.)

The goal is not a perfect system. The goal is a system you understand completely, that you can debug when it breaks, and that you can iterate on based on real user feedback.
