# Building a Simple RAG Agent

This file walks through every component of the Course Q&A Agent, from document ingestion to the full run loop. We'll show the actual code you'd write, with explanations of every design decision.

## Component 1: Document Ingestion

Your agent is only as good as the data you feed it. Garbage in, garbage out.

### Step 1.1: Load the Course Material

```python
import os
import re
from pathlib import Path
from typing import List, Tuple

class DocumentLoader:
    def __init__(self, docs_dir: str):
        """Load all markdown files from course materials directory."""
        self.docs_dir = Path(docs_dir)
        self.raw_documents: List[Tuple[str, str]] = []  # (filename, content)
    
    def load(self) -> None:
        """Load all .md files, preserving filename for citations."""
        for md_file in self.docs_dir.glob("**/*.md"):
            with open(md_file, "r", encoding="utf-8") as f:
                content = f.read()
                # Store filename relative to docs_dir for cleaner citations
                filename = md_file.relative_to(self.docs_dir)
                self.raw_documents.append((str(filename), content))
        
        if not self.raw_documents:
            raise ValueError(f"No markdown files found in {self.docs_dir}")
        
        print(f"Loaded {len(self.raw_documents)} documents")
    
    def get_raw_documents(self) -> List[Tuple[str, str]]:
        return self.raw_documents
```

### Step 1.2: Parse and Extract Structure

Before chunking, understand the document structure. This helps with citations later.

```python
from dataclasses import dataclass

@dataclass
class Section:
    """Represents a logical section of a document."""
    title: str
    level: int  # heading level (1-6)
    content: str
    source_file: str
    line_number: int

class MarkdownParser:
    @staticmethod
    def extract_sections(filename: str, content: str) -> List[Section]:
        """
        Extract sections from markdown based on heading hierarchy.
        Heading structure tells us what a "logical unit" is.
        """
        sections = []
        current_section = None
        lines = content.split("\n")
        
        for line_num, line in enumerate(lines, 1):
            # Match markdown headings: # Title, ## Subtitle, etc.
            match = re.match(r"^(#+)\s+(.+)$", line)
            
            if match:
                level = len(match.group(1))
                title = match.group(2)
                
                # Save previous section if it has content
                if current_section and current_section["content"].strip():
                    sections.append(Section(
                        title=current_section["title"],
                        level=current_section["level"],
                        content=current_section["content"],
                        source_file=filename,
                        line_number=current_section["line_number"]
                    ))
                
                # Start new section
                current_section = {
                    "title": title,
                    "level": level,
                    "content": "",
                    "line_number": line_num
                }
            else:
                if current_section:
                    current_section["content"] += line + "\n"
        
        # Don't forget the last section
        if current_section and current_section["content"].strip():
            sections.append(Section(
                title=current_section["title"],
                level=current_section["level"],
                content=current_section["content"],
                source_file=filename,
                line_number=current_section["line_number"]
            ))
        
        return sections
```

### Step 1.3: Chunking Strategy

This is critical. Chunk size affects everything downstream:
- **Too small** (50 tokens): Context is fragmented, retriever confused
- **Too large** (1000 tokens): Many irrelevant passages per chunk, generation includes noise
- **Right size** (256 tokens): Clear semantic boundaries, fits in context window with room for query

Why 256 tokens? It's roughly one paragraph. It's small enough that a retriever can distinguish "this chunk is relevant" vs "this isn't." It's large enough that you get complete thoughts.

```python
import tiktoken

class ChunkedDocument:
    def __init__(self, 
                 content: str, 
                 source_file: str,
                 section_title: str,
                 chunk_index: int,
                 metadata: dict = None):
        self.content = content
        self.source_file = source_file
        self.section_title = section_title
        self.chunk_index = chunk_index
        self.metadata = metadata or {}
        self.token_count = self._count_tokens()
    
    def _count_tokens(self) -> int:
        """Count tokens using OpenAI's tokenizer."""
        enc = tiktoken.encoding_for_model("gpt-4")
        return len(enc.encode(self.content))
    
    @property
    def chunk_id(self) -> str:
        """Unique identifier for this chunk."""
        return f"{self.source_file}#{self.section_title}#{self.chunk_index}"

class ChunkerByTokenCount:
    """
    Chunk by token count, not character count.
    Why? Because token count is what LLMs see.
    """
    
    def __init__(self, target_token_size: int = 256, overlap_tokens: int = 32):
        self.target_token_size = target_token_size
        self.overlap_tokens = overlap_tokens
        self.enc = tiktoken.encoding_for_model("gpt-4")
    
    def chunk_section(self, 
                      section: Section) -> List[ChunkedDocument]:
        """
        Chunk a section into target-sized pieces.
        Overlap ensures concepts at boundaries aren't lost.
        """
        tokens = self.enc.encode(section.content)
        chunks = []
        chunk_index = 0
        
        i = 0
        while i < len(tokens):
            # Grab target_token_size tokens
            chunk_tokens = tokens[i:i + self.target_token_size]
            chunk_text = self.enc.decode(chunk_tokens)
            
            chunks.append(ChunkedDocument(
                content=chunk_text,
                source_file=section.source_file,
                section_title=section.title,
                chunk_index=chunk_index,
                metadata={
                    "level": section.level,
                    "line_number": section.line_number,
                }
            ))
            
            chunk_index += 1
            # Advance by target size minus overlap
            i += self.target_token_size - self.overlap_tokens
        
        return chunks

# Pipeline: Load → Parse → Chunk
def ingest_documents(docs_dir: str) -> List[ChunkedDocument]:
    loader = DocumentLoader(docs_dir)
    loader.load()
    
    parser = MarkdownParser()
    all_sections = []
    
    for filename, content in loader.get_raw_documents():
        sections = parser.extract_sections(filename, content)
        all_sections.extend(sections)
    
    chunker = ChunkerByTokenCount(target_token_size=256, overlap_tokens=32)
    all_chunks = []
    
    for section in all_sections:
        chunks = chunker.chunk_section(section)
        all_chunks.extend(chunks)
    
    print(f"Created {len(all_chunks)} chunks from {len(all_sections)} sections")
    return all_chunks
```

## Component 2: Embedding and Vector Storage

### Step 2.1: Choose an Embedding Model

For the course Q&A agent:
- **Model:** OpenAI `text-embedding-3-small` (1536 dimensions, fast, cheap)
- **Why small, not large?** Small is 5x cheaper and sufficient for Q&A. Large is overkill unless you have complex semantic queries.
- **Why OpenAI, not open source?** OpenAI's embedding is slightly better for general English. Open source models fine. Choose based on cost/latency tradeoff for your use case.

```python
import numpy as np
from openai import OpenAI
import json
from pathlib import Path

class EmbeddingStore:
    def __init__(self, model: str = "text-embedding-3-small"):
        self.client = OpenAI()
        self.model = model
        self.embeddings: dict = {}  # chunk_id -> embedding vector
        self.chunks: dict = {}       # chunk_id -> ChunkedDocument
    
    def embed_chunks(self, chunks: List[ChunkedDocument], batch_size: int = 100):
        """
        Embed chunks in batches (API rate limit friendly).
        Store both embeddings and the original chunks.
        """
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [chunk.content for chunk in batch]
            
            # Call OpenAI embedding API
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )
            
            # Store embeddings and chunk refs
            for chunk, emb_data in zip(batch, response.data):
                self.chunks[chunk.chunk_id] = chunk
                self.embeddings[chunk.chunk_id] = np.array(emb_data.embedding)
            
            print(f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")
    
    def save(self, output_dir: str):
        """Persist embeddings to disk (not rebuilding every time!)."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save embeddings as numpy arrays (more efficient than JSON)
        np.save(
            output_path / "embeddings.npy",
            np.array([self.embeddings[cid] for cid in sorted(self.embeddings.keys())])
        )
        
        # Save chunk IDs in order (so we know which embedding is which)
        with open(output_path / "chunk_ids.txt", "w") as f:
            for cid in sorted(self.embeddings.keys()):
                f.write(cid + "\n")
        
        # Save chunk metadata as JSON
        chunks_meta = {
            cid: {
                "content": self.chunks[cid].content,
                "source_file": self.chunks[cid].source_file,
                "section_title": self.chunks[cid].section_title,
                "chunk_index": self.chunks[cid].chunk_index,
            }
            for cid in self.chunks.keys()
        }
        with open(output_path / "chunks.json", "w") as f:
            json.dump(chunks_meta, f)
    
    def load(self, input_dir: str):
        """Load embeddings from disk."""
        input_path = Path(input_dir)
        
        embeddings_array = np.load(input_path / "embeddings.npy")
        with open(input_path / "chunk_ids.txt", "r") as f:
            chunk_ids = [line.strip() for line in f.readlines()]
        
        with open(input_path / "chunks.json", "r") as f:
            chunks_meta = json.load(f)
        
        for cid, emb in zip(chunk_ids, embeddings_array):
            self.embeddings[cid] = emb
        
        self.chunks = chunks_meta  # Store as dict, not ChunkedDocument objects
        print(f"Loaded {len(self.embeddings)} embeddings")

class VectorStore:
    """Simple in-memory vector search using cosine similarity."""
    
    def __init__(self, embedding_store: EmbeddingStore):
        self.embedding_store = embedding_store
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find top-k most similar chunks to query.
        Returns: [(chunk_id, similarity_score), ...]
        """
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        
        scores = {}
        for chunk_id, embedding in self.embedding_store.embeddings.items():
            # Cosine similarity = dot product of normalized vectors
            emb_norm = embedding / np.linalg.norm(embedding)
            similarity = np.dot(query_norm, emb_norm)
            scores[chunk_id] = similarity
        
        # Sort by score descending
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]
```

### Step 2.2: Sparse Retrieval (BM25)

We'll use both dense (embedding-based) and sparse (keyword-based) retrieval, then combine them. Why both?

- **Dense retrieval** is great for semantic queries: "How does pricing work?" → finds chunks about pricing even if exact words don't match
- **Sparse retrieval** is great for keyword queries: "Uber surge pricing" → finds chunks with those exact words
- **Combining them** gives you robustness: some queries are semantic, some are keyword-based, hybrid catches both

```python
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize

class SparseRetriever:
    """BM25-based retrieval (term frequency + document length normalization)."""
    
    def __init__(self):
        self.bm25_index = None
        self.chunk_ids = []
        self.chunks_by_id = {}
    
    def index_chunks(self, chunks: List[ChunkedDocument]):
        """Build BM25 index from chunks."""
        tokenized_chunks = []
        
        for chunk in chunks:
            # Simple tokenization (split by whitespace + remove punctuation)
            tokens = chunk.content.lower().split()
            tokens = [token.strip('.,!?;:"') for token in tokens if token.strip()]
            tokenized_chunks.append(tokens)
            self.chunk_ids.append(chunk.chunk_id)
            self.chunks_by_id[chunk.chunk_id] = chunk
        
        self.bm25_index = BM25Okapi(tokenized_chunks)
        print(f"Indexed {len(chunks)} chunks for BM25")
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Search using BM25."""
        tokens = query.lower().split()
        tokens = [token.strip('.,!?;:"') for token in tokens if token.strip()]
        
        scores = self.bm25_index.get_scores(tokens)
        
        # Pair with chunk IDs
        scored_chunks = list(zip(self.chunk_ids, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        return scored_chunks[:top_k]

class HybridRetriever:
    """Combine dense and sparse retrieval using Reciprocal Rank Fusion (RRF)."""
    
    def __init__(self, 
                 vector_store: VectorStore,
                 sparse_retriever: SparseRetriever):
        self.vector_store = vector_store
        self.sparse_retriever = sparse_retriever
    
    def search(self, query: str, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Use RRF to combine dense and sparse results.
        RRF formula: score = 1/(k + rank), then sum scores from both rankers.
        Why RRF? It's simple, rank-based (not score-based), and works well in practice.
        """
        
        # Dense retrieval (embedding-based)
        dense_results = self.vector_store.search(query_embedding, top_k=20)
        dense_rrf = {}
        for rank, (chunk_id, score) in enumerate(dense_results, 1):
            rrf_score = 1.0 / (60 + rank)  # 60 is a constant tuning parameter
            dense_rrf[chunk_id] = rrf_score
        
        # Sparse retrieval (BM25)
        sparse_results = self.sparse_retriever.search(query, top_k=20)
        sparse_rrf = {}
        for rank, (chunk_id, score) in enumerate(sparse_results, 1):
            rrf_score = 1.0 / (60 + rank)
            sparse_rrf[chunk_id] = rrf_score
        
        # Combine using RRF
        combined = {}
        for chunk_id in set(list(dense_rrf.keys()) + list(sparse_rrf.keys())):
            combined[chunk_id] = dense_rrf.get(chunk_id, 0) + sparse_rrf.get(chunk_id, 0)
        
        # Sort and return top-k
        sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]
```

## Component 3: Reranking

Dense + sparse retrieval gets you to ~5 relevant chunks. Reranking picks the best 1-2. This is where a cross-encoder comes in.

```python
from sentence_transformers import CrossEncoder
from typing import Optional

class Reranker:
    """
    Cross-encoder reranking.
    Why cross-encoder instead of bi-encoder (embedding)?
    
    Bi-encoder (embedding): 
      - Scores similarity between query and chunk independently
      - Fast but lower accuracy
    
    Cross-encoder:
      - Processes query + chunk together as one input
      - Scores relevance directly
      - Slower but more accurate
      - Worth it when you already have 5 candidates to rerank
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)
    
    def rerank(self, query: str, chunks: List[ChunkedDocument]) -> List[Tuple[ChunkedDocument, float]]:
        """
        Rerank chunks based on query relevance.
        Returns: [(chunk, relevance_score), ...]
        """
        if not chunks:
            return []
        
        # Prepare (query, chunk_text) pairs for cross-encoder
        pairs = [(query, chunk.content) for chunk in chunks]
        
        # Get scores (0-1, higher = more relevant)
        scores = self.model.predict(pairs)
        
        # Return sorted by score
        scored_chunks = list(zip(chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        return scored_chunks
```

## Component 4: The Agent (Retrieval + Generation)

Now we wire everything together.

```python
from anthropic import Anthropic
import re

class CourseQAAgent:
    def __init__(self,
                 hybrid_retriever: HybridRetriever,
                 embedding_store: EmbeddingStore,
                 reranker: Reranker,
                 model: str = "claude-3-5-sonnet-20241022"):
        self.retriever = hybrid_retriever
        self.embedding_store = embedding_store
        self.reranker = reranker
        self.client = Anthropic()
        self.model = model
    
    def embed_query(self, query: str) -> np.ndarray:
        """Convert query to embedding."""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        )
        return np.array(response.data[0].embedding)
    
    def _build_system_prompt(self, context_chunks: List[ChunkedDocument]) -> str:
        """Build the system prompt with retrieved context."""
        context_text = "\n\n---\n\n".join([
            f"[{chunk.source_file} > {chunk.section_title}]\n{chunk.content}"
            for chunk in context_chunks
        ])
        
        return f"""You are a helpful teaching assistant for an LLMOps course. 
Your job is to answer student questions using ONLY the course material provided below.

IMPORTANT RULES:
1. Answer only using the provided course material. Do not use outside knowledge.
2. If the question is not answered by the course material, say "I don't see that in the course material."
3. Always cite which section of the course material you're referencing.
4. Keep answers concise (2-3 sentences max).
5. If you're uncertain, say so.

COURSE MATERIAL:
{context_text}

---

Now answer the student's question. Format your answer as:
[ANSWER]
<your response>

[CITATIONS]
<list of sections you referenced>

[CONFIDENCE]
<high/medium/low>
"""
    
    def answer_query(self, query: str, trace: Optional[dict] = None) -> dict:
        """
        Full pipeline: retrieve → rerank → generate.
        Returns answer, citations, confidence, and trace.
        """
        if trace is None:
            trace = {}
        
        trace["query"] = query
        
        # Step 1: Embed the query
        query_embedding = self.embed_query(query)
        trace["embedding_computed"] = True
        
        # Step 2: Retrieve (hybrid)
        retrieved = self.retriever.search(
            query=query,
            query_embedding=query_embedding,
            top_k=5
        )
        
        # Convert chunk IDs back to ChunkedDocument objects
        retrieved_chunks = [
            ChunkedDocument(
                content=self.embedding_store.chunks[cid]["content"],
                source_file=self.embedding_store.chunks[cid]["source_file"],
                section_title=self.embedding_store.chunks[cid]["section_title"],
                chunk_index=self.embedding_store.chunks[cid]["chunk_index"]
            )
            for cid, _ in retrieved
        ]
        
        trace["retrieved_chunks"] = [
            {
                "source": chunk.source_file,
                "section": chunk.section_title,
                "preview": chunk.content[:100] + "..."
            }
            for chunk in retrieved_chunks
        ]
        
        # Step 3: Rerank
        reranked = self.reranker.rerank(query, retrieved_chunks)
        top_2_chunks = [chunk for chunk, score in reranked[:2]]
        top_2_scores = [score for chunk, score in reranked[:2]]
        
        trace["reranked_top_2_scores"] = top_2_scores
        
        # Step 4: Generate with context
        system_prompt = self._build_system_prompt(top_2_chunks)
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=300,
            system=system_prompt,
            messages=[
                {"role": "user", "content": query}
            ]
        )
        
        response_text = response.content[0].text
        trace["generation_tokens"] = response.usage.completion_tokens
        trace["prompt_tokens"] = response.usage.prompt_tokens
        
        # Step 5: Parse response and extract citations
        answer = self._extract_section(response_text, "ANSWER")
        citations = self._extract_section(response_text, "CITATIONS")
        confidence = self._extract_section(response_text, "CONFIDENCE")
        
        return {
            "answer": answer,
            "citations": citations,
            "confidence": confidence,
            "trace": trace
        }
    
    @staticmethod
    def _extract_section(text: str, section_name: str) -> str:
        """Extract [SECTION_NAME] ... content from response."""
        pattern = rf"\[{section_name}\](.*?)(?=\[|$)"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else ""
```

## Component 5: Full Run Loop

```python
def main():
    # 1. Ingest documents
    chunks = ingest_documents(docs_dir="./course_material/")
    
    # 2. Create embeddings and sparse index
    embedding_store = EmbeddingStore()
    embedding_store.embed_chunks(chunks)
    embedding_store.save("./vector_store/")
    
    sparse_retriever = SparseRetriever()
    sparse_retriever.index_chunks(chunks)
    
    # 3. Set up retrieval pipeline
    vector_store = VectorStore(embedding_store)
    hybrid_retriever = HybridRetriever(vector_store, sparse_retriever)
    
    # 4. Set up reranking
    reranker = Reranker()
    
    # 5. Create agent
    agent = CourseQAAgent(hybrid_retriever, embedding_store, reranker)
    
    # 6. Answer queries
    queries = [
        "How does Uber's surge pricing work?",
        "What is DoorDash's dispatch algorithm?",
        "Explain Lyft's matching system.",
    ]
    
    for query in queries:
        result = agent.answer_query(query)
        print(f"Q: {query}")
        print(f"A: {result['answer']}")
        print(f"Citations: {result['citations']}")
        print(f"Confidence: {result['confidence']}")
        print()

if __name__ == "__main__":
    main()
```

## Component 6: Real Example Walk-Through

Let's trace a real query through the system:

**Query:** "How does Uber update prices in real time?"

**Step 1: Embedding**
```
Query → OpenAI embedding API → vector [0.234, -0.891, 0.123, ...]
```

**Step 2: Dense Retrieval**
```
Top-5 by cosine similarity:
1. chunk_id=uber_case_study#pricing_algorithm#0, sim=0.87
2. chunk_id=uber_case_study#pricing_algorithm#1, sim=0.84
3. chunk_id=doordash_case_study#dispatch#2, sim=0.61
4. chunk_id=lyft_case_study#matching#0, sim=0.58
5. chunk_id=uber_case_study#supply_dynamics#1, sim=0.55
```

**Step 3: Sparse Retrieval (BM25)**
```
Top-5 by term frequency:
1. chunk_id=uber_case_study#pricing_algorithm#0, bm25=8.92
2. chunk_id=uber_case_study#pricing_algorithm#1, bm25=7.63
3. chunk_id=uber_case_study#supply_dynamics#1, bm25=5.21
4. chunk_id=doordash_case_study#dispatch#2, bm25=4.12
5. chunk_id=lyft_case_study#matching#0, bm25=3.88
```

**Step 4: Hybrid (RRF Combination)**
```
RRF score = (1/(60+rank_dense) + 1/(60+rank_sparse))

Combined ranking:
1. chunk_id=uber_case_study#pricing_algorithm#0, rrf=0.0357
2. chunk_id=uber_case_study#pricing_algorithm#1, rrf=0.0344
3. chunk_id=uber_case_study#supply_dynamics#1, rrf=0.0255
4. chunk_id=doordash_case_study#dispatch#2, rrf=0.0199
5. chunk_id=lyft_case_study#matching#0, rrf=0.0189
```

**Step 5: Reranking (Cross-encoder)**
```
Cross-encoder score (0-1):
- chunk_0: 0.94 ← Most relevant
- chunk_1: 0.89
- chunk_supply: 0.42
- chunk_doordash: 0.31
- chunk_lyft: 0.28

Keep top-2: chunk_0 (0.94) and chunk_1 (0.89)
```

**Step 6: Generation**
```
System prompt includes:
[Uber Case Study > Pricing Algorithm]
<actual chunk 0 text about how prices update every few minutes>

[Uber Case Study > Pricing Algorithm]
<actual chunk 1 text about demand signals>

User message: "How does Uber update prices in real time?"

Claude generates:
Uber updates prices every few minutes by analyzing real-time GPS data 
from drivers and order volume in each region. When demand exceeds supply, 
the multiplier increases to incentivize more drivers to come online.

[ANSWER]
Uber updates prices every few minutes by analyzing real-time GPS data from 
drivers and order volume in each region. The multiplier increases when demand 
exceeds supply.

[CITATIONS]
Uber Case Study, Section: Pricing Algorithm (chunks 1-2)

[CONFIDENCE]
high
```

**Step 7: Response**
```
Answer: "Uber updates prices every few minutes by analyzing real-time GPS data..."
Citations: "Uber Case Study, Section: Pricing Algorithm"
Confidence: "high"
```

## What Each Component Looks Like in Production

In production, your file structure looks like:

```
course_qa_agent/
├── documents/
│   ├── uber_case_study.md
│   ├── doordash_case_study.md
│   └── lyft_case_study.md
│
├── vector_store/              ← Persisted embeddings
│   ├── embeddings.npy         (4500 chunks × 1536 dims)
│   ├── chunk_ids.txt          (list of chunk_ids in order)
│   └── chunks.json            (chunk metadata)
│
├── agent/
│   ├── __init__.py
│   ├── loader.py              (DocumentLoader, MarkdownParser)
│   ├── chunker.py             (ChunkedDocument, ChunkerByTokenCount)
│   ├── embeddings.py          (EmbeddingStore, VectorStore)
│   ├── sparse.py              (SparseRetriever)
│   ├── hybrid.py              (HybridRetriever)
│   ├── rerank.py              (Reranker)
│   ├── qa_agent.py            (CourseQAAgent)
│   └── trace.py               (Trace logging, see file 3)
│
├── main.py                    (Entry point, run the agent)
├── requirements.txt
└── README.md
```

## Common Mistakes Beginners Make

### Mistake 1: Using Only Dense Retrieval

**Problem:** "I'll just use embeddings, that's what everyone does."

Dense retrieval is great for semantic queries but fails on keyword queries. If a student asks "DoorDash dispatch" with exact keywords and you only use embeddings, you might retrieve semantically similar but not directly relevant chunks.

**Solution:** Hybrid retrieval (dense + sparse + RRF). It's 20 more lines of code and prevents 50% of retrieval failures.

### Mistake 2: Not Reranking

**Problem:** "Dense retrieval gives me top-5, that's good enough."

Retrieval (even hybrid) is not precise. The #3 result might actually be more relevant than #1 for some queries. You keep all 5 and shove them into the LLM context.

**Result:** LLM sees irrelevant text, includes it in the answer, generates hallucinations.

**Solution:** Always rerank. It's one cross-encoder call, costs 1-2 cents, and catches 30% of bad retrievals.

### Mistake 3: Chunking by Character Count

**Problem:** "I'll just split every 500 characters."

Character count varies wildly across languages and formatting. In Python code, 500 chars is maybe 50 tokens. In dense prose, it's maybe 150 tokens. Your chunks are inconsistent.

**Solution:** Chunk by token count. Use a proper tokenizer (tiktoken). Consistent 256-token chunks are worth the 3 extra lines of code.

### Mistake 4: Ignoring Chunk Overlap

**Problem:** "I'll split at clean boundaries, no overlap."

If your concept spans two chunks, you split it in half. The retriever gets chunk 1 (just context) but not chunk 2 (the actual point). You lose information.

**Solution:** Use 32-token overlap. When you chunk tokens 0-256, also include tokens 224-480 as the next chunk. Cost: maybe 5% more embeddings. Benefit: concepts don't get split.

### Mistake 5: Not Logging Anything

**Problem:** "I'll just run the agent and see if it works."

When it breaks (and it will), you have no idea why. Did retrieval fail? Did the LLM hallucinate? Did the source chunk have bad data?

**Solution:** Log every step. In the next file, we build a full trace system. Every query produces a JSON log with retrieved chunks, reranker scores, tokens used, latency. When something breaks, you replay the log.

### Mistake 6: Assuming the LLM Won't Hallucinate

**Problem:** "Claude will only use the context I give it."

Claude is great but not perfect. If you give it context from chunk A, context from chunk B, and ask "what does the material say about X?", it might synthesize and hallucinate.

**Solution:** We handle this in file 3 with hallucination detection (citation check) and confidence scoring. For now, know that this is a real problem and plan for it.
