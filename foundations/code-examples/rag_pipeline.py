"""
RAG (Retrieval-Augmented Generation) Pipeline Demonstration

This module demonstrates a minimal RAG pipeline with in-memory storage:
1. Chunk text into passages
2. Compute embeddings (using simple random vectors as placeholder)
3. Store in memory
4. Retrieve relevant passages via similarity search
5. Generate answer using retrieved context

In production, you'd use:
- Real embeddings (OpenAI's text-embedding-3, Sentence Transformers, etc.)
- Vector databases (Pinecone, Weaviate, Milvus, Qdrant, etc.)
- Actual LLM for generation (GPT-4, Claude, Llama, etc.)

How to run:
    python rag_pipeline.py

Expected output:
    A RAG pipeline retrieving relevant documents and generating an answer with context.
"""

import math
import random
from dataclasses import dataclass
from typing import Optional


@dataclass
class Passage:
    """A chunk of text with an embedding."""
    id: str
    text: str
    embedding: list[float]


class SimpleEmbedder:
    """
    Placeholder embedder using random vectors.
    In production, replace with real embeddings (e.g., SentenceTransformer, OpenAI API).
    """

    def __init__(self, dimension: int = 256, seed: Optional[int] = None):
        self.dimension = dimension
        if seed is not None:
            random.seed(seed)

    def embed(self, text: str) -> list[float]:
        """Generate a random embedding for text (deterministic by text hash)."""
        # For demo: use text hash to generate deterministic random vector
        seed = hash(text) % (2**31)
        rng = random.Random(seed)
        return [rng.gauss(0, 1) for _ in range(self.dimension)]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts."""
        return [self.embed(text) for text in texts]


class VectorStore:
    """In-memory vector store with cosine similarity search."""

    def __init__(self):
        self.passages: dict[str, Passage] = {}

    def add(self, passage: Passage) -> None:
        """Add a passage to the store."""
        self.passages[passage.id] = passage

    def add_batch(self, passages: list[Passage]) -> None:
        """Add multiple passages."""
        for passage in passages:
            self.add(passage)

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        mag_a = math.sqrt(sum(a * a for a in vec_a))
        mag_b = math.sqrt(sum(b * b for b in vec_b))

        if mag_a == 0 or mag_b == 0:
            return 0.0

        return dot_product / (mag_a * mag_b)

    def search(self, query_embedding: list[float], k: int = 3) -> list[Passage]:
        """Retrieve top-k most similar passages."""
        scored = []
        for passage in self.passages.values():
            score = self.cosine_similarity(query_embedding, passage.embedding)
            scored.append((score, passage))

        # Sort by score descending and return top k
        scored.sort(key=lambda x: x[0], reverse=True)
        return [passage for _, passage in scored[:k]]


class RAGPipeline:
    """End-to-end RAG pipeline."""

    def __init__(self, embedder: SimpleEmbedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def chunk_text(self, text: str, chunk_size: int = 100) -> list[str]:
        """Split text into roughly equal-sized chunks."""
        sentences = text.split(". ")
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) < chunk_size:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def ingest(self, documents: list[str]) -> None:
        """Ingest documents into the RAG pipeline."""
        print("Ingesting documents...")
        all_passages = []

        for doc_idx, doc in enumerate(documents):
            chunks = self.chunk_text(doc)
            print(f"  Document {doc_idx + 1}: {len(chunks)} chunks")

            for chunk_idx, chunk_text in enumerate(chunks):
                passage_id = f"doc_{doc_idx}_chunk_{chunk_idx}"
                embedding = self.embedder.embed(chunk_text)
                passage = Passage(
                    id=passage_id,
                    text=chunk_text,
                    embedding=embedding
                )
                all_passages.append(passage)

        self.vector_store.add_batch(all_passages)
        print(f"Total passages in store: {len(self.vector_store.passages)}")

    def retrieve(self, query: str, k: int = 3) -> list[Passage]:
        """Retrieve relevant passages for a query."""
        query_embedding = self.embedder.embed(query)
        results = self.vector_store.search(query_embedding, k=k)
        return results

    def generate(self, query: str, context_passages: list[Passage]) -> str:
        """
        Generate an answer using retrieved context.
        In production, call an actual LLM here.
        """
        # Simple mock generation: concatenate context and query
        context_text = "\n".join([
            f"[{p.id}] {p.text}" for p in context_passages
        ])

        answer = f"""
Based on the following context:

{context_text}

Answer to query "{query}":
The information provided discusses various topics related to your query.
Refer to the cited passages above for specific details.
"""
        return answer.strip()

    def query(self, query: str, k: int = 3) -> dict:
        """Full RAG pipeline: retrieve then generate."""
        print(f"\nQuery: '{query}'")

        # Retrieve
        print(f"Retrieving top {k} passages...")
        passages = self.retrieve(query, k=k)

        print(f"Retrieved passages:")
        for i, passage in enumerate(passages, 1):
            print(f"  {i}. [{passage.id}] {passage.text[:80]}...")

        # Generate
        print("Generating answer...")
        answer = self.generate(query, passages)

        return {
            "query": query,
            "retrieved_passages": [(p.id, p.text) for p in passages],
            "answer": answer
        }


def main():
    """Demonstrate the RAG pipeline."""
    print("RAG Pipeline Demonstration")
    print("=" * 70)

    # Sample documents
    documents = [
        """
        Artificial Intelligence is transforming how we work and live.
        Machine learning algorithms can learn patterns from data.
        Deep learning uses neural networks with multiple layers.
        Natural language processing helps computers understand human language.
        """,
        """
        Cloud computing provides on-demand access to computing resources.
        Microservices architecture breaks applications into smaller, independent services.
        Kubernetes is an orchestration platform for containerized applications.
        DevOps practices integrate development and operations teams.
        """,
        """
        Quantum computing leverages quantum mechanics for computation.
        Qubits can exist in superposition, enabling parallel processing.
        Quantum entanglement is a key property used in quantum algorithms.
        Current quantum computers are in early stages of development.
        """
    ]

    # Initialize pipeline
    embedder = SimpleEmbedder(dimension=128, seed=42)
    vector_store = VectorStore()
    pipeline = RAGPipeline(embedder, vector_store)

    # Ingest documents
    print("\nStep 1: Ingest Documents")
    print("-" * 70)
    pipeline.ingest(documents)

    # Run queries
    print("\n" + "=" * 70)
    print("Step 2: Query the RAG Pipeline")
    print("=" * 70)

    queries = [
        "How does machine learning work?",
        "What is Kubernetes?",
        "Tell me about quantum computing",
    ]

    results = []
    for query in queries:
        print("\n" + "-" * 70)
        result = pipeline.query(query, k=2)
        results.append(result)
        print(f"Answer: {result['answer'][:150]}...")

    print("\n" + "=" * 70)
    print("RAG Pipeline Complete")
    print(f"Processed {len(queries)} queries")
    print("=" * 70)


if __name__ == "__main__":
    main()
