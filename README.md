# Module 10 – Advanced RAG Engineering

This module improves retrieval quality, grounded answers, and operating cost for the Northwind Knowledge Operations Platform. You will rewrite and expand queries, retrieve with multiple strategies, rerank results, use metadata and parent-child chunks, answer across documents, and measure retrieval quality, groundedness, and faithfulness.

Labs use SQL Server for live order facts, PostgreSQL with pgvector for passages, Ollama for embeddings, and Groq or Ollama for chat. Each lab prints more than one query variation and includes corner cases such as an empty question, an unauthorized role, or a missing citation.

## Learning objectives

- Rewrite and expand user queries before retrieval.
- Run multi-query, hybrid, metadata-aware, and contextual retrieval.
- Rerank candidate passages.
- Retrieve parent documents from child chunks.
- Answer questions that span multiple documents.
- Evaluate retrieval quality, groundedness, and faithfulness.
- Reduce RAG latency and token cost without hiding the trade-offs.
- Handle empty questions, unauthorized roles, and ungrounded answers.

## Prerequisites

- A working understanding of RAG from Module 09.
- Ability to generate embeddings and call a chat model from .NET.
- Docker Desktop running.

## Required software and technology

- .NET 10 SDK
- Git
- Docker Desktop
- SQL Server container `learnpath-sql` for live order facts
- PostgreSQL with pgvector container `learnpath-pgvector`
- Redis container `learnpath-redis` for repeated-query cache
- Ollama container `learnpath-ollama` with `nomic-embed-text` and `llama3.2:1b`
- A Groq API key for hosted chat, or Ollama for local chat

## Labs

1. [Implementing Query Rewriting](Labs/01-Implementing-Query-Rewriting.md)
2. [Implementing Query Expansion](Labs/02-Implementing-Query-Expansion.md)
3. [Implementing Multi-Query Retrieval](Labs/03-Implementing-Multi-Query-Retrieval.md)
4. [Implementing Hybrid Retrieval](Labs/04-Implementing-Hybrid-Retrieval.md)
5. [Implementing Reranking](Labs/05-Implementing-Reranking.md)
6. [Implementing Metadata-Aware Retrieval](Labs/06-Implementing-Metadata-Aware-Retrieval.md)
7. [Implementing Contextual Retrieval](Labs/07-Implementing-Contextual-Retrieval.md)
8. [Implementing Parent-Child Document Retrieval](Labs/08-Implementing-Parent-Child-Document-Retrieval.md)
9. [Implementing Multi-Document Question Answering](Labs/09-Implementing-Multi-Document-Question-Answering.md)
10. [Evaluating RAG Retrieval Quality](Labs/10-Evaluating-RAG-Retrieval-Quality.md)
11. [Measuring Groundedness and Faithfulness](Labs/11-Measuring-Groundedness-And-Faithfulness.md)
12. [Optimizing RAG Performance and Cost](Labs/12-Optimizing-RAG-Performance-And-Cost.md)

## Recommended learning sequence

Follow the labs in the order listed above. Retrieval improvements come first. Evaluation and cost labs come last so you can measure the earlier changes. Run each lab with the happy-path question, then repeat the corner cases in the verification section.
