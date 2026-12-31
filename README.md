# Module 10 – Advanced RAG Engineering

A simple RAG system answers easy questions. Then real users come: they write unclear questions, use other words, ask three things at once, and find old documents. This module shows **one technique for each problem**, and how to measure if it really helps.

Not every technique helps in every case. Some labs show honestly that a method changes nothing or makes the result worse. **Measure before you add something.**

## How each lab works

Each lab is an **independent lesson about one topic**. It is not a part of a larger project, and you do not need code from any other lab. You can start with the lab that interests you.

Every lab follows the same path:

1. **Context** explains the idea in simple words, with an everyday comparison.
2. Each step starts with a **Concept** box. You read *what* and *why* before you write code.
3. You add **one small file per idea** and run only this part, for example `dotnet run -- 2`.
4. You compare: **without and with** the concept, or several inputs with the same code.
5. **Read the output** explains what you see, including mistakes that models make.
6. **Verification** has checks, small experiments (**Try it**) and the key takeaways.

> **Your output will look different.** Models do not always write the same words. The printed outputs come from real runs with the local model named below. Compare the *pattern*, not each word. Labs or parts that do not call a model are marked, and there your output should match.

## Learning objectives

- Improve the question before the search.
- Improve the order and the content of the search results.
- Give chunks the context they need.
- Answer questions that need several documents.
- Measure the search and the answer.
- Make the system faster and cheaper without making it worse.

## Prerequisites

- You have built a simple RAG function (Module 09, Lab 07).
- You know semantic search and RRF (Module 08, Labs 04 and 09).

## Setup

You need the **.NET 10 SDK** and an embedding model, and for most labs a chat model. The labs choose a provider in this order:

| Provider | Setting | Embedding model | Chat model |
|---|---|---|---|
| Groq (hosted) | `GROQ_API_KEY` | none, uses OpenAI or Ollama | `openai/gpt-oss-20b` |
| OpenAI (hosted) | `OPENAI_API_KEY` | `text-embedding-3-small` | `gpt-4.1-mini` |
| Ollama (local, free) | nothing | `nomic-embed-text` | `qwen2.5:3b` |

For the local way, install Docker Desktop and run this once:

```powershell
docker run -d --name learnpath-ollama -p 11434:11434 ollama/ollama
docker exec learnpath-ollama ollama pull nomic-embed-text   # embeddings
docker exec learnpath-ollama ollama pull qwen2.5:3b        # chat
```

Later, `docker start learnpath-ollama` is enough.

> **Scores are not universal.** Each embedding model has its own scale. A limit such as 0.5 fits `nomic-embed-text`, and you must find it again for another model. Never mix vectors of two models.

Never write a real API key in a source file. Use environment variables or user secrets.

All example data is in memory. You do not need a database for this module.

## Labs

| Lab | The question it answers | What you compare |
|---|---|---|
| 1. [Implementing Query Rewriting](Labs/01-Implementing-Query-Rewriting.md) | What if the question is unclear? | Original and rewritten question |
| 2. [Implementing Query Expansion](Labs/02-Implementing-Query-Expansion.md) | What if my pages use other words? | Without and with additional words; too many words |
| 3. [Implementing Multi-Query Retrieval](Labs/03-Implementing-Multi-Query-Retrieval.md) | What if one message contains several questions? | One search and several |
| 4. [Implementing Hybrid Retrieval](Labs/04-Implementing-Hybrid-Retrieval.md) | How do I combine keywords and vectors well? | Counting and BM25; vectors and hybrid |
| 5. [Implementing Reranking](Labs/05-Implementing-Reranking.md) | What if the best text is not on place 1? | Vector order, rules, model |
| 6. [Implementing Metadata-Aware Retrieval](Labs/06-Implementing-Metadata-Aware-Retrieval.md) | What if a document is old or for another country? | Without and with metadata; filter and bonus |
| 7. [Implementing Contextual Retrieval](Labs/07-Implementing-Contextual-Retrieval.md) | What if a chunk is not clear alone? | Bare chunk and chunk with context |
| 8. [Implementing Parent-Child Document Retrieval](Labs/08-Implementing-Parent-Child-Document-Retrieval.md) | Small or large chunks? | Child, parent and both |
| 9. [Implementing Multi-Document Question Answering](Labs/09-Implementing-Multi-Document-Question-Answering.md) | What if the answer is in several documents? | One and two documents; hidden and visible conflict |
| 10. [Evaluating RAG Retrieval Quality](Labs/10-Evaluating-RAG-Retrieval-Quality.md) | How good is my search? | Different k; questions with and without an answer |
| 11. [Measuring Groundedness and Faithfulness](Labs/11-Measuring-Groundedness-And-Faithfulness.md) | Is the answer really in the sources? | Numbers, words and a model as judge |
| 12. [Optimizing RAG Performance and Cost](Labs/12-Optimizing-RAG-Performance-And-Cost.md) | How do I save time and money? | Long and short answers; exact and similar cache |

## Recommended learning sequence

Do **Lab 10 early**, because you need its measurements to judge all the others. Then choose by problem: Labs 01 to 03 improve the question, Labs 04 to 06 the search, Labs 07 to 09 the content. Finish with Labs 11 and 12.

The folder `Module10.1` contains a larger example that uses many of these techniques together.
