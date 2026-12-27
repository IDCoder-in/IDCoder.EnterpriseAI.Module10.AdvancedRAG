# Lab 04 – Implementing Hybrid Retrieval

## 1. Context

Keyword search finds exact identifiers. Vector search finds meaning. Hybrid retrieval combines both scores so `ORD-1001` and `tea packing` can both surface the same packing note.

This lab ranks documents for `ORD-1001 tea packing`, `SKU-MUG`, and an empty query.

## 2. Goal

Create a .NET 10 console application named `HybridRetrievalLab`.

The first document for `ORD-1001 tea packing` must be `DOC-1`. The first document for `SKU-MUG` must be `DOC-3`. An empty query must be rejected.

## 3. Prerequisites

- .NET 10 SDK
- Docker Desktop
- An OpenAI API key, or Ollama with `nomic-embed-text`
- PowerShell or another terminal

```powershell
dotnet --version
docker start learnpath-ollama
```

This lab is self-contained.

## 4. Step-by-Step Practice

### Step 1 – Create the project

```powershell
mkdir C:\LearnPath\Module10\Lab04
cd C:\LearnPath\Module10\Lab04
dotnet new console -n HybridRetrievalLab -f net10.0
cd HybridRetrievalLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Embeddings;

var documents = new Dictionary<string, string>
{
    ["DOC-1"] = "ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50.",
    ["DOC-2"] = "Contoso Cafe restock note for SKU-TEA.",
    ["DOC-3"] = "Fabrikam Foods invoice for SKU-MUG 7.08."
};

IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
await RankAsync(embeddings, documents, "ORD-1001 tea packing");
await RankAsync(embeddings, documents, "SKU-MUG");
await RankAsync(embeddings, documents, "");

static async Task RankAsync(IEmbeddingGenerator<string, Embedding<float>> embeddings, Dictionary<string, string> documents, string query)
{
    if (string.IsNullOrWhiteSpace(query))
    {
        Console.WriteLine("Query '': rejected");
        return;
    }

    Embedding<float> queryEmbedding = await embeddings.GenerateAsync(query);
    var ranked = new List<(string Id, double Score)>();
    foreach ((string id, string text) in documents)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(text);
        double vectorScore = Cosine(queryEmbedding.Vector.Span, embedding.Vector.Span);
        double keywordScore = KeywordScore(query, text);
        ranked.Add((id, (0.5 * vectorScore) + (0.5 * keywordScore)));
    }

    string winner = ranked.OrderByDescending(item => item.Score).First().Id;
    Console.WriteLine($"Query '{query}': {winner}");
}

static double KeywordScore(string query, string text)
{
    string[] terms = query.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    int hits = terms.Count(term => text.Contains(term, StringComparison.OrdinalIgnoreCase));
    return terms.Length == 0 ? 0 : (double)hits / terms.Length;
}

static double Cosine(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
{
    double dot = 0, leftNorm = 0, rightNorm = 0;
    for (int i = 0; i < left.Length; i++)
    {
        dot += left[i] * right[i];
        leftNorm += left[i] * left[i];
        rightNorm += right[i] * right[i];
    }

    return dot / (Math.Sqrt(leftNorm) * Math.Sqrt(rightNorm));
}

static IEmbeddingGenerator<string, Embedding<float>> CreateEmbeddingGenerator()
{
    string? openAiKey = Environment.GetEnvironmentVariable("OPENAI_API_KEY");
    if (!string.IsNullOrWhiteSpace(openAiKey))
    {
        return new EmbeddingClient("text-embedding-3-small", openAiKey).AsIEmbeddingGenerator();
    }

    return new EmbeddingClient(
        model: "nomic-embed-text",
        credential: new ApiKeyCredential("ollama"),
        options: new OpenAIClientOptions { Endpoint = new Uri("http://localhost:11434/v1") })
        .AsIEmbeddingGenerator();
}
```

### Step 3 – Build

```powershell
dotnet build
```

## 5. Execution

```powershell
dotnet run
```

## 6. Expected Output

```text
Query 'ORD-1001 tea packing': DOC-1
Query 'SKU-MUG': DOC-3
Query '': rejected
```

## 7. Verification

1. Confirm the mixed query ranks `DOC-1` first.
2. Confirm the mug query ranks `DOC-3` first.
3. Confirm the empty query is rejected.
4. Confirm both keyword and vector scores are used.
