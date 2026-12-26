# Lab 04 – Implementing Hybrid Retrieval

## 1. Context

Keyword search finds exact identifiers. Vector search finds meaning. Hybrid retrieval combines both scores so `ORD-1001` and `tea packing` can both surface the same packing note.

This lab ranks documents with a keyword score plus a cosine score.

## 2. Goal

Create a .NET 10 console application named `HybridRetrievalLab`.

The application must print a ranked list. The first document must be `DOC-1`.

## 3. Prerequisites

- .NET 10 SDK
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

string query = "ORD-1001 tea packing";
IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
Embedding<float> queryEmbedding = await embeddings.GenerateAsync(query);

var ranked = new List<(string Id, double Score)>();
foreach ((string id, string text) in documents)
{
    Embedding<float> embedding = await embeddings.GenerateAsync(text);
    double vectorScore = Cosine(queryEmbedding.Vector.Span, embedding.Vector.Span);
    double keywordScore = KeywordScore(query, text);
    double hybrid = (0.5 * vectorScore) + (0.5 * keywordScore);
    ranked.Add((id, hybrid));
    Console.WriteLine($"{id} vector={vectorScore:F3} keyword={keywordScore:F3} hybrid={hybrid:F3}");
}

foreach ((string id, double score) in ranked.OrderByDescending(item => item.Score))
{
    Console.WriteLine($"Ranked: {id} {score:F3}");
}

static double KeywordScore(string query, string text)
{
    string[] terms = query.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    int hits = terms.Count(term => text.Contains(term, StringComparison.OrdinalIgnoreCase));
    return terms.Length == 0 ? 0 : (double)hits / terms.Length;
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

static double Cosine(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
{
    double dot = 0;
    double leftNorm = 0;
    double rightNorm = 0;
    for (int i = 0; i < left.Length; i++)
    {
        dot += left[i] * right[i];
        leftNorm += left[i] * left[i];
        rightNorm += right[i] * right[i];
    }

    return dot / (Math.Sqrt(leftNorm) * Math.Sqrt(rightNorm));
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

The score lines vary. The first `Ranked:` line must name `DOC-1`.

## 7. Verification

1. Confirm each document prints vector, keyword, and hybrid scores.
2. Confirm the first ranked document is `DOC-1`.
3. Confirm embeddings use OpenAI or Ollama.
