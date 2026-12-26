# Lab 07 – Implementing Contextual Retrieval

## 1. Context

A child sentence can lose the document it came from. Contextual retrieval prepends the document title and customer to each chunk before embedding, so a short chunk still carries `ORD-1001` and `Northwind Retail`.

This lab compares a bare chunk with a contextual chunk and retrieves with the contextual text.

## 2. Goal

Create a .NET 10 console application named `ContextualRetrievalLab`.

The application must print the contextual chunk and retrieve a passage that contains `ORD-1001`.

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
mkdir C:\LearnPath\Module10\Lab07
cd C:\LearnPath\Module10\Lab07
dotnet new console -n ContextualRetrievalLab -f net10.0
cd ContextualRetrievalLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Embeddings;

var chunks = new[]
{
    new Chunk("DOC-1", "Northwind Retail packing note ORD-1001", "Total 32.08. SKU-TEA 12.50."),
    new Chunk("DOC-2", "Contoso Cafe restock note", "SKU-TEA quantity 20."),
    new Chunk("DOC-3", "Fabrikam Foods invoice", "SKU-MUG 7.08.")
};

foreach (Chunk chunk in chunks)
{
    Console.WriteLine($"Bare: {chunk.Text}");
    Console.WriteLine($"Contextual: {chunk.Context} {chunk.Text}");
}

IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
Chunk retrieved = await RetrieveAsync(embeddings, chunks, "ORD-1001 total");
Console.WriteLine($"Retrieved: {retrieved.DocumentId} {retrieved.Context} {retrieved.Text}");

static async Task<Chunk> RetrieveAsync(
    IEmbeddingGenerator<string, Embedding<float>> embeddings,
    Chunk[] chunks,
    string query)
{
    Embedding<float> queryEmbedding = await embeddings.GenerateAsync(query);
    Chunk best = chunks[0];
    double bestScore = double.NegativeInfinity;
    foreach (Chunk chunk in chunks)
    {
        string contextual = $"{chunk.Context} {chunk.Text}";
        Embedding<float> embedding = await embeddings.GenerateAsync(contextual);
        double score = Cosine(queryEmbedding.Vector.Span, embedding.Vector.Span);
        if (score > bestScore)
        {
            bestScore = score;
            best = chunk;
        }
    }

    return best;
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

sealed record Chunk(string DocumentId, string Context, string Text);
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

Each chunk prints a bare line and a contextual line. The retrieved line must contain `ORD-1001`.

## 7. Verification

1. Confirm the contextual chunk for `DOC-1` contains `ORD-1001`.
2. Confirm the retrieved passage contains `ORD-1001`.
3. Confirm embeddings use OpenAI or Ollama.
