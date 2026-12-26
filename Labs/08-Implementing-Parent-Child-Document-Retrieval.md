# Lab 08 – Implementing Parent-Child Document Retrieval

## 1. Context

Small chunks retrieve well. Generation often needs the parent document. Parent-child retrieval matches a child chunk, then returns the parent packing note.

This lab stores child chunks for `DOC-1`, retrieves the child that mentions `32.08`, and prints the parent document.

## 2. Goal

Create a .NET 10 console application named `ParentChildRetrievalLab`.

The application must print the matched child chunk and the parent document `DOC-1`.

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
mkdir C:\LearnPath\Module10\Lab08
cd C:\LearnPath\Module10\Lab08
dotnet new console -n ParentChildRetrievalLab -f net10.0
cd ParentChildRetrievalLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Embeddings;

var parents = new Dictionary<string, string>
{
    ["DOC-1"] = "ORD-1001 Northwind Retail packing note. SKU-TEA 12.50. SKU-MUG 7.08. Total 32.08. Warehouse WH-NORTH.",
    ["DOC-2"] = "Contoso Cafe restock note. SKU-TEA quantity 20."
};

var children = new[]
{
    new ChildChunk("DOC-1", "SKU-TEA 12.50"),
    new ChildChunk("DOC-1", "SKU-MUG 7.08"),
    new ChildChunk("DOC-1", "Total 32.08"),
    new ChildChunk("DOC-2", "SKU-TEA quantity 20")
};

IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
ChildChunk child = await RetrieveAsync(embeddings, children, "What is the total of ORD-1001?");
Console.WriteLine($"Child: {child.ParentId} {child.Text}");
Console.WriteLine($"Parent: {child.ParentId} {parents[child.ParentId]}");

static async Task<ChildChunk> RetrieveAsync(
    IEmbeddingGenerator<string, Embedding<float>> embeddings,
    ChildChunk[] children,
    string query)
{
    Embedding<float> queryEmbedding = await embeddings.GenerateAsync(query);
    ChildChunk best = children[0];
    double bestScore = double.NegativeInfinity;
    foreach (ChildChunk child in children)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync($"{child.ParentId} {child.Text}");
        double score = Cosine(queryEmbedding.Vector.Span, embedding.Vector.Span);
        if (score > bestScore)
        {
            bestScore = score;
            best = child;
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

sealed record ChildChunk(string ParentId, string Text);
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

The child line varies. The parent line must name `DOC-1` and contain `ORD-1001` and `32.08`.

## 7. Verification

1. Confirm a child chunk is printed.
2. Confirm the parent document is `DOC-1`.
3. Confirm the parent text contains `32.08`.
4. Confirm embeddings use OpenAI or Ollama.
