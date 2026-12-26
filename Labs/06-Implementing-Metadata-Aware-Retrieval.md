# Lab 06 – Implementing Metadata-Aware Retrieval

## 1. Context

Enterprise retrieval must respect warehouse, customer, and document type. Metadata-aware retrieval filters the corpus before it ranks passages.

This lab keeps only `WH-NORTH` documents, then retrieves the packing note for `ORD-1001`.

## 2. Goal

Create a .NET 10 console application named `MetadataRetrievalLab`.

The application must print the filtered document identifiers and a retrieved passage that contains `ORD-1001` and `WH-NORTH`.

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
mkdir C:\LearnPath\Module10\Lab06
cd C:\LearnPath\Module10\Lab06
dotnet new console -n MetadataRetrievalLab -f net10.0
cd MetadataRetrievalLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Embeddings;

var documents = new[]
{
    new Document("DOC-1", "WH-NORTH", "ORD-1001 Northwind Retail packing note. Total 32.08. Warehouse WH-NORTH."),
    new Document("DOC-2", "WH-SOUTH", "ORD-1002 Contoso Cafe packing note. Total 18.40. Warehouse WH-SOUTH."),
    new Document("DOC-3", "WH-NORTH", "SKU-MUG restock note. Warehouse WH-NORTH.")
};

string warehouse = "WH-NORTH";
Document[] filtered = documents.Where(document => document.Warehouse == warehouse).ToArray();
Console.WriteLine($"Filter: {warehouse}");
foreach (Document document in filtered)
{
    Console.WriteLine($"Allowed: {document.Id}");
}

IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
Document retrieved = await RetrieveAsync(embeddings, filtered, "ORD-1001 total");
Console.WriteLine($"Retrieved: {retrieved.Id} {retrieved.Text}");

static async Task<Document> RetrieveAsync(
    IEmbeddingGenerator<string, Embedding<float>> embeddings,
    Document[] documents,
    string query)
{
    Embedding<float> queryEmbedding = await embeddings.GenerateAsync(query);
    Document best = documents[0];
    double bestScore = double.NegativeInfinity;
    foreach (Document document in documents)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(document.Text);
        double score = Cosine(queryEmbedding.Vector.Span, embedding.Vector.Span);
        if (score > bestScore)
        {
            bestScore = score;
            best = document;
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

sealed record Document(string Id, string Warehouse, string Text);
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

The allowed documents must be `DOC-1` and `DOC-3`. The retrieved line must contain `ORD-1001` and `WH-NORTH`.

## 7. Verification

1. Confirm `DOC-2` is not listed as allowed.
2. Confirm the retrieved passage contains `ORD-1001`.
3. Confirm the retrieved passage contains `WH-NORTH`.
4. Confirm embeddings use OpenAI or Ollama.
