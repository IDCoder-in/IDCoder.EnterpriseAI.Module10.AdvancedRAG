# Lab 03 – Implementing Multi-Query Retrieval

## 1. Context

One query can miss a relevant passage. Multi-query retrieval runs several queries, then unions the hits so the answer can use every matching document.

This lab retrieves with `ORD-1001 total`, `SKU-TEA packing`, and `Northwind Retail`, then prints the unique documents.

## 2. Goal

Create a .NET 10 console application named `MultiQueryRetrievalLab`.

The application must print the unique retrieved documents. The union must include `DOC-1`.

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
mkdir C:\LearnPath\Module10\Lab03
cd C:\LearnPath\Module10\Lab03
dotnet new console -n MultiQueryRetrievalLab -f net10.0
cd MultiQueryRetrievalLab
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

string[] queries = ["ORD-1001 total", "SKU-TEA packing", "Northwind Retail"];
IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
var hits = new HashSet<string>(StringComparer.Ordinal);

foreach (string query in queries)
{
    string id = await RetrieveAsync(embeddings, documents, query);
    Console.WriteLine($"Query: {query} -> {id}");
    hits.Add(id);
}

Console.WriteLine($"Union: {string.Join(", ", hits.OrderBy(id => id))}");

static async Task<string> RetrieveAsync(
    IEmbeddingGenerator<string, Embedding<float>> embeddings,
    Dictionary<string, string> documents,
    string query)
{
    Embedding<float> queryEmbedding = await embeddings.GenerateAsync(query);
    string bestId = documents.Keys.First();
    double bestScore = double.NegativeInfinity;
    foreach ((string id, string text) in documents)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(text);
        double score = Cosine(queryEmbedding.Vector.Span, embedding.Vector.Span);
        if (score > bestScore)
        {
            bestScore = score;
            bestId = id;
        }
    }

    return bestId;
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

Each query prints a document identifier. The union line must contain `DOC-1`.

## 7. Verification

1. Confirm three query lines are printed.
2. Confirm the union contains `DOC-1`.
3. Confirm embeddings use OpenAI or Ollama.
