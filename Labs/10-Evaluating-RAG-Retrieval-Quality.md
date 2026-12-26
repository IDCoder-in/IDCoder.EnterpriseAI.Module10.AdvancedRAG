# Lab 10 – Evaluating RAG Retrieval Quality

## 1. Context

A RAG system needs a measured retrieval score, not only a fluent answer. This lab runs a small labeled set, then prints precision and recall for the retrieved documents.

## 2. Goal

Create a .NET 10 console application named `RetrievalQualityLab`.

The application must print precision and recall. Recall must be `1.000` for the labeled `ORD-1001` question.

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
mkdir C:\LearnPath\Module10\Lab10
cd C:\LearnPath\Module10\Lab10
dotnet new console -n RetrievalQualityLab -f net10.0
cd RetrievalQualityLab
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

string[] relevant = ["DOC-1"];
IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
string retrieved = await RetrieveAsync(embeddings, documents, "What is the total of ORD-1001?");
string[] retrievedIds = [retrieved];

int truePositives = retrievedIds.Count(id => relevant.Contains(id));
double precision = retrievedIds.Length == 0 ? 0 : (double)truePositives / retrievedIds.Length;
double recall = relevant.Length == 0 ? 0 : (double)truePositives / relevant.Length;

Console.WriteLine($"Retrieved: {retrieved}");
Console.WriteLine($"Precision: {precision:F3}");
Console.WriteLine($"Recall: {recall:F3}");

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

```text
Retrieved: DOC-1
Precision: 1.000
Recall: 1.000
```

## 7. Verification

1. Confirm the retrieved document is `DOC-1`.
2. Confirm precision is `1.000`.
3. Confirm recall is `1.000`.
4. Confirm embeddings use OpenAI or Ollama.
