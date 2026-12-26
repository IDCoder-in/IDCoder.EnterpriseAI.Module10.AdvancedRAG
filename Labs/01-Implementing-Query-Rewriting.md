# Lab 01 – Implementing Query Rewriting

## 1. Context

A user question is often too vague for retrieval. Query rewriting turns that question into a search query that names the order, customer, or SKU the retriever needs.

This lab rewrites `how much did they pay for the tea order?` and retrieves the `ORD-1001` packing note.

## 2. Goal

Create a .NET 10 console application named `QueryRewriteLab`.

The application must print the original question, a non-empty rewritten query, and a retrieved passage that contains `ORD-1001`.

## 3. Prerequisites

- .NET 10 SDK
- A Groq API key, an OpenAI API key, or Ollama with `llama3.2:1b`
- An OpenAI API key, or Ollama with `nomic-embed-text`
- PowerShell or another terminal

```powershell
dotnet --version
$env:GROQ_API_KEY = "<your-groq-key>"
docker start learnpath-ollama
```

This lab is self-contained.

## 4. Step-by-Step Practice

### Step 1 – Create the project

```powershell
mkdir C:\LearnPath\Module10\Lab01
cd C:\LearnPath\Module10\Lab01
dotnet new console -n QueryRewriteLab -f net10.0
cd QueryRewriteLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;
using OpenAI.Embeddings;

var chunks = new[]
{
    "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50. SKU-MUG 7.08.",
    "DOC-2 Contoso Cafe restock note for SKU-TEA.",
    "DOC-3 Fabrikam Foods invoice for SKU-MUG 7.08."
};

string original = "how much did they pay for the tea order?";
IChatClient chat = CreateChatClient();
ChatResponse rewrite = await chat.GetResponseAsync(
    "Rewrite the user question as a short search query for Northwind order documents. " +
    "Keep order identifiers and totals if they are implied. Reply with the query only.\n" +
    $"Question: {original}");
string rewritten = rewrite.Text.Trim();
Console.WriteLine($"Original: {original}");
Console.WriteLine($"Rewritten: {rewritten}");

IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
string retrieved = await RetrieveAsync(embeddings, chunks, rewritten);
Console.WriteLine($"Retrieved: {retrieved}");

static async Task<string> RetrieveAsync(
    IEmbeddingGenerator<string, Embedding<float>> embeddings,
    string[] chunks,
    string query)
{
    Embedding<float> queryEmbedding = await embeddings.GenerateAsync(query);
    string best = chunks[0];
    double bestScore = double.NegativeInfinity;
    foreach (string chunk in chunks)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(chunk);
        double score = Cosine(queryEmbedding.Vector.Span, embedding.Vector.Span);
        if (score > bestScore)
        {
            bestScore = score;
            best = chunk;
        }
    }

    return best;
}

static IChatClient CreateChatClient()
{
    string? groqKey = Environment.GetEnvironmentVariable("GROQ_API_KEY");
    if (!string.IsNullOrWhiteSpace(groqKey))
    {
        return new ChatClient(
            model: "openai/gpt-oss-20b",
            credential: new ApiKeyCredential(groqKey),
            options: new OpenAIClientOptions { Endpoint = new Uri("https://api.groq.com/openai/v1") })
            .AsIChatClient();
    }

    string? openAiKey = Environment.GetEnvironmentVariable("OPENAI_API_KEY");
    if (!string.IsNullOrWhiteSpace(openAiKey))
    {
        return new ChatClient("gpt-4.1-mini", openAiKey).AsIChatClient();
    }

    return new ChatClient(
        model: "llama3.2:1b",
        credential: new ApiKeyCredential("ollama"),
        options: new OpenAIClientOptions { Endpoint = new Uri("http://localhost:11434/v1") })
        .AsIChatClient();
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

The rewritten query varies. The original line must contain the user question. The rewritten line must be non-empty. The retrieved passage must contain `ORD-1001`.

## 7. Verification

1. Confirm the original question is printed.
2. Confirm the rewritten query is not empty.
3. Confirm the retrieved passage contains `ORD-1001`.
4. Confirm chat uses Groq, OpenAI, or Ollama.
5. Confirm embeddings use OpenAI or Ollama.
