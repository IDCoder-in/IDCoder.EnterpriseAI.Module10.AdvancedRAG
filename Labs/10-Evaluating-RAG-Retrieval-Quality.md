# Lab 10 – Evaluating RAG Retrieval Quality

## 1. Context

A RAG system needs a measured retrieval score, not only a fluent answer. This lab runs a labeled set, prints precision and recall, and includes a miss case.

## 2. Goal

Create a .NET 10 console application named `RetrievalQualityLab`.

The application must print precision and recall for the labeled `ORD-1001` question. Recall must be `1.000`. A query with no relevant label must print `Recall: n/a`.

## 3. Prerequisites

- .NET 10 SDK
- Docker Desktop
- An OpenAI API key, or Ollama with `nomic-embed-text`
- PowerShell or another terminal

```powershell
dotnet --version
docker start learnpath-pgvector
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
dotnet add package Npgsql --version 10.0.4
dotnet add package Pgvector --version 0.3.2
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using Npgsql;
using OpenAI;
using OpenAI.Embeddings;
using Pgvector;

await IndexAsync();
await EvaluateAsync("What is the total of ORD-1001?", ["DOC-1"]);
await EvaluateAsync("Where is Contoso Cafe restocking tea?", ["DOC-2"]);
await EvaluateAsync("unlabeled question", []);

static async Task EvaluateAsync(string question, string[] relevant)
{
    string retrieved = await RetrieveAsync(question);
    string retrievedId = retrieved.Split(' ')[0];
    Console.WriteLine($"Question: {question}");
    Console.WriteLine($"Retrieved: {retrievedId}");

    if (relevant.Length == 0)
    {
        Console.WriteLine("Recall: n/a");
        return;
    }

    int truePositive = relevant.Contains(retrievedId) ? 1 : 0;
    double precision = truePositive;
    double recall = (double)truePositive / relevant.Length;
    Console.WriteLine($"Precision: {precision:F3}");
    Console.WriteLine($"Recall: {recall:F3}");
}

static async Task IndexAsync()
{
    var chunks = new[]
    {
        "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08.",
        "DOC-2 Contoso Cafe restock note for SKU-TEA.",
        "DOC-3 Fabrikam Foods invoice for SKU-MUG 7.08."
    };
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> first = await embeddings.GenerateAsync(chunks[0]);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await ExecuteAsync(connection, "CREATE EXTENSION IF NOT EXISTS vector");
    await connection.ReloadTypesAsync();
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_10; CREATE TABLE rag_chunks_10_10 (chunk_text text, embedding vector({first.Vector.Length}))");
    foreach (string chunk in chunks)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(chunk);
        await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_10 (chunk_text, embedding) VALUES ($1, $2)", connection);
        insert.Parameters.AddWithValue(chunk);
        insert.Parameters.AddWithValue(new Vector(embedding.Vector.ToArray()));
        await insert.ExecuteNonQueryAsync();
    }
}

static async Task<string> RetrieveAsync(string question)
{
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> query = await embeddings.GenerateAsync(question);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await using NpgsqlCommand search = new("SELECT chunk_text FROM rag_chunks_10_10 ORDER BY embedding <=> $1 LIMIT 1", connection);
    search.Parameters.AddWithValue(new Vector(query.Vector.ToArray()));
    return (string?)await search.ExecuteScalarAsync() ?? string.Empty;
}

static async Task ExecuteAsync(NpgsqlConnection connection, string sql)
{
    await using NpgsqlCommand command = new(sql, connection);
    await command.ExecuteNonQueryAsync();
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

The `ORD-1001` question must print `Recall: 1.000`. The unlabeled question must print `Recall: n/a`.

## 7. Verification

1. Confirm the `ORD-1001` retrieval is `DOC-1`.
2. Confirm recall is `1.000` for that question.
3. Confirm the Contoso question prints a retrieved id and scores.
4. Confirm the unlabeled question prints `Recall: n/a`.
