# Lab 07 – Implementing Contextual Retrieval

## 1. Context

A short chunk can lose the document title. **Contextual retrieval** stores the chunk with a short document header so `lane B` still belongs to `ORD-1001`.

This lab compares a bare chunk with a contextual chunk, then rejects an empty question.

## 2. Goal

Create a .NET 10 console application named `ContextualRetrievalLab`.

The contextual retrieval for `Which lane is ORD-1001 on?` must contain `ORD-1001` and `lane B`. An empty question must be rejected.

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
mkdir C:\LearnPath\Module10\Lab07
cd C:\LearnPath\Module10\Lab07
dotnet new console -n ContextualRetrievalLab -f net10.0
cd ContextualRetrievalLab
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
await SearchAsync("Which lane is ORD-1001 on?");
await SearchAsync("Where was the mug packed?");
await SearchAsync("");

static async Task SearchAsync(string question)
{
    if (string.IsNullOrWhiteSpace(question))
    {
        Console.WriteLine("Question '': rejected");
        return;
    }

    Console.WriteLine($"Bare: {await RetrieveAsync("bare_text", question)}");
    Console.WriteLine($"Contextual: {await RetrieveAsync("contextual_text", question)}");
}

static async Task IndexAsync()
{
    var rows = new[]
    {
        new Row("Staged on lane B.", "ORD-1001 Northwind packing note. Staged on lane B."),
        new Row("Keep upright.", "SKU-MUG warehouse SOP. Keep upright.")
    };
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> first = await embeddings.GenerateAsync(rows[0].Contextual);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await ExecuteAsync(connection, "CREATE EXTENSION IF NOT EXISTS vector");
    await connection.ReloadTypesAsync();
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_07; CREATE TABLE rag_chunks_10_07 (bare_text text, contextual_text text, bare_embedding vector({first.Vector.Length}), contextual_embedding vector({first.Vector.Length}))");
    foreach (Row row in rows)
    {
        Embedding<float> bare = await embeddings.GenerateAsync(row.Bare);
        Embedding<float> contextual = await embeddings.GenerateAsync(row.Contextual);
        await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_07 (bare_text, contextual_text, bare_embedding, contextual_embedding) VALUES ($1, $2, $3, $4)", connection);
        insert.Parameters.AddWithValue(row.Bare);
        insert.Parameters.AddWithValue(row.Contextual);
        insert.Parameters.AddWithValue(new Vector(bare.Vector.ToArray()));
        insert.Parameters.AddWithValue(new Vector(contextual.Vector.ToArray()));
        await insert.ExecuteNonQueryAsync();
    }
}

static async Task<string> RetrieveAsync(string column, string question)
{
    string embeddingColumn = column == "bare_text" ? "bare_embedding" : "contextual_embedding";
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> query = await embeddings.GenerateAsync(question);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await using NpgsqlCommand search = new($"SELECT {column} FROM rag_chunks_10_07 ORDER BY {embeddingColumn} <=> $1 LIMIT 1", connection);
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

sealed record Row(string Bare, string Contextual);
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

The contextual line for the lane question must contain `ORD-1001` and `lane B`. The empty question prints `Question '': rejected`.

## 7. Verification

1. Confirm the contextual lane result contains `ORD-1001`.
2. Confirm the contextual lane result contains `lane B`.
3. Confirm the mug question also prints bare and contextual lines.
4. Confirm the empty question is rejected.
