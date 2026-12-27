# Lab 06 – Implementing Metadata-Aware Retrieval

## 1. Context

A Warehouse user must not retrieve a Finance invoice. **Metadata-aware retrieval** filters pgvector rows by role before ranking.

This lab retrieves for `Warehouse` and `Finance`, then rejects role `Unknown`.

## 2. Goal

Create a .NET 10 console application named `MetadataRetrievalLab`.

Warehouse retrieval must return `DOC-PACK`. Finance retrieval must return `DOC-INV`. Role `Unknown` must print `Role Unknown: rejected`.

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
mkdir C:\LearnPath\Module10\Lab06
cd C:\LearnPath\Module10\Lab06
dotnet new console -n MetadataRetrievalLab -f net10.0
cd MetadataRetrievalLab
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
await SearchAsync("Warehouse", "What is the total of ORD-1001?");
await SearchAsync("Finance", "What is the margin of ORD-1001?");
await SearchAsync("Unknown", "What is the total of ORD-1001?");

static async Task SearchAsync(string role, string question)
{
    if (role is not ("Warehouse" or "Finance"))
    {
        Console.WriteLine($"Role {role}: rejected");
        return;
    }

    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> query = await embeddings.GenerateAsync(question);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await using NpgsqlCommand search = new("""
        SELECT document_id, chunk_text FROM rag_chunks_10_06
        WHERE role_name = $1
        ORDER BY embedding <=> $2
        LIMIT 1
        """, connection);
    search.Parameters.AddWithValue(role);
    search.Parameters.AddWithValue(new Vector(query.Vector.ToArray()));
    await using NpgsqlDataReader reader = await search.ExecuteReaderAsync();
    await reader.ReadAsync();
    Console.WriteLine($"{role}: {reader.GetString(0)} {reader.GetString(1)}");
}

static async Task IndexAsync()
{
    var chunks = new[]
    {
        new Chunk("DOC-PACK", "Warehouse", "Packing note for ORD-1001. Total 32.08. Packed at WH-NORTH."),
        new Chunk("DOC-INV", "Finance", "Finance invoice for ORD-1001. Margin 4.20.")
    };
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> first = await embeddings.GenerateAsync(chunks[0].Text);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await ExecuteAsync(connection, "CREATE EXTENSION IF NOT EXISTS vector");
    await connection.ReloadTypesAsync();
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_06; CREATE TABLE rag_chunks_10_06 (document_id text, role_name text, chunk_text text, embedding vector({first.Vector.Length}))");
    foreach (Chunk chunk in chunks)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(chunk.Text);
        await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_06 (document_id, role_name, chunk_text, embedding) VALUES ($1, $2, $3, $4)", connection);
        insert.Parameters.AddWithValue(chunk.Id);
        insert.Parameters.AddWithValue(chunk.Role);
        insert.Parameters.AddWithValue(chunk.Text);
        insert.Parameters.AddWithValue(new Vector(embedding.Vector.ToArray()));
        await insert.ExecuteNonQueryAsync();
    }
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

sealed record Chunk(string Id, string Role, string Text);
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
Warehouse: DOC-PACK Packing note for ORD-1001. Total 32.08. Packed at WH-NORTH.
Finance: DOC-INV Finance invoice for ORD-1001. Margin 4.20.
Role Unknown: rejected
```

## 7. Verification

1. Confirm Warehouse returns `DOC-PACK` and does not include `4.20`.
2. Confirm Finance returns `DOC-INV`.
3. Confirm role `Unknown` is rejected.
4. Confirm the role filter is applied in SQL.
