# Lab 02 – Implementing Query Expansion

## 1. Context

A short query can miss a relevant passage. **Query expansion** adds related terms such as `packing`, `total`, or `WH-NORTH` before retrieval.

This lab expands `ORD-1001 tea`, expands `mug`, and rejects an empty query.

## 2. Goal

Create a .NET 10 console application named `QueryExpansionLab`.

The application must print expanded queries that contain extra terms, retrieve `ORD-1001` for the tea query, and reject an empty query.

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
mkdir C:\LearnPath\Module10\Lab02
cd C:\LearnPath\Module10\Lab02
dotnet new console -n QueryExpansionLab -f net10.0
cd QueryExpansionLab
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
await RunAsync("ORD-1001 tea");
await RunAsync("mug");
await RunAsync("");

static async Task RunAsync(string query)
{
    if (string.IsNullOrWhiteSpace(query))
    {
        Console.WriteLine("Query '': rejected");
        return;
    }

    string expanded = Expand(query);
    string retrieved = await RetrieveAsync(expanded);
    Console.WriteLine($"Original: {query}");
    Console.WriteLine($"Expanded: {expanded}");
    Console.WriteLine($"Retrieved: {retrieved}");
}

static string Expand(string query)
{
    List<string> terms = [query];
    if (query.Contains("tea", StringComparison.OrdinalIgnoreCase) || query.Contains("ORD-1001", StringComparison.OrdinalIgnoreCase))
    {
        terms.Add("Northwind Retail packing note total 32.08 WH-NORTH");
    }

    if (query.Contains("mug", StringComparison.OrdinalIgnoreCase))
    {
        terms.Add("SKU-MUG ceramic 7.08");
    }

    return string.Join(" ", terms);
}

static async Task IndexAsync()
{
    var chunks = new[]
    {
        "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50. Packed at WH-NORTH.",
        "DOC-2 Contoso Cafe restock note for SKU-TEA.",
        "DOC-3 SKU-MUG ceramic mug 7.08."
    };
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> first = await embeddings.GenerateAsync(chunks[0]);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await ExecuteAsync(connection, "CREATE EXTENSION IF NOT EXISTS vector");
    await connection.ReloadTypesAsync();
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_02; CREATE TABLE rag_chunks_10_02 (chunk_text text not null, embedding vector({first.Vector.Length}) not null)");
    foreach (string chunk in chunks)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(chunk);
        await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_02 (chunk_text, embedding) VALUES ($1, $2)", connection);
        insert.Parameters.AddWithValue(chunk);
        insert.Parameters.AddWithValue(new Vector(embedding.Vector.ToArray()));
        await insert.ExecuteNonQueryAsync();
    }
}

static async Task<string> RetrieveAsync(string query)
{
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> embedding = await embeddings.GenerateAsync(query);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await using NpgsqlCommand search = new("SELECT chunk_text FROM rag_chunks_10_02 ORDER BY embedding <=> $1 LIMIT 1", connection);
    search.Parameters.AddWithValue(new Vector(embedding.Vector.ToArray()));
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

The first expanded query must contain `32.08` or `WH-NORTH`. The first retrieved passage must contain `ORD-1001`. The empty query must print `Query '': rejected`.

## 7. Verification

1. Confirm the tea query is expanded.
2. Confirm the tea retrieval contains `ORD-1001`.
3. Confirm the mug query is expanded with `SKU-MUG`.
4. Confirm the empty query is rejected.
