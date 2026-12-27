# Lab 03 – Implementing Multi-Query Retrieval

## 1. Context

One rewritten query can still miss a passage. **Multi-query retrieval** runs several related queries and unions the hits.

This lab searches `ORD-1001 total`, `Northwind packing`, and `SKU-TEA`, then rejects an empty query list.

## 2. Goal

Create a .NET 10 console application named `MultiQueryLab`.

The union of retrieved passages must include `DOC-1`. An empty query list must print `Queries: rejected`.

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
mkdir C:\LearnPath\Module10\Lab03
cd C:\LearnPath\Module10\Lab03
dotnet new console -n MultiQueryLab -f net10.0
cd MultiQueryLab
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
await RunAsync(["ORD-1001 total", "Northwind packing", "SKU-TEA"]);
await RunAsync([]);

static async Task RunAsync(string[] queries)
{
    if (queries.Length == 0)
    {
        Console.WriteLine("Queries: rejected");
        return;
    }

    HashSet<string> hits = [];
    foreach (string query in queries)
    {
        string retrieved = await RetrieveAsync(query);
        Console.WriteLine($"Query '{query}': {retrieved}");
        hits.Add(retrieved);
    }

    Console.WriteLine($"Union count: {hits.Count}");
    Console.WriteLine(hits.Any(hit => hit.Contains("DOC-1")) ? "Union contains DOC-1" : "Union missing DOC-1");
}

static async Task IndexAsync()
{
    var chunks = new[]
    {
        "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50.",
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
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_03; CREATE TABLE rag_chunks_10_03 (chunk_text text not null, embedding vector({first.Vector.Length}) not null)");
    foreach (string chunk in chunks)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(chunk);
        await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_03 (chunk_text, embedding) VALUES ($1, $2)", connection);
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
    await using NpgsqlCommand search = new("SELECT chunk_text FROM rag_chunks_10_03 ORDER BY embedding <=> $1 LIMIT 1", connection);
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

Each query prints a retrieved passage. The union must contain `DOC-1`. The empty list prints `Queries: rejected`.

## 7. Verification

1. Confirm three query lines print.
2. Confirm `Union contains DOC-1`.
3. Confirm the empty query list is rejected.
4. Confirm retrieval uses pgvector.
