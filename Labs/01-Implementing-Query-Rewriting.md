# Lab 01 – Implementing Query Rewriting

## 1. Context

A warehouse user often asks a vague question such as `how much did they pay for the tea order?`. Query rewriting turns that question into a search query that names `ORD-1001` or `SKU-TEA`.

This lab rewrites two questions, retrieves from pgvector, and rejects an empty question.

## 2. Goal

Create a .NET 10 console application named `QueryRewriteLab`.

The application must print a non-empty rewritten query, a retrieved passage that contains `ORD-1001`, and reject an empty question.

## 3. Prerequisites

- .NET 10 SDK
- Docker Desktop
- A Groq API key, an OpenAI API key, or Ollama with `llama3.2:1b`
- An OpenAI API key, or Ollama with `nomic-embed-text`
- PowerShell or another terminal

```powershell
dotnet --version
docker start learnpath-pgvector
docker start learnpath-ollama
$env:GROQ_API_KEY = "<your-groq-key>"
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
dotnet add package Npgsql --version 10.0.4
dotnet add package Pgvector --version 0.3.2
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using Npgsql;
using OpenAI;
using OpenAI.Chat;
using OpenAI.Embeddings;
using Pgvector;

await IndexAsync();
await RunAsync("how much did they pay for the tea order?");
await RunAsync("where was the Northwind mug packed?");
await RunAsync("   ");

static async Task RunAsync(string original)
{
    if (string.IsNullOrWhiteSpace(original))
    {
        Console.WriteLine("Question '': rejected");
        return;
    }

    IChatClient chat = CreateChatClient();
    ChatResponse rewrite = await chat.GetResponseAsync(
        "Rewrite the user question as a short search query for Northwind order documents. " +
        "Keep order identifiers and product names if they are implied. Reply with the query only.\n" +
        $"Question: {original}");
    string rewritten = string.IsNullOrWhiteSpace(rewrite.Text) ? original : rewrite.Text.Trim();
    string retrieved = await RetrieveAsync(rewritten);
    Console.WriteLine($"Original: {original}");
    Console.WriteLine($"Rewritten: {rewritten}");
    Console.WriteLine($"Retrieved: {retrieved}");
}

static async Task IndexAsync()
{
    var chunks = new[]
    {
        "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50. SKU-MUG 7.08. Packed at WH-NORTH.",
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
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_01; CREATE TABLE rag_chunks_10_01 (chunk_text text not null, embedding vector({first.Vector.Length}) not null)");
    foreach (string chunk in chunks)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(chunk);
        await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_01 (chunk_text, embedding) VALUES ($1, $2)", connection);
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
    await using NpgsqlCommand search = new("SELECT chunk_text FROM rag_chunks_10_01 ORDER BY embedding <=> $1 LIMIT 1", connection);
    search.Parameters.AddWithValue(new Vector(embedding.Vector.ToArray()));
    return (string?)await search.ExecuteScalarAsync() ?? string.Empty;
}

static async Task ExecuteAsync(NpgsqlConnection connection, string sql)
{
    await using NpgsqlCommand command = new(sql, connection);
    await command.ExecuteNonQueryAsync();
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

The rewritten text varies. The first retrieved passage must contain `ORD-1001`. The empty question must print:

```text
Question '': rejected
```

## 7. Verification

1. Confirm the first rewritten query is not empty.
2. Confirm the first retrieved passage contains `ORD-1001`.
3. Confirm the second question also prints a rewritten query and a retrieved passage.
4. Confirm the empty question is rejected.
