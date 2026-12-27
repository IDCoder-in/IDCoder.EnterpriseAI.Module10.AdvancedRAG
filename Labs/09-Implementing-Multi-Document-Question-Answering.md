# Lab 09 – Implementing Multi-Document Question Answering

## 1. Context

Some questions need more than one document. `What was packed for ORD-1001 and what is the mug price?` needs the packing note and the catalog note.

This lab retrieves two documents, asks the model to answer from both, and rejects an empty question plus a weather question that has no matching documents.

## 2. Goal

Create a .NET 10 console application named `MultiDocumentQaLab`.

The application must print two source ids for each packing question, a non-empty answer, `Question '': rejected` for an empty question, and `No sources: rejected` for the weather question.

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
mkdir C:\LearnPath\Module10\Lab09
cd C:\LearnPath\Module10\Lab09
dotnet new console -n MultiDocumentQaLab -f net10.0
cd MultiDocumentQaLab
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
await AskAsync("What was packed for ORD-1001 and what is the mug price?");
await AskAsync("What is the SKU-MUG price and the ORD-1001 total?");
await AskAsync("What is the weather in warehouse WH-NORTH?");
await AskAsync("   ");

static async Task AskAsync(string question)
{
    if (string.IsNullOrWhiteSpace(question))
    {
        Console.WriteLine("Question '': rejected");
        return;
    }

    List<string> sources = await RetrieveAsync(question, 2);
    if (!HasSupportingSource(question, sources))
    {
        Console.WriteLine("No sources: rejected");
        return;
    }

    foreach (string source in sources)
    {
        Console.WriteLine($"Source: {source}");
    }

    IChatClient chat = CreateChatClient();
    ChatResponse response = await chat.GetResponseAsync(
        "Answer in one sentence using only these sources. Copy SKU names, prices, and totals exactly.\n" +
        $"{string.Join("\n", sources)}\nQuestion: {question}");
    Console.WriteLine($"Answer: {response.Text}");
}

static bool HasSupportingSource(string question, List<string> sources)
{
    string[] tokens = question.Split([' ', '?', ',', '.'], StringSplitOptions.RemoveEmptyEntries);
    return sources.Any(source => tokens.Any(token =>
        token.Length >= 4 && source.Contains(token, StringComparison.OrdinalIgnoreCase)));
}

static async Task IndexAsync()
{
    var chunks = new[]
    {
        "DOC-PACK ORD-1001 packed SKU-TEA and SKU-MUG. Total 32.08.",
        "DOC-CATALOG SKU-MUG ceramic mug price 7.08.",
        "DOC-CAFE Contoso Cafe restock note for SKU-TEA."
    };
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> first = await embeddings.GenerateAsync(chunks[0]);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await ExecuteAsync(connection, "CREATE EXTENSION IF NOT EXISTS vector");
    await connection.ReloadTypesAsync();
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_09; CREATE TABLE rag_chunks_10_09 (chunk_text text, embedding vector({first.Vector.Length}))");
    foreach (string chunk in chunks)
    {
        Embedding<float> embedding = await embeddings.GenerateAsync(chunk);
        await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_09 (chunk_text, embedding) VALUES ($1, $2)", connection);
        insert.Parameters.AddWithValue(chunk);
        insert.Parameters.AddWithValue(new Vector(embedding.Vector.ToArray()));
        await insert.ExecuteNonQueryAsync();
    }
}

static async Task<List<string>> RetrieveAsync(string question, int take)
{
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> query = await embeddings.GenerateAsync(question);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await using NpgsqlCommand search = new("SELECT chunk_text FROM rag_chunks_10_09 ORDER BY embedding <=> $1 LIMIT $2", connection);
    search.Parameters.AddWithValue(new Vector(query.Vector.ToArray()));
    search.Parameters.AddWithValue(take);
    List<string> sources = [];
    await using NpgsqlDataReader reader = await search.ExecuteReaderAsync();
    while (await reader.ReadAsync())
    {
        sources.Add(reader.GetString(0));
    }

    return sources;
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

Each packing question prints two `Source:` lines and a non-empty answer. The weather question prints `No sources: rejected`. The empty question prints `Question '': rejected`.

## 7. Verification

1. Confirm two sources print for the packing question.
2. Confirm the second packing question also prints two sources and a non-empty answer.
3. Confirm the weather question is rejected.
4. Confirm the empty question is rejected.
5. Confirm chat uses Groq, OpenAI, or Ollama.
