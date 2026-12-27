# Lab 08 – Implementing Parent-Child Document Retrieval

## 1. Context

A child chunk can be the best match, but the answer often needs the parent document. **Parent-child retrieval** finds the child, then loads the parent packing note from SQL Server.

This lab retrieves a child about `lane B`, loads parent `DOC-PACK`, and rejects an unknown child id.

## 2. Goal

Create a .NET 10 console application named `ParentChildLab`.

The application must print the child hit, the parent document containing `32.08`, and `Parent missing: DOC-UNKNOWN`.

## 3. Prerequisites

- .NET 10 SDK
- Docker Desktop
- An OpenAI API key, or Ollama with `nomic-embed-text`
- PowerShell or another terminal

```powershell
dotnet --version
docker start learnpath-sql
docker start learnpath-pgvector
docker start learnpath-ollama
```

This lab is self-contained.

## 4. Step-by-Step Practice

### Step 1 – Create the project

```powershell
mkdir C:\LearnPath\Module10\Lab08
cd C:\LearnPath\Module10\Lab08
dotnet new console -n ParentChildLab -f net10.0
cd ParentChildLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
dotnet add package Microsoft.Data.SqlClient --version 6.1.8
dotnet add package Npgsql --version 10.0.4
dotnet add package Pgvector --version 0.3.2
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Data.SqlClient;
using Microsoft.Extensions.AI;
using Npgsql;
using OpenAI;
using OpenAI.Embeddings;
using Pgvector;

await SeedParentAsync();
await IndexChildrenAsync();
string child = await RetrieveChildAsync("Which lane is ORD-1001 on?");
Console.WriteLine($"Child: {child}");
Console.WriteLine($"Parent: {await LoadParentAsync("DOC-PACK")}");
Console.WriteLine($"Parent: {await LoadParentAsync("DOC-UNKNOWN")}");

static async Task SeedParentAsync()
{
    const string master = "Server=localhost,1433;Database=master;User Id=sa;Password=LearnPath!2026;TrustServerCertificate=True";
    await using (SqlConnection connection = new(master))
    {
        await connection.OpenAsync();
        await using SqlCommand createDb = new("IF DB_ID('NorthwindKnowledge1008') IS NULL CREATE DATABASE [NorthwindKnowledge1008];", connection);
        await createDb.ExecuteNonQueryAsync();
    }

    await using SqlConnection db = new("Server=localhost,1433;Database=NorthwindKnowledge1008;User Id=sa;Password=LearnPath!2026;TrustServerCertificate=True");
    await db.OpenAsync();
    await using SqlCommand seed = new("""
        IF OBJECT_ID('dbo.ParentDocuments') IS NULL
        CREATE TABLE dbo.ParentDocuments (DocumentId nvarchar(40) PRIMARY KEY, Body nvarchar(max) NOT NULL);
        MERGE dbo.ParentDocuments AS target
        USING (SELECT 'DOC-PACK' AS DocumentId, 'Parent packing note. ORD-1001 Northwind Retail total 32.08. Staged on lane B at WH-NORTH.' AS Body) AS source
        ON target.DocumentId = source.DocumentId
        WHEN MATCHED THEN UPDATE SET Body = source.Body
        WHEN NOT MATCHED THEN INSERT VALUES (source.DocumentId, source.Body);
        """, db);
    await seed.ExecuteNonQueryAsync();
}

static async Task IndexChildrenAsync()
{
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> child = await embeddings.GenerateAsync("Staged on lane B.");
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await ExecuteAsync(connection, "CREATE EXTENSION IF NOT EXISTS vector");
    await connection.ReloadTypesAsync();
    await ExecuteAsync(connection, $"DROP TABLE IF EXISTS rag_chunks_10_08; CREATE TABLE rag_chunks_10_08 (parent_id text, child_text text, embedding vector({child.Vector.Length}))");
    await using NpgsqlCommand insert = new("INSERT INTO rag_chunks_10_08 (parent_id, child_text, embedding) VALUES ($1, $2, $3)", connection);
    insert.Parameters.AddWithValue("DOC-PACK");
    insert.Parameters.AddWithValue("Staged on lane B.");
    insert.Parameters.AddWithValue(new Vector(child.Vector.ToArray()));
    await insert.ExecuteNonQueryAsync();
}

static async Task<string> RetrieveChildAsync(string question)
{
    IEmbeddingGenerator<string, Embedding<float>> embeddings = CreateEmbeddingGenerator();
    Embedding<float> query = await embeddings.GenerateAsync(question);
    NpgsqlDataSourceBuilder builder = new("Host=localhost;Port=5433;Username=learnpath;Password=LearnPath!2026;Database=learnpath");
    builder.UseVector();
    await using NpgsqlDataSource dataSource = builder.Build();
    await using NpgsqlConnection connection = await dataSource.OpenConnectionAsync();
    await using NpgsqlCommand search = new("SELECT parent_id, child_text FROM rag_chunks_10_08 ORDER BY embedding <=> $1 LIMIT 1", connection);
    search.Parameters.AddWithValue(new Vector(query.Vector.ToArray()));
    await using NpgsqlDataReader reader = await search.ExecuteReaderAsync();
    await reader.ReadAsync();
    return $"{reader.GetString(0)} {reader.GetString(1)}";
}

static async Task<string> LoadParentAsync(string documentId)
{
    await using SqlConnection db = new("Server=localhost,1433;Database=NorthwindKnowledge1008;User Id=sa;Password=LearnPath!2026;TrustServerCertificate=True");
    await db.OpenAsync();
    await using SqlCommand command = new("SELECT Body FROM dbo.ParentDocuments WHERE DocumentId = @id", db);
    command.Parameters.AddWithValue("@id", documentId);
    string? body = (string?)await command.ExecuteScalarAsync();
    return body ?? $"Parent missing: {documentId}";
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

```text
Child: DOC-PACK Staged on lane B.
Parent: Parent packing note. ORD-1001 Northwind Retail total 32.08. Staged on lane B at WH-NORTH.
Parent: Parent missing: DOC-UNKNOWN
```

## 7. Verification

1. Confirm the child hit names parent `DOC-PACK`.
2. Confirm the parent body contains `32.08`.
3. Confirm the unknown parent prints `Parent missing: DOC-UNKNOWN`.
4. Confirm the parent is loaded from SQL Server.
