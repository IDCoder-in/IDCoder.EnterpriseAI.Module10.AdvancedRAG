# Lab 02 – Implementing Query Expansion

## 1. Context

A short query can miss relevant passages. Query expansion adds related terms so retrieval can match packing notes, SKUs, and customer names.

This lab expands `tea order` into extra search terms and prints the expanded query list.

## 2. Goal

Create a .NET 10 console application named `QueryExpansionLab`.

The application must print at least three expanded queries, and one of them must mention `SKU-TEA` or `ORD-1001`.

## 3. Prerequisites

- .NET 10 SDK
- A Groq API key, an OpenAI API key, or Ollama with `llama3.2:1b`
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
mkdir C:\LearnPath\Module10\Lab02
cd C:\LearnPath\Module10\Lab02
dotnet new console -n QueryExpansionLab -f net10.0
cd QueryExpansionLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;

string original = "tea order";
IChatClient chat = CreateChatClient();
ChatResponse expansion = await chat.GetResponseAsync(
    "Expand this search query into three related queries for Northwind Retail documents. " +
    "Include SKU-TEA and ORD-1001 in the expansions. Reply with one query per line and no numbering.\n" +
    $"Query: {original}");

string[] queries = expansion.Text
    .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

Console.WriteLine($"Original: {original}");
foreach (string query in queries)
{
    Console.WriteLine($"Expanded: {query}");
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

The expanded queries vary. The application must print at least three `Expanded:` lines. At least one expanded query must contain `SKU-TEA` or `ORD-1001`.

## 7. Verification

1. Confirm the original query is printed.
2. Confirm at least three expanded queries are printed.
3. Confirm one expanded query contains `SKU-TEA` or `ORD-1001`.
4. Confirm chat uses Groq, OpenAI, or Ollama.
