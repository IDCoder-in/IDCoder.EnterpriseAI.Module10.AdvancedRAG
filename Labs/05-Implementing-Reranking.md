# Lab 05 – Implementing Reranking

## 1. Context

A first-pass retriever can return several plausible passages. A reranker scores those candidates against the question and keeps the best one for generation.

This lab retrieves three candidates, then asks a chat model to rerank them for `What is the total of ORD-1001?`.

## 2. Goal

Create a .NET 10 console application named `RerankLab`.

The application must print the candidate list and a reranked winner that contains `ORD-1001`.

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
mkdir C:\LearnPath\Module10\Lab05
cd C:\LearnPath\Module10\Lab05
dotnet new console -n RerankLab -f net10.0
cd RerankLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;

string[] candidates =
[
    "DOC-2 Contoso Cafe restock note for SKU-TEA.",
    "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50.",
    "DOC-3 Fabrikam Foods invoice for SKU-MUG 7.08."
];

string question = "What is the total of ORD-1001?";
Console.WriteLine("Candidates:");
foreach (string candidate in candidates)
{
    Console.WriteLine(candidate);
}

IChatClient chat = CreateChatClient();
ChatResponse rerank = await chat.GetResponseAsync(
    "Rerank these passages for the question. Reply with the single best passage only.\n" +
    $"Question: {question}\n" +
    string.Join('\n', candidates));
Console.WriteLine($"Reranked: {rerank.Text.Trim()}");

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

The reranked text varies. The candidate list must include `DOC-1`. The reranked line must contain `ORD-1001`.

## 7. Verification

1. Confirm three candidates are printed.
2. Confirm the reranked passage contains `ORD-1001`.
3. Confirm chat uses Groq, OpenAI, or Ollama.
