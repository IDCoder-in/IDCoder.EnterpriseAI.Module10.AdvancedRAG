# Lab 12 – Optimizing RAG Performance and Cost

## 1. Context

RAG cost grows with retrieved tokens and extra model calls. This lab compares a full-document prompt with a short retrieved chunk, then prints token usage and elapsed time.

## 2. Goal

Create a .NET 10 console application named `RagCostLab`.

The application must print token counts and elapsed milliseconds for a full-context call and a retrieved-chunk call. Both answers must be non-empty.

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
mkdir C:\LearnPath\Module10\Lab12
cd C:\LearnPath\Module10\Lab12
dotnet new console -n RagCostLab -f net10.0
cd RagCostLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using System.Diagnostics;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;

string fullContext =
    "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50. SKU-MUG 7.08. " +
    "DOC-2 Contoso Cafe restock note for SKU-TEA. DOC-3 Fabrikam Foods invoice for SKU-MUG 7.08. " +
    "Warehouse notes, carrier scans, and unrelated catalog text for SKU-TEA and SKU-MUG.";
string retrievedChunk = "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08.";
string question = "What is the total of ORD-1001?";

IChatClient chat = CreateChatClient();
await MeasureAsync(chat, "Full", fullContext, question);
await MeasureAsync(chat, "Retrieved", retrievedChunk, question);

static async Task MeasureAsync(IChatClient chat, string label, string context, string question)
{
    var stopwatch = Stopwatch.StartNew();
    ChatResponse response = await chat.GetResponseAsync(
        $"Answer only from this context.\nContext: {context}\nQuestion: {question}");
    stopwatch.Stop();
    long inputTokens = response.Usage?.InputTokenCount ?? 0;
    long outputTokens = response.Usage?.OutputTokenCount ?? 0;
    Console.WriteLine($"{label}Answer: {response.Text}");
    Console.WriteLine($"{label}Tokens: input={inputTokens} output={outputTokens} total={inputTokens + outputTokens}");
    Console.WriteLine($"{label}ElapsedMs: {stopwatch.ElapsedMilliseconds}");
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

The answers and timings vary. Both answers must be non-empty. Token and elapsed lines must be printed for `Full` and `Retrieved`.

## 7. Verification

1. Confirm both answers are not empty.
2. Confirm token counts are printed for both calls.
3. Confirm elapsed milliseconds are printed for both calls.
4. Confirm chat uses Groq, OpenAI, or Ollama.
