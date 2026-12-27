# Lab 12 – Optimizing RAG Performance and Cost

## 1. Context

RAG cost grows with retrieved tokens and extra model calls. This lab compares a full-document prompt with a short retrieved chunk, then repeats the short question through Redis so the second lookup is a cache hit. An empty question is rejected.

## 2. Goal

Create a .NET 10 console application named `RagCostLab`.

The application must print token counts and elapsed milliseconds for a full-context call and a retrieved-chunk call. Both answers must be non-empty. The first Redis lookup must print `Cache: miss`. The repeated lookup must print `Cache: hit`. An empty question must print `Question '': rejected`.

## 3. Prerequisites

- .NET 10 SDK
- Docker Desktop
- A Groq API key, an OpenAI API key, or Ollama with `llama3.2:1b`
- PowerShell or another terminal

```powershell
dotnet --version
docker start learnpath-redis
docker start learnpath-ollama
$env:GROQ_API_KEY = "<your-groq-key>"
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
dotnet add package StackExchange.Redis --version 2.8.16
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using System.Diagnostics;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;
using StackExchange.Redis;

string fullContext = """
    ORD-1001 Northwind Retail packing note. SKU-TEA 12.50. SKU-MUG 7.08. Total 32.08.
    Warehouse SOP. Cold-pack tea. Keep the mug upright. Courier pickup is 16:00.
    Finance invoice. Margin 4.20. Payment terms Net 15.
    """;
string shortContext = "ORD-1001 Northwind Retail total 32.08.";
string question = "What is the total of ORD-1001?";

await AskAsync("full", fullContext, question);
string shortAnswer = await AskAsync("short", shortContext, question);

await using ConnectionMultiplexer redis = await ConnectionMultiplexer.ConnectAsync("localhost:6379");
IDatabase cache = redis.GetDatabase();
string cacheKey = "rag:cost:ORD-1001";
await cache.KeyDeleteAsync(cacheKey);

if (await cache.StringGetAsync(cacheKey) is { HasValue: true } cached)
{
    Console.WriteLine("Cache: hit");
    Console.WriteLine($"cached answer {cached}");
}
else
{
    Console.WriteLine("Cache: miss");
    await cache.StringSetAsync(cacheKey, shortAnswer, TimeSpan.FromMinutes(10));
}

if (await cache.StringGetAsync(cacheKey) is { HasValue: true } repeated)
{
    Console.WriteLine("Cache: hit");
    Console.WriteLine($"cached answer {repeated}");
}

await AskAsync("empty", shortContext, "   ");

static async Task<string> AskAsync(string name, string context, string question)
{
    if (string.IsNullOrWhiteSpace(question))
    {
        Console.WriteLine("Question '': rejected");
        return string.Empty;
    }

    IChatClient chat = CreateChatClient();
    Stopwatch watch = Stopwatch.StartNew();
    ChatResponse response = await chat.GetResponseAsync(
        "Reply with one sentence. Copy the decimal total from the context. Do not copy digits from the order id.\n" +
        $"Context: {context}\nQuestion: {question}");
    watch.Stop();
    string answer = response.Text ?? string.Empty;
    int tokens = context.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length;
    Console.WriteLine($"{name} tokens {tokens}");
    Console.WriteLine($"{name} ms {watch.ElapsedMilliseconds}");
    Console.WriteLine($"{name} answer {answer}");
    return answer;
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

Elapsed times vary. The short context token count must be smaller than the full context token count. Both answers must be non-empty. Redis must print `Cache: miss` and then `Cache: hit`. The empty question must print `Question '': rejected`.

## 7. Verification

1. Confirm the short token count is smaller than the full token count.
2. Confirm both answers are not empty.
3. Confirm the first Redis lookup prints `Cache: miss`.
4. Confirm the repeated lookup prints `Cache: hit` and the cached answer.
5. Confirm the empty question is rejected.
