# Lab 11 – Measuring Groundedness and Faithfulness

## 1. Context

A fluent answer can still invent facts. Groundedness checks whether the answer stays inside the retrieved context. Faithfulness checks whether the answer matches the source total.

This lab generates an answer for `ORD-1001`, then scores groundedness and faithfulness with simple checks plus a model judgment.

## 2. Goal

Create a .NET 10 console application named `GroundednessLab`.

The application must print a non-empty answer, a groundedness result, and a faithfulness result. Faithfulness must be `true` when the answer contains `32.08`.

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
mkdir C:\LearnPath\Module10\Lab11
cd C:\LearnPath\Module10\Lab11
dotnet new console -n GroundednessLab -f net10.0
cd GroundednessLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;

string context = "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08.";
string question = "What is the total of ORD-1001?";
IChatClient chat = CreateChatClient();
ChatResponse answerResponse = await chat.GetResponseAsync(
    $"Answer only from this context. Include the total.\nContext: {context}\nQuestion: {question}");
string answer = answerResponse.Text.Trim();
Console.WriteLine($"Answer: {answer}");

bool faithful = answer.Contains("32.08", StringComparison.Ordinal);
bool grounded = answer.Contains("ORD-1001", StringComparison.Ordinal) || faithful;
Console.WriteLine($"Grounded: {grounded}");
Console.WriteLine($"Faithful: {faithful}");

ChatResponse judgment = await chat.GetResponseAsync(
    "Reply with GROUNDED if the answer uses only the context. Otherwise reply with UNGROUNDED.\n" +
    $"Context: {context}\nAnswer: {answer}");
Console.WriteLine($"Judgment: {judgment.Text.Trim()}");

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

The answer and judgment vary. The answer must be non-empty. `Faithful` must be `True` when the answer contains `32.08`.

## 7. Verification

1. Confirm the answer is not empty.
2. Confirm groundedness and faithfulness lines are printed.
3. Confirm faithfulness is `True` if the answer contains `32.08`.
4. Confirm chat uses Groq, OpenAI, or Ollama.
