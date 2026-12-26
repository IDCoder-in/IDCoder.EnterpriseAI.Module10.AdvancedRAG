# Lab 09 – Implementing Multi-Document Question Answering

## 1. Context

Some questions need more than one document. Multi-document question answering retrieves several passages, then asks the model to answer from the combined context.

This lab retrieves the Northwind packing note and the Contoso restock note, then answers a question that needs both.

## 2. Goal

Create a .NET 10 console application named `MultiDocumentQaLab`.

The application must print both retrieved documents and a non-empty answer that mentions `ORD-1001` or `32.08`.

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
mkdir C:\LearnPath\Module10\Lab09
cd C:\LearnPath\Module10\Lab09
dotnet new console -n MultiDocumentQaLab -f net10.0
cd MultiDocumentQaLab
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;

string[] documents =
[
    "DOC-1 ORD-1001 Northwind Retail packing note. Total 32.08. SKU-TEA 12.50.",
    "DOC-2 Contoso Cafe restock note. SKU-TEA quantity 20."
];

Console.WriteLine("Context:");
foreach (string document in documents)
{
    Console.WriteLine(document);
}

string question = "What is the ORD-1001 total, and which customer restocked SKU-TEA?";
IChatClient chat = CreateChatClient();
ChatResponse response = await chat.GetResponseAsync(
    "Answer only from the documents. Mention ORD-1001, 32.08, and Contoso Cafe.\n" +
    string.Join('\n', documents) +
    $"\nQuestion: {question}");
Console.WriteLine($"Answer: {response.Text}");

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

The answer varies. Both documents must be printed. The answer must be non-empty and must mention `ORD-1001` or `32.08`.

## 7. Verification

1. Confirm `DOC-1` and `DOC-2` are printed.
2. Confirm the answer is not empty.
3. Confirm the answer mentions `ORD-1001` or `32.08`.
4. Confirm chat uses Groq, OpenAI, or Ollama.
