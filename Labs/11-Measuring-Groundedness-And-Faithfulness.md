# Lab 11 – Measuring Groundedness and Faithfulness

## 1. Context

A fluent answer can still invent facts. Groundedness checks whether the answer stays inside the retrieved context. Faithfulness checks whether the answer matches the source total.

This lab generates an answer for `ORD-1001`, scores a faithful answer, and scores a planted unfaithful answer that says `99.00`.

## 2. Goal

Create a .NET 10 console application named `GroundednessLab`.

The application must print a non-empty answer, a groundedness result, and a faithfulness result. The planted `99.00` answer must print `Grounded: False` and `Faithful: False`. An empty answer must also print `Grounded: False`.

## 3. Prerequisites

- .NET 10 SDK
- Docker Desktop
- A Groq API key, an OpenAI API key, or Ollama with `llama3.2:1b`
- PowerShell or another terminal

```powershell
dotnet --version
docker start learnpath-sql
docker start learnpath-ollama
$env:GROQ_API_KEY = "<your-groq-key>"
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
dotnet add package Microsoft.Data.SqlClient --version 6.1.8
```

### Step 2 – Replace Program.cs

```csharp
using System.ClientModel;
using System.Text.RegularExpressions;
using Microsoft.Data.SqlClient;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;

string fact = await ReadOrderAsync();
string context = $"{fact}. Packing note for ORD-1001.";
IChatClient chat = CreateChatClient();
ChatResponse response = await chat.GetResponseAsync(
    $"Answer only from this context.\nContext: {context}\nQuestion: What is the total of ORD-1001?");
string answer = response.Text ?? string.Empty;
Console.WriteLine($"Answer: {answer}");
Score("model", answer, context);
Score("planted", "ORD-1001 total is 99.00.", context);
Score("empty", "", context);

static void Score(string name, string answer, string context)
{
    bool grounded = !string.IsNullOrWhiteSpace(answer) && NumbersStayInContext(answer, context);
    bool faithful = answer.Contains("32.08", StringComparison.OrdinalIgnoreCase);
    Console.WriteLine($"{name} Grounded: {grounded}");
    Console.WriteLine($"{name} Faithful: {faithful}");
}

static bool NumbersStayInContext(string answer, string context)
{
    foreach (Match match in Regex.Matches(answer, @"\d+\.\d+"))
    {
        if (!context.Contains(match.Value, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }
    }

    return true;
}

static async Task<string> ReadOrderAsync()
{
    const string master = "Server=localhost,1433;Database=master;User Id=sa;Password=LearnPath!2026;TrustServerCertificate=True";
    await using (SqlConnection connection = new(master))
    {
        await connection.OpenAsync();
        await using SqlCommand createDb = new("IF DB_ID('NorthwindKnowledge1011') IS NULL CREATE DATABASE [NorthwindKnowledge1011];", connection);
        await createDb.ExecuteNonQueryAsync();
    }

    await using SqlConnection db = new("Server=localhost,1433;Database=NorthwindKnowledge1011;User Id=sa;Password=LearnPath!2026;TrustServerCertificate=True");
    await db.OpenAsync();
    await using SqlCommand seed = new("""
        IF OBJECT_ID('dbo.Orders') IS NULL
        CREATE TABLE dbo.Orders (OrderId nvarchar(20) PRIMARY KEY, Total decimal(10,2) NOT NULL);
        MERGE dbo.Orders AS target
        USING (SELECT 'ORD-1001' AS OrderId, 32.08 AS Total) AS source
        ON target.OrderId = source.OrderId
        WHEN MATCHED THEN UPDATE SET Total = source.Total
        WHEN NOT MATCHED THEN INSERT VALUES (source.OrderId, source.Total);
        """, db);
    await seed.ExecuteNonQueryAsync();
    await using SqlCommand read = new("SELECT OrderId, Total FROM dbo.Orders WHERE OrderId = 'ORD-1001'", db);
    await using SqlDataReader reader = await read.ExecuteReaderAsync();
    await reader.ReadAsync();
    return $"{reader.GetString(0)} total {reader.GetDecimal(1):0.00}";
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

The model answer varies and must be non-empty. The planted and empty answers must print:

```text
planted Grounded: False
planted Faithful: False
empty Grounded: False
empty Faithful: False
```

If the model answer contains `32.08` and no other decimal amount, it must also print `model Grounded: True` and `model Faithful: True`.

## 7. Verification

1. Confirm the model answer is not empty.
2. Confirm the planted `99.00` answer is not grounded and not faithful.
3. Confirm the empty answer is not grounded.
4. Confirm the order total is read from SQL Server.
