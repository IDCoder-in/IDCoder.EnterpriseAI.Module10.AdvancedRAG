# Lab 09 – Implementing Multi-Document Question Answering

## 1. Context

Some answers are not in **one** document. "Can I still return my mug, and who pays for the parcel?" needs the return rules **and** the price list. "Which kettle is lighter?" needs two product pages.

> **Concept – a detective.** One witness saw the car, another heard the time. Only both statements together solve the case. A detective also notes **who** said what, and notices when two witnesses contradict each other.

| Type | Example |
|---|---|
| **Combine** | A fact from A and a fact from B |
| **Compare** | The same fact from A and from B |
| **Conflict** | A and B say different things |

## 2. Goal

- See an incomplete answer from only one document.
- Combine facts from several documents.
- Compare: let the model read and let C# calculate.
- Show conflicts instead of hiding them.

## 3. Prerequisites

- .NET 10 SDK (`dotnet --version` prints `10.0.x`)
- PowerShell or another terminal
- **One** AI provider: local Ollama (free, used for the outputs in this lab), a Groq API key, or an OpenAI API key

Local setup with Docker Desktop. The `docker run` line is needed only the first time:

```powershell
docker run -d --name learnpath-ollama -p 11434:11434 ollama/ollama
docker start learnpath-ollama
docker exec learnpath-ollama ollama pull qwen2.5:3b
docker exec learnpath-ollama ollama pull nomic-embed-text
```

To use a hosted provider instead, set its key in the terminal. Never write a key in a source file.

```powershell
$env:GROQ_API_KEY = "<your-groq-key>"
# or
$env:OPENAI_API_KEY = "<your-openai-key>"
```

Groq has no embedding model. With only a Groq key, the lab uses Groq for chat and local Ollama for embeddings.

This lab stands alone. You do not need code from any other lab.

## 4. Step-by-Step Practice

### Step 1 – Create the project

```powershell
mkdir C:\LearnPath\Module10\Lab09
cd C:\LearnPath\Module10\Lab09
dotnet new console -n MultiDocument -f net10.0
cd MultiDocument
dotnet add package Microsoft.Extensions.AI --version 11.1.0
dotnet add package Microsoft.Extensions.AI.OpenAI --version 11.1.0
```

**Replace the entire file:** `Program.cs`

```csharp
// dotnet run        -> runs every part
// dotnet run -- 2   -> runs only part 2
Console.OutputEncoding = System.Text.Encoding.UTF8;   // show é, ₹ and emoji correctly
string only = args.FirstOrDefault() ?? "all";
```

Each step below adds one small file (one idea) and one line here, so you can run the ideas one at a time.

**Create:** `Ai.cs`

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;

public static class Ai
{
    public static string Provider { get; private set; } = "";
    public static IChatClient Chat { get; } = CreateChatClient();

    // Sends one prompt (plus an optional system message) and returns the reply text.
    public static async Task<string> AskAsync(
        string prompt, string? system = null, float temperature = 0f, int maxTokens = 200)
    {
        List<ChatMessage> messages = [];
        if (system is not null) messages.Add(new ChatMessage(ChatRole.System, system));
        messages.Add(new ChatMessage(ChatRole.User, prompt));

        ChatResponse response = await Chat.GetResponseAsync(messages, Options(temperature, maxTokens));
        return response.Text.Trim();
    }

    // The Groq model "thinks" before it answers, and thinking uses output tokens too.
    public static ChatOptions Options(float temperature = 0f, int maxTokens = 200) => new()
    {
        Temperature = temperature,
        MaxOutputTokens = Provider == "Groq" ? maxTokens + 1000 : maxTokens
    };

    private static IChatClient CreateChatClient()
    {
        string? groqKey = Environment.GetEnvironmentVariable("GROQ_API_KEY");
        if (!string.IsNullOrWhiteSpace(groqKey))
            return Connect("Groq", "openai/gpt-oss-20b", groqKey, "https://api.groq.com/openai/v1");

        string? openAiKey = Environment.GetEnvironmentVariable("OPENAI_API_KEY");
        if (!string.IsNullOrWhiteSpace(openAiKey))
            return Connect("OpenAI", "gpt-4.1-mini", openAiKey, "https://api.openai.com/v1");

        string localModel = Environment.GetEnvironmentVariable("OLLAMA_MODEL") ?? "qwen2.5:3b";
        return Connect("Ollama", localModel, "ollama", "http://localhost:11434/v1");
    }

    private static IChatClient Connect(string provider, string model, string key, string endpoint)
    {
        Provider = provider;
        OpenAIClientOptions options = new()
        {
            Endpoint = new Uri(endpoint),
            NetworkTimeout = TimeSpan.FromMinutes(3)
        };
        return new OpenAIClient(new ApiKeyCredential(key), options).GetChatClient(model).AsIChatClient();
    }
}
```

`Ai.cs` is plumbing, not the lesson. It picks a provider (Groq, then OpenAI, then local Ollama) and gives you `Ai.AskAsync(prompt)`, which sends one prompt and returns the text. Temperature is `0` by default, so that two runs differ because of **your change**, not because of chance.

**Create:** `Embed.cs`

```csharp
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;

public static class Embed
{
    public static IEmbeddingGenerator<string, Embedding<float>> Generator { get; } = Create();

    public static async Task<float[]> TextAsync(string text) =>
        (await Generator.GenerateAsync(text)).Vector.ToArray();

    // 1.0 = same direction (same meaning), near 0 = unrelated.
    public static double Cosine(float[] a, float[] b)
    {
        double dot = 0, lengthA = 0, lengthB = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            lengthA += a[i] * a[i];
            lengthB += b[i] * b[i];
        }
        return dot / (Math.Sqrt(lengthA) * Math.Sqrt(lengthB));
    }

    private static IEmbeddingGenerator<string, Embedding<float>> Create()
    {
        string? openAiKey = Environment.GetEnvironmentVariable("OPENAI_API_KEY");
        if (!string.IsNullOrWhiteSpace(openAiKey))
            return new OpenAIClient(openAiKey)
                .GetEmbeddingClient("text-embedding-3-small").AsIEmbeddingGenerator();

        OpenAIClientOptions local = new() { Endpoint = new Uri("http://localhost:11434/v1") };
        return new OpenAIClient(new ApiKeyCredential("ollama"), local)
            .GetEmbeddingClient("nomic-embed-text").AsIEmbeddingGenerator();
    }
}
```

`Embed.cs` is plumbing. It picks an embedding provider (OpenAI, otherwise local Ollama) and offers `Embed.TextAsync(text)` and `Embed.Cosine(a, b)`.

**Create:** `Library.cs`

```csharp
public static class Library
{
    public static readonly Dictionary<string, string> Docs = new()
    {
        ["returns.txt"] = "You can send unused products back within 14 days.",
        ["prices.txt"] = "A return parcel costs 4.90. The customer pays for it.",
        ["travel-kettle.txt"] = "The travel kettle weighs 0.6 kg, holds 0.5 litres and costs 19.90.",
        ["classic-kettle.txt"] = "The classic kettle weighs 1.1 kg, holds 1.5 litres and costs 49.90.",
        ["glass-kettle.txt"] = "The glass kettle weighs 1.4 kg, holds 1.7 litres and costs 39.90."
    };

    public static async Task<string[]> SearchAsync(string question, int top)
    {
        float[] q = await Embed.TextAsync(question);
        List<(string Name, double Score)> scored = [];
        foreach (var (name, text) in Docs) scored.Add((name, Embed.Cosine(q, await Embed.TextAsync(text))));
        return scored.OrderByDescending(s => s.Score).Take(top).Select(s => s.Name).ToArray();
    }

    public static string AsText(IEnumerable<string> names) => string.Join("\n", names.Select(n => $"[{n}] {Docs[n]}"));
}
```

### Step 2 – One document is not enough

> **Concept.** If a question has two parts, the facts can be in two documents. With only one document, the model cannot know the second part. Ask for each part on its own line, so that a gap becomes visible.

**Create:** `OneOrTwo.cs`

```csharp
public static class OneOrTwo
{
    public static async Task RunAsync()
    {
        const string question = "I want to send an unused mug back. How many days do I have, and what does the parcel cost?";
        foreach (int top in new[] { 1, 2 })
        {
            string[] names = await Library.SearchAsync(question, top);
            string answer = await Ai.AskAsync($"""
                Sources:
                {Library.AsText(names)}

                Question: {question}

                Answer both parts with facts from the sources, in this form:
                Days: ...
                Cost: ...
                If a fact is missing in the sources, write: not found
                """, maxTokens: 60);
            Console.WriteLine($"top {top} [{string.Join(", ", names)}]\n{answer}\n");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await OneOrTwo.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
top 1 [returns.txt]
Days: 14
Cost: not found

top 2 [returns.txt, prices.txt]
Days: 14
Cost: 4.90
```

The form with two lines makes sure that a **missing part is visible**. In free text, a model often answers only the part that it knows, and nobody notices the gap.

### Step 3 – Compare: the model reads, C# calculates

> **Concept – map and reduce.** Do not give all documents to the model at once and ask "Which one is the lightest?". Small models mix up numbers. Instead:
>
> - **Map:** read *one* document at a time and extract the values.
> - **Reduce:** compare the values in C#.

**Create:** `Compare.cs`

```csharp
using System.ComponentModel;
using Microsoft.Extensions.AI;

public sealed record Kettle(
    [property: Description("Weight in kg")] double Weight,
    [property: Description("Capacity in litres")] double Litres,
    [property: Description("Price")] double Price);

public static class Compare
{
    public static async Task RunAsync()
    {
        string[] names = Library.Docs.Keys.Where(n => n.Contains("kettle")).ToArray();
        Dictionary<string, Kettle> table = [];
        foreach (string name in names)                                                      // map: one document at a time
        {
            ChatResponse<Kettle> r = await Ai.Chat.GetResponseAsync<Kettle>($"Read the values from this text:\n{Library.Docs[name]}", Ai.Options(maxTokens: 60));
            if (r.TryGetResult(out Kettle? k)) table[name] = k;
            else Console.WriteLine($"{name}: could not be read");
        }
        var c = System.Globalization.CultureInfo.InvariantCulture;
        foreach (var (name, k) in table) Console.WriteLine(string.Create(c, $"{name,-19} {k.Weight:0.0} kg  {k.Litres:0.0} l  {k.Price:0.00}"));

        Console.WriteLine($"lightest         : {table.MinBy(t => t.Value.Weight).Key}");     // reduce: exact calculation
        Console.WriteLine($"cheapest for 1 l : {table.Where(t => t.Value.Litres >= 1).MinBy(t => t.Value.Price).Key}");
        Console.WriteLine(string.Create(c, $"difference in price classic - glass: {table["classic-kettle.txt"].Price - table["glass-kettle.txt"].Price:0.00}"));
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await Compare.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
travel-kettle.txt   0.6 kg  0.5 l  19.90
classic-kettle.txt  1.1 kg  1.5 l  49.90
glass-kettle.txt    1.4 kg  1.7 l  39.90
lightest         : travel-kettle.txt
cheapest for 1 l : glass-kettle.txt
difference in price classic - glass: 10.00
```

Once you have the table, you can answer many comparison questions without another model call. The map step also works for 100 documents, because each call stays small.

### Step 4 – Documents that contradict each other

> **Concept.** Two documents say different things, and nothing tells you which one is right. A model often picks one **silently**. It is better to show the conflict. Read the fact from each document separately, and compare in C#.

**Create:** `Conflict.cs`

```csharp
using System.Text.RegularExpressions;

public static class Conflict
{
    public static async Task RunAsync()
    {
        Dictionary<string, string> docs = new()
        {
            ["website.txt"] = "Products can be sent back within 14 days.",
            ["flyer.txt"] = "Our promise: 30 days to send products back!",
            ["mail.txt"] = "You have 14 days to return a product."
        };
        const string question = "How many days do customers have to send products back?";
        string all = string.Join("\n", docs.Select(d => $"[{d.Key}] {d.Value}"));
        Console.WriteLine("all at once: " + await Ai.AskAsync($"Sources:\n{all}\n\n{question} Answer in one short sentence.", maxTokens: 50));

        Dictionary<string, string> facts = [];
        foreach (var (name, text) in docs)
            facts[name] = Regex.Match(await Ai.AskAsync($"Text: {text}\n\n{question} Reply with the number only.", maxTokens: 10), @"\d+").Value;

        var groups = facts.GroupBy(f => f.Value).ToList();
        Console.WriteLine(groups.Count == 1
            ? $"checked    : {groups[0].Key} days"
            : $"checked    : CONFLICT: {string.Join("; ", groups.Select(g => $"{g.Key} days ({string.Join(", ", g.Select(f => f.Key))})"))}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Conflict.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
all at once: Customers have 14 days to send products back according to the sources.
checked    : CONFLICT: 14 days (website.txt, mail.txt); 30 days (flyer.txt)
```

Do not decide by majority: two old documents can be wrong together. Use the date or the most official source (Lab 06), and tell the owner of the documents about the conflict.

### Step 5 – Name each source

> **Concept.** If you mix all documents in one call, you must trust the model to name the right source. If each fact has its own call, your program already knows the source.

**Create:** `NameSources.cs`

```csharp
public static class NameSources
{
    public static async Task RunAsync()
    {
        string[] names = ["returns.txt", "prices.txt"];
        List<string> facts = [];
        foreach (string name in names)
            facts.Add($"{await Ai.AskAsync($"Text: {Library.Docs[name]}\n\nA customer wants to send a product back. Write the important fact for them from this text as one short sentence.", maxTokens: 40)} ({name})");
        Console.WriteLine(string.Join("\n", facts));
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await NameSources.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
The important fact for the customer from the text is that they can send unused products back within 14 days. (returns.txt)
The cost to return a parcel is 4.90, which the customer needs to pay. (prices.txt)
```

Each fact comes from its own call, so C# **knows** the source and can add it. The model cannot mix them up.

## 5. Execution

Run every part in order:

```powershell
dotnet run
```

Or run one part, for example part 2:

```powershell
dotnet run -- 2
```

Your finished `Program.cs`:

```csharp
// dotnet run        -> runs every part
// dotnet run -- 2   -> runs only part 2
Console.OutputEncoding = System.Text.Encoding.UTF8;   // show é, ₹ and emoji correctly
string only = args.FirstOrDefault() ?? "all";

if (only is "all" or "1") await OneOrTwo.RunAsync();
if (only is "all" or "2") await Compare.RunAsync();
if (only is "all" or "3") await Conflict.RunAsync();
if (only is "all" or "4") await NameSources.RunAsync();
```

## 6. Expected Output

The wording depends on the model.

| Question | Method |
|---|---|
| Combine facts | More chunks, one line for each part |
| Compare or calculate | Read each document alone, calculate in C# |
| Possible conflict | Read each document alone, compare |

## 7. Verification

1. Part 1: with one document, a part is missing.
2. Part 2: check the table against the texts, and the three results against the table.
3. Part 3: the conflict names the documents on both sides.
4. **Try it.** Add a fourth kettle and ask for the best price per litre.
5. **Think.** What does map and reduce cost for 1,000 documents? (1,000 calls. Extract the values once while indexing, and store them as metadata.)

**Key takeaways**

- One document is not always enough. Make missing parts visible.
- The model reads single documents, and C# compares.
- Show conflicts openly.

Next: [Lab 10 – Evaluating RAG Retrieval Quality](10-Evaluating-RAG-Retrieval-Quality.md)
