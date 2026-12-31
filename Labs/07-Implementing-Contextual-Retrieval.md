# Lab 07 – Implementing Contextual Retrieval

## 1. Context

Chunks are cut out of a document, and they lose their surroundings. "Press the button for 3 seconds to reset it." Which button? Of which device? In the manual it was clear, because the title was "Travel kettle". In the chunk it is lost.

**Contextual retrieval** adds this lost information to each chunk **before** the embedding is created.

> **Concept – a photo without a label.** You find an old photo: a beach and two people. Nobody knows who or where. With a note on the back, "Aunt Ida and Karl, Rügen, 1987", everything is clear. Contextual retrieval writes the note on the back of each chunk.

```text
bare chunk     : Press the button for 3 seconds to reset it.
with context   : Travel kettle manual, chapter Reset: Press the button for 3 seconds to reset it.
```

## 2. Goal

- See two chunks that the search cannot distinguish.
- Add context from titles, for free.
- Let a model write the context when there are no titles.
- Compare the hit rate and the cost.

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
mkdir C:\LearnPath\Module10\Lab07
cd C:\LearnPath\Module10\Lab07
dotnet new console -n ContextualRetrieval -f net10.0
cd ContextualRetrieval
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

**Create:** `Manuals.cs`

```csharp
public sealed record Part(string Device, string Chapter, string Text)
{
    public string WithTitle => $"{Device}, {Chapter}: {Text}";
}

public static class Manuals
{
    public static readonly Part[] Parts =
    [
        new("Travel kettle", "Reset", "Press the button for 3 seconds to reset it."),
        new("Travel kettle", "Power", "It needs 230 volts."),
        new("Travel kettle", "Cleaning", "Wipe it with a soft cloth."),
        new("Tea timer", "Reset", "Press the button for 10 seconds to reset it."),
        new("Tea timer", "Power", "It needs two AAA batteries."),
        new("Tea timer", "Cleaning", "Wipe it with a dry paper towel.")
    ];

    public static async Task<(int Index, double Score)[]> RankAsync(string question, IEnumerable<string> texts)
    {
        float[] q = await Embed.TextAsync(question);
        List<(int, double)> scored = [];
        foreach (string t in texts) scored.Add((scored.Count, Embed.Cosine(q, await Embed.TextAsync(t))));
        return scored.OrderByDescending(s => s.Item2).ToArray();
    }
}
```

### Step 2 – Bare chunks and chunks with a title

> **Concept.** Put the device and the chapter in front of the text **before** you create the embedding. The vector then describes the content **and** where it belongs.

**Create:** `BareOrTitle.cs`

```csharp
public static class BareOrTitle
{
    public static async Task RunAsync()
    {
        foreach (string question in new[] { "How do I reset the tea timer?", "What power does the travel kettle need?" })
        {
            Console.WriteLine($"Q: {question}");
            foreach (var (label, texts) in new[] { ("bare", Manuals.Parts.Select(p => p.Text)), ("title", Manuals.Parts.Select(p => p.WithTitle)) })
            {
                var top = (await Manuals.RankAsync(question, texts)).Take(2).Select(r => $"{Manuals.Parts[r.Index].Device}/{Manuals.Parts[r.Index].Chapter} {r.Score:0.000}");
                Console.WriteLine($"   {label,-5}: {string.Join(" | ", top)}");
            }
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await BareOrTitle.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
Q: How do I reset the tea timer?
   bare : Travel kettle/Reset 0.660 | Tea timer/Reset 0.654
   title: Tea timer/Reset 0.922 | Tea timer/Cleaning 0.799
Q: What power does the travel kettle need?
   bare : Travel kettle/Power 0.538 | Tea timer/Power 0.474
   title: Travel kettle/Power 0.861 | Travel kettle/Reset 0.765
```

**What changed?** The bare chunks do not contain the name of the device, so the search has to guess between two almost equal texts. The title gives each chunk its identity. It costs nothing, because the title is already in the document (Module 09, Lab 03 kept the headings for this reason).

### Step 3 – Notice a wrong chunk

> **Concept.** Not only the search needs the context. If the wrong chunk reaches the model, a bare text gives no sign of the mistake. The model simply uses it. If the chunk knows its **device**, your program can compare it with the question **before** the model is called.

**Create:** `WrongChunk.cs`

```csharp
public static class WrongChunk
{
    public static async Task RunAsync()
    {
        const string question = "How many seconds do I press the button to reset my tea timer?";
        Part wrong = Manuals.Parts[0];                        // belongs to the kettle. The correct answer is 10 seconds

        Console.WriteLine("bare chunk : " + await Ai.AskAsync($"Source: {wrong.Text}\n\nQuestion: {question}\nAnswer in one short sentence with the fact from the source.", maxTokens: 50));

        string? asked = Manuals.Parts.Select(p => p.Device).Distinct().FirstOrDefault(d => question.Contains(d, StringComparison.OrdinalIgnoreCase));
        Console.WriteLine(asked is null || asked == wrong.Device
            ? "with device: chunk fits, ask the model"
            : $"with device: rejected in C#, the chunk is about '{wrong.Device}' and the question about '{asked}'");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await WrongChunk.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
bare chunk : Source: Press the button for 3 seconds to reset it. Answer: You press the button for 3 seconds to reset the tea timer.
with device: rejected in C#, the chunk is about 'Travel kettle' and the question about 'Tea timer'
```

The first answer sounds perfect and is wrong. We also tried to let our small model notice the mistake by itself from the title. It worked only sometimes. A comparison in C# always works.

### Step 4 – A model writes the context

> **Concept.** Emails, notes and old files often have no good titles. Then a chat model can read the **whole document** and write one short sentence for each chunk: what is it about, and what does "it" mean? You do this **once**, while indexing.

**Create:** `WrittenByModel.cs`

```csharp
public static class WrittenByModel
{
    private const string Document = """
        Notes from the meeting with the company Teafields, 4 May.
        They want to change the contract. The price goes up to 12.40 per kilo.
        It starts in July. Omar will answer them this week.
        """;
    private static readonly string[] Chunks = ["The price goes up to 12.40 per kilo.", "It starts in July."];

    public static async Task RunAsync()
    {
        const string question = "When does the new contract with Teafields start?";
        float[] q = await Embed.TextAsync(question);
        foreach (string chunk in Chunks)
        {
            string context = await Ai.AskAsync($"""
                <document>
                {Document}
                </document>

                This sentence is a part of the document: {chunk}

                Write one short sentence that says which company and which topic this part is about. Use only facts from the document.
                Reply with this sentence only.
                """, maxTokens: 50);
            Console.WriteLine($"chunk  : {chunk}\ncontext: {context}");
            Console.WriteLine($"   score alone {Embed.Cosine(q, await Embed.TextAsync(chunk)):0.000}, with context {Embed.Cosine(q, await Embed.TextAsync($"{context} {chunk}")):0.000}\n");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await WrittenByModel.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
chunk  : The price goes up to 12.40 per kilo.
context: This part is about Teafields changing the contract with a price increase to 12.40 per kilo starting in July.
   score alone 0.427, with context 0.716

chunk  : It starts in July.
context: This part is about Teafields changing the contract starting in July.
   score alone 0.554, with context 0.830
```

Check the sentences against the document. A wrong context is dangerous, because it stays in your index. Always store the original chunk **separately**, and use the written context only for the search.

### Step 5 – Measure it

> **Concept.** A few examples are not a proof. We use six questions, know the correct chunk for each, and count how often it is on place 1.

**Create:** `Measure.cs`

```csharp
public static class Measure
{
    public static async Task RunAsync()
    {
        (string Question, int Needed)[] tests =
        [
            ("How do I reset the travel kettle?", 0), ("How do I reset the tea timer?", 3), ("What power does the travel kettle need?", 1),
            ("Which batteries are in the tea timer?", 4), ("How do I clean the travel kettle?", 2), ("How do I clean the tea timer?", 5)
        ];
        foreach (var (label, texts) in new[] { ("bare", Manuals.Parts.Select(p => p.Text).ToArray()), ("title", Manuals.Parts.Select(p => p.WithTitle).ToArray()) })
        {
            int correct = 0;
            foreach (var (question, needed) in tests) if ((await Manuals.RankAsync(question, texts))[0].Index == needed) correct++;
            Console.WriteLine($"{label,-5}: {correct}/{tests.Length} on place 1, {texts.Sum(t => t.Length)} characters to embed");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await Measure.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
bare : 4/6 on place 1, 190 characters to embed
title: 6/6 on place 1, 316 characters to embed
```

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

if (only is "all" or "1") await BareOrTitle.RunAsync();
if (only is "all" or "2") await WrongChunk.RunAsync();
if (only is "all" or "3") await WrittenByModel.RunAsync();
if (only is "all" or "4") await Measure.RunAsync();
```

## 6. Expected Output

Scores and written sentences depend on your models.

| Source of the context | Cost | Use it when |
|---|---|---|
| Title, chapter, file name | None | Always, if they exist |
| Written by a model | One call for each chunk, once | Documents without structure |

## 7. Verification

1. Part 1: compare the distance between the first two results, with and without a title.
2. Part 2: the bare chunk leads to a wrong answer, and the device name prevents it.
3. Part 4: the title brings more questions to place 1.
4. **Try it.** Add a third device with the same chapters.
5. **Think.** You have 50,000 chunks and use a model for the context. What changes when one document is corrected? (Only its chunks need a new context, Module 09, Lab 12.)

**Key takeaways**

- A chunk must say what it is about.
- Titles are the cheapest improvement of a RAG system.
- A model can write the context, but keep the original text.

Next: [Lab 08 – Implementing Parent-Child Document Retrieval](08-Implementing-Parent-Child-Document-Retrieval.md)
