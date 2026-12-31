# Lab 03 – Implementing Multi-Query Retrieval

## 1. Context

"My mug arrived in pieces, I want to send it back, and how long does the money take?" This is not one question. It is three. One vector can stand at only **one** place on the map of meaning, so at least one topic is lost.

**Multi-query retrieval** sends **several** questions to the search and merges the results.

> **Concept – several fishing lines.** One line catches what swims by at one place. With three lines at three places, you catch more. But you need more time, and sometimes you catch the same fish twice. So you must sort the catch.

## 2. Goal

- Split a question with several topics.
- Ask the same question in different words.
- Merge the lists without duplicates (RRF).
- Compare the benefit with the cost.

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
mkdir C:\LearnPath\Module10\Lab03
cd C:\LearnPath\Module10\Lab03
dotnet new console -n MultiQuery -f net10.0
cd MultiQuery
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

**Create:** `Kb.cs`

```csharp
// A small knowledge base with its vectors.
public static class Kb
{
    public static readonly string[] Pages =
    [
        "Returns: You can send products back within 14 days. The product must be unused.",
        "Refunds: The money is back on your account 5 days after we receive the product.",
        "Delivery: Parcels arrive in 3 working days. Express delivery takes 1 day and costs 9.90.",
        "Warranty: Kettles have a guarantee of 2 years. Keep the invoice.",
        "Descaling: Fill the kettle with water and vinegar, boil it and wait 30 minutes.",
        "Storage: Keep tea dry and dark. It stays fresh for 18 months.",
        "Payment: We accept card and bank transfer.",
        "Opening hours: The shop is open from 9 to 18, Monday to Saturday.",
        "Damage: Send a photo of a broken product within 48 hours."
    ];
    private static float[][]? _vectors;

    public static async Task<List<(string Title, string Text, double Score)>> SearchAsync(string question, int top)
    {
        _vectors ??= (await Embed.Generator.GenerateAsync(Pages)).Select(e => e.Vector.ToArray()).ToArray();
        float[] q = await Embed.TextAsync(question);
        return Pages.Select((p, i) => (p.Split(':')[0], p, Embed.Cosine(q, _vectors[i]))).OrderByDescending(x => x.Item3).Take(top).ToList();
    }
}
```

### Step 2 – One search or three

> **Concept.** One search has to share its few places among all topics, and a strong topic can push out a weak one. If each topic has its **own** search, each one gets its own place.

We start with parts that we wrote ourselves, so that you see the effect without a model.

**Create:** `OneOrThree.cs`

```csharp
public static class OneOrThree
{
    public const string Message = "My mug arrived broken. Can I send back the unused tea too, and can I pay for a new mug by bank transfer?";
    public static readonly string[] Needed = ["Damage", "Returns", "Payment"];

    public static string Found(IEnumerable<string> titles)
    {
        string[] t = titles.ToArray();
        return $"{Needed.Count(t.Contains)} of {Needed.Length} needed pages [{string.Join(", ", t)}]";
    }

    public static async Task RunAsync()
    {
        var one = await Kb.SearchAsync(Message, 3);
        Console.WriteLine($"one search, top 3    : {Found(one.Select(h => h.Title))}");

        List<string> many = [];
        foreach (string part in new[] { "My mug arrived broken.", "Can I send back the unused tea?", "Can I pay by bank transfer?" })
            many.Add((await Kb.SearchAsync(part, 1))[0].Title);
        Console.WriteLine($"three searches, top 1: {Found(many)}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await OneOrThree.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
one search, top 3    : 2 of 3 needed pages [Damage, Returns, Refunds]
three searches, top 1: 3 of 3 needed pages [Damage, Returns, Payment]
```

Both ways return three pages. Only the second way gives **each topic** its own place.

### Step 3 – Let a model split the question

> **Concept.** Ask for a list as a typed response. Limit the number in C#: a long message must not start twenty searches.

**Create:** `Split.cs`

```csharp
using System.ComponentModel;
using Microsoft.Extensions.AI;

public sealed record Parts([property: Description("One short sentence for each topic of the message, understandable alone. A problem without a question mark is a topic too")] string[] Questions);

public static class Split
{
    public static async Task<string[]> AskAsync(string message)
    {
        ChatResponse<Parts> r = await Ai.Chat.GetResponseAsync<Parts>($"Customer message:\n{message}\n\nSplit the message into its separate topics: problems and questions. If there is only one topic, return one.", Ai.Options(maxTokens: 150));
        string[] questions = r.TryGetResult(out Parts? p) ? p.Questions.Where(q => !string.IsNullOrWhiteSpace(q)).Take(4).ToArray() : [];
        return questions.Length > 0 ? questions : [message];                 // if something fails: the original message
    }

    public static async Task RunAsync()
    {
        foreach (string message in new[] { OneOrThree.Message, "How much is express delivery?" })
        {
            Console.WriteLine($"Message: {message}");
            foreach (string q in await AskAsync(message)) Console.WriteLine($"   {q} -> {(await Kb.SearchAsync(q, 1))[0].Title}");
            Console.WriteLine($"   (+ the original message) -> {(await Kb.SearchAsync(message, 1))[0].Title}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await Split.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
Message: My mug arrived broken. Can I send back the unused tea too, and can I pay for a new mug by bank transfer?
   Can I send back the unused tea too? -> Returns
   Can I pay for a new mug by bank transfer? -> Payment
   (+ the original message) -> Damage
Message: How much is express delivery?
   How much is express delivery? -> Delivery
   (+ the original message) -> Delivery
```

Read the parts critically. Our small model found the two **questions**, but it forgot the **broken mug**, because that sentence is not a question. This is why the last line is there: always search with the **original message** too. It costs only one more search, and here it brings back the lost page.

### Step 4 – The same question in other words

> **Concept.** Even for **one** topic, several wordings can help. One wording finds page A, another finds page B. A page that appears in **several** lists is probably important. **RRF** (Module 08, Lab 09) turns this idea into points: `1 / (60 + place)` from each list.

**Create:** `OtherWords.cs`

```csharp
public static class OtherWords
{
    public static List<(string Title, double Points, int Lists)> Merge(IEnumerable<List<string>> lists) =>
        lists.SelectMany(l => l.Select((title, place) => (title, Points: 1.0 / (61 + place))))
            .GroupBy(x => x.title)                                              // the same page only once
            .Select(g => (g.Key, g.Sum(x => x.Points), g.Count()))
            .OrderByDescending(x => x.Item2).ToList();

    public static async Task RunAsync()
    {
        string[] wordings = ["It does not work any more.", "My kettle is defective after a year.", "Does the guarantee cover my kettle?", "warranty for a defective device"];
        List<List<string>> lists = [];
        foreach (string w in wordings)
        {
            List<string> titles = (await Kb.SearchAsync(w, 3)).Select(h => h.Title).ToList();
            lists.Add(titles);
            Console.WriteLine($"{w,-38} {string.Join(", ", titles)}");
        }
        Console.WriteLine("\nmerged:");
        foreach (var (title, points, n) in Merge(lists).Take(3)) Console.WriteLine($"   {points:0.0000}  {title} (in {n} of {lists.Count} lists)");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await OtherWords.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
It does not work any more.             Returns, Descaling, Refunds
My kettle is defective after a year.   Warranty, Descaling, Storage
Does the guarantee cover my kettle?    Warranty, Descaling, Storage
warranty for a defective device        Warranty, Damage, Returns

merged:
   0.0492  Warranty (in 3 of 4 lists)
   0.0484  Descaling (in 3 of 4 lists)
   0.0323  Returns (in 2 of 4 lists)
```

The first wording is so vague that the warranty is not even in its list. Together, the four lists put it on place 1. One bad wording does little harm if the others are good.

### Step 5 – What does it cost?

> **Concept.** The searches do not depend on each other, so you can run them at the **same time**. The expensive part is the model call that creates the questions.

**Create:** `Cost.cs`

```csharp
using System.Diagnostics;

public static class Cost
{
    public static async Task RunAsync()
    {
        await Kb.SearchAsync("warm up", 1);
        await Split.AskAsync("warm up");

        Stopwatch watch = Stopwatch.StartNew();
        await Kb.SearchAsync(OneOrThree.Message, 3);
        Console.WriteLine($"one search               : {watch.ElapsedMilliseconds,5} ms");

        watch.Restart();
        string[] parts = await Split.AskAsync(OneOrThree.Message);
        long split = watch.ElapsedMilliseconds;
        await Task.WhenAll(parts.Select(p => Kb.SearchAsync(p, 1)));
        Console.WriteLine($"split + {parts.Length} searches       : {watch.ElapsedMilliseconds,5} ms, of which {split} ms for the model");

        static bool NeedsSplit(string m) => m.Count(c => c == '?') > 1 || m.Contains(" and ");
        foreach (string m in new[] { OneOrThree.Message, "How much is express delivery?" })
            Console.WriteLine($"rule: {(NeedsSplit(m) ? "split " : "search")} <- {m}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await Cost.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
one search               :   110 ms
split + 2 searches       :  5922 ms, of which 5804 ms for the model
rule: split  <- My mug arrived broken. Can I send back the unused tea too, and can I pay for a new mug by bank transfer?
rule: search <- How much is express delivery?
```

A simple rule saves the model call for all messages with one topic.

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

if (only is "all" or "1") await OneOrThree.RunAsync();
if (only is "all" or "2") await Split.RunAsync();
if (only is "all" or "3") await OtherWords.RunAsync();
if (only is "all" or "4") await Cost.RunAsync();
```

## 6. Expected Output

The words of the split questions and the times can differ.

| Situation | Method |
|---|---|
| Several topics in one message | Split |
| One topic, unclear words | Several wordings + RRF |
| One clear question | One search |

## 7. Verification

1. Part 1: compare the number of needed pages.
2. Part 3: the warranty is on place 1 after merging.
3. Part 4: most of the time is spent in the model.
4. **Try it.** Send a message with five topics. What does the limit of 4 do?
5. **Think.** How do you build the final prompt for three topics? (All found pages, and all parts as a list, so that no part is forgotten.)

**Key takeaways**

- One vector can express one topic.
- Split several topics, or ask one topic in several ways.
- Merge by place, remove duplicates, and limit the number.

Next: [Lab 04 – Implementing Hybrid Retrieval](04-Implementing-Hybrid-Retrieval.md)
