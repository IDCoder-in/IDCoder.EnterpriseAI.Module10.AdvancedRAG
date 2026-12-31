# Lab 02 – Implementing Query Expansion

## 1. Context

The customer writes "chalk in my kettle". Your page says "descaling". Both mean the same, but the words are different. **Query expansion** *adds* related words to the question, so that the chance of a match grows.

> **Concept – call the cat by all its names.** Your neighbour's cat hears "Minka", "Mimi" or "Kitty". If you do not know which one works, you call all of them. Expansion calls the topic by several names.

**Rewriting or expansion?** Rewriting (Lab 01) *replaces* the question with a clearer one. Expansion *keeps* it and adds something.

## 2. Goal

- Add words from your own list, and from a model.
- Search with an invented answer (HyDE).
- See how too much expansion does harm.
- Compare the variants.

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
mkdir C:\LearnPath\Module10\Lab02
cd C:\LearnPath\Module10\Lab02
dotnet new console -n QueryExpansion -f net10.0
cd QueryExpansion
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

**Create:** `WordSearch.cs`

```csharp
using System.Text.RegularExpressions;

// A simple keyword search. Expansion helps it the most, because it needs the same words.
public static class WordSearch
{
    private static readonly HashSet<string> Filler = [.. "the and you can are how when what with for your our does have has too much get want".Split(' ')];
    public static string[] Words(string text) => Regex.Matches(text.ToLowerInvariant(), @"[a-z]{3,}").Select(m => m.Value).Where(w => !Filler.Contains(w)).Distinct().ToArray();

    public static string Best(string question)
    {
        string[] q = Words(question);
        var best = Kb.Pages.Select(p => (Page: p, Hits: Words(p).Intersect(q).Count())).MaxBy(x => x.Hits);
        return best.Hits == 0 ? "(nothing)" : $"{best.Page.Split(':')[0]} ({best.Hits} words)";
    }
}
```

### Step 2 – Your own word list

> **Concept.** You know the language of your customers best. A small list of synonyms is free, fast, and always gives the same result.

**Create:** `OwnList.cs`

```csharp
public static class OwnList
{
    private static readonly Dictionary<string, string> Synonyms = new()
    {
        ["chalk"] = "descaling", ["limescale"] = "descaling", ["cash"] = "money refunds",
        ["shipping"] = "delivery parcels", ["broken"] = "damage"
    };

    public static string Expand(string question) =>
        question + " " + string.Join(" ", WordSearch.Words(question).Where(Synonyms.ContainsKey).Select(w => Synonyms[w]));

    public static Task RunAsync()
    {
        foreach (string question in new[] { "chalk in there", "shipping", "limescale", "opening hours" })
            Console.WriteLine($"{question,-16} without: {WordSearch.Best(question),-26} with '{Expand(question).Trim()}': {WordSearch.Best(Expand(question))}");
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await OwnList.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
chalk in there   without: (nothing)                  with 'chalk in there descaling': Descaling (1 words)
shipping         without: (nothing)                  with 'shipping delivery parcels': Delivery (2 words)
limescale        without: (nothing)                  with 'limescale descaling': Descaling (1 words)
opening hours    without: Opening hours (2 words)    with 'opening hours': Opening hours (2 words)
```

### Step 3 – Let a model find the words

> **Concept.** You cannot think of every word. A model knows many synonyms. Ask for a short list, and keep the **original question** in front, so that the topic stays clear.

**Create:** `ModelWords.cs`

```csharp
using Microsoft.Extensions.AI;

public static class ModelWords
{
    public static async Task<string> WordsAsync(string question)
    {
        ChatMessage[] messages =
        [
            new(ChatRole.System, "You help the search of a tea and kettle shop. The user gives a search text. Reply with 8 other single words that a help page about this problem could contain, separated by commas."),
            new(ChatRole.User, "the lid is lost"),                                          // one example shows the wanted form
            new(ChatRole.Assistant, "missing, part, spare, order, replacement, cover, kettle, buy"),
            new(ChatRole.User, question)
        ];
        return (await Ai.Chat.GetResponseAsync(messages, Ai.Options(maxTokens: 50))).Text.Trim();
    }

    public static async Task RunAsync()
    {
        foreach (string question in new[] { "limescale", "shipping", "car park" })
        {
            string words = await WordsAsync(question);
            Console.WriteLine($"Q: {question}\n   words  : {words}\n   without: {WordSearch.Best(question)}\n   with   : {WordSearch.Best(question + " " + words)}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await ModelWords.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
Q: limescale
   words  : remove, clean, vinegar, soak, surface, buildup, scrub, products
   without: (nothing)
   with   : Returns (1 words)
Q: shipping
   words  : estimate, delay, cost, tracking, update, method, delivery, insurance
   without: (nothing)
   with   : Delivery (1 words)
Q: car park
   words  : find, location, map, nearest, available, reservation, parking, fees
   without: (nothing)
   with   : (nothing)
```

**Read the output.** For "shipping", the new word *delivery* finds the right page. For "limescale", the model had a very good idea (*vinegar*) and a bad one (*products*). The word *products* is in the returns page, so two pages have one hit each, and the **wrong** one comes first. This is typical: a model expands *generally*, and it does not know which words **your** pages use. BM25 (Lab 04) reduces this problem, because it gives general words less weight. We have no page about a car park, so "nothing" is the correct result there. If expansion finds a page for such a question, it is a wrong one: more words find more, also more of the wrong things.

### Step 4 – Search with an invented answer (HyDE)

> **Concept – HyDE (Hypothetical Document Embeddings).** A question does not look like an answer. "How do I get rid of the chalk?" and "Fill the kettle with vinegar" have few things in common. So let the model **write an answer**, and search with its embedding. The answer may be wrong. We never show it. It only has to *look* like the page that we need.

**Create:** `Hyde.cs`

```csharp
public static class Hyde
{
    public static async Task RunAsync()
    {
        foreach (string question in new[] { "chalk layer", "How much is express delivery?" })
        {
            string invented = await Ai.AskAsync($"Write one or two sentences from the help page of a tea and kettle shop that answer this question: {question}\nReply with the sentences only.", maxTokens: 60);
            var before = await Kb.SearchAsync(question, 2);
            var after = await Kb.SearchAsync(invented, 2);
            Console.WriteLine($"Q: {question}\n   invented: {invented.ReplaceLineEndings(" ")}");
            Console.WriteLine($"   question: {before[0].Title} {before[0].Score:0.000}, second {before[1].Title} {before[1].Score:0.000}");
            Console.WriteLine($"   HyDE    : {after[0].Title} {after[0].Score:0.000}, second {after[1].Title} {after[1].Score:0.000}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Hyde.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
Q: chalk layer
   invented: When using your kettle, we recommend cleaning the chalk layer inside to ensure a smooth and efficient boiling process.
   question: Descaling 0.471, second Storage 0.393
   HyDE    : Descaling 0.718, second Warranty 0.634
Q: How much is express delivery?
   invented: We offer express delivery for an additional charge of $5.00 per order.
   question: Delivery 0.801, second Returns 0.457
   HyDE    : Delivery 0.740, second Refunds 0.511
```

HyDE helps most with short or unusual questions. If the question already finds its page, you only pay for one more call. And if the model does not know the topic at all, it writes something wrong and leads the search away.

### Step 5 – Too much of a good thing

> **Concept.** Expansion moves the vector of the question. A few fitting words move it closer to the right page. Many loosely related words move it to the middle of nowhere.

**Create:** `TooMuch.cs`

```csharp
public static class TooMuch
{
    public static async Task RunAsync()
    {
        foreach (var (label, text) in new[]
        {
            ("original", "How much is express delivery?"),
            ("3 good words", "How much is express delivery? parcel shipping price"),
            ("too many words", "How much is express delivery? parcel shipping price money bank transfer account card payment invoice cost refund charge pay cash credit")
        })
        {
            var hits = await Kb.SearchAsync(text, 2);
            Console.WriteLine($"{label,-15} 1. {hits[0].Title} {hits[0].Score:0.000}   2. {hits[1].Title} {hits[1].Score:0.000}   distance {hits[0].Score - hits[1].Score:0.000}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await TooMuch.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
original        1. Delivery 0.801   2. Returns 0.457   distance 0.345
3 good words    1. Delivery 0.813   2. Returns 0.472   distance 0.341
too many words  1. Delivery 0.789   2. Payment 0.633   distance 0.157
```

Each additional word pulls the vector in its own direction. With too many words, the question loses its topic.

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

if (only is "all" or "1") await OwnList.RunAsync();
if (only is "all" or "2") await ModelWords.RunAsync();
if (only is "all" or "3") await Hyde.RunAsync();
if (only is "all" or "4") await TooMuch.RunAsync();
```

## 6. Expected Output

Part 1 is exact. The others depend on the models.

| Method | Cost | Good for |
|---|---|---|
| Own list | Free | Known terms of your company |
| Words from a model | One call | Keyword search, unknown terms |
| HyDE | One call | Semantic search with short questions |

## 7. Verification

1. Part 1: the list repairs three of four searches, and leaves the last one unchanged.
2. Part 3: compare the distance between first and second page.
3. Part 4: too many words make the result worse.
4. **Try it.** Add a synonym for "gift" and a page about gift wrapping.
5. **Think.** Your logs show 50 searches without a result. How do you use them? (They are the best source for your own word list.)

**Key takeaways**

- Expansion adds words, and keeps the question.
- Start with your own list. It is free and predictable.
- A few good words help. General words such as "products" hurt.

Next: [Lab 03 – Implementing Multi-Query Retrieval](03-Implementing-Multi-Query-Retrieval.md)
