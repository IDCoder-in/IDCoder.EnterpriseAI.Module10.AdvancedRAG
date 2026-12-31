# Lab 06 – Implementing Metadata-Aware Retrieval

## 1. Context

In Module 08 you filtered with fixed conditions. In a RAG system, the conditions are often hidden in the **question**: "What were the return rules **in 2023**?", "Is that different **in Switzerland**?". **Metadata-aware retrieval** recognises such conditions, and it also knows which documents are valid.

> **Concept – a kitchen fridge.** You look for milk. Two cartons look the same. One has a date from last month. The text on the carton is the same, and only the **date** tells you which one to take. For documents, the metadata is this date.

## 2. Goal

- See how an old version wins without metadata.
- Get the filter from the question with a model, and check it in C#.
- Relax the filter in a controlled way.
- Know the difference between a filter and a bonus.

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
mkdir C:\LearnPath\Module10\Lab06
cd C:\LearnPath\Module10\Lab06
dotnet new console -n MetadataRetrieval -f net10.0
cd MetadataRetrieval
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

**Create:** `Rules.cs`

```csharp
public sealed record Rule(string Text, string Country, int From, int? Until);

public static class Rules
{
    public static readonly Rule[] All =
    [
        new("How long can I return a product? You can return a product within 14 days.", "DE", 2020, 2024),
        new("Returns are accepted for 30 days after the purchase.", "DE", 2025, null),
        new("In our Swiss shop, returns are accepted for 10 days.", "CH", 2022, null),
        new("Express delivery costs 9.90.", "DE", 2025, null),
        new("Express delivery to Swiss addresses costs 19.00.", "CH", 2022, null)
    ];
    private static readonly Dictionary<string, float[]> Vectors = [];

    public static bool Valid(Rule r, int year) => r.From <= year && (r.Until is null || r.Until >= year);

    public static async Task<List<(Rule Rule, double Score)>> RankAsync(string question, IEnumerable<Rule> rules)
    {
        float[] q = await Embed.TextAsync(question);
        foreach (Rule r in All) if (!Vectors.ContainsKey(r.Text)) Vectors[r.Text] = await Embed.TextAsync(r.Text);
        return rules.Select(r => (r, Embed.Cosine(q, Vectors[r.Text]))).OrderByDescending(x => x.Item2).ToList();
    }
}
```

In this lab, "today" is the year 2026.

### Step 2 – The old rule wins

> **Concept.** Two versions of a rule are nearly the same text. The vector does not know which one is valid today. Only a stored date (`From`, `Until`) can tell.

**Create:** `OldRule.cs`

```csharp
public static class OldRule
{
    public static async Task RunAsync()
    {
        const string question = "How long can I return a product?";
        var without = (await Rules.RankAsync(question, Rules.All))[0];
        var with = (await Rules.RankAsync(question, Rules.All.Where(r => Rules.Valid(r, 2026) && r.Country == "DE")))[0];
        Console.WriteLine($"without metadata: {without.Score:0.000} {without.Rule.Text} (valid until {without.Rule.Until})");
        Console.WriteLine($"with metadata   : {with.Score:0.000} {with.Rule.Text}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await OldRule.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
without metadata: 0.935 How long can I return a product? You can return a product within 14 days. (valid until 2024)
with metadata   : 0.759 Returns are accepted for 30 days after the purchase.
```

The old text fits the question **better**, so it has the higher score. No better embedding model can solve this. Only the metadata knows that the rule is no longer valid.

### Step 3 – Read the filter from the question

> **Concept.** A chat model is good at finding "Switzerland" or "in 2023" in a sentence. Ask for a typed response with fixed values. C# then sets the defaults and checks the values. The model never writes a database query itself.

**Create:** `FromQuestion.cs`

```csharp
using System.ComponentModel;
using System.Text.Json.Serialization;
using Microsoft.Extensions.AI;

[JsonConverter(typeof(JsonStringEnumConverter<Country>))]
public enum Country { NotMentioned, Germany, Switzerland }

public sealed record Wish(
    [property: Description("The country that is written in the question. NotMentioned if there is none")] Country Country,
    [property: Description("The year that is written in the question as a number. 0 if there is none")] int Year);

public static class FromQuestion
{
    public static async Task<(string Country, int Year)> ReadAsync(string question)
    {
        ChatResponse<Wish> r = await Ai.Chat.GetResponseAsync<Wish>($"Question: {question}\n\nWhich country and which year are written in the question?", Ai.Options(maxTokens: 40));
        Wish wish = r.TryGetResult(out Wish? w) ? w : new(Country.NotMentioned, 0);
        int year = question.Contains(wish.Year.ToString()) && wish.Year is >= 2020 and <= 2026 ? wish.Year : 2026;     // really in the question? otherwise today
        return (wish.Country == Country.Switzerland ? "CH" : "DE", year);                                            // default: Germany
    }

    public static async Task RunAsync()
    {
        foreach (string question in new[]
        {
            "How long can I return a product?", "How long could I return a product in 2023?", "How long can I return a product in Switzerland?", "What does express delivery to Zurich, Switzerland cost?"
        })
        {
            var (country, year) = await ReadAsync(question);
            var best = (await Rules.RankAsync(question, Rules.All.Where(r => Rules.Valid(r, year) && r.Country == country)))[0];
            Console.WriteLine($"Q: {question}\n   filter: {country}, {year} -> {best.Rule.Text}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await FromQuestion.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
Q: How long can I return a product?
   filter: DE, 2026 -> Returns are accepted for 30 days after the purchase.
Q: How long could I return a product in 2023?
   filter: DE, 2023 -> How long can I return a product? You can return a product within 14 days.
Q: How long can I return a product in Switzerland?
   filter: CH, 2026 -> In our Swiss shop, returns are accepted for 10 days.
Q: What does express delivery to Zurich, Switzerland cost?
   filter: CH, 2026 -> Express delivery to Swiss addresses costs 19.00.
```

Three questions are nearly the same for the vector search. The metadata makes three different, correct answers possible.

### Step 4 – Nothing found: relax, but honestly

> **Concept.** If the filter leaves nothing, you can remove a condition, but tell the user. A Swiss customer must not get a German rule without a note.

**Create:** `Relax.cs`

```csharp
public static class Relax
{
    public static async Task RunAsync()
    {
        foreach (var (question, country, year) in new[] { ("How long can I return a product?", "CH", 2026), ("How long can I return a product?", "CH", 2021) })
        {
            var strict = await Rules.RankAsync(question, Rules.All.Where(r => r.Country == country && Rules.Valid(r, year)));
            if (strict.Count > 0) { Console.WriteLine($"{country} {year}: {strict[0].Rule.Text}"); continue; }
            var relaxed = await Rules.RankAsync(question, Rules.All.Where(r => r.Country == country));
            Console.WriteLine($"{country} {year}: Note: I have no rule for {year}. The rule since {relaxed[0].Rule.From} says: {relaxed[0].Rule.Text}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Relax.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
CH 2026: In our Swiss shop, returns are accepted for 10 days.
CH 2021: Note: I have no rule for 2021. The rule since 2022 says: In our Swiss shop, returns are accepted for 10 days.
```

### Step 5 – Filter or bonus?

> **Concept.** A **filter** says "never show this". A **bonus** says "I prefer this". Use a filter for facts: country, validity, rights. Use a bonus for wishes: newer news first, official documents before forum posts.

**Create:** `FilterOrBonus.cs`

```csharp
public static class FilterOrBonus
{
    public static async Task RunAsync()
    {
        (string Text, int Year)[] news =
        [
            ("Tea festival in Bremen: Programme and tickets for the tea festival", 2019),
            ("This year the festival has 40 tea sellers", 2026),
            ("New blue mugs in the shop", 2026)
        ];
        float[] q = await Embed.TextAsync("tea festival Bremen");
        List<(string Text, int Year, double Score)> scored = [];
        foreach (var (text, year) in news) scored.Add((text, year, Embed.Cosine(q, await Embed.TextAsync(text))));

        foreach (double bonus in new[] { 0.0, 0.05, 0.6 })
        {
            var best = scored.MaxBy(s => s.Score - bonus * Math.Min(1, (2026 - s.Year) / 5.0));        // older than 5 years: full deduction
            Console.WriteLine($"bonus for new texts {bonus:0.00}: {best.Year} {best.Text}");
        }
        foreach (var s in scored) Console.WriteLine($"   score alone {s.Score:0.000}  {s.Year} {s.Text}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await FilterOrBonus.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
bonus for new texts 0.00: 2019 Tea festival in Bremen: Programme and tickets for the tea festival
bonus for new texts 0.05: 2019 Tea festival in Bremen: Programme and tickets for the tea festival
bonus for new texts 0.60: 2026 This year the festival has 40 tea sellers
   score alone 0.873  2019 Tea festival in Bremen: Programme and tickets for the tea festival
   score alone 0.663  2026 This year the festival has 40 tea sellers
   score alone 0.423  2026 New blue mugs in the shop
```

A small bonus changes nothing here, and a large one prefers the new text. If the bonus is too large, the date is more important than the topic. Test the value with your own questions.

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

if (only is "all" or "1") await OldRule.RunAsync();
if (only is "all" or "2") await FromQuestion.RunAsync();
if (only is "all" or "3") await Relax.RunAsync();
if (only is "all" or "4") await FilterOrBonus.RunAsync();
```

## 6. Expected Output

The scores depend on the embedding model.

| Metadata | Use as |
|---|---|
| Valid from / until | Filter |
| Country, language, product line | Filter |
| Access rights | Filter, always |
| Date of a news text, quality of the source | Bonus |

## 7. Verification

1. Part 1: the old rule has the higher score and is wrong.
2. Part 2: check the filter for each question.
3. Part 3: the second line contains a note for the user.
4. **Try it.** Ask "Is it different in France?". What does the program do, and what should it say?
5. **Think.** Where does the metadata come from? (From ingestion, Module 09, Lab 02. What was not recorded there is missing here.)

**Key takeaways**

- The most similar text can be out of date.
- A model reads conditions from the question, and C# checks and applies them.
- Filter for facts, bonus for wishes.

Next: [Lab 07 – Implementing Contextual Retrieval](07-Implementing-Contextual-Retrieval.md)
