# Lab 12 – Optimizing RAG Performance and Cost

## 1. Context

Your RAG system gives good answers. Now it should be faster and cheaper, **without** becoming worse. Many people start to change things at once. The better way: **measure first**, then change the largest part.

> **Concept – losing time on the way to work.** Your way takes 60 minutes: 2 minutes to the station, 50 minutes on the train, 8 minutes on foot. Buying faster shoes saves almost nothing. Only the train matters. In RAG, the "train" is nearly always the **model call**.

## 2. Goal

- Measure the time of each step.
- Save tokens in the prompt and in the answer.
- Use an exact cache, and understand the danger of a similar one.
- Compare the cost with simple calculations.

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
mkdir C:\LearnPath\Module10\Lab12
cd C:\LearnPath\Module10\Lab12
dotnet new console -n RagPerformance -f net10.0
cd RagPerformance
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

### Step 2 – Where does the time go?

> **Concept.** A `Stopwatch` around each step shows where the time goes. Improve the largest part first. Everything else is hardly noticeable.

**Create:** `Stages.cs`

```csharp
using System.Diagnostics;
using Microsoft.Extensions.AI;

public static class Stages
{
    public static string Prompt(string sources, string question) => $"Sources:\n{sources}\n\nQuestion: {question}\nAnswer in one short sentence with facts from the sources.";

    public static async Task RunAsync()
    {
        await Kb.SearchAsync("warm up", 1);
        await Ai.AskAsync("Say ok.", maxTokens: 5);
        const string question = "How much is express delivery?";

        Stopwatch watch = Stopwatch.StartNew();
        var hits = await Kb.SearchAsync(question, 3);
        double search = watch.Elapsed.TotalMilliseconds;

        watch.Restart();
        string prompt = Prompt(string.Join("\n", hits.Select(h => h.Text)), question);
        double build = watch.Elapsed.TotalMilliseconds;

        watch.Restart();
        ChatResponse r = await Ai.Chat.GetResponseAsync(prompt, Ai.Options(maxTokens: 60));
        double model = watch.Elapsed.TotalMilliseconds, all = search + build + model;

        foreach (var (name, ms) in new[] { ("search", search), ("build prompt", build), ("model", model) }) Console.WriteLine($"{name,-13} {ms,7:0} ms  {ms / all,4:P0}");
        Console.WriteLine($"answer: {r.Text.Trim()}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await Stages.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
search             75 ms    1%
build prompt        6 ms    0%
model            5722 ms   99%
answer: Express delivery costs 9.90.
```

Making the search twice as fast would hardly be noticed. So we look at the model call.

### Step 3 – Fewer tokens in, fewer tokens out

> **Concept.** The time and the price of a model call depend on two numbers: tokens **in** (your prompt) and tokens **out** (the answer). Output is written word by word, so it is slow, and it usually costs more for each token. A short answer saves the most time.

**Create:** `FewerTokens.cs`

```csharp
using System.Diagnostics;
using Microsoft.Extensions.AI;

public static class FewerTokens
{
    public static async Task RunAsync()
    {
        const string question = "How much is express delivery?";
        await Ai.AskAsync("Say ok.", maxTokens: 5);
        string all = string.Join("\n", Kb.Pages), two = string.Join("\n", (await Kb.SearchAsync(question, 2)).Select(h => h.Text));
        foreach (var (label, sources, style) in new[]
        {
            ("9 pages, long answer", all, "Explain the answer in detail in about 100 words."),
            ("9 pages, short answer", all, "Answer in one short sentence."),
            ("2 pages, short answer", two, "Answer in one short sentence.")
        })
        {
            Stopwatch watch = Stopwatch.StartNew();
            ChatResponse r = await Ai.Chat.GetResponseAsync($"Sources:\n{sources}\n\nQuestion: {question}\n{style}", Ai.Options(maxTokens: 200));
            Console.WriteLine($"{label,-22} in {r.Usage?.InputTokenCount,4}  out {r.Usage?.OutputTokenCount,4}  {watch.ElapsedMilliseconds,6} ms  has 9.90: {(r.Text.Contains("9.90") ? "yes" : "no")}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await FewerTokens.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
9 pages, long answer   in  215  out   85   23407 ms  has 9.90: yes
9 pages, short answer  in  207  out   10    2124 ms  has 9.90: yes
2 pages, short answer  in   90  out   10    2951 ms  has 9.90: yes
```

The long answer needs by far the most time. Between the two short answers, the difference in time is only noise in our run: both prompts are small. But the number of input tokens is less than half, and with a hosted model you pay for each of them.

The last column is as important as the others: is the answer still **correct**? A saving that makes answers wrong is not a saving.

### Step 4 – Do not answer the same question twice

> **Concept – cache.** Store the answer with the question as the key. **Normalise** the key first (lower case, no additional spaces or question marks), so that small differences do not matter. The key must also contain everything that changes the answer: the version of the documents and the rights of the user.

**Create:** `Cache.cs`

```csharp
using System.Diagnostics;
using System.Text.RegularExpressions;

public static class Cache
{
    private static readonly Dictionary<string, string> Store = [];
    public static string Key(string question, string version) => $"{version}|{Regex.Replace(question.ToLowerInvariant(), @"[^\w]+", " ").Trim()}";

    public static async Task RunAsync()
    {
        await Kb.SearchAsync("warm up", 1);
        foreach (var (question, version) in new[]
        {
            ("How much is express delivery?", "v1"), ("how much is  express delivery", "v1"), ("What does express delivery cost?", "v1"), ("How much is express delivery?", "v2")
        })
        {
            Stopwatch watch = Stopwatch.StartNew();
            string key = Key(question, version);
            bool hit = Store.TryGetValue(key, out string? answer);
            if (!hit) Store[key] = answer = await Ai.AskAsync(Stages.Prompt((await Kb.SearchAsync(question, 1))[0].Text, question), maxTokens: 60);
            Console.WriteLine($"{(hit ? "cache" : "model")} {watch.ElapsedMilliseconds,6} ms  documents {version}  {question}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Cache.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
model   3023 ms  documents v1  How much is express delivery?
cache      0 ms  documents v1  how much is  express delivery
model   2577 ms  documents v1  What does express delivery cost?
model   3269 ms  documents v2  How much is express delivery?
```

- The second question differs only in its form: cache.
- The third means the same but has other words: the exact cache does not know it.
- The fourth has **new documents** (v2): the old answer must not be used.

### Step 5 – A similar question is not the same question

> **Concept.** A **semantic cache** also accepts *similar* questions. It saves more and is dangerous: "for 1 kettle" and "for 10 kettles" are nearly the same for an embedding.

**Create:** `SimilarCache.cs`

```csharp
public static class SimilarCache
{
    public static async Task RunAsync()
    {
        const string stored = "How long is the guarantee for a kettle?";
        float[] s = await Embed.TextAsync(stored);
        Console.WriteLine($"stored: {stored}");
        foreach (var (question, same) in new[]
        {
            ("How long is the guarantee for my kettle?", true), ("For how many years is a kettle covered?", true),
            ("How long is the guarantee for a mug?", false), ("Is there no guarantee for a kettle?", false)
        })
            Console.WriteLine($"   {Embed.Cosine(s, await Embed.TextAsync(question)):0.000}  may use the stored answer: {(same ? "yes" : "NO "),-3}  {question}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await SimilarCache.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
stored: How long is the guarantee for a kettle?
   0.980  may use the stored answer: yes  How long is the guarantee for my kettle?
   0.822  may use the stored answer: yes  For how many years is a kettle covered?
   0.828  may use the stored answer: NO   How long is the guarantee for a mug?
   0.869  may use the stored answer: NO   Is there no guarantee for a kettle?
```

Look for a limit that accepts every "yes" and rejects every "NO". In our run there is **none**: a question about something else is more similar than a correct one in other words. So start with the exact cache.

### Step 6 – Calculate before you optimise

> **Concept.** The cost is a simple calculation: questions x (tokens in x price in + tokens out x price out). With it, you see the effect of an idea before you build it.

**Create:** `Calculate.cs`

```csharp
using System.Globalization;

public static class Calculate
{
    public static Task RunAsync()
    {
        // Example prices for 1 million tokens. Replace them with the current prices of your provider.
        const double priceIn = 0.50, priceOut = 2.00;
        const int questions = 100_000;
        double Cost(int tokensIn, int tokensOut, double cached) => questions * (1 - cached) * (tokensIn * priceIn + tokensOut * priceOut) / 1_000_000;

        foreach (var (label, i, o, cached) in new[]
        {
            ("start: 10 chunks, long answers", 4000, 400, 0.0), ("4 chunks", 1600, 400, 0.0), ("+ short answers", 1600, 100, 0.0), ("+ 30 % from the cache", 1600, 100, 0.3)
        })
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{label,-31} {Cost(i, o, cached),7:0.00} for {questions:N0} questions"));
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "5") await Calculate.RunAsync();
```

```powershell
dotnet run -- 5
```

Output:

```text
start: 10 chunks, long answers   280.00 for 100,000 questions
4 chunks                         160.00 for 100,000 questions
+ short answers                  100.00 for 100,000 questions
+ 30 % from the cache             70.00 for 100,000 questions
```

The prices are only an example. The method is what matters: change **one** thing, calculate, and check the quality with your test set (Labs 10 and 11).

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

if (only is "all" or "1") await Stages.RunAsync();
if (only is "all" or "2") await FewerTokens.RunAsync();
if (only is "all" or "3") await Cache.RunAsync();
if (only is "all" or "4") await SimilarCache.RunAsync();
if (only is "all" or "5") await Calculate.RunAsync();
```

## 6. Expected Output

Times depend strongly on your computer. A local model on a processor is much slower than a hosted one.

| Order | Measure |
|---|---|
| 1 | Shorter answers |
| 2 | Fewer and better chunks |
| 3 | Exact cache |
| 4 | Smaller model for simple steps |
| 5 | Streaming (Module 07): not faster, but it feels faster |

## 7. Verification

1. Part 1: the model needs most of the time.
2. Part 2: the shorter versions still contain 9.90.
3. Part 3: the cache answers only one of four questions.
4. Part 4: look for a safe limit.
5. **Try it.** Change the prices in part 5 to those of your provider.
6. **Think.** Which of your changes could make answers worse without anybody noticing? (Fewer chunks. That is why you need the test set.)

**Key takeaways**

- Measure first, then change the largest part.
- Short answers and few good chunks save time and money together.
- A cache needs the right key. Similar is not the same.

You have finished Module 10. You can now find out **why** a RAG system gives a bad answer, and which step you have to improve.
