# Lab 05 – Implementing Reranking

## 1. Context

A vector search is fast, but it reads the question and the document **separately**. It compares two finished points on the map. **Reranking** is a second step: a slower, more careful judge looks at the question **together** with each found text and sorts again.

> **Concept – hiring.** You receive 500 applications. First you sort quickly by a few signs and keep 10. Then you talk to each of these 10 people in person. Interviews with all 500 would take too long. Without interviews, you might choose the wrong person.

```text
10,000 chunks ─▶ vector search (fast) ─▶ 10 candidates ─▶ reranker (careful) ─▶ best 3
```

## 2. Goal

- See a case in which the vector search chooses the wrong order.
- Rerank with simple rules, and with a chat model.
- Understand why the number of candidates matters.
- Measure the price in time.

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
mkdir C:\LearnPath\Module10\Lab05
cd C:\LearnPath\Module10\Lab05
dotnet new console -n Reranking -f net10.0
cd Reranking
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

**Create:** `Search.cs`

```csharp
public sealed record Hit(string Text, double Score);

public static class Search
{
    public static readonly string[] Chunks =
    [
        "Many customers ask how long the guarantee for a kettle is.",
        "How long is a kettle? The kettle is 22 cm long, and it has a cable of 75 cm.",
        "Kettles and all other electric devices are covered for 24 months.",
        "The guarantee for a kettle ends if you open the device.",
        "The cable of the kettle: we replace a damaged cable within 5 days.",
        "Tea stays fresh for 18 months.",
        "Send a photo of a broken product within 48 hours."
    ];

    public static async Task<List<Hit>> VectorAsync(string question, int top)
    {
        float[] q = await Embed.TextAsync(question);
        List<Hit> hits = [];
        foreach (string c in Chunks) hits.Add(new(c, Embed.Cosine(q, await Embed.TextAsync(c))));
        return hits.OrderByDescending(h => h.Score).Take(top).ToList();
    }
}
```

### Step 2 – Similar is not the same as useful

> **Concept.** A vector search measures how **similar** two texts are. A text that repeats the question is very similar to it, and can still contain no answer.

**Create:** `SimilarNotUseful.cs`

```csharp
public static class SimilarNotUseful
{
    public static async Task RunAsync()
    {
        Console.WriteLine("Q: How long is the guarantee for a kettle?");
        foreach (Hit h in await Search.VectorAsync("How long is the guarantee for a kettle?", 4)) Console.WriteLine($"   {h.Score:0.000}  {h.Text}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await SimilarNotUseful.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
Q: How long is the guarantee for a kettle?
   0.916  Many customers ask how long the guarantee for a kettle is.
   0.811  The guarantee for a kettle ends if you open the device.
   0.761  How long is a kettle? The kettle is 22 cm long, and it has a cable of 75 cm.
   0.752  Kettles and all other electric devices are covered for 24 months.
```

The first text **repeats** the question and does not answer it. The real answer ("24 months") uses other words and stands further down. The search measured similarity, not usefulness.

### Step 3 – Rerank with rules

> **Concept.** Sometimes you know what a good answer looks like. A question with "how long" needs a **time**. A rule can give extra points for that. It is free and fast, but it works only for cases you have thought of.

**Create:** `WithRules.cs`

```csharp
using System.Text.RegularExpressions;

public static class WithRules
{
    public static async Task RunAsync()
    {
        foreach (string question in new[] { "How long is the guarantee for a kettle?", "How long is the cable of the kettle?" })
        {
            var hits = await Search.VectorAsync(question, 4);
            bool wantsTime = question.StartsWith("How long");
            var reranked = hits.OrderByDescending(h => h.Score + (wantsTime && Regex.IsMatch(h.Text, @"\d+ (hours|days|months|years)") ? 0.3 : 0)).ToList();
            Console.WriteLine($"Q: {question}\n   vector: {hits[0].Text}\n   rule  : {reranked[0].Text}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await WithRules.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
Q: How long is the guarantee for a kettle?
   vector: Many customers ask how long the guarantee for a kettle is.
   rule  : Kettles and all other electric devices are covered for 24 months.
Q: How long is the cable of the kettle?
   vector: How long is a kettle? The kettle is 22 cm long, and it has a cable of 75 cm.
   rule  : The cable of the kettle: we replace a damaged cable within 5 days.
```

The rule repairs the first question and **breaks** the second one, because there "how long" means a length. Rules do not understand the question.

### Step 4 – Rerank with a model

> **Concept.** Show the chat model the question and **all** candidates with a number, and ask: which text states the answer? It returns only the number. That is one small call for all candidates. C# checks that the number exists, and moves this text to place 1. The others keep their order.
>
> There are also special **reranking models** (cross-encoders). They give each text a score, and are faster than a chat model.

**Create:** `WithModel.cs`

```csharp
using System.ComponentModel;
using Microsoft.Extensions.AI;

public sealed record Pick([property: Description("Number of the text that states the answer")] int Best);

public static class WithModel
{
    public static async Task<List<Hit>> RerankAsync(string question, List<Hit> hits)
    {
        string texts = string.Join("\n", hits.Select((h, i) => $"[{i + 1}] {h.Text}"));
        ChatResponse<Pick> r = await Ai.Chat.GetResponseAsync<Pick>(
            $"Question: {question}\n\n{texts}\n\nWhich text states the answer, with its value? Reply with its number.", Ai.Options(maxTokens: 30));

        if (!r.TryGetResult(out Pick? pick) || pick.Best < 1 || pick.Best > hits.Count) return hits;      // invalid number: keep the old order
        Hit best = hits[pick.Best - 1];
        return [best, .. hits.Where(h => h != best)];
    }

    public static async Task RunAsync()
    {
        foreach (string question in new[] { "How long is the guarantee for a kettle?", "How long is the cable of the kettle?" })
        {
            var hits = await Search.VectorAsync(question, 4);
            Console.WriteLine($"Q: {question}\n   vector: {hits[0].Text}\n   model : {(await RerankAsync(question, hits))[0].Text}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await WithModel.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
Q: How long is the guarantee for a kettle?
   vector: Many customers ask how long the guarantee for a kettle is.
   model : Kettles and all other electric devices are covered for 24 months.
Q: How long is the cable of the kettle?
   vector: How long is a kettle? The kettle is 22 cm long, and it has a cable of 75 cm.
   model : How long is a kettle? The kettle is 22 cm long, and it has a cable of 75 cm.
```

The model reads the question and the text **together**. It understands that "covered for 24 months" is the answer to a question about a guarantee, and that a cable has a length and not a duration.

### Step 5 – How many candidates, and at what price?

> **Concept.** A reranker can only sort what it receives. If the correct text is on place 4 and you pass on 2, it is lost. More candidates find more and take more time.

**Create:** `Candidates.cs`

```csharp
using System.Diagnostics;

public static class Candidates
{
    public static async Task RunAsync()
    {
        const string question = "How long is the guarantee for a kettle?";
        await WithModel.RerankAsync(question, await Search.VectorAsync(question, 2));            // warm up
        foreach (int count in new[] { 1, 2, 4 })
        {
            var hits = await Search.VectorAsync(question, count);
            Stopwatch watch = Stopwatch.StartNew();
            var best = (await WithModel.RerankAsync(question, hits))[0];
            Console.WriteLine($"{count} candidate(s), {watch.ElapsedMilliseconds,5} ms -> has the answer: {(best.Text.Contains("24 months") ? "yes" : "no "),-3}  {best.Text}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await Candidates.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
1 candidate(s),  2290 ms -> has the answer: no   Many customers ask how long the guarantee for a kettle is.
2 candidate(s),  3346 ms -> has the answer: no   The guarantee for a kettle ends if you open the device.
4 candidate(s),  2280 ms -> has the answer: yes  Kettles and all other electric devices are covered for 24 months.
```

With one or two candidates, the reranker has no chance: the answer is not among them. The times are close together here because the texts are short. With long chunks, each additional candidate costs noticeable time.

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

if (only is "all" or "1") await SimilarNotUseful.RunAsync();
if (only is "all" or "2") await WithRules.RunAsync();
if (only is "all" or "3") await WithModel.RunAsync();
if (only is "all" or "4") await Candidates.RunAsync();
```

## 6. Expected Output

Scores and times depend on your models and computer.

| Reranker | Cost | Understands the question |
|---|---|---|
| Rules | Almost none | No |
| Special reranking model | Small | Yes |
| Chat model | One call | Yes |

## 7. Verification

1. Part 1: the text with "24 months" is not on place 1.
2. Part 2: the rule helps one question and harms the other.
3. Part 3: the model chooses the right text for both questions.
4. Part 4: find the smallest number of candidates that contains the answer.
5. **Try it.** Add the text "The guarantee for mugs is 6 months." Does the model still choose the right text for the kettle question?
6. **Think.** Why not send all 10 candidates to the final model and skip the reranking? (That works for short texts. With long ones it costs more tokens and brings more noise.)

**Key takeaways**

- Similar does not mean useful.
- First search fast and wide, then judge carefully and few.
- The reranker cannot find what the search did not bring.

Next: [Lab 06 – Implementing Metadata-Aware Retrieval](06-Implementing-Metadata-Aware-Retrieval.md)
