# Lab 01 – Implementing Query Rewriting

## 1. Context

People do not write perfect search questions. They write "It does not work any more" and expect that you know what "it" is. **Query rewriting** changes the message into a clear search question **before** the search.

> **Concept – a good shop assistant.** A customer says: "I need another one of those." The assistant does not run to the shelf at once. They think: *We just talked about blue mugs, so: another blue mug.* Only then do they look for it. Query rewriting is this short moment of thinking.

```text
message + conversation ─▶ small model ─▶ clear question ─▶ search
```

| Problem in the message | Example | Rewritten |
|---|---|---|
| Vague | "It does not work" | "The kettle does not work" |
| Depends on the conversation | "And how long for that?" | "How long does the refund take?" |
| Too much text | A long story with one small question | Only the question |

## 2. Goal

- See the search fail with the original message and work with the rewritten one.
- Use the conversation to complete a question.
- Remove a story around a question.
- Protect numbers and codes against changes.
- Know when you should not rewrite.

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
mkdir C:\LearnPath\Module10\Lab01
cd C:\LearnPath\Module10\Lab01
dotnet new console -n QueryRewriting -f net10.0
cd QueryRewriting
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

### Step 2 – Complete a question with the conversation

> **Concept.** Words such as "it" or "that" point to something earlier in the conversation. The search does not see the conversation. So a small model call replaces these words with the thing they mean.

**Create:** `Rewriter.cs`

```csharp
public static class Rewriter
{
    public static Task<string> RewriteAsync(string message, string conversation = "(none)") => Ai.AskAsync($"""
        Conversation so far:
        {conversation}

        New message: {message}

        Write the new message again, so that it can be understood without the conversation.
        Keep the simple words of the customer, and keep all numbers and codes.
        Only replace words like "it" and "that" with the thing they mean. Do not answer.
        Reply with the new message only.
        """, maxTokens: 50);

    public static async Task CompareAsync(string message, string conversation)
    {
        string rewritten = await RewriteAsync(message, conversation);
        foreach (var (label, text) in new[] { ("original ", message), ("rewritten", rewritten) })
        {
            var hit = (await Kb.SearchAsync(text, 1))[0];
            Console.WriteLine($"{label}: {text}\n           -> {hit.Title} ({hit.Score:0.000})");
        }
        Console.WriteLine();
    }
}
```

**Create:** `WithConversation.cs`

```csharp
public static class WithConversation
{
    public static async Task RunAsync()
    {
        await Rewriter.CompareAsync("And how long do I have to wait for it?",
            "Customer: I sent the mug back. Do I get a refund?\nAssistant: Yes, you get a refund.");
        await Rewriter.CompareAsync("It does not work any more. Is that covered?",
            "Customer: I bought a kettle last year.\nAssistant: How can I help you with your kettle?");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await WithConversation.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
original : And how long do I have to wait for it?
           -> Returns (0.630)
rewritten: And how long do I have to wait to receive the refund?
           -> Refunds (0.770)

original : It does not work any more. Is that covered?
           -> Returns (0.511)
rewritten: Is the warranty still valid for your kettle?
           -> Warranty (0.843)
```

**What changed?** The search engine and the pages are the same. The original messages contain almost no useful word. The rewritten questions contain the **topic**.

> The sentence "keep the simple words of the customer" is important. In our first version, the model wrote a formal question about "non-functioning products", without the word *kettle*, and the search found the wrong page.

### Step 3 – Find the question in a long message

> **Concept.** An embedding describes the *whole* text. In a long message, the story hides the question. So extract the question first.

**Create:** `LongMessage.cs`

```csharp
public static class LongMessage
{
    public static async Task RunAsync()
    {
        const string message = "Hello, my aunt is lovely and she visited me on Saturday. We went to the park and drank tea. She gave me a mug, but I have so many mugs already!! Can it go back to you?";
        string question = await Ai.AskAsync($"Message:\n{message}\n\nWhat does the customer want to know from the shop? Write it as one short question from the customer. Reply with the question only.", maxTokens: 40);
        foreach (var (label, text) in new[] { ("whole message", message), ("only question", question) })
        {
            var hits = await Kb.SearchAsync(text, 2);
            Console.WriteLine($"{label} ({text.Length,3} characters): {hits[0].Title} {hits[0].Score:0.000}, second: {hits[1].Title} {hits[1].Score:0.000}");
        }
        Console.WriteLine($"question: {question}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await LongMessage.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
whole message (167 characters): Returns 0.579, second: Refunds 0.552
only question ( 21 characters): Returns 0.622, second: Refunds 0.579
question: Can I return the mug?
```

Look at the score, and at the distance between the first and the second page. The larger the distance, the safer the search.

### Step 4 – Protect important details

> **Concept.** A model that rewrites a text can also **change** it. If `ORD-1002` becomes `ORD-1022`, you search for the wrong order. So compare all numbers and codes in C#. If one is missing or new, use the original.

**Create:** `Protect.cs`

```csharp
using System.Text.RegularExpressions;

public static class Protect
{
    private static HashSet<string> Details(string text) => Regex.Matches(text, @"[A-Z]{2,}-\d+|\d+(\.\d+)?").Select(m => m.Value).ToHashSet();

    public static string Choose(string original, string rewritten) => Details(original).SetEquals(Details(rewritten)) ? rewritten : original;

    public static async Task RunAsync()
    {
        const string original = "that thing ORD-1002, I paid 49.90, where is it";
        foreach (string rewritten in new[]
        {
            await Rewriter.RewriteAsync(original),
            "Where is order ORD-1022, for which I paid 49.90?",             // prepared bad examples
            "Where is my order?"
        })
            Console.WriteLine($"{(Choose(original, rewritten) == rewritten ? "use rewritten" : "keep original")}: {rewritten}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Protect.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
use rewritten: That thing ORD-1002, I paid 49.90, where is it now?
keep original: Where is order ORD-1022, for which I paid 49.90?
keep original: Where is my order?
```

### Step 5 – When you should not rewrite

> **Concept.** Each rewriting costs a model call and time, and it can make a good question worse. A clear question needs no help. A simple rule in C# decides.

**Create:** `WhenToRewrite.cs`

```csharp
using System.Text.RegularExpressions;

public static class WhenToRewrite
{
    private static string? Reason(string message) =>
        Regex.IsMatch(message, @"^(and|but|or)\b|\b(it|that|this|them|those)\b", RegexOptions.IgnoreCase) ? "refers to something before"
        : message.Length > 120 ? "long message"
        : null;

    public static Task RunAsync()
    {
        foreach (string message in new[] { "How much is express delivery?", "And in the evening?", "Is that covered?", "ORD-1002", "How long does tea stay fresh?" })
            Console.WriteLine($"{(Reason(message) is string r ? $"rewrite ({r})" : "search directly"),-38} {message}");
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await WhenToRewrite.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
search directly                        How much is express delivery?
rewrite (refers to something before)   And in the evening?
rewrite (refers to something before)   Is that covered?
search directly                        ORD-1002
search directly                        How long does tea stay fresh?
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

if (only is "all" or "1") await WithConversation.RunAsync();
if (only is "all" or "2") await LongMessage.RunAsync();
if (only is "all" or "3") await Protect.RunAsync();
if (only is "all" or "4") await WhenToRewrite.RunAsync();
```

## 6. Expected Output

The rewritten questions can have other words. The found page is what counts.

| Rewrite | Do not rewrite |
|---|---|
| Follow-up questions | Clear questions |
| Long stories | Codes and numbers alone |
| Unclear words such as "it" | When speed is more important |

## 7. Verification

1. Part 1: both rewritten questions find a better page than the originals.
2. Part 3: the two bad examples are not used.
3. **Try it.** In part 1, change the conversation: the customer speaks about tea and not about a kettle. Does the rewriting change?
4. **Try it.** Remove the sentence "Do not answer". What does the model do?
5. **Think.** Which question do you give to the model for the final answer: the original or the rewritten one? (Usually the rewritten one, or both. Show the original in the chat.)

**Key takeaways**

- Search needs a complete question. People write half ones.
- Rewriting uses the conversation, and never invents details.
- Check codes and numbers, and skip clear questions.

Next: [Lab 02 – Implementing Query Expansion](02-Implementing-Query-Expansion.md)
