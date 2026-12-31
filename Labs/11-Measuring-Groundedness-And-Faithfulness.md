# Lab 11 – Measuring Groundedness and Faithfulness

## 1. Context

Lab 10 measured the **search**. This lab measures the **answer**. The most important question is: does everything in the answer come from the sources?

- An answer is **grounded** (or *faithful*) if the sources support each of its statements.
- An answer is a **hallucination** if it contains something that the sources do not say.

> **Concept – a newspaper check.** Before an article is printed, somebody compares each statement with the notes of the reporter. "The shop has 40 employees" – is it in the notes? Yes: fine. No: remove it, **even if it might be true**. Groundedness does not ask "Is it true?". It asks "Is it in the notes?".

| Answer | Source says "14 days" | Grounded? |
|---|---|---|
| "You have 14 days." | Yes | Yes |
| "You have 14 days and it is free." | Nothing about costs | Only partly |
| "You have 30 days." | Something else | No |

## 2. Goal

- Find invented numbers with simple code.
- Measure how many words come from the source.
- Let a model judge each statement.
- Understand why *grounded* does not mean *correct*.

## 3. Prerequisites

- .NET 10 SDK (`dotnet --version` prints `10.0.x`)
- PowerShell or another terminal
- **One** AI provider: local Ollama (free, used for the outputs in this lab), a Groq API key, or an OpenAI API key

Local setup with Docker Desktop. The `docker run` line is needed only the first time:

```powershell
docker run -d --name learnpath-ollama -p 11434:11434 ollama/ollama
docker start learnpath-ollama
docker exec learnpath-ollama ollama pull qwen2.5:3b
```

To use a hosted provider instead, set its key in the terminal. Never write a key in a source file.

```powershell
$env:GROQ_API_KEY = "<your-groq-key>"
# or
$env:OPENAI_API_KEY = "<your-openai-key>"
```

This lab stands alone. You do not need code from any other lab.

## 4. Step-by-Step Practice

### Step 1 – Create the project

```powershell
mkdir C:\LearnPath\Module10\Lab11
cd C:\LearnPath\Module10\Lab11
dotnet new console -n Groundedness -f net10.0
cd Groundedness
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

**Create:** `Samples.cs`

```csharp
// Prepared answers, so that we know the correct result and can test the CHECKS.
public static class Samples
{
    public const string Source = "You can send unused products back within 14 days. A return parcel costs 4.90. The money is back on your account after 5 days.";

    public static readonly (string Name, string Answer, bool Grounded)[] Answers =
    [
        ("good", "You can return unused products within 14 days.", true),
        ("good, other words", "If you did not use the product, you have two weeks to return it.", true),
        ("wrong number", "You can return unused products within 30 days.", false),
        ("invented fact", "You can return unused products within 14 days. You also get a voucher as a gift.", false),
        ("opposite", "You can send used products back within 14 days.", false)
    ];
}
```

### Step 2 – Check the numbers

> **Concept.** Wrong numbers cause the most damage: prices, periods, amounts. A few lines of C# compare all numbers of the answer with the source. It is free, fast, and never tired.

**Create:** `Numbers.cs`

```csharp
using System.Text.RegularExpressions;

public static class Numbers
{
    private static string[] In(string text) => Regex.Matches(text, @"\d+(\.\d+)?").Select(m => m.Value).ToArray();
    public static string[] Unknown(string answer, string source) => In(answer).Except(In(source)).ToArray();

    public static Task RunAsync()
    {
        foreach (var (name, answer, grounded) in Samples.Answers)
        {
            string[] unknown = Unknown(answer, Samples.Source);
            Console.WriteLine($"{name,-18} {(unknown.Length == 0 ? "no problem found" : $"UNKNOWN NUMBER {string.Join(", ", unknown)}"),-18} (really grounded: {(grounded ? "yes" : "no")})");
        }
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await Numbers.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
good               no problem found   (really grounded: yes)
good, other words  no problem found   (really grounded: yes)
wrong number       UNKNOWN NUMBER 30  (really grounded: no)
invented fact      no problem found   (really grounded: no)
opposite           no problem found   (really grounded: no)
```

It finds the wrong number without any doubt. It cannot see the voucher or the opposite, because they contain no wrong number. One check is not enough.

### Step 3 – Check the words

> **Concept.** Split the answer into sentences, and count how many important words of each sentence are also in the source. A sentence with few known words is suspicious.

**Create:** `WordCheck.cs`

```csharp
using System.Text.RegularExpressions;

public static class WordCheck
{
    private static string[] Words(string t) => Regex.Matches(t.ToLowerInvariant(), @"[a-z]{4,}|\d+").Select(m => m.Value).Distinct().ToArray();

    public static Task RunAsync()
    {
        string[] known = Words(Samples.Source);
        foreach (var (name, answer, _) in Samples.Answers)
            foreach (string sentence in Regex.Split(answer, @"(?<=\.)\s+"))
            {
                string[] words = Words(sentence);
                double share = (double)words.Intersect(known).Count() / words.Length;
                Console.WriteLine($"{name,-18} {share,4:P0} {(share < 0.5 ? "SUSPICIOUS" : "ok        ")} {sentence}");
            }
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await WordCheck.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
good               100% ok         You can return unused products within 14 days.
good, other words   25% SUSPICIOUS If you did not use the product, you have two weeks to return it.
wrong number        83% ok         You can return unused products within 30 days.
invented fact      100% ok         You can return unused products within 14 days.
invented fact        0% SUSPICIOUS You also get a voucher as a gift.
opposite            86% ok         You can send used products back within 14 days.
```

It finds the voucher. But it also accuses the good answer in other words ("two weeks"), and it accepts the opposite, because *used* and *unused* are only one word apart. Words are not meaning.

### Step 4 – A model as judge

> **Concept – LLM as a judge.** A second model call compares the **meaning**. Three things make it more reliable: judge **one sentence** at a time, use **labels** and not points, and first let the model copy the fitting part of the source.

**Create:** `Judge.cs`

```csharp
using System.ComponentModel;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Microsoft.Extensions.AI;

[JsonConverter(typeof(JsonStringEnumConverter<Verdict>))]
public enum Verdict { Supported, Contradicted, NotMentioned }

public sealed record Finding(
    [property: Description("The part of the source about the same topic as the statement, copied word for word. Write none if the source says nothing about it")] string Evidence,
    [property: Description("Supported = the source says the same. Contradicted = the source says something different. NotMentioned = the source says nothing about it")] Verdict Verdict);

public static class Judge
{
    public static async Task<Verdict> AskAsync(string sentence, string source)
    {
        ChatResponse<Finding> r = await Ai.Chat.GetResponseAsync<Finding>(
            $"Source: {source}\n\nStatement: {sentence}\n\nCompare the statement with the source. Look at every number and at words such as \"not\" or \"un-\".", Ai.Options(maxTokens: 100));
        return r.TryGetResult(out Finding? f) ? f.Verdict : Verdict.NotMentioned;                // if it fails: do not trust the statement
    }

    public static async Task RunAsync()
    {
        int agree = 0;
        foreach (var (name, answer, grounded) in Samples.Answers)
        {
            List<Verdict> verdicts = [];
            foreach (string sentence in Regex.Split(answer, @"(?<=\.)\s+")) verdicts.Add(await AskAsync(sentence, Samples.Source));
            bool result = verdicts.All(v => v == Verdict.Supported);
            if (result == grounded) agree++;
            Console.WriteLine($"{name,-18} judge: {(result ? "grounded" : "NOT grounded"),-12} really: {(grounded ? "grounded" : "NOT grounded"),-12} [{string.Join(", ", verdicts)}]");
        }
        Console.WriteLine($"the judge is right in {agree} of {Samples.Answers.Length} cases");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Judge.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
good               judge: grounded     really: grounded     [Supported]
good, other words  judge: grounded     really: grounded     [Supported]
wrong number       judge: NOT grounded really: NOT grounded [NotMentioned]
invented fact      judge: NOT grounded really: NOT grounded [NotMentioned, NotMentioned]
opposite           judge: NOT grounded really: NOT grounded [NotMentioned]
the judge is right in 5 of 5 cases
```

**Read the labels, not only the last line.** The final result is right in every case, but single labels are not. In the row "invented fact", the first sentence *is* in the source, and the judge still says `NotMentioned`. The wrong number should be `Contradicted`. So the judge was sometimes right for the wrong reason.

**Test your judge before you trust it.** We could count the mistakes only because we know the correct results. A judge is also a model and makes mistakes, and a small one makes more. Use a larger model as a judge if you can, and combine it with the free checks from Steps 2 and 3.

### Step 5 – Grounded is not the same as correct

> **Concept.** *Grounded* compares the answer with the **source**. *Correct* compares it with the **truth**. If the source is old, an answer can be grounded and wrong. The combination tells you where to repair.

**Create:** `GroundedOrCorrect.cs`

```csharp
public static class GroundedOrCorrect
{
    public static Task RunAsync()
    {
        const string today = "30";                                       // the valid rule: 30 days
        foreach (var (label, source, answer) in new[]
        {
            ("good source, good answer", "Returns within 30 days.", "You have 30 days."),
            ("OLD source, faithful answer", "Returns within 14 days.", "You have 14 days."),
            ("good source, invented answer", "Returns within 30 days.", "You have 60 days."),
            ("old source, lucky answer", "Returns within 14 days.", "You have 30 days.")
        })
        {
            bool grounded = Numbers.Unknown(answer, source).Length == 0, correct = answer.Contains(today);
            string repair = (grounded, correct) switch
            {
                (true, true) => "nothing", (true, false) => "documents or search", (false, false) => "prompt or model", _ => "check: right by accident"
            };
            Console.WriteLine($"{label,-29} grounded: {(grounded ? "yes" : "no "),-3}  correct: {(correct ? "yes" : "no "),-3}  repair: {repair}");
        }
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await GroundedOrCorrect.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
good source, good answer      grounded: yes  correct: yes  repair: nothing
OLD source, faithful answer   grounded: yes  correct: no   repair: documents or search
good source, invented answer  grounded: no   correct: no   repair: prompt or model
old source, lucky answer      grounded: no   correct: yes  repair: check: right by accident
```

The second line is the important one: the model did everything right, and the answer is wrong. So measure the search (Lab 10) **and** the answer.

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

if (only is "all" or "1") await Numbers.RunAsync();
if (only is "all" or "2") await WordCheck.RunAsync();
if (only is "all" or "3") await Judge.RunAsync();
if (only is "all" or "4") await GroundedOrCorrect.RunAsync();
```

## 6. Expected Output

Parts 1, 2 and 4 are exact. The judge depends on your model.

| Check | Price | Strong at | Blind for |
|---|---|---|---|
| Numbers | Free | Wrong values | Invented text |
| Words | Free | Invented sentences | Other wording, opposites |
| Model as judge | One call for each sentence | Meaning | Its own mistakes |

## 7. Verification

1. Part 1: one of three bad answers is found.
2. Part 2: find one false alarm and one missed error.
3. Part 3: compare the judge with the column "really".
4. **Try it.** Add the answer "A return parcel costs 4.90 and arrives in 14 days." All numbers are known. Is it grounded?
5. **Think.** When would you run these checks: for each answer, or once a day on a sample? (The free ones for each answer, the judge on a sample or for important topics.)

**Key takeaways**

- Grounded means: the sources say it.
- Combine cheap checks with a judge, and test the judge.
- A faithful answer from an old document is still wrong.

Next: [Lab 12 – Optimizing RAG Performance and Cost](12-Optimizing-RAG-Performance-And-Cost.md)
