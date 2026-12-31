# Lab 10 – Evaluating RAG Retrieval Quality

## 1. Context

You changed the chunk size. Is the search better now? "I tried three questions, it looks good" is a feeling. **Evaluation** turns it into a number.

You need a **test set**: questions, and for each one the pages that *should* be found. Then you compare.

> **Concept – fishing with a net.** There are 4 salmon in the lake. Your net brings up 5 fish, 3 of them are salmon.
>
> - **Recall** = found salmon / all salmon = 3 of 4 = 75 %. *Did I get everything I need?*
> - **Precision** = salmon in the net / all fish in the net = 3 of 5 = 60 %. *How much of my catch is useful?*

| Measure | Question |
|---|---|
| **Recall@k** | Are the needed pages in the first k results? |
| **Precision@k** | How many of the k results are needed? |
| **Hit rate** | For how many questions was at least one needed page found? |
| **MRR** | On which place is the first needed page? (1st = 1, 2nd = 1/2, 3rd = 1/3; then the average) |

## 2. Goal

- Calculate the four measures by hand and with code.
- Compare settings with the same test set.
- Find the questions that fail.
- Test questions that have no answer.

## 3. Prerequisites

- .NET 10 SDK (`dotnet --version` prints `10.0.x`)
- PowerShell or another terminal
- **One** AI provider: local Ollama (free, used for the outputs in this lab), or an OpenAI API key. Groq has no embedding model in this LearnPath

Local setup with Docker Desktop. The `docker run` line is needed only the first time:

```powershell
docker run -d --name learnpath-ollama -p 11434:11434 ollama/ollama
docker start learnpath-ollama
docker exec learnpath-ollama ollama pull nomic-embed-text
```

To use a hosted provider instead, set its key in the terminal. Never write a key in a source file.

```powershell
$env:OPENAI_API_KEY = "<your-openai-key>"
```

This lab stands alone. You do not need code from any other lab.

## 4. Step-by-Step Practice

### Step 1 – Create the project

```powershell
mkdir C:\LearnPath\Module10\Lab10
cd C:\LearnPath\Module10\Lab10
dotnet new console -n RetrievalEvaluation -f net10.0
cd RetrievalEvaluation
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

### Step 2 – The measures, without any search

> **Concept.** For each question, you compare two lists: the pages that were **found** and the pages that are **needed**. All measures are simple divisions. We start with letters instead of pages, so that you can check each number.

**Create:** `Metrics.cs`

```csharp
public static class Metrics
{
    public static double Recall(string[] found, string[] needed) => (double)found.Intersect(needed).Count() / needed.Length;
    public static double Precision(string[] found, string[] needed) => found.Length == 0 ? 0 : (double)found.Intersect(needed).Count() / found.Length;
    public static double FirstPlace(string[] found, string[] needed)
    {
        int place = Array.FindIndex(found, needed.Contains);
        return place < 0 ? 0 : 1.0 / (place + 1);
    }

    public static Task RunAsync()
    {
        string[] needed = ["A", "B"];
        foreach (var (label, found) in new (string, string[])[]
        {
            ("perfect", ["A", "B"]), ("one missing", ["A", "X"]), ("too much", ["A", "B", "X", "Y"]), ("bad order", ["X", "Y", "A", "B"]), ("nothing", ["X", "Y"])
        })
            Console.WriteLine($"{label,-12} [{string.Join(" ", found),-7}] recall {Recall(found, needed):0.00}  precision {Precision(found, needed):0.00}  first place {FirstPlace(found, needed):0.00}");
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await Metrics.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
perfect      [A B    ] recall 1.00  precision 1.00  first place 1.00
one missing  [A X    ] recall 0.50  precision 0.50  first place 1.00
too much     [A B X Y] recall 1.00  precision 0.50  first place 1.00
bad order    [X Y A B] recall 1.00  precision 0.50  first place 0.33
nothing      [X Y    ] recall 0.00  precision 0.00  first place 0.00
```

Compare "too much" and "bad order". They found the same pages, so recall and precision are equal. Only the last measure sees that the useful page came late.

### Step 3 – Find a good k

> **Concept.** `k` is the number of results that you pass on. Run the same test set with several values, and compare the averages.

**Create:** `Tests.cs`

```csharp
public static class Tests
{
    // Written by a person who knows the pages. Use the words of customers, not the words of the page.
    public static readonly (string Question, string[] Needed)[] All =
    [
        ("How long do I have to send a mug back?", ["Returns"]),
        ("When do I get my money?", ["Refunds"]),
        ("My kettle stopped working after a year", ["Warranty"]),
        ("There is chalk in my kettle", ["Descaling"]),
        ("Can I pay by card?", ["Payment"]),
        ("My mug arrived in pieces, I want my money back", ["Damage", "Refunds"]),
        ("I need it tomorrow, what does it cost?", ["Delivery"]),
        ("Are you there on Sunday?", ["Opening hours"]),
        ("It does not work any more", ["Warranty"]),
        ("How do I find out if I can still drink it?", ["Storage"])
    ];
}
```

**Create:** `BestK.cs`

```csharp
public static class BestK
{
    public static async Task RunAsync()
    {
        Console.WriteLine($"{"k",2} recall precision hit rate  MRR");
        foreach (int k in new[] { 1, 2, 3, 5 })
        {
            List<(double R, double P, double F)> values = [];
            foreach (var (question, needed) in Tests.All)
            {
                string[] found = (await Kb.SearchAsync(question, k)).Select(h => h.Title).ToArray();
                values.Add((Metrics.Recall(found, needed), Metrics.Precision(found, needed), Metrics.FirstPlace(found, needed)));
            }
            Console.WriteLine($"{k,2} {values.Average(v => v.R),6:0.00} {values.Average(v => v.P),9:0.00} {values.Average(v => v.F > 0 ? 1 : 0),8:0.00} {values.Average(v => v.F),4:0.00}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await BestK.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
 k recall precision hit rate  MRR
 1   0.85      0.90     0.90 0.90
 2   0.90      0.50     0.90 0.90
 3   0.90      0.33     0.90 0.90
 5   0.90      0.20     0.90 0.90
```

**Read the table from top to bottom.** With a larger k, recall goes up and precision goes down. For RAG, recall is usually more important: a missing page means no correct answer, and one useless page only costs tokens. Choose the smallest k after which recall hardly grows.

### Step 4 – Look at the failures

> **Concept.** An average tells you *that* something is wrong, not *what*. The list of failed questions is the most valuable output of an evaluation.

**Create:** `Failures.cs`

```csharp
public static class Failures
{
    public static async Task RunAsync()
    {
        foreach (var (question, needed) in Tests.All)
        {
            string[] found = (await Kb.SearchAsync(question, 2)).Select(h => h.Title).ToArray();
            string[] missing = needed.Except(found).ToArray();
            if (missing.Length > 0) Console.WriteLine($"missing {string.Join(", ", missing)}: '{question}'\n   found instead: {string.Join(", ", found)}");
        }
        Console.WriteLine("(all other questions are fine)");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Failures.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
missing Warranty: 'It does not work any more'
   found instead: Returns, Descaling
(all other questions are fine)
```

For each line, ask **why**. Is the question too vague (Lab 01)? Does the page use other words (Lab 02)? Are there two topics in one question (Lab 03)?

### Step 5 – Questions without an answer

> **Concept.** A test set with only answerable questions hides a problem: does the system know when it has **nothing**? Test the minimum score with both kinds of questions. A limit that is too low lets nonsense in. A limit that is too high throws good pages away.

**Create:** `NoAnswer.cs`

```csharp
public static class NoAnswer
{
    public static async Task RunAsync()
    {
        string[] without = ["Who won the football match?", "What is the capital of Peru?", "Can you write me a poem?", "How do I repair my car?"];
        async Task<double[]> BestScores(IEnumerable<string> questions)
        {
            List<double> s = [];
            foreach (string q in questions) s.Add((await Kb.SearchAsync(q, 1))[0].Score);
            return s.ToArray();
        }
        double[] good = await BestScores(Tests.All.Select(t => t.Question)), bad = await BestScores(without);
        Console.WriteLine($"lowest score with an answer: {good.Min():0.000}, highest without: {bad.Max():0.000}");
        foreach (double limit in new[] { 0.40, 0.50, 0.55, 0.65 })
            Console.WriteLine($"limit {limit:0.00}: keeps {good.Count(s => s >= limit)}/{good.Length} good questions, rejects {bad.Count(s => s < limit)}/{bad.Length} others");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await NoAnswer.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
lowest score with an answer: 0.513, highest without: 0.558
limit 0.40: keeps 10/10 good questions, rejects 0/4 others
limit 0.50: keeps 10/10 good questions, rejects 3/4 others
limit 0.55: keeps 8/10 good questions, rejects 3/4 others
limit 0.65: keeps 5/10 good questions, rejects 4/4 others
```

Often there is no perfect limit. If you must choose, let a few wrong questions pass: the prompt rule "say that you do not know" is your second gate (Module 09, Lab 07).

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

if (only is "all" or "1") await Metrics.RunAsync();
if (only is "all" or "2") await BestK.RunAsync();
if (only is "all" or "3") await Failures.RunAsync();
if (only is "all" or "4") await NoAnswer.RunAsync();
```

## 6. Expected Output

Part 1 is exact. The others depend on the embedding model.

| If this is low | Try |
|---|---|
| Recall | Larger k, hybrid search, better chunks, rewriting |
| Precision | Reranking, filters, minimum score |
| MRR | Reranking |

## 7. Verification

1. Part 1: calculate the values for "one missing" on paper.
2. Part 2: find the smallest k with a good recall.
3. Part 3: explain one failure.
4. **Try it.** Change one page in `Kb.cs` (for example add "chalk" to the descaling page), and run part 2 again.
5. **Think.** Why must the test set stay the same when you compare two settings? (Otherwise you do not know if the setting or the questions made the difference.)

**Key takeaways**

- A test set of 30 to 50 real questions is worth more than any opinion.
- Recall first, then precision.
- Read the failed questions. They tell you what to improve.

Next: [Lab 11 – Measuring Groundedness and Faithfulness](11-Measuring-Groundedness-And-Faithfulness.md)
