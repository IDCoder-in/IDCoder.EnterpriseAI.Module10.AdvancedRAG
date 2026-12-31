# Lab 04 – Implementing Hybrid Retrieval

## 1. Context

In Module 08 you merged a word search and a semantic search. There, the word search only **counted** matching words. This lab makes the word side better, and it looks at the effect in a **RAG** system: are the needed chunks among those that the model will see?

> **Concept – rare words are worth more.** You look for a person: "a man with a jacket and a **violin**". Many people have a jacket, and very few have a violin. The rare detail helps the most. **BM25**, the classic formula of search engines, uses three ideas:
>
> 1. A **rare** word is worth more than a frequent one.
> 2. A word that appears ten times is not ten times as good.
> 3. A match in a **short** text is worth more than in a long one.

## 2. Goal

- Compare simple counting with BM25.
- Merge BM25 and vectors with RRF.
- See for which questions each part is needed.
- Measure honestly: hybrid is not always the winner.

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
mkdir C:\LearnPath\Module10\Lab04
cd C:\LearnPath\Module10\Lab04
dotnet new console -n HybridRetrieval -f net10.0
cd HybridRetrieval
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

**Create:** `Manual.cs`

```csharp
public static class Manual
{
    public static readonly string[] Chunks =
    [
        "Error 1007: The kettle has no water. Fill the kettle and start again.",
        "Error 1012: The lid of the kettle is open. Close the lid of the kettle.",
        "Error 1021: The kettle is too hot. Let the kettle cool down for 10 minutes.",
        "Error 1017: The filter of the kettle is missing. Put the filter back.",
        "Error 1070: The cable of the kettle is damaged. Do not use the kettle.",
        "Error 1071: The kettle stands on a wet plate. Dry the plate.",
        "Cleaning: Wipe the kettle with a soft cloth. Never put the kettle under water.",
        "Descaling: Fill the kettle with water and vinegar, boil it and wait 30 minutes.",
        "Noise: A loud noise before boiling is normal. Bubbles of steam cause it.",
        "Disposal: Old devices do not belong in the household waste. Bring them to a collection point."
    ];
}
```

### Step 2 – Counting or BM25

> **Concept.** Simple counting treats all words alike. **BM25** first calculates how **rare** each word is in your documents, and multiplies the hits by this value.

**Create:** `Bm25.cs`

```csharp
using System.Text.RegularExpressions;

public static class Bm25
{
    // Words that say nothing about the topic. Step 4 shows what happens without this list.
    private static readonly HashSet<string> Filler = [.. "the a an is it so that i do does my what in to of and be on for with me may was where when".Split(' ')];
    public static bool UseFillerList { get; set; }

    private static string[] Words(string text) => Regex.Matches(text.ToLowerInvariant(), @"[a-z0-9]+").Select(m => m.Value).ToArray();
    private static readonly string[][] Docs = Manual.Chunks.Select(Words).ToArray();

    // Simple: count all matching words, repeated ones too.
    public static double[] Count(string question) => Docs.Select(d => (double)d.Count(Words(question).Contains)).ToArray();

    // How rare is a word? In few chunks = high value.
    public static double Rarity(string word)
    {
        int n = Docs.Count(d => d.Contains(word));
        return Math.Log(1 + (Docs.Length - n + 0.5) / (n + 0.5));
    }

    public static double[] Score(string question)
    {
        const double k = 1.2, b = 0.75;                                     // usual values
        double average = Docs.Average(d => d.Length);
        return Docs.Select(d => Words(question).Distinct().Where(w => !UseFillerList || !Filler.Contains(w)).Sum(w =>
        {
            int times = d.Count(x => x == w);
            return Rarity(w) * times * (k + 1) / (times + k * (1 - b + b * d.Length / average));
        })).ToArray();
    }

    public static string Best(double[] s) => s.Max() <= 0 ? "(nothing)" : Manual.Chunks[Array.IndexOf(s, s.Max())].Split(':')[0];

    public static Task RunAsync()
    {
        Console.WriteLine($"rarity: 'the' {Rarity("the"):0.00}, 'kettle' {Rarity("kettle"):0.00}, '1007' {Rarity("1007"):0.00}");
        foreach (string question in new[] { "the kettle shows 1007", "what is the loud noise of the kettle" })
            Console.WriteLine($"{question,-38} counting: {Best(Count(question)),-10} BM25: {Best(Score(question))}");
        return Task.CompletedTask;
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await Bm25.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
rarity: 'the' 0.15, 'kettle' 0.26, '1007' 1.99
the kettle shows 1007                  counting: Error 1012 BM25: Error 1007
what is the loud noise of the kettle   counting: Error 1012 BM25: Noise
```

**What changed?** Simple counting rewards the chunk that repeats "the" and "kettle". BM25 knows that these words are everywhere, and gives the rare word `1007` or `noise` the most weight.

### Step 3 – Merge with vectors

> **Concept.** Both searches return a list. RRF looks only at the **places** and gives `1 / (60 + place)` points for each list. A chunk that is high in both lists wins.

**Create:** `Hybrid.cs`

```csharp
public static class Hybrid
{
    private static float[][]? _vectors;
    public static async Task<double[]> VectorAsync(string question)
    {
        _vectors ??= (await Embed.Generator.GenerateAsync(Manual.Chunks)).Select(e => e.Vector.ToArray()).ToArray();
        float[] q = await Embed.TextAsync(question);
        return _vectors.Select(v => Embed.Cosine(q, v)).ToArray();
    }

    public static int[] Top(double[] scores, int n) => Enumerable.Range(0, scores.Length).Where(i => scores[i] > 0).OrderByDescending(i => scores[i]).Take(n).ToArray();

    // RRF: 1 / (60 + place) points from each list
    public static double[] Merge(double[] a, double[] b)
    {
        double[] points = new double[a.Length];
        foreach (double[] list in new[] { a, b })
        {
            int[] order = Top(list, list.Length);
            for (int place = 0; place < order.Length; place++) points[order[place]] += 1.0 / (61 + place);
        }
        return points;
    }

    public static async Task RunAsync()
    {
        foreach (string question in new[] { "1021", "white layer inside", "Where do I bring my old one?" })
        {
            double[] words = Bm25.Score(question), vectors = await VectorAsync(question);
            string Names(double[] s) => string.Join(", ", Top(s, 2).Select(i => Manual.Chunks[i].Split(':')[0])) is { Length: > 0 } t ? t : "(nothing)";
            Console.WriteLine($"Q: {question}\n   BM25   : {Names(words)}\n   vectors: {Names(vectors)}\n   hybrid : {Names(Merge(words, vectors))}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await Hybrid.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
Q: 1021
   BM25   : Error 1021
   vectors: Error 1021, Error 1071
   hybrid : Error 1021, Error 1071
Q: white layer inside
   BM25   : (nothing)
   vectors: Descaling, Noise
   hybrid : Descaling, Noise
Q: Where do I bring my old one?
   BM25   : Disposal, Error 1070
   vectors: Disposal, Cleaning
   hybrid : Disposal, Error 1070
```

If BM25 finds nothing, its list is empty, and the vectors decide alone. So hybrid search does not fail when one side is silent.

### Step 4 – Measure for RAG

> **Concept – hit rate at k.** In RAG, the first place is not everything. The model reads the top 2 or 5 chunks. The question is: **is the needed chunk among them?**
>
> **Filler words** such as "is", "it" and "my" are in many questions and in some chunks by accident. We measure everything twice: with these words, and without them.

**Create:** `HitRate.cs`

```csharp
public static class HitRate
{
    public static async Task RunAsync()
    {
        (string Question, string Needed)[] tests =
        [
            ("The display shows 1021", "Error 1021"), ("What does 1070 mean?", "Error 1070"),
            ("My kettle is full of water and shows 1071", "Error 1071"), ("Help, 1017 again", "Error 1017"),
            ("white layer inside", "Descaling"), ("How do I get rid of the chalk?", "Descaling"),
            ("Is it okay that it is so loud?", "Noise"), ("Where do I bring my old one?", "Disposal"), ("May I wash it in the sink?", "Cleaning")
        ];
        foreach (bool withList in new[] { false, true })
        {
            Bm25.UseFillerList = withList;
            Console.WriteLine(withList ? "filler words ignored" : "all words count");
            string[] names = ["BM25", "vectors", "hybrid"];
            int[] first = new int[3], top2 = new int[3];
            foreach (var (question, needed) in tests)
            {
                double[] w = Bm25.Score(question), v = await Hybrid.VectorAsync(question);
                double[][] all = [w, v, Hybrid.Merge(w, v)];
                for (int i = 0; i < 3; i++)
                {
                    int[] top = Hybrid.Top(all[i], 2);
                    if (top.Length > 0 && Manual.Chunks[top[0]].StartsWith(needed)) first[i]++;
                    if (top.Any(t => Manual.Chunks[t].StartsWith(needed))) top2[i]++;
                }
            }
            for (int i = 0; i < 3; i++) Console.WriteLine($"   {names[i],-8} place 1: {first[i]}/{tests.Length}   in the top 2: {top2[i]}/{tests.Length}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await HitRate.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
all words count
   BM25     place 1: 4/9   in the top 2: 5/9
   vectors  place 1: 8/9   in the top 2: 9/9
   hybrid   place 1: 6/9   in the top 2: 7/9
filler words ignored
   BM25     place 1: 5/9   in the top 2: 6/9
   vectors  place 1: 8/9   in the top 2: 9/9
   hybrid   place 1: 7/9   in the top 2: 9/9
```

**Read the output.** Two honest lessons:

1. When all words count, hybrid is **worse** than vectors alone. BM25 finds chunks by accident through words such as "it" and "do", and pulls the wrong ones up. A weak list harms the merged list.
2. With the filler list, hybrid finds as many needed chunks in the top 2 as vectors alone, but in this small manual it is **not better**. Our chunks are short, and the vectors find even the codes.

So is hybrid useless? No. In Module 08, Lab 09, the vectors confused order numbers, and hybrid search repaired one of them. The answer depends on **your** documents, and only a measurement shows it.

Nine questions are only a small sample. One question more or less changes the picture. Use at least 30 to 50 real questions before you decide.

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

if (only is "all" or "1") await Bm25.RunAsync();
if (only is "all" or "2") await Hybrid.RunAsync();
if (only is "all" or "3") await HitRate.RunAsync();
```

## 6. Expected Output

BM25 is exact. Vectors and hybrid depend on the embedding model.

| Your documents contain | Hybrid is |
|---|---|
| Error codes, part numbers, names | Very useful |
| Only normal sentences | Often a small gain |

You do not have to write BM25 yourself. Azure AI Search, Elasticsearch and many databases include it or something similar. PostgreSQL has a full-text search with its own ranking.

## 7. Verification

1. Part 1: "the" is worth almost nothing, and `1007` a lot.
2. Part 2: find the question for which BM25 finds nothing.
3. Part 3: the filler list repairs the hybrid search.
4. **Try it.** Add five questions from your own experience to part 3.
5. **Think.** Why is "in the top 2" more important for RAG than for a web search? (The model reads all chunks. A person often clicks only on the first.)

**Key takeaways**

- BM25 = rare words count more.
- Hybrid search is a safety net, but only if both lists are good.
- For RAG, measure if the needed chunk is in the top k.

Next: [Lab 05 – Implementing Reranking](05-Implementing-Reranking.md)
