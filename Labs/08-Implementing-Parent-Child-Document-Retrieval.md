# Lab 08 – Implementing Parent-Child Document Retrieval

## 1. Context

The size of a chunk is a compromise. **Small** chunks are found precisely, but they contain too little for an answer. **Large** chunks contain everything, but they are found less precisely. **Parent-child retrieval** uses both sizes:

```text
search in small CHILDREN (sentences) ─▶ hit ─▶ give the model the large PARENT (section)
```

> **Concept – the register of a cookbook.** You look up "cinnamon" in the register. The entry is one word: small and precise. But you do not cook with the entry. You open the **whole recipe** on page 84. The child finds, the parent answers.

## 2. Goal

- Compare small and large chunks.
- Find with the child and answer with the parent.
- Use a window of sentences as a second way.
- Avoid sending the same parent twice.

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
mkdir C:\LearnPath\Module10\Lab08
cd C:\LearnPath\Module10\Lab08
dotnet new console -n ParentChild -f net10.0
cd ParentChild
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

**Create:** `Guide.cs`

```csharp
using System.Text.RegularExpressions;

public sealed record Child(int Parent, int Position, string Text);

public static class Guide
{
    // The parents: complete sections
    public static readonly string[] Sections =
    [
        "Brewing green tea. Use water with 70 degrees, not boiling water. Boiling water makes it bitter. Let it stand for 2 minutes. You can use the leaves three times.",
        "Brewing black tea. Use boiling water. Let it stand for 4 minutes. With milk, it can stand longer.",
        "Caring for the teapot. Rinse it with hot water after use. Do not use soap, because the clay takes on the taste. Let it dry without the lid.",
        "Storing tea. Keep it dry and dark. Strong smells such as coffee spoil the tea. Use a tin with a tight lid."
    ];

    // The children: single sentences that know their parent
    public static readonly Child[] Children = Sections
        .SelectMany((s, p) => Regex.Split(s, @"(?<=\.)\s+").Select((text, i) => new Child(p, i, text))).ToArray();

    public static async Task<List<(int Index, double Score)>> RankAsync(string question, IEnumerable<string> texts)
    {
        float[] q = await Embed.TextAsync(question);
        return (await Embed.Generator.GenerateAsync(texts.ToArray()))
            .Select((e, i) => (i, Embed.Cosine(q, e.Vector.ToArray()))).OrderByDescending(x => x.Item2).ToList();
    }
}
```

The important detail is `Parent`: each child remembers where it comes from. You must store this while indexing.

### Step 2 – Small, large, or both

> **Concept.** Each child stores the number of its parent. The search compares the question only with the children. After a hit, you use this number to get the complete parent.

**Create:** `SmallLargeBoth.cs`

```csharp
public static class SmallLargeBoth
{
    public static async Task RunAsync()
    {
        foreach (string question in new[] { "Why is my green tea bitter?", "Can I wash the pot with soap?" })
        {
            var child = (await Guide.RankAsync(question, Guide.Children.Select(c => c.Text)))[0];
            var section = (await Guide.RankAsync(question, Guide.Sections))[0];
            Console.WriteLine($"Q: {question}");
            Console.WriteLine($"   only small   {child.Score:0.000}: {Guide.Children[child.Index].Text}");
            Console.WriteLine($"   only large   {section.Score:0.000}: {Guide.Sections[section.Index]}");
            Console.WriteLine($"   child finds, parent answers: {Guide.Sections[Guide.Children[child.Index].Parent]}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "1") await SmallLargeBoth.RunAsync();
```

```powershell
dotnet run -- 1
```

Output:

```text
Q: Why is my green tea bitter?
   only small   0.725: Boiling water makes it bitter.
   only large   0.760: Brewing green tea. Use water with 70 degrees, not boiling water. Boiling water makes it bitter. Let it stand for 2 minutes. You can use the leaves three times.
   child finds, parent answers: Brewing green tea. Use water with 70 degrees, not boiling water. Boiling water makes it bitter. Let it stand for 2 minutes. You can use the leaves three times.
Q: Can I wash the pot with soap?
   only small   0.662: Do not use soap, because the clay takes on the taste.
   only large   0.701: Caring for the teapot. Rinse it with hot water after use. Do not use soap, because the clay takes on the taste. Let it dry without the lid.
   child finds, parent answers: Caring for the teapot. Rinse it with hot water after use. Do not use soap, because the clay takes on the taste. Let it dry without the lid.
```

The small hit is exact, but it does not contain what the user needs next, for example the right temperature. The parent does. In this small guide, the large chunks work just as well: the sections are short, and their scores are even a little higher. The next step shows when this changes.

### Step 3 – Long sections hide details

> **Concept.** Real sections are often much longer. The longer the section, the more a single detail disappears in its vector. The child still finds it.

**Create:** `HiddenDetail.cs`

```csharp
public static class HiddenDetail
{
    public static async Task RunAsync()
    {
        const string detail = "Dogs are welcome in the tea garden.";
        string longSection = "About our house. The house was built in 1890. It has two floors and a small garden. We renovated the kitchen in 2015. " +
            "The tea room has 30 seats. The walls are blue. " + detail + " The menu changes each month. We bake the cakes ourselves. Groups can reserve a table by phone. The next bus stop is 200 metres away.";
        const string other = "Rules for the pet food shop next door. They sell food for cats and dogs. Their door is on the left side.";

        const string question = "Can I bring my dog?";
        float[] q = await Embed.TextAsync(question);
        Console.WriteLine($"Q: {question}");
        Console.WriteLine($"   long section with the answer : {Embed.Cosine(q, await Embed.TextAsync(longSection)):0.000}");
        Console.WriteLine($"   other section, wrong         : {Embed.Cosine(q, await Embed.TextAsync(other)):0.000}");
        Console.WriteLine($"   child sentence of the answer : {Embed.Cosine(q, await Embed.TextAsync(detail)):0.000}");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "2") await HiddenDetail.RunAsync();
```

```powershell
dotnet run -- 2
```

Output:

```text
Q: Can I bring my dog?
   long section with the answer : 0.510
   other section, wrong         : 0.562
   child sentence of the answer : 0.618
```

With large chunks only, the **wrong** section wins. With children, the right one is far ahead.

### Step 4 – A window instead of the parent

> **Concept – sentence window.** Some parents are too long for the prompt. Then take only the sentences **around** the hit. It is a small parent that you cut out when you need it.

**Create:** `Window.cs`

```csharp
public static class Window
{
    public static async Task RunAsync()
    {
        Child hit = Guide.Children[(await Guide.RankAsync("Why is my green tea bitter?", Guide.Children.Select(c => c.Text)))[0].Index];
        foreach (int size in new[] { 0, 1, 2 })
        {
            var window = Guide.Children.Where(c => c.Parent == hit.Parent && Math.Abs(c.Position - hit.Position) <= size);      // never leave the parent
            string text = string.Join(" ", window.Select(c => c.Text));
            Console.WriteLine($"window {size}: {text.Length,3} characters: {text}");
        }
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "3") await Window.RunAsync();
```

```powershell
dotnet run -- 3
```

Output:

```text
window 0:  30 characters: Boiling water makes it bitter.
window 1: 104 characters: Use water with 70 degrees, not boiling water. Boiling water makes it bitter. Let it stand for 2 minutes.
window 2: 159 characters: Brewing green tea. Use water with 70 degrees, not boiling water. Boiling water makes it bitter. Let it stand for 2 minutes. You can use the leaves three times.
```

### Step 5 – Two children, one parent

> **Concept.** Often several children of the same section are found. Without a check, you send the same parent two or three times and pay for it each time. Group the hits by parent. Many hits in one parent are also a good sign that it is important.

**Create:** `SameParent.cs`

```csharp
public static class SameParent
{
    public static async Task RunAsync()
    {
        var hits = (await Guide.RankAsync("What water do I use for green tea, and why does it get bitter?", Guide.Children.Select(c => c.Text))).Take(5).Select(h => Guide.Children[h.Index]).ToList();
        Console.WriteLine("found children:");
        foreach (Child c in hits) Console.WriteLine($"   section {c.Parent}: {c.Text}");

        int[] parents = hits.Select(h => h.Parent).ToArray();
        Console.WriteLine($"without a check: {parents.Length} parents, {parents.Sum(p => Guide.Sections[p].Length)} characters");
        Console.WriteLine($"each parent once: {parents.Distinct().Count()} parents, {parents.Distinct().Sum(p => Guide.Sections[p].Length)} characters");
        foreach (var g in hits.GroupBy(h => h.Parent).OrderByDescending(g => g.Count())) Console.WriteLine($"   section {g.Key}: {g.Count()} hit(s)");
    }
}
```

Add this line at the end of `Program.cs`, then run it:

```csharp
if (only is "all" or "4") await SameParent.RunAsync();
```

```powershell
dotnet run -- 4
```

Output:

```text
found children:
   section 0: Boiling water makes it bitter.
   section 0: Brewing green tea.
   section 3: Strong smells such as coffee spoil the tea.
   section 1: Use boiling water.
   section 1: Brewing black tea.
without a check: 5 parents, 618 characters
each parent once: 3 parents, 362 characters
   section 0: 2 hit(s)
   section 1: 2 hit(s)
   section 3: 1 hit(s)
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

if (only is "all" or "1") await SmallLargeBoth.RunAsync();
if (only is "all" or "2") await HiddenDetail.RunAsync();
if (only is "all" or "3") await Window.RunAsync();
if (only is "all" or "4") await SameParent.RunAsync();
```

## 6. Expected Output

Scores depend on the embedding model.

| Method | Search | Prompt |
|---|---|---|
| Small chunks | Precise | Too little |
| Large chunks | Less precise | Enough |
| Child → parent | Precise | Enough |
| Child → window | Precise | As much as you choose |

## 7. Verification

1. Part 1: the parent contains more than the child.
2. Part 2: compare the scores of the long section, the wrong section and the child.
3. Part 4: count how often the same parent would be sent.
4. **Try it.** Ask "How long does black tea have to stand?" Does the child come from the right section? (The sentence alone does not say which tea. Combine this lab with Lab 07.)
5. **Think.** What must you do with the children if a parent changes? (Delete and create all of its children again.)

**Key takeaways**

- Find with small pieces, answer with large ones.
- Each child must know its parent.
- Send each parent only once.

Next: [Lab 09 – Implementing Multi-Document Question Answering](09-Implementing-Multi-Document-Question-Answering.md)
