# Lab 05 – Implementing Reranking

## 1. Context

The first retriever can return several plausible passages. **Reranking** scores those candidates again with a stricter rule, such as exact order id plus warehouse, and keeps the best one.

This lab retrieves three candidates for `ORD-1001 WH-NORTH`, reranks them, and rejects an empty candidate list.

## 2. Goal

Create a .NET 10 console application named `RerankLab`.

The reranked winner must be `DOC-1`. An empty candidate list must print `Candidates: rejected`.

## 3. Prerequisites

- .NET 10 SDK
- PowerShell or another terminal

```powershell
dotnet --version
```

This lab is self-contained.

## 4. Step-by-Step Practice

### Step 1 – Create the project

```powershell
mkdir C:\LearnPath\Module10\Lab05
cd C:\LearnPath\Module10\Lab05
dotnet new console -n RerankLab -f net10.0
cd RerankLab
```

### Step 2 – Replace Program.cs

```csharp
var candidates = new[]
{
    new Candidate("DOC-2", "Contoso Cafe restock note for SKU-TEA.", 0.81),
    new Candidate("DOC-1", "ORD-1001 Northwind Retail packing note. Total 32.08. Packed at WH-NORTH.", 0.74),
    new Candidate("DOC-3", "Fabrikam Foods invoice for SKU-MUG 7.08.", 0.69)
};

Rerank("ORD-1001 WH-NORTH", candidates);
Rerank("SKU-MUG", candidates);
Rerank("ORD-1001", []);

static void Rerank(string query, Candidate[] candidates)
{
    if (candidates.Length == 0)
    {
        Console.WriteLine("Candidates: rejected");
        return;
    }

    Candidate winner = candidates
        .Select(candidate => candidate with { Score = candidate.Score + Bonus(query, candidate.Text) })
        .OrderByDescending(candidate => candidate.Score)
        .First();
    Console.WriteLine($"Query '{query}': {winner.Id}");
}

static double Bonus(string query, string text)
{
    double bonus = 0;
    if (query.Contains("ORD-1001", StringComparison.OrdinalIgnoreCase) && text.Contains("ORD-1001", StringComparison.OrdinalIgnoreCase))
    {
        bonus += 0.30;
    }

    if (query.Contains("WH-NORTH", StringComparison.OrdinalIgnoreCase) && text.Contains("WH-NORTH", StringComparison.OrdinalIgnoreCase))
    {
        bonus += 0.20;
    }

    if (query.Contains("SKU-MUG", StringComparison.OrdinalIgnoreCase) && text.Contains("SKU-MUG", StringComparison.OrdinalIgnoreCase))
    {
        bonus += 0.40;
    }

    return bonus;
}

sealed record Candidate(string Id, string Text, double Score);
```

### Step 3 – Build

```powershell
dotnet build
```

## 5. Execution

```powershell
dotnet run
```

## 6. Expected Output

```text
Query 'ORD-1001 WH-NORTH': DOC-1
Query 'SKU-MUG': DOC-3
Candidates: rejected
```

## 7. Verification

1. Confirm the warehouse query reranks `DOC-1` first even though `DOC-2` started with a higher vector score.
2. Confirm the mug query reranks `DOC-3` first.
3. Confirm the empty candidate list is rejected.
4. Confirm the bonus uses exact identifiers.
