// Typed client for the Technical Remediation Platform (FastAPI) service.
// Target: .NET 8+. JSON is camelCase on the wire; System.Text.Json web defaults map it 1:1.
//
// ---------------------------------------------------------------- DI registration (Program.cs)
//
//   builder.Services.AddHttpClient<TechRemediationClient>(c =>
//   {
//       c.BaseAddress = new Uri(builder.Configuration["Trp:BaseUrl"]!);   // e.g. http://trp-service:8000/
//       c.DefaultRequestHeaders.Add("X-API-Key", builder.Configuration["Trp:ApiKey"]);
//       c.Timeout = TimeSpan.FromMinutes(5);                               // sync mode can take a while
//   })
//   .AddStandardResilienceHandler();                                       // Microsoft.Extensions.Http.Resilience (optional)
//
// ---------------------------------------------------------------- usage
//
//   var accepted = await trp.StartEvaluationAsync(assessmentId, request, ct);
//   var run = await trp.WaitForCompletionAsync(assessmentId, accepted.RunId, TimeSpan.FromMinutes(10), ct);
//   foreach (var r in run.Results.Where(r => r.Status == RunStatus.NeedsReview))
//       await trp.SubmitReviewAsync(assessmentId, run.RunId, r.AttributeId,
//           new ReviewRequest(ReviewDecision.Override, "jane.doe", Score: 3, Notes: "Node 16 is EOL"), ct);
//
// ---------------------------------------------------------------- callback webhook (Minimal API)
// Set EvaluateRequest.CallbackUrl = "https://your-dotnet-api/trp/callbacks" and the service POSTs the
// final RunView once the run is completed/failed. Header X-Correlation-Id carries your correlationId.
//
//   app.MapPost("/trp/callbacks", async (RunView run, HttpRequest req, IAssessmentStore store) =>
//   {
//       var correlationId = req.Headers["X-Correlation-Id"].ToString();
//       await store.SaveRecommendationsAsync(run.AssessmentId, run, correlationId);  // must be idempotent
//       return Results.Ok();
//   });

using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace TechRemediation.Client;

// ------------------------------------------------------------------ enums
[JsonConverter(typeof(JsonStringEnumConverter<RunStatus>))]
public enum RunStatus
{
    [JsonStringEnumMemberName("queued")] Queued,
    [JsonStringEnumMemberName("running")] Running,
    [JsonStringEnumMemberName("needs_review")] NeedsReview,
    [JsonStringEnumMemberName("completed")] Completed,
    [JsonStringEnumMemberName("failed")] Failed,
}

[JsonConverter(typeof(JsonStringEnumConverter<ReviewDecision>))]
public enum ReviewDecision
{
    [JsonStringEnumMemberName("approve")] Approve,
    [JsonStringEnumMemberName("override")] Override,
    [JsonStringEnumMemberName("reject")] Reject,
}

// ------------------------------------------------------------------ requests
public record RubricLevel(int Score, string Description, string? Label = null);

public record AttributeDefinition(
    string AttributeId,
    string Name,
    IReadOnlyList<RubricLevel> Rubric,
    string Category = "general",
    string? Description = null,
    bool? RequiresTechResearch = null);

public record TechnologyItem(string Name, string? Version = null, string? Component = null);

public record ApplicationData(
    string ApplicationId,
    string Name,
    IReadOnlyList<TechnologyItem>? Technologies = null,
    IReadOnlyDictionary<string, object?>? Attributes = null,
    IReadOnlyList<string>? Documents = null);

public record EvaluateRequest(
    ApplicationData Application,
    IReadOnlyList<AttributeDefinition> Attributes,
    string? CallbackUrl = null,
    string? CorrelationId = null);

public record ReviewRequest(ReviewDecision Decision, string Reviewer, int? Score = null, string? Notes = null);

// ------------------------------------------------------------------ responses
public record EvidenceItem(string Source, string Snippet, bool Verified);

public record TechFinding(
    string Name, string? Version, string Status, string? LatestVersion,
    string? EolDate, string? Source, string? Note);

public record Recommendation(
    string AttributeId,
    string AttributeName,
    int? RecommendedScore,
    string? MatchedLevel,
    double Confidence,
    string Rationale,
    IReadOnlyList<EvidenceItem> Evidence,
    IReadOnlyList<TechFinding> TechFindings,
    IReadOnlyList<string> RemediationActions,
    IReadOnlyList<string> Flags,
    bool NeedsHumanReview,
    string? ReviewedBy,
    IReadOnlyList<string> AgentTrace);

public record AttributeResult(
    string AttributeId, RunStatus Status, Recommendation? Recommendation,
    string? Error, DateTimeOffset? UpdatedAt);

public record RunAccepted(string AssessmentId, string RunId, RunStatus Status, int TotalAttributes, string StatusUrl);

public record RunView(
    string AssessmentId,
    string RunId,
    RunStatus Status,
    int TotalAttributes,
    int CompletedAttributes,
    int NeedsReviewAttributes,
    int FailedAttributes,
    DateTimeOffset CreatedAt,
    DateTimeOffset UpdatedAt,
    IReadOnlyList<AttributeResult> Results)
{
    /// <summary>No more automatic progress: done, failed, or waiting on a human.</summary>
    public bool IsSettled => Status is RunStatus.Completed or RunStatus.Failed or RunStatus.NeedsReview;
}

/// <summary>Message published on the results queue (one per attribute).</summary>
public record AttributeResultEvent(
    string AssessmentId, string RunId, string AttributeId, RunStatus Status,
    Recommendation? Recommendation, string? Error);

public class TechRemediationApiException(HttpStatusCode status, string body)
    : Exception($"TRP API returned {(int)status}: {body}")
{
    public HttpStatusCode StatusCode { get; } = status;
    public string Body { get; } = body;
}

// ------------------------------------------------------------------ client
public sealed class TechRemediationClient(HttpClient http)
{
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    private static string Seg(string s) => Uri.EscapeDataString(s);
    private static string Base(string assessmentId) => $"api/v1/assessments/{Seg(assessmentId)}";

    /// <summary>Queues one job per attribute (mode=async). Returns 202 data.</summary>
    public async Task<RunAccepted> StartEvaluationAsync(string assessmentId, EvaluateRequest request,
        CancellationToken ct = default)
    {
        using var resp = await http.PostAsJsonAsync($"{Base(assessmentId)}/evaluate?mode=async", request, Json, ct);
        return await ReadAsync<RunAccepted>(resp, ct);
    }

    /// <summary>Phase-1 path: evaluates inline and returns the finished run (small payloads only, else 413).</summary>
    public async Task<RunView> EvaluateSyncAsync(string assessmentId, EvaluateRequest request,
        CancellationToken ct = default)
    {
        using var resp = await http.PostAsJsonAsync($"{Base(assessmentId)}/evaluate?mode=sync", request, Json, ct);
        return await ReadAsync<RunView>(resp, ct);
    }

    public async Task<RunView?> GetRunAsync(string assessmentId, string runId, CancellationToken ct = default)
    {
        using var resp = await http.GetAsync($"{Base(assessmentId)}/runs/{Seg(runId)}", ct);
        if (resp.StatusCode == HttpStatusCode.NotFound) return null;
        return await ReadAsync<RunView>(resp, ct);
    }

    public async Task<IReadOnlyList<RunView>> ListRunsAsync(string assessmentId, CancellationToken ct = default)
    {
        using var resp = await http.GetAsync($"{Base(assessmentId)}/runs", ct);
        return await ReadAsync<List<RunView>>(resp, ct);
    }

    public async Task<AttributeResult> GetAttributeAsync(string assessmentId, string runId, string attributeId,
        CancellationToken ct = default)
    {
        using var resp = await http.GetAsync(
            $"{Base(assessmentId)}/runs/{Seg(runId)}/attributes/{Seg(attributeId)}", ct);
        return await ReadAsync<AttributeResult>(resp, ct);
    }

    /// <summary>Polls with exponential backoff (1s -> 15s) until the run is settled
    /// (completed / failed / needs_review) or the timeout / token fires.</summary>
    public async Task<RunView> WaitForCompletionAsync(string assessmentId, string runId, TimeSpan timeout,
        CancellationToken ct = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(timeout);
        var delay = TimeSpan.FromSeconds(1);
        var maxDelay = TimeSpan.FromSeconds(15);
        try
        {
            while (true)
            {
                var run = await GetRunAsync(assessmentId, runId, cts.Token)
                          ?? throw new TechRemediationApiException(HttpStatusCode.NotFound, $"run {runId} not found");
                if (run.IsSettled) return run;
                await Task.Delay(delay, cts.Token);
                delay = TimeSpan.FromMilliseconds(Math.Min(delay.TotalMilliseconds * 2, maxDelay.TotalMilliseconds));
            }
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            throw new TimeoutException($"run {runId} did not settle within {timeout}");
        }
    }

    /// <summary>Resumes a paused (needs_review) attribute. 409 if it is not awaiting review.</summary>
    public async Task<AttributeResult> SubmitReviewAsync(string assessmentId, string runId, string attributeId,
        ReviewRequest review, CancellationToken ct = default)
    {
        using var resp = await http.PostAsJsonAsync(
            $"{Base(assessmentId)}/runs/{Seg(runId)}/attributes/{Seg(attributeId)}/review", review, Json, ct);
        return await ReadAsync<AttributeResult>(resp, ct);
    }

    private static async Task<T> ReadAsync<T>(HttpResponseMessage resp, CancellationToken ct)
    {
        if (!resp.IsSuccessStatusCode)
            throw new TechRemediationApiException(resp.StatusCode, await resp.Content.ReadAsStringAsync(ct));
        return (await resp.Content.ReadFromJsonAsync<T>(Json, ct))!;
    }
}
