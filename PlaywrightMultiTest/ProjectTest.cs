using Microsoft.Playwright;
using Microsoft.Testing.Platform.Requests;
using PlaywrightMultiTest;
using SpawnDev.UnitTesting;

public class ProjectTest
{
    public TestableProject Project { get; }
    public string Name { get; }
    public string? TestClassName { get; }
    public string? TestTypeName { get; }
    public string? TestMethodName { get; }
    public string? TestPageUrl { get; }
    public TestResult Result { get; set; }
    public string? ResultMessage { get; set; }
    /// <summary>
    /// The test's "[report] " lines (its measurements), from the page console (browser) or the test process's output
    /// (desktop). Printed to stderr, which dotnet test shows for passing tests too (stdout of a passing test is kept by
    /// NUnit and never shown), and written to the run's playwright-*.json.
    /// </summary>
    public List<string> Reports { get; } = new();
    public Func<IPage, Task> TestFunc { get; set; }
    /// <summary>
    /// The test's own time limit from its page row (data-test-timeout, SpawnDev.UnitTesting 2.5.8-local.4+; 0 = the
    /// runner's default). The wait for the test to finish is at least this plus a minute, so the page reports its own
    /// timeout before this driver calls the test hung.
    /// </summary>
    public int TimeoutMs { get; set; }
    /// <summary>How long to wait for the test to finish: the generic 660 s, or the test's own limit + 60 s when longer.</summary>
    private int FinishWaitMs => Math.Max(660_000, TimeoutMs > 0 ? TimeoutMs + 60_000 : 0);
    public ProjectTest(TestableProject testableProject, string name)
    {
        Project = testableProject;
        Name = name;
        SetSuccess();
    }
    public ProjectTest(TestableProject testableProject, string typeName, string methodName, string testPage = "")
    {
        Project = testableProject;
        TestTypeName = typeName;
        TestMethodName = methodName;
        Name = $"{TestTypeName}.{TestMethodName}";
        TestClassName = $"{TestTypeName}-{TestMethodName}";
        TestPageUrl = testPage;
        TestFunc = RunTest;
    }
    public void SetSuccess()
    {
        Result = TestResult.Success;
        TestFunc = (page) => Task.CompletedTask;
    }
    public void SetError(string? err = null)
    {
        Result = TestResult.Error;
        TestFunc = async (page) =>
        {
            throw new Exception(string.IsNullOrWhiteSpace(err) ? "Failed" : err);
        };
    }
    public void SetDefault()
    {
        TestFunc = (page) => RunTest(page);
    }

    /// <summary>
    /// Checks if the Blazor error UI (#blazor-error-ui) is visible on the page.
    /// </summary>
    private static async Task<bool> IsBlazorErrorVisible(IPage page)
    {
        return await page.EvaluateAsync<bool>(
            "() => { var el = document.getElementById('blazor-error-ui'); return el != null && getComputedStyle(el).display !== 'none'; }");
    }

    /// <summary>
    /// The Blazor error UI's text if it is visible, null otherwise. It does not reload the page: the caller marks the
    /// page's runtime dead so the next test gets a fresh page.
    /// </summary>
    private static async Task<string?> ReadBlazorError(IPage page)
    {
        var visible = await IsBlazorErrorVisible(page);
        if (!visible) return null;
        var errorText = await page.EvaluateAsync<string>(
            "() => { var el = document.getElementById('blazor-error-ui'); return el ? el.innerText : ''; }");
        return string.IsNullOrWhiteSpace(errorText) ? "Blazor unhandled error (no message)" : errorText.Trim();
    }

    /// <summary>
    /// Per-page record of a dead .NET runtime. Once Mono asserts or the runtime exits, the page's DOM is frozen: the Run
    /// buttons stay enabled and the rows keep their old state, so reading them reports PASS for every later test (a run
    /// on 2026-10-25 logged 2,489 fake passes at ~250 ms each after one runtime exit). The test running when it died is
    /// failed with the runtime's message and the page is reloaded before the next test.
    /// </summary>
    private sealed class PageRuntime
    {
        public string? DeadReason;
        /// <summary>Why the page had to be reloaded when the reload got no answer: the browser is gone.</summary>
        public string? Gone;
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<IPage, PageRuntime> PageRuntimes = new();

    /// <summary>Console text that means the runtime is gone (the same set as SpawnDev.ILGPU.ML's PMT).</summary>
    private static readonly string[] RuntimeDeadMarkers =
    {
        "runtime already exited",               // the follow-on asserts
        "Garbage collector could not allocate", // managed heap exhausted - the real first line
        "ExitStatus",                           // dotnet.native.js when the runtime calls exit()
        "MONO_WASM: Assert failed",             // any mono-level assert takes the runtime with it
        "[MONO] * Assertion",                   // the runtime's own assert line, the FIRST fatal line
        "Aborted(",                             // emscripten abort
        "FATAL UNHANDLED EXCEPTION",            // mono: an unhandled exception ends the runtime (e.g. stack overflow)
    };

    private static PageRuntime WatchRuntime(IPage page)
    {
        if (PageRuntimes.TryGetValue(page, out var state)) return state;
        state = new PageRuntime();
        PageRuntimes.Add(page, state);
        page.Console += (_, msg) =>
        {
            if (msg.Type != "error" || state.DeadReason != null) return;
            var text = msg.Text;
            if (Array.Exists(RuntimeDeadMarkers, m => text.Contains(m, StringComparison.Ordinal)))
                state.DeadReason = Clip(text, 400);
        };
        page.Crash += (_, _) => state.DeadReason ??= "the page crashed";
        return state;
    }

    private static string Clip(string text, int max) => text.Length <= max ? text : text.Substring(0, max) + $"... ({text.Length} chars)";

    public async Task RunTest(IPage page)
    {
        var runtime = WatchRuntime(page);
        try
        {
            // Codec kernels (entropy walkers, transform chains) currently
            // compile to ~750KB Wasm functions with ~52K locals (5K inlined
            // call sites - same root cause as the WGSL walker fn-def
            // codegen issue). Cold-compile cost on the first dispatch can
            // exceed Playwright's 30s default actionability timeout while
            // V8 tier-up runs. Bump per-page default timeout to 5 minutes
            // so the click action's post-click stability wait survives
            // cold compile until the underlying ILGPU codegen path emits
            // helpers as Wasm fn-defs (Geordi's lane). Cheap on hot tests
            // (timeout doesn't fire when the page is responsive).
            page.SetDefaultTimeout(300_000);

            var rowSelector = $"tr.{TestClassName}";

            // make sure we are on the test page this test is on, with a live runtime
            if (runtime.Gone != null) throw new Exception($"Not run: the browser did not answer a reload ({runtime.Gone})");
            if (page.Url != TestPageUrl || runtime.DeadReason != null)
            {
                var why = runtime.DeadReason;
                runtime.DeadReason = null;
                // A reload that gets no answer either: the browser is gone (a remote session that ended), so fail what is left at once.
                try { await page.GotoAsync(TestPageUrl).WaitAsync(TimeSpan.FromSeconds(330)); }
                catch (TimeoutException) { runtime.Gone = why ?? "first load"; throw; }

                // wait for test to load (5min - codec test pages enumerate
                // hundreds of test rows; bootstrap can exceed 30s under V8
                // tier-up while the kernel surface is still cold-compiling)
                await page.WaitForSelectorAsync(rowSelector, new() { Timeout = 300_000 });
            }

            // Check if Blazor error UI is already visible before this test
            var hadPreExistingBlazorError = await IsBlazorErrorVisible(page);

            // Capture console messages (errors + warnings) during the test
            var consoleErrors = new List<string>();
            var consoleWarnings = new List<string>();
            // A test reports measurements (timings, sizes) with a Console.WriteLine that starts with "[report] ":
            // those lines are printed with the test's name, so a browser lane's numbers reach the run log.
            var consoleReports = new List<string>();
            void OnConsole(object? sender, IConsoleMessage msg)
            {
                if (msg.Type == "error")
                    consoleErrors.Add(msg.Text);
                else if (msg.Type == "warning")
                    consoleWarnings.Add(msg.Text);
                else if (msg.Text.StartsWith("[report] ", StringComparison.Ordinal))
                    consoleReports.Add(msg.Text);
            }
            page.Console += OnConsole;

            // run the test
            var row = page.Locator(rowSelector);

            // find the button within THIS specific row
            var runButton = row.GetByRole(AriaRole.Button, new() { Name = "Run" });

            // One poll of the Run button. Playwright's own 30 s limit on the check throws while Chrome's GPU process is busy with
            // a long shader compile (Data, 2026-12-15: a passed test was reported as not finished): that poll says "not yet",
            // and the wait's own deadline still applies.
            async Task<bool> RunEnabledAsync()
            {
                try { return await runButton.IsEnabledAsync(); }
                catch (TimeoutException) { return false; }
            }

            // wait for test button to be enabled
            await page.WaitForConditionAsync(async () =>
            {
                return await RunEnabledAsync();
            });

            // Self-test of the dead-runtime guard: PMT_SELFTEST_EXIT_RUNTIME=<test name> exits the page's .NET runtime
            // (dotnet.js RuntimeAPI.exit) just before that test, so it must FAIL and the next test must pass after a reload.
            var exitBefore = Environment.GetEnvironmentVariable("PMT_SELFTEST_EXIT_RUNTIME");
            if (!string.IsNullOrEmpty(exitBefore) && Name.EndsWith(exitBefore, StringComparison.Ordinal))
                await page.EvaluateAsync("() => { try { globalThis.getDotnetRuntime(0).exit(1, 'PMT self-test'); } catch (e) { console.error('MONO_WASM: Assert failed: PMT self-test exit threw ' + e); } }");

            // The row's state before the run: a test whose row is unchanged afterwards never ran (a frozen page keeps its
            // Run button enabled, so the wait below returns at once and the stale row would read as PASS).
            var stateBefore = await row.Locator(".test-state").TextContentAsync();
            var classBefore = await row.GetAttributeAsync("class");

            // click the button to start the process for this row (button will be disabled)
            await runButton.ClickAsync();

            // wait for test to finish (button will become enabled again) or for the runtime to die
            await page.WaitForConditionAsync(async () =>
            {
                return runtime.DeadReason != null || await RunEnabledAsync();
            }, FinishWaitMs);

            // Stop capturing console
            page.Console -= OnConsole;

            // A dead runtime leaves the row as it was: never read it as a result (the next test reloads the page).
            if (runtime.DeadReason != null)
                throw new Exception($"The page's .NET runtime died during this test: {runtime.DeadReason}");

            // Only flag a Blazor error if it appeared NEW during this test (wasn't already there)
            string? blazorError = null;
            if (!hadPreExistingBlazorError)
                blazorError = await ReadBlazorError(page);
            // After a Blazor unhandled error the app is in an unknown state, and a fatal one (a StackOverflowException in
            // the page, 2026-10-28) leaves the DOM frozen: the Run buttons stay enabled and later rows read as PASS. So
            // the next test always gets a fresh page.
            if (blazorError != null)
                runtime.DeadReason ??= $"Blazor error during {Name}";

            // current state text
            var stateMessage = await row.Locator(".test-state").TextContentAsync();
            var classAfter = await row.GetAttributeAsync("class");
            if (stateMessage == stateBefore && classAfter == classBefore)
            {
                runtime.DeadReason ??= $"{Name} never ran (its row did not change)";
                throw new Exception($"The test never ran: its row is unchanged after Run (the page's runtime is not responding). {blazorError}");
            }

            // An out-of-memory in the page leaves the .NET heap unusable (2026-10-25: the next tiny test hung 10 min):
            // report this test as it is, but give the next one a fresh page.
            if (stateMessage != null && stateMessage.Contains("OutOfMemoryException", StringComparison.Ordinal))
                runtime.DeadReason ??= "OutOfMemoryException in the previous test";
            // The in-page runner gave up waiting on a test that is still running: same as a hang.
            if (stateMessage != null && stateMessage.Contains("still running", StringComparison.Ordinal))
                runtime.DeadReason ??= $"{Name} was still running when the page gave up on it";

            //  check for error  class
            var wasError = await row.EvaluateAsync<bool>("el => el.classList.contains('test-error')");

            //  check for error  class
            var unsupported = await row.EvaluateAsync<bool>("el => el.classList.contains('test-unsupported')");

            // Log console errors/warnings to stderr for diagnostics
            if (consoleErrors.Count > 0 || consoleWarnings.Count > 0)
            {
                Console.Error.WriteLine($"[{Name}] Console: {consoleErrors.Count} error(s), {consoleWarnings.Count} warning(s)");
                foreach (var err in consoleErrors.Take(10))
                    Console.Error.WriteLine($"  ERROR: {Clip(err, 2000)}");
                foreach (var warn in consoleWarnings.Take(10))
                    Console.Error.WriteLine($"  WARN: {Clip(warn, 2000)}");
            }
            foreach (var report in consoleReports.Take(50))
            {
                Reports.Add(Clip(report, 4000));
                Console.Error.WriteLine($"[{Name}] {Clip(report, 4000)}");
            }

            ResultMessage = stateMessage;

            if (unsupported)
            {
                Result = TestResult.Unsupported;
                if (string.IsNullOrWhiteSpace(stateMessage))
                {
                    stateMessage = "Skipped";
                }
            }
            else if (wasError || blazorError != null)
            {
                Result = TestResult.Error;
                if (blazorError != null && !wasError)
                {
                    // Test reported success but Blazor framework threw an unhandled error
                    stateMessage = $"Blazor error during test: {blazorError}";
                }
                else if (string.IsNullOrWhiteSpace(stateMessage))
                {
                    stateMessage = "Failed";
                }
                throw new Exception(stateMessage);
            }
            else
            {
                Result = TestResult.Success;
                if (string.IsNullOrWhiteSpace(stateMessage))
                {
                    stateMessage = "Success";
                }
            }
        }
        catch (Exception ex)
        {
            // A test that never finished is still running in the page: the next test needs a fresh page, or it
            // waits behind the hung one (each later test would burn the whole wait).
            if (ex is TimeoutException) runtime.DeadReason ??= $"{Name} never finished";
            throw new Exception($"Test {Name} failed with error: {ex.Message}");
        }
    }
}
