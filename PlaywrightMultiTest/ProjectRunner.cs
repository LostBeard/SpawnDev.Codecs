using Microsoft.Playwright;
using SpawnDev.UnitTesting;
using System.Diagnostics;
using System.Text.Json;

namespace PlaywrightMultiTest
{
    public class ProjectRunner
    {
        public static ProjectRunner Instance => GetRunner().GetAwaiter().GetResult()!;
        private static Task<ProjectRunner>? _projectRunner;
        public List<TestableProject> TestableProjects { get; } = new List<TestableProject>();

        /// <summary>
        /// Returns an initialized ProjectRunner singleton
        /// </summary>
        /// <returns></returns>
        static Task<ProjectRunner> GetRunner() => _projectRunner ??= new Func<Task<ProjectRunner>>(async () =>
        {
            var ret = new ProjectRunner();
            await ret.Init().ConfigureAwait(false);
            return ret;
        })();

        /// <summary>
        /// Private consturoctor to prevent external instantiation. The runner should only be created through the GetRunner property which ensures proper initialization.
        /// </summary>
        private ProjectRunner() { }

        /// <summary>
        /// Chromium launch args. Do NOT put "Vulkan" in --enable-features: on Windows that
        /// pushes Dawn off its native D3D12 path and the browser silently falls back to the
        /// SwiftShader SOFTWARE WebGPU adapter (vendor=google arch=swiftshader
        /// isFallbackAdapter=true). Fail loudly with --disable-software-rasterizer rather than
        /// silently measuring CPU-rasterizer time. Matches SpawnDev.ILGPU / SpawnDev.ILGPU.ML.
        /// </summary>
        private static string[] BuildChromiumArgs(string certSpkiSha256Base64)
        {
            var args = new System.Collections.Generic.List<string>
            {
                "--enable-unsafe-webgpu",
                "--enable-features=WebGPUService,SkiaGraphite,FileSystemAccessPersistentPermission",
                "--ignore-gpu-blocklist",
                "--disable-software-rasterizer",
                "--enable-webgpu-developer-features",
                "--no-sandbox",
                "--disable-features=FileSystemAccessPermissionPrompt",
                "--allow-file-access-from-files",
                // Fake camera + microphone, no permission prompt. Playwright .NET ignores a PLAYWRIGHT_ARGS env var,
                // so these must be launch args (matches SpawnDev.ILGPU.ML).
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                // Trust exactly the test server's certificate, by its public key, so the browser lanes do not depend on the machine
                // trusting it (GATEGAMER does not: ERR_CERT_AUTHORITY_INVALID, no browser test ran, 2026-12-22; as SpawnDev.RTC's
                // runner). Chrome honours this only with a user data dir, which the persistent profile is.
                $"--ignore-certificate-errors-spki-list={certSpkiSha256Base64}"
            };
            // PMT_WEBGPU_ADAPTER=swiftshader runs WebGPU on Chrome's CPU adapter on purpose: a kernel that never ends then
            // spins CPU cores in the test browser's GPU process instead of hanging the real GPU (no watchdog reset, the desktop
            // stays responsive). For screening kernels suspected of hanging; slow, and not a performance lane.
            var adapter = Environment.GetEnvironmentVariable("PMT_WEBGPU_ADAPTER");
            if (!string.IsNullOrEmpty(adapter))
            {
                args.Remove("--disable-software-rasterizer");
                args.Add($"--use-webgpu-adapter={adapter}");
                if (string.Equals(adapter, "swiftshader", StringComparison.OrdinalIgnoreCase)) args.Add("--enable-unsafe-swiftshader");
                LogStatus($"[PMT_WEBGPU_ADAPTER] WebGPU adapter forced to '{adapter}'");
            }
            // TCP CDP endpoint so an in-flight run can be inspected (pipe is exclusive to Playwright).
            // Default 9224 - deliberately not 9222 (hand-debug) or 9223 (ILGPU PMT).
            var cdpPort = Environment.GetEnvironmentVariable("PMT_CDP_PORT");
            if (!string.Equals(cdpPort, "off", StringComparison.OrdinalIgnoreCase) && cdpPort != "0")
            {
                var port = int.TryParse(cdpPort, out var p) ? p : 9224;
                args.Add($"--remote-debugging-port={port}");
                LogStatus($"[PMT_CDP] DevTools endpoint on http://127.0.0.1:{port} (PMT_CDP_PORT=off to disable)");
            }
            return args.ToArray();
        }

        /// <summary>
        /// The limit of one desktop test's process: 300 s for every test, whatever its own [TestMethod(Timeout)] says. It does not move to
        /// let slow code through (TJ, 2026-09-08): a test that cannot finish inside it is a finding. PMT_CONSOLE_TIMEOUT_MS replaces it for
        /// one deliberate run that measures how long something needs, as in SpawnDev.ILGPU.ML's runner.
        /// </summary>
        private static int ConsoleTestTimeoutMs()
            => int.TryParse(Environment.GetEnvironmentVariable("PMT_CONSOLE_TIMEOUT_MS"), out var ms) && ms > 0 ? ms : 300_000;

        /// <summary>
        /// Runs dotnet and waits for it. A run is killed when it has printed NOTHING for <c>PMT_DOTNET_IDLE_SECONDS</c> (default 600: hung), or
        /// past <c>PMT_DOTNET_MAX_SECONDS</c> in all (default 3600). It used to be killed after a flat 300 s, which killed healthy work: a cold first
        /// publish of the demo in a fresh clone (restoring every package) ran past 300 s while still progressing, and PMT then refused the whole
        /// sweep with "no browser page" (Lore on SpawnDev.ILGPU.ML, 2026-11-18; same code here, ported from ML 4ad4125c).
        /// </summary>
        private static async Task<int> RunDotnetAsync(string args, string workingDir)
        {
            int idleSeconds = int.TryParse(Environment.GetEnvironmentVariable("PMT_DOTNET_IDLE_SECONDS"), out var idl) && idl > 0 ? idl : 600;
            int maxSeconds = int.TryParse(Environment.GetEnvironmentVariable("PMT_DOTNET_MAX_SECONDS"), out var mx) && mx > 0 ? mx : 3600;
            LogStatus($"RunDotnetAsync: dotnet {args.Split(' ')[0]} (killed after {idleSeconds}s without output or {maxSeconds}s in all)");
            var startInfo = new ProcessStartInfo("dotnet", args)
            {
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
            };
            using var p = new Process();
            p.StartInfo = startInfo;
            p.EnableRaisingEvents = true;

            // Use event-based async reads to avoid pipe buffer deadlocks; every line resets the idle clock.
            long lastOutputTicks = Environment.TickCount64;
            p.OutputDataReceived += (_, e) => { if (e.Data != null) Interlocked.Exchange(ref lastOutputTicks, Environment.TickCount64); };
            p.ErrorDataReceived += (_, e) => { if (e.Data != null) Interlocked.Exchange(ref lastOutputTicks, Environment.TickCount64); };

            var exitTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            p.Exited += (_, _) => exitTcs.TrySetResult(true);

            p.Start();
            LogStatus($"RunDotnetAsync: started PID={p.Id}");
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();

            // Wait for exit, a silence of idleSeconds (hung) or maxSeconds in all
            long startTicks = Environment.TickCount64;
            string? killReason = null;
            bool exited = false;
            while (!exited)
            {
                var done = await Task.WhenAny(exitTcs.Task, Task.Delay(1000)).ConfigureAwait(false);
                if (done == exitTcs.Task) { exited = true; break; }
                long now = Environment.TickCount64;
                long idleMs = now - Interlocked.Read(ref lastOutputTicks);
                if (idleMs >= idleSeconds * 1000L) killReason = $"no output for {idleMs / 1000}s";
                else if (now - startTicks >= maxSeconds * 1000L) killReason = $"{(now - startTicks) / 1000}s in all";
                if (killReason != null) break;
            }

            if (exited)
            {
                // WaitForExit() with no args can hang if child processes still hold
                // redirected stream handles. Use a short timed wait instead.
                p.WaitForExit(5000);
                LogStatus($"RunDotnetAsync: done PID={p.Id} exit={p.ExitCode}");
                return p.ExitCode;
            }
            else
            {
                LogStatus($"RunDotnetAsync: TIMEOUT ({killReason}), killing PID={p.Id}...");
                Console.WriteLine($"[PMT] dotnet {args.Split(' ')[0]} killed: {killReason} (PMT_DOTNET_IDLE_SECONDS / PMT_DOTNET_MAX_SECONDS)");
                try { p.Kill(entireProcessTree: true); } catch { }
                return -1;
            }
        }
        /// <summary>
        /// Async initialization method for the ProjectRunner. This is where you can perform any setup that needs to happen before tests are enumerated, such as reading configuration files, setting up logging, etc.
        /// </summary>
        /// <returns></returns>
        // Status file for diagnosing startup hangs
        private static readonly string StatusFile = Path.Combine(
            AppContext.BaseDirectory, "..", "..", "..", "init_status.log");
        /// <summary>A line for the status file only: which test runs, for a run that stops answering (passing tests print nothing).</summary>
        internal static void LogTest(string msg)
        {
            try { File.AppendAllText(StatusFile, $"[{DateTime.Now:HH:mm:ss.fff}] {msg}\n"); } catch { }
        }

        private static void LogStatus(string msg)
        {
            var tid = Environment.CurrentManagedThreadId;
            var isPool = Thread.CurrentThread.IsThreadPoolThread;
            var line = $"[{DateTime.Now:HH:mm:ss.fff}] [T{tid}{(isPool ? ",pool" : "")}] {msg}";
            Console.Error.WriteLine($"[PlaywrightMultiTest] {msg}");
            try { File.AppendAllText(StatusFile, line + "\n"); } catch { }
        }

        /// <summary>A comma-separated filter: true when any term is a case-insensitive substring of the test's name, class or method.</summary>
        private static bool MatchesFilter(string filter, ProjectTest t)
        {
            foreach (var term in filter.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
            {
                if ((t.Name?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false)
                    || (t.TestTypeName?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false)
                    || (t.TestMethodName?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false))
                    return true;
            }
            return false;
        }

        private async Task Init()
        {
            try { File.WriteAllText(StatusFile, ""); } catch { } // clear
            LogStatus("Init() started");

            string[] args = Environment.GetCommandLineArgs();
            // Support both --filter=VALUE and --filter VALUE formats
            var filter = args.LastOrDefault(o => o.StartsWith("--filter="))?.Substring(9);
            if (filter == null)
            {
                for (int i = 0; i < args.Length - 1; i++)
                {
                    if (args[i] == "--filter")
                    {
                        filter = args[i + 1];
                        break;
                    }
                }
            }
            // `dotnet test --filter` is applied by the NUnit adapter to PMT's wrapper cases and is NOT passed to this
            // testhost; a filter of several `|` terms selected every case (the 1.1.0 sweep's WebGPU|Wasm|WebGL filter
            // also ran the desktop classes). PMT_FILTER is read here and scopes what PMT enumerates: comma-separated
            // terms, each a case-insensitive substring of "Class.Method", the class or the method (as in SpawnDev.ILGPU.ML),
            // e.g. PMT_FILTER=WebGPUCodecsTests.,WasmCodecsTests.,WebGLCodecsTests.
            filter ??= Environment.GetEnvironmentVariable("PMT_FILTER") is { Length: > 0 } envFilter ? envFilter : null;
            LogStatus(filter == null ? "Test filter: NONE (every test of every project)" : $"Test filter: {filter}");


            LogStatus("Discovering projects...");
            var projects = ProjectDiscovery.GetWorkspaceRoot();
            LogStatus($"Found {projects.Count()} projects");
            // add tests to _tests list based on the projects found. You can use the ProjectDetails to determine what kind of project it is and how to get the tests from it. For example, if it's a Blazor WASM project, you might want to start a Playwright instance and navigate to the app to get the tests. If it's a console app, you might want to run the exe with a specific argument to get the tests.
            foreach (var project in projects)
            {
                if (project.AppProjectType == ProjectType.BlazorWasm)
                {
                    var testableProject = new TestableBlazorWasm
                    {
                        ProjectDetails = project,
                    };
                    TestableProjects.Add(testableProject);

                    var buildTest = new ProjectTest(testableProject, $"Build {project.Name}");
                    testableProject.Tests.Add(buildTest);

                    var indexPath = Path.Combine(testableProject.ProjectDetails.WwwRoot, "index.html");

                    // A Blazor publish never deletes the fingerprinted assets of earlier publishes (each SpawnDev.Codecs.<hash>.wasm
                    // is ~19 MB, the Demo.Shared one ~118 MB) nor their compressed copies in obj: 2026-12-15 they had grown to 62 GB
                    // and filled D:. Start every publish from an empty folder, and drop compressed copies older than two days
                    // (an asset that did not change keeps its recent copy; an old one is rebuilt if it is still needed).
                    if (System.IO.Directory.Exists(project.PublishPath)) System.IO.Directory.Delete(project.PublishPath, recursive: true);
                    var compressed = Path.Combine(project.Directory, "obj", "Release", project.TargetFramework ?? "net10.0", "compressed");
                    if (System.IO.Directory.Exists(compressed))
                        foreach (var file in new DirectoryInfo(compressed).EnumerateFiles("*", SearchOption.AllDirectories))
                            if (file.LastWriteTimeUtc < DateTime.UtcNow.AddDays(-2)) file.Delete();

                    // build a publish version of the app for testing
                    LogStatus($"Publishing {project.Name}...");
                    var pubResult = await RunDotnetAsync($"publish \"{project.CsprojPath}\" -c Release", project.Directory).ConfigureAwait(false);
                    LogStatus($"Publish {project.Name}: exit={pubResult}");
                    if (pubResult != 0 || !File.Exists(indexPath))
                    {
                        // build failed
                        buildTest.SetError();
                        continue;
                    }

                    try
                    {
                        LogStatus("Installing Playwright browsers...");
                        var exitCode = Microsoft.Playwright.Program.Main(new[] { "install" });

                        if (exitCode != 0)
                        {
                            throw new Exception($"Playwright browser installation failed with exit code {exitCode}");
                        }

                        // start a static file server to serve the published output
                        // Fixed port so IndexedDB persists across runs (same origin = same IDB).
                        // Port picked to not conflict with other SpawnDev projects (ILGPU.ML=5551,
                        // Lost Spawns=5019, VoxelEngine=5192). Not adjacent to any - per Captain's
                        // "don't just add 1 in case someone else did similar" rule 2026-04-23.
                        var _port = 6421;
                        var baseUrl = $"https://localhost:{_port}/";
                        testableProject.Server = new StaticFileServer(testableProject.ProjectDetails.WwwRoot, baseUrl);
                        // start https server to serve the Blazor WASM app
                        testableProject.Server.Start();

                        // create a playwright browser, navigate to the app, and enumerate the tests
                        LogStatus("Creating Playwright instance...");
                        testableProject.Playwright = await Playwright.CreateAsync().ConfigureAwait(false);
                        // launch browser
                        // Use persistent context so IndexedDB, localStorage, and
                        // File System Access permissions survive across test runs.
                        // This enables ShaderDebugService's debug folder persistence.
                        // One profile per working tree (a short hash of this PMT's folder): two Codecs trees (a clone, a worktree)
                        // running PMT at once shared one profile, and Chrome refused the second launch ("Target page, context or
                        // browser has been closed", 2026-11-19), so that run tested nothing in the browser.
                        var treeKey = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
                            System.Text.Encoding.UTF8.GetBytes(Path.GetFullPath(AppContext.BaseDirectory).ToLowerInvariant())))[..8];
                        var userDataDir = Path.Combine(Path.GetTempPath(), "SpawnDev.Codecs.PlaywrightProfile-" + treeKey);
                        Directory.CreateDirectory(userDataDir);
                        // The profile's HTTP cache goes before every run: a corrupt entry makes a boot file fail with
                        // net::ERR_CACHE_READ_FAILURE and the test page never starts (GameUI's 1.1.1 gate, 2026-11-26; SpawnDev.ILGPU's
                        // runner has the same step). A run publishes fresh files, so the cache holds nothing it needs; site storage stays.
                        foreach (var cacheDir in new[] { "Cache", "Code Cache" })
                        {
                            var cachePath = Path.Combine(userDataDir, "Default", cacheDir);
                            try { if (Directory.Exists(cachePath)) Directory.Delete(cachePath, true); }
                            catch (Exception ex) { LogStatus($"Could not clear the profile's {cacheDir} ({ex.Message}); a corrupt entry there can stop the test page from starting"); }
                        }
                        // PMT_CLEAR_GPU_CACHE=1: the GPU shader caches go too (Dawn keeps every compiled WebGPU pipeline on disk,
                        // keyed by the WGSL: a kernel whose WGSL an earlier run compiled loads from it). For first-use timing:
                        // without it a "first use" is a cache hit whenever the WGSL did not change since an earlier run
                        // (Opus measured 9.0 s warm-cached vs 21.8 s cold on the same machine, 2026-12-07). Off by default: a
                        // normal run reuses the compiled shaders.
                        if (Environment.GetEnvironmentVariable("PMT_CLEAR_GPU_CACHE") == "1")
                        {
                            foreach (var gpuDir in new[] { @"Default\DawnWebGPUCache", @"Default\DawnGraphiteCache", @"Default\GPUCache", "ShaderCache", "GPUPersistentCache", "GrShaderCache", "GraphiteDawnCache" })
                            {
                                var gpuPath = Path.Combine(userDataDir, gpuDir);
                                try { if (Directory.Exists(gpuPath)) Directory.Delete(gpuPath, true); }
                                catch (Exception ex) { LogStatus($"Could not clear the profile's {gpuDir} ({ex.Message}): first-use timings would include cache hits"); }
                            }
                            LogStatus("PMT_CLEAR_GPU_CACHE=1: the profile's GPU shader caches were cleared (every shader compiles cold)");
                        }
                        if (BrowserStackRemote.Enabled)
                        {
                            // PMT_REMOTE=browserstack: a BrowserStack browser (Apple Metal etc.) through the Local tunnel
                            (testableProject.Browser, testableProject.BrowserContext) =
                                await BrowserStackRemote.ConnectAsync(testableProject.Playwright, LogStatus).ConfigureAwait(false);
                        }
                        else
                        {
                        LogStatus($"Launching Chrome (persistent profile: {userDataDir})...");
                        testableProject.BrowserContext = await testableProject.Playwright.Chromium.LaunchPersistentContextAsync(
                            userDataDir,
                            new BrowserTypeLaunchPersistentContextOptions
                            {
                                Headless = false,
                                // Installed Chrome by DEFAULT, not Playwright's bundled Chromium: the
                                // bundled build only ever exposes the SwiftShader SOFTWARE WebGPU
                                // adapter on this machine (vendor=google arch=swiftshader
                                // isFallbackAdapter=true). Real Chrome exposes the hardware adapter
                                // (and is what users run anyway). PMT_BROWSER_CHANNEL overrides
                                // (set "bundled" to deliberately run Playwright's Chromium).
                                Channel = Environment.GetEnvironmentVariable("PMT_BROWSER_CHANNEL") switch
                                {
                                    "bundled" => null,
                                    string s => s,
                                    null => "chrome",
                                },
                                Args = BuildChromiumArgs(testableProject.Server.CertSpkiSha256Base64)
                            }).ConfigureAwait(false);
                        testableProject.Browser = testableProject.BrowserContext.Browser;
                        }
                        // Grant all available permissions to avoid prompts
                        try
                        {
                            await testableProject.BrowserContext.GrantPermissionsAsync(
                                new[] { "clipboard-read", "clipboard-write" }).ConfigureAwait(false);
                        }
                        catch (Exception ex) when (BrowserStackRemote.Enabled) { LogStatus($"BrowserStack: clipboard permissions not granted ({ex.Message})"); }

                        // PMT_INIT_SCRIPT: a JS file every page of this context runs before its own scripts (recycled pages
                        // too), e.g. a WebGPU call recorder for a driver-bug reproduction.
                        var initScript = Environment.GetEnvironmentVariable("PMT_INIT_SCRIPT");
                        if (!string.IsNullOrEmpty(initScript))
                        {
                            await testableProject.BrowserContext.AddInitScriptAsync(scriptPath: initScript).ConfigureAwait(false);
                            LogStatus($"[PMT_INIT_SCRIPT] {initScript}");
                        }

                        // new page
                        testableProject.Page = await testableProject.BrowserContext.NewPageAsync().ConfigureAwait(false);

                        // Temporary: capture browser console output containing WGSL dumps to a log file
                        var wgslDumpDir = Path.Combine(project.Directory, "..", "PlaywrightMultiTest", "WGSLDumps");
                        Directory.CreateDirectory(wgslDumpDir);
                        var consoleLogPath = Path.Combine(wgslDumpDir, "browser_console.log");
                        File.WriteAllText(consoleLogPath, ""); // clear previous log
                        var wasmDumpChunks = new System.Collections.Generic.List<string>();
                        testableProject.Page.Console += (_, msg) =>
                        {
                            var text = msg.Text;
                            // Capture Wasm binary dumps: collect base64 chunks and write to disk
                            if (text.StartsWith("[Wasm_DUMP]"))
                            {
                                wasmDumpChunks.Add(text.Substring("[Wasm_DUMP]".Length));
                            }
                            else if (text.StartsWith("[Wasm_DUMP_END]") && wasmDumpChunks.Count > 0)
                            {
                                try
                                {
                                    var b64 = string.Join("", wasmDumpChunks);
                                    var bytes = Convert.FromBase64String(b64);
                                    var wasmPath = Path.Combine(wgslDumpDir, $"wasm_dump_{DateTime.Now:HHmmss}.wasm");
                                    File.WriteAllBytes(wasmPath, bytes);
                                    LogStatus($"Wasm binary dumped: {wasmPath} ({bytes.Length} bytes)");
                                }
                                catch (Exception ex) { LogStatus($"Wasm dump failed: {ex.Message}"); }
                                wasmDumpChunks.Clear();
                            }
                            else if (text.StartsWith("[Wasm_DUMP_START]"))
                            {
                                wasmDumpChunks.Clear();
                            }
                            // Only log messages related to WGSL dumps, Wasm worker traces, or errors
                            if (text.Contains("WGSL") || text.Contains("@compute") || text.Contains("@workgroup_size") || text.Contains("WGSL_DUMP") || text.Contains("GLSL_DUMP") || text.Contains("[WasmWorker]") || text.Contains("[Wasm") || text.Contains("CONV2D_TRACE") || text.Contains("TEX_UNIT") || text.Contains("PREPROCESS_TRACE") || text.Contains("LAYER_TRACE") || text.Contains("LOGITS_TRACE") || text.Contains("CPU_LOGITS") || text.Contains("DISP_TRACE") || text.Contains("TF_OFFSET") || text.Contains("CODEC_TRACE") || text.Contains("VP9_STAGE") || msg.Type == "error")
                            {
                                try
                                {
                                    File.AppendAllText(consoleLogPath, $"[{msg.Type}] {(text.Length > 20000 && !text.Contains("WGSL") ? text.Substring(0, 20000) + "..." : text)}\n---END_MSG---\n");
                                }
                                catch { }
                            }
                        };

                        // go to the app's unit tests page.
                        var testPageUrl = new Uri(new Uri(baseUrl), testableProject.TestPage).ToString();
                        // PMT_PAGE_ENV="NAME=value;NAME2=value2": environment variables for the .NET runtime in the page
                        // (the demo's Program.cs sets them at startup from ?env=), so a test's diagnostics switch read
                        // with Environment.GetEnvironmentVariable (VP9_STAGE_TIMES=1, ...) works in the browser lanes too.
                        var pageEnv = Environment.GetEnvironmentVariable("PMT_PAGE_ENV");
                        if (!string.IsNullOrEmpty(pageEnv))
                        {
                            testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "env=" + Uri.EscapeDataString(pageEnv);
                            LogStatus($"[PMT_PAGE_ENV] {pageEnv}");
                        }
                        LogStatus($"Navigating to {testPageUrl}...");
                        await testableProject.Page.GotoAsync(testPageUrl).ConfigureAwait(false);
                        LogStatus("Page loaded, waiting for test table...");

                        // wait for tests to load
                        await testableProject.Page.WaitForSelectorAsync("table.unit-test-ready", new() { Timeout = 30000 }).ConfigureAwait(false);
                        LogStatus("Test table ready");

                        // Bulk-scrape the test rows in one Page.EvaluateAsync call.
                        // The previous per-row Locator loop did 2 IPC round-trips per
                        // row, which scaled to 2-5 minutes once a project crossed
                        // ~3000 test rows. Doing the scrape in browser-side JS and
                        // returning all rows as a single JSON payload reduces the
                        // enumeration phase to sub-second on the same row counts.
                        var rowsJson = await testableProject.Page.EvaluateAsync<JsonElement>(@"() => {
                            const rows = document.querySelectorAll('table.unit-test-view tbody tr');
                            return Array.from(rows).map(r => ({
                                typeName: r.querySelector('.test-type-name')?.textContent ?? '',
                                methodName: r.querySelector('.test-method-name')?.textContent ?? '',
                                timeoutMs: parseInt(r.getAttribute('data-test-timeout') ?? '0', 10) || 0
                            }));
                        }").ConfigureAwait(false);

                        int totalRows = rowsJson.GetArrayLength();
                        for (int i = 0; i < totalRows; i++)
                        {
                            var row = rowsJson[i];
                            var typeName = row.GetProperty("typeName").GetString() ?? "";
                            var methodName = row.GetProperty("methodName").GetString() ?? "";

                            var rowTest = new ProjectTest(testableProject, typeName, methodName, testPageUrl)
                            {
                                TimeoutMs = row.TryGetProperty("timeoutMs", out var tm) && tm.ValueKind == JsonValueKind.Number ? tm.GetInt32() : 0,
                            };

                            if (filter != null)
                            {
                                if (!MatchesFilter(filter, rowTest))
                                {
                                    continue;
                                }
                            }

                            testableProject.Tests.Add(rowTest);
                        }
                        LogStatus($"Browser tests enumerated: {testableProject.Tests.Count} tests (from {totalRows} rows)");

                    }
                    catch (Exception ex)
                    {
                        LogStatus($"Error initializing {project.Name}: {ex.Message}");
                        // the browser project could not run (server, Chrome, page): fail its build row, or the run reports
                        // success with no browser test executed (seen 2026-11-19: 'Passed 6' = build rows only)
                        buildTest.SetError($"Browser project not initialized: {ex.Message}");
                    }
                }
                else if (project.AppProjectType == ProjectType.Exe)
                {
                    // Set TEST_SERVER_URL so DemoConsole tests can access
                    // reference data served by the static file server.
                    // The Blazor WASM project's static server runs at port 6421 (Codecs-specific).
                    if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("TEST_SERVER_URL")))
                    {
                        Environment.SetEnvironmentVariable("TEST_SERVER_URL", "https://localhost:6421/");
                        LogStatus("Set TEST_SERVER_URL=https://localhost:6421/ for desktop tests");
                    }

                    var testableProject = new TestableConsole
                    {
                        ProjectDetails = project,
                    };
                    TestableProjects.Add(testableProject);

                    var buildTest = new ProjectTest(testableProject, $"Build {project.Name}");
                    testableProject.Tests.Add(buildTest);

                    // build a publish version of the app for testing
                    LogStatus($"Publishing {project.Name}...");
                    var pubResult = await RunDotnetAsync($"publish \"{project.CsprojPath}\" -c Release", project.Directory).ConfigureAwait(false);
                    LogStatus($"Publish {project.Name}: exit={pubResult}");
                    var publishedBinary = project.ExistingPublishBinary;
                    if (pubResult != 0 || string.IsNullOrEmpty(publishedBinary))
                    {
                        // build failed
                        buildTest.SetError();
                        continue;
                    }

                    // get list of tests by running the exe with a specific argument
                    LogStatus($"Enumerating tests from {Path.GetFileName(publishedBinary)}...");
                    var result = await ProcessRunner.Run(publishedBinary).ConfigureAwait(false);
                    LogStatus($"Enumeration done: exit={result.ExitCode}, lines={result.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Length}");
                    var testList = result.Text.Split(new[] { '\n', '\r' }, StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                    foreach (var test in testList)
                    {
                        // get test type name
                        var typeName = test.Split(".")[0];

                        // get test method name
                        var methodName = test.Split(".")[1];

                        var rowTest = new ProjectTest(testableProject, typeName!, methodName!);
                        if (filter != null)
                        {
                            if (!MatchesFilter(filter, rowTest))
                            {
                                continue;
                            }
                        }
                        testableProject.Tests.Add(rowTest);

                        rowTest.TestFunc = async (page) =>
                        {
                            int limitMs = ConsoleTestTimeoutMs();
                            var running = System.Diagnostics.Stopwatch.StartNew();
                            var result = await ProcessRunner.Run(publishedBinary, rowTest.Name, timeout: limitMs).ConfigureAwait(false);
                            var resultLines = result.Text.Split(new[] { '\n', '\r' }, StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                            // the test's measurements (see ProjectTest.Reports): dropped here before 11-22
                            foreach (var report in resultLines.Where(l => l.StartsWith("[report] ", StringComparison.Ordinal)).Take(50))
                            {
                                var clipped = report.Length > 4000 ? report[..4000] : report;
                                rowTest.Reports.Add(clipped);
                                Console.Error.WriteLine($"[{rowTest.Name}] {clipped}");
                            }
                            var testResltTest = resultLines.LastOrDefault(o => o.StartsWith("TEST: "))?.Substring(6);
                            var unitTest = testResltTest != null ? JsonSerializer.Deserialize<UnitTest>(testResltTest) : null;
                            if (unitTest == null)
                            {
                                // stopped at the limit or crashed: the two need opposite fixes, and both used to say "Test run failed"
                                throw new Exception(running.ElapsedMilliseconds >= limitMs * 0.95
                                    ? $"PMT stopped this test at its {limitMs / 1000} s limit for desktop tests: it did not crash, and had not finished. " +
                                      "Find out why it needs longer (PMT_CONSOLE_TIMEOUT_MS measures how long, for one run)"
                                    : $"The test's process ended without a result after {running.Elapsed.TotalSeconds:F0} s (exit code {result.ExitCode}): it crashed");
                            }
                            var stateMessage = unitTest.ResultText;
                            rowTest.Result = unitTest.Result;

                            if (rowTest.Result == TestResult.Unsupported)
                            {
                                if (string.IsNullOrWhiteSpace(stateMessage))
                                {
                                    stateMessage = "Skipped";
                                }
                            }
                            else if (rowTest.Result == TestResult.Error)
                            {
                                // Include the actual error details from the test output
                                var errorDetail = unitTest.Error;
                                if (!string.IsNullOrWhiteSpace(errorDetail))
                                    stateMessage = errorDetail.Length > TestResultsWriter.MaxErrorLength ? errorDetail[..TestResultsWriter.MaxErrorLength] : errorDetail;
                                else if (string.IsNullOrWhiteSpace(stateMessage))
                                    stateMessage = "Failed";
                                rowTest.ResultMessage = stateMessage;
                                throw new Exception(stateMessage);
                            }
                            else
                            {
                                if (string.IsNullOrWhiteSpace(stateMessage))
                                {
                                    stateMessage = "Success";
                                }
                            }

                            rowTest.ResultMessage = stateMessage;
                            rowTest.Result = unitTest.Result;
                            var nmtt = true;
                        };
                    }

                    var nmt11 = true;
                }
            }
            LogStatus($"Init() complete. Total projects={TestableProjects.Count}, " +
                $"total tests={TestableProjects.Sum(p => p.Tests.Count)}");
            var nmt = true;
        }
        IEnumerable<TestCaseData>? _TestCases;
        public IEnumerable<TestCaseData> TestCases => _TestCases ??= GetPlaywrightTasks();

        /// <summary>
        /// Returns all the tests that are found. This is called before StartUp, so you should not rely on any services or infrastructure being available when this is called. You can return any tests you want to run here, and they will be run by the test runner.
        /// </summary>
        /// <returns></returns>
        public IEnumerable<TestCaseData> GetPlaywrightTasks()
        {
            Debug.WriteLine("GetPlaywrightTasks()");
            foreach (var testableProject in TestableProjects)
            {
                foreach (var test in testableProject.Tests)
                {
                    var testCaseData = new TestCaseData(test).SetName(test.Name).SetCategory(test.TestTypeName ?? test.Name);
                    yield return testCaseData;
                }
            }
            var nmt = true;
        }

        /// <summary>
        /// This is called after tests have been enumerated bu before they are run. You can use this to start up any services or infrastructure needed for the tests.
        /// </summary>
        /// <returns></returns>
        public async Task StartUp()
        {
            Debug.WriteLine("StartUp()");
        }

        /// <summary>
        /// This is called after tests have ran. You can use this to stop any services or infrastructure started in StartUp.
        /// </summary>
        /// <returns></returns>
        public async Task Shutdown()
        {
            Debug.WriteLine("Shutdown()");
            foreach (var testableProject in TestableProjects)
            {
                if (testableProject is TestableBlazorWasm blazorProj)
                {
                    try { if (blazorProj.Page != null) await blazorProj.Page.CloseAsync().ConfigureAwait(false); } catch { }
                    try { if (blazorProj.BrowserContext != null) await blazorProj.BrowserContext.CloseAsync().ConfigureAwait(false); } catch { }
                    try { if (blazorProj.Browser != null) await blazorProj.Browser.CloseAsync().ConfigureAwait(false); } catch { }
                    BrowserStackRemote.Stop();
                    try { blazorProj.Playwright?.Dispose(); } catch { }
                    try { if (blazorProj.Server != null) await blazorProj.Server.Stop().ConfigureAwait(false); } catch { }
                }
                else if (testableProject is TestableConsole consoleProj)
                {
                    // do any cleanup needed for console projects
                }
            }
        }
    }
}