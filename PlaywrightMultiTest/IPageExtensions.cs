using Microsoft.Playwright;

namespace PlaywrightMultiTest
{
    public static class IPageExtensions
    {
        /// <summary>
        /// Polls <paramref name="condition"/> until it is true or <paramref name="timeoutMs"/> passes. Each poll is bounded by the time
        /// left: a page whose main thread or GPU process is busy never answers one, and an unbounded <c>await condition()</c> held the
        /// whole run past its deadline (SpawnDev.ILGPU.ML 2026-12-15, 63 min; a BrowserStack Mac here 2026-12-16). While a poll is
        /// open, something is sent to the page every 20 s: BrowserStack closes a session without traffic as idle.
        /// </summary>
        public static async Task WaitForConditionAsync(this IPage page, Func<Task<bool>> condition, int timeoutMs = 660_000)
        {
            // Longer than the longest in-page [TestMethod(Timeout = 600000)]: the page must report its own timeout (with the
            // test's name and state) before this generic wait gives up; equal windows race.
            var clock = System.Diagnostics.Stopwatch.StartNew();
            while (clock.ElapsedMilliseconds < timeoutMs)
            {
                var poll = condition();
                while (await Task.WhenAny(poll, Task.Delay((int)Math.Clamp(timeoutMs - clock.ElapsedMilliseconds, 1, 20_000))) != poll)
                {
                    if (clock.ElapsedMilliseconds >= timeoutMs)
                    {
                        Forget(poll);
                        throw new TimeoutException($"Condition was not met within {timeoutMs / 1000} s: the page stopped answering (its main thread or the GPU process is busy).");
                    }
                    Forget(page.EvaluateAsync<int>("() => 1"));
                }
                if (await poll) return;
                await Task.Delay(100); // Polling interval
            }
            throw new TimeoutException("Condition was not met within the timeout.");
        }

        /// <summary>Nobody waits for the task any more: its exception counts as seen.</summary>
        private static void Forget(Task task) => task.ContinueWith(t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);
    }
}
