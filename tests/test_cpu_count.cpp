/*
 * test_cpu_count.cpp - Unit tests for the "0 = auto" thread count (#202)
 * No model downloads required.
 *
 * Auteur: David Orel
 *
 * SPDX-License-Identifier: MIT
 */

#include <libembedding/detail/cpu_count.hpp>

#include <cstdio>
#include <thread>

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        failures++; \
    } else { \
        passes++; \
    } \
} while(0)

int main() {
    int passes = 0, failures = 0;
    using lembed::detail::resolve_thread_count;
    using lembed::detail::usable_logical_cpu_count;
    using lembed::detail::usable_physical_core_count;

    const int logical = usable_logical_cpu_count();
    const int physical = usable_physical_core_count();
    printf("usable logical = %d, usable physical = %d, hardware_concurrency() = %u\n",
           logical, physical, std::thread::hardware_concurrency());

    /* Never 0, physical <= logical <= the machine's CPU count. */
    ASSERT(logical >= 1, "usable_logical_cpu_count() is at least 1");
    ASSERT(physical >= 1, "usable_physical_core_count() is at least 1");
    ASSERT(physical <= logical, "physical cores <= logical CPUs");
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw > 0) ASSERT(logical <= (int)hw, "logical <= hardware_concurrency()");
    /* SMT puts at most a handful of threads on a core (2 on x86, 4 or 8 on POWER). */
    ASSERT(physical * 8 >= logical, "physical cores are not undercounted");

    /* An explicit count is kept as is, even above the CPU count. */
    ASSERT(resolve_thread_count(1) == 1, "explicit 1 kept");
    ASSERT(resolve_thread_count(3) == 3, "explicit 3 kept");
    ASSERT(resolve_thread_count(logical + 5) == logical + 5, "explicit oversubscription kept");

    /* 0 and negative values mean auto (physical cores), never the old fixed 4. */
    ASSERT(resolve_thread_count(0) == physical, "0 resolves to the physical cores");
    ASSERT(resolve_thread_count(-1) == physical, "negative resolves to the physical cores");

#if defined(__linux__)
    /* The affinity mask wins over the machine's CPU count: pin the process to
     * one CPU, as taskset or a cpuset cgroup would, and "auto" must follow. */
    {
        cpu_set_t original;
        CPU_ZERO(&original);
        if (sched_getaffinity(0, sizeof(original), &original) == 0) {
            int first = -1;
            for (int i = 0; i < CPU_SETSIZE; ++i) {
                if (CPU_ISSET(i, &original)) { first = i; break; }
            }
            cpu_set_t one;
            CPU_ZERO(&one);
            if (first >= 0) CPU_SET(first, &one);
            if (first >= 0 && sched_setaffinity(0, sizeof(one), &one) == 0) {
                ASSERT(usable_logical_cpu_count() == 1, "pinned to one CPU -> 1 logical");
                ASSERT(usable_physical_core_count() == 1, "pinned to one CPU -> 1 core");
                ASSERT(resolve_thread_count(0) == 1, "pinned to one CPU -> auto is 1");
                sched_setaffinity(0, sizeof(original), &original);
                ASSERT(usable_logical_cpu_count() == logical, "affinity restored");
            } else {
                printf("SKIP: sched_setaffinity not permitted\n");
            }
        }
    }
#endif

    printf("\n%d passed, %d failed\n", passes, failures);
    return failures > 0 ? 1 : 0;
}
