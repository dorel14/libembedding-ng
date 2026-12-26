/*
 * libembedding - detail/cpu_count.hpp
 * Resolves the "0 = auto" thread count shared by every backend.
 *
 * Auteur: David Orel
 * Version: 2.1.0
 *
 * Why this exists (#202)
 * ----------------------
 * `num_threads = 0` is documented as "auto", but each backend read it its own
 * way: the ONNX session left ONNX Runtime's default in place (measured close to
 * one thread on a 2-core Linux VM), and the llama.cpp sessions replaced it with
 * a hard-coded 4, which oversubscribes 2 cores and leaves 16 idle. "Auto" now
 * means one thing everywhere, passed explicitly to the backend: the physical
 * cores this process may run on.
 *
 * Physical, not logical: on an i7-1065G7 (4 cores, 8 threads) going from 4 to 8
 * ONNX threads loses 20 to 30 % of throughput (docs/performance_tuning.md), two
 * hyper-threads sharing one core's vector units. "May run on": a cpuset,
 * `taskset` or `start /affinity` restricts the process to fewer CPUs than the
 * machine has, and std::thread::hardware_concurrency() may ignore that. CPU
 * quotas (`docker run --cpus`) are not an affinity mask and are not seen.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_CPU_COUNT_HPP
#define LIBEMBEDDING_DETAIL_CPU_COUNT_HPP

#if defined(_WIN32) || defined(WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#elif defined(__APPLE__)
#include <cstddef>
/* Declared here rather than through <sys/sysctl.h>, as in
 * autotune_cache_impl.hpp: that header pulls in <sys/proc.h>, which fails in
 * the iOS build of libembedding_shlib.cpp ("field has incomplete type 'struct
 * itimerval'"). Signature from sysctlbyname(3), the same declaration. */
extern "C" int sysctlbyname(const char* name, void* oldp, size_t* oldlenp,
                            void* newp, size_t newlen);
#endif

#include <cstdio>
#include <cstdlib>
#include <set>
#include <thread>
#include <vector>

namespace lembed { namespace detail {

/* Number of logical CPUs this process may run on, at least 1.
 *
 * Linux / Android: sched_getaffinity (respects taskset and cpuset cgroups).
 * Windows: the process affinity mask when every CPU sits in one processor
 * group (64 or fewer), else every active processor -- a process may span
 * groups, and its mask only describes the first one.
 * Elsewhere (macOS, iOS): std::thread::hardware_concurrency(). */
inline int usable_logical_cpu_count() {
#if defined(_WIN32) || defined(WIN32)
    const DWORD active = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (active > 0 && active <= 64) {
        DWORD_PTR process_mask = 0, system_mask = 0;
        if (GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask)
            && process_mask != 0) {
            int n = 0;
            for (DWORD_PTR m = process_mask; m != 0; m &= (m - 1)) ++n;
            if (n > 0) return n;
        }
    }
    if (active > 0) return (int)active;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int n = CPU_COUNT(&set);
        if (n > 0) return n;
    }
#endif
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? (int)hw : 1;
}

#if defined(__linux__)
/* Reads one integer from a sysfs file; false when it cannot. */
inline bool read_sysfs_int(const char* path, long& value) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    const bool ok = std::fscanf(f, "%ld", &value) == 1;
    std::fclose(f);
    return ok;
}
#endif

/* Number of physical cores this process may run on, at least 1.
 *
 * Linux / Android: the CPUs of the affinity mask, counted once per group of
 * SMT siblings (/sys/devices/system/cpu/cpuN/topology/thread_siblings_list).
 * Not (physical_package_id, core_id): on ARM big.LITTLE core_id restarts at 0
 * in each cluster while recent kernels report a single package. When sysfs is
 * not readable, the logical count (ARM SoCs have no SMT anyway).
 * Windows: the processor cores (GetLogicalProcessorInformationEx) that hold at
 * least one CPU of the affinity mask; with several processor groups, every core.
 * macOS / iOS: hw.physicalcpu (no affinity masks there).
 * Never more than usable_logical_cpu_count(). */
inline int usable_physical_core_count() {
    const int logical = usable_logical_cpu_count();
    int physical = 0;
#if defined(_WIN32) || defined(WIN32)
    DWORD_PTR process_mask = 0, system_mask = 0;
    const bool single_group = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) <= 64 &&
        GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) &&
        process_mask != 0;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<unsigned char> buf(len);
        auto* first = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, first, &len)) {
            for (DWORD off = 0; off < len;) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                    buf.data() + off);
                if (info->Relationship == RelationProcessorCore) {
                    const GROUP_AFFINITY& g = info->Processor.GroupMask[0];
                    if (!single_group || (g.Group == 0 && (g.Mask & process_mask) != 0))
                        ++physical;
                }
                if (info->Size == 0) break;
                off += info->Size;
            }
        }
    }
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        std::set<long> cores;
        bool readable = true;
        for (int cpu = 0; cpu < CPU_SETSIZE && readable; ++cpu) {
            if (!CPU_ISSET(cpu, &set)) continue;
            char path[96];
            long first_sibling = 0;   /* "0-1" or "0,4": the first number */
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
            if (!read_sysfs_int(path, first_sibling)) { readable = false; break; }
            cores.insert(first_sibling);
        }
        if (readable) physical = (int)cores.size();
    }
#elif defined(__APPLE__)
    int value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname("hw.physicalcpu", &value, &size, nullptr, 0) == 0) physical = value;
#endif
    if (physical <= 0 || physical > logical) physical = logical;
    return physical;
}

/* The thread count a session should use: `requested` when positive, else
 * usable_physical_core_count(). */
inline int resolve_thread_count(int requested) {
    return requested > 0 ? requested : usable_physical_core_count();
}

}} // namespace lembed::detail

#endif // LIBEMBEDDING_DETAIL_CPU_COUNT_HPP
