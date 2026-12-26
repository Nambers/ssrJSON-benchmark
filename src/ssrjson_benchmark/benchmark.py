import enum
import gc
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import struct
import subprocess
import sys
import time
from importlib.util import find_spec
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .typed_models import Model

from . import _ssrjson_benchmark as internal
from .result_types import (
    BenchmarkFinalResult,
    BenchmarkResultPerFile,
    BenchmarkResultPerFileTargetLib,
    SystemInfo,
    summarize_times,
)

_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_NS_IN_ONE_S = 1000000000

_NAME_DUMPSTOBYTES = "dumps_to_bytes"
_NAME_DUMPSTOSTR = "dumps_to_str"
_NAME_LOADS = "loads"
_NAME_TYPED_LOADS = "typed_loads"
# Report section order.
BASE_INDEX_GROUPS = [
    _NAME_DUMPSTOBYTES,
    _NAME_DUMPSTOSTR,
    _NAME_LOADS,
    _NAME_TYPED_LOADS,
]
# "load&dump" is the pre-split index group; kept only so result files written
# before the split still render.
_NAME_LOADDUMP = "load&dump"
_BASE_PRINT_NAMES = {
    _NAME_DUMPSTOBYTES: "Dumps to bytes",
    _NAME_DUMPSTOSTR: "Dumps to str",
    _NAME_LOADS: "Loads",
    _NAME_TYPED_LOADS: "Typed loads",
    _NAME_LOADDUMP: "Loads & Dumps to str",
}

# Separator between the base index group and the locality in an index key,
# e.g. "dumps_to_bytes|cold".
_INDEX_SEP = "|"

# The stdlib default separators are (', ', ': '), which makes the baseline
# emit ~7% more bytes than every compact library and inflates every ratio.
_COMPACT = (",", ":")

# Rationale for both budgets is in the README notes.
DEFAULT_MIN_ITERATIONS = 100
DEFAULT_PROCESS_GIGABYTES = 0.05
# At 8x the LLC cold dumps were within 7% of 16x, while
# smaller rings were off by up to 40% (instruments.json at 1x, twitter.json
# 14-16% at 1-2x); loads barely move.
DEFAULT_COLD_MULTIPLE = 8.0
# One per library, so each takes every position in the rotation once.
DEFAULT_ROUNDS = 6
DEFAULT_STATISTIC = "median"
_FALLBACK_LLC_BYTES = 8 * 1024 * 1024
_WARMUP_MIN = 20
_WARMUP_MAX = 200
# Unmeasured samples after every cold ring rebuild: on ctm.json the first four
# orjson dumps and the first two ssrJSON dumps after a build ran 1.4-1.6x slow.
_REBUILD_WARMUP = 8
# A sample spans at least this many clock steps, so rounding to the clock
# costs it at most ~1%.
_BATCH_TARGET_STEPS = 100
# How long a fresh process keeps its core busy before measuring anything.
_SPIN_UP_SECONDS = 0.5
# Inputs whose insignificant whitespace is below this share of their bytes get
# no compact twin: it would only re-measure practically the same bytes.
COMPACT_MIN_WHITESPACE = 0.01


def make_index_name(base: str, locality: str) -> str:
    return f"{base}{_INDEX_SEP}{locality}"


def split_index_name(index_name: str) -> tuple[str, str]:
    """Split an index key into (base, locality). Old result files carry no
    locality suffix, in which case locality is an empty string."""
    base, _, locality = index_name.partition(_INDEX_SEP)
    return base, locality


def print_index_name(index_name: str) -> str:
    base, locality = split_index_name(index_name)
    pretty = _BASE_PRINT_NAMES.get(base, base)
    return f"{pretty} ({locality})" if locality else pretty


# ---------------------------------------------------------------------------
# Library availability detection
# ---------------------------------------------------------------------------


def _lib_available(name: str) -> bool:
    return find_spec(name) is not None


def _get_available_third_party_libs() -> list[str]:
    """Return list of available third-party JSON libraries (excluding stdlib json)."""
    candidates = ["ujson", "pydantic_core", "msgspec", "orjson", "ssrjson"]
    return [lib for lib in candidates if _lib_available(lib)]


def _import_lib(name: str):
    """Dynamically import a library by name."""
    import importlib

    return importlib.import_module(name)


# ---------------------------------------------------------------------------
# Benchmark function / group definitions
# ---------------------------------------------------------------------------


class BenchmarkCategory(enum.Enum):
    LOADS = "loads"
    TYPED_LOADS = "typed_loads"
    DUMPS = "dumps"
    DUMPS_TO_BYTES = "dumps_to_bytes"


class Locality(enum.Enum):
    """Whether the measured object sits in cache when the call starts.

    HOT keeps a single live copy, so the allocator hands back the same memory
    every iteration. COLD keeps a ring whose total size exceeds the last level
    cache, so each measured object has been evicted by the intervening copies.
    This is the *only* control over object temperature; it is deliberately
    independent of whether copies are needed at all (see InputKind).
    """

    HOT = "hot"
    COLD = "cold"


class InputKind(enum.Enum):
    """What the benchmarked callable is fed, which decides whether a fresh
    object is required per iteration.

    A fresh object is needed only to keep a UTF-8 cache from being reused
    across iterations, so it is needed only when the relevant data is
    non-ASCII -- ASCII PyUnicode objects carry no separate UTF-8 buffer.
    """

    BYTES = "bytes"  # raw bytes: no UTF-8 cache exists, never copy
    STR = "str"  # decoded document: copy when the document is non-ASCII
    OBJECT = "object"  # parsed object: copy when any string in it is non-ASCII
    OBJECT_CACHED = "object_cached"  # parsed object with its cache deliberately warm


class RunOptions:
    """Knobs that apply to every measurement in a run."""

    __slots__ = (
        "statistic",
        "rounds",
        "verify_output",
        "allow_output_mismatch",
        "timer_resolution_ns",
    )

    def __init__(
        self,
        statistic: str = "median",
        rounds: int = DEFAULT_ROUNDS,
        verify_output: bool = True,
        allow_output_mismatch: bool = False,
    ):
        self.statistic = statistic
        self.rounds = rounds
        self.verify_output = verify_output
        self.allow_output_mismatch = allow_output_mismatch
        # Measured at the start of the run; decides how many calls a sample
        # batches together.
        self.timer_resolution_ns = 0


class BenchmarkFunction:
    """One library's call, as user code writes it: ``func(obj, **kwargs)``,
    then ``.decode("utf-8")`` / ``.encode("utf-8")`` when *then* names it.

    Kept as data rather than a lambda so the C loop can make the call itself.
    A lambda adds a Python frame (~10ns) to exactly the libraries that need an
    argument or a conversion, and that is a sizeable share of a small call.
    """

    __slots__ = ("library_name", "func", "kwargs", "then")

    def __init__(
        self,
        library_name: str,
        func: Callable,
        then: str | None = None,
        **kwargs,
    ) -> None:
        self.library_name = library_name
        self.func = func
        self.kwargs = kwargs
        self.then = then

    def __call__(self, obj):
        """The same call, for the untimed paths (verification, sizing)."""
        out = self.func(obj, **self.kwargs)
        return getattr(out, self.then)("utf-8") if self.then else out

    def run_kwargs(self) -> dict:
        """Arguments for ``internal.benchmark_run`` that describe this call."""
        return {"func": self.func, "kwargs": self.kwargs, "then": self.then}


class BenchmarkGroup:
    def __init__(
        self,
        functions: list[BenchmarkFunction],
        base_index_name: str,
        group_name: str,
        category: BenchmarkCategory,
        input_kind: InputKind,
        locality: Locality,
        skip_when_ascii: bool = False,
        unfair_when_non_ascii: bool = False,
        baseline: str = "json",
        model: "Model | None" = None,
    ) -> None:
        self.functions = functions
        self.base_index_name = base_index_name
        self.group_name = group_name
        self.category = category
        self.input_kind = input_kind
        self.locality = locality
        self.skip_when_ascii = skip_when_ascii
        self.unfair_when_non_ascii = unfair_when_non_ascii
        self.baseline = baseline
        self.model = model

    @property
    def index_name(self) -> str:
        return make_index_name(self.base_index_name, self.locality.value)

    @property
    def is_dumps(self) -> bool:
        return self.category in (
            BenchmarkCategory.DUMPS,
            BenchmarkCategory.DUMPS_TO_BYTES,
        )

    def accepts(self, bench_input: "BenchmarkInput") -> bool:
        return not (bench_input.loads_only and self.is_dumps)


# ---------------------------------------------------------------------------
# Object preparation helpers
# ---------------------------------------------------------------------------


def _gc_prepare():
    gc.collect()
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    return gc_was_enabled


def _check_str_cache(s: str, want_cache: bool):
    _, _, is_ascii, _ = internal.inspect_pyunicode(s)
    return is_ascii or want_cache == internal.pyunicode_has_utf8_cache(s)


def _recursive_check_cache(obj, want_cache: bool):
    if isinstance(obj, str):
        return _check_str_cache(obj, want_cache)
    if isinstance(obj, list):
        for item in obj:
            if not _recursive_check_cache(item, want_cache):
                return False
        return True
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not _recursive_check_cache(key, want_cache):
                return False
            if not _recursive_check_cache(value, want_cache):
                return False
        return True
    return True


def _copy_bytes(data: bytes) -> bytes:
    """A genuinely distinct bytes object.

    bytes(b), b[:] and b + b"" all return the original object for an exact
    bytes, which would collapse a cold ring into a single shared buffer.
    """
    return bytes(memoryview(data))


def ensure_utf8_cache(encodable):
    import orjson

    orjson.dumps(encodable)


# ---------------------------------------------------------------------------
# CPU pinning and environment capture
# ---------------------------------------------------------------------------


def _read_sys(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _read_sys_int(path: str) -> int | None:
    value = _read_sys(path)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _linux_cpus() -> list[tuple[int, int, int, str]]:
    """[(cpu_id, capacity, max_freq_khz, siblings_list)] from sysfs."""
    base = "/sys/devices/system/cpu"
    cpus = []
    try:
        entries = os.listdir(base)
    except OSError:
        return cpus
    for entry in entries:
        match = re.fullmatch(r"cpu(\d+)", entry)
        if not match:
            continue
        cpu_id = int(match.group(1))
        capacity = _read_sys_int(f"{base}/{entry}/cpu_capacity") or 0
        freq = _read_sys_int(f"{base}/{entry}/cpufreq/cpuinfo_max_freq") or 0
        siblings = _read_sys(f"{base}/{entry}/topology/thread_siblings_list")
        cpus.append((cpu_id, capacity, freq, siblings or str(cpu_id)))
    return sorted(cpus)


def _speed_ranks(cpus) -> tuple[dict[int, int], str]:
    """Per-CPU speed rank, using whichever sysfs signal actually discriminates.

    cpu_capacity is the natural choice on arm big.LITTLE, but Intel hybrid
    parts report a uniform 1024 for every core while cpuinfo_max_freq correctly
    separates P cores (5.3GHz) from E cores (4.2GHz). Preferring capacity
    unconditionally would fail to see the split on exactly the hardware where
    landing on the wrong core class inverts the comparison.
    """
    by_capacity = {cpu_id: capacity for cpu_id, capacity, _, _ in cpus}
    by_freq = {cpu_id: freq for cpu_id, _, freq, _ in cpus}
    if len(set(by_capacity.values())) > 1:
        return by_capacity, "cpu_capacity"
    if len(set(by_freq.values())) > 1:
        return by_freq, "cpuinfo_max_freq"
    return by_capacity if any(by_capacity.values()) else by_freq, "uniform"


def choose_pin_core() -> tuple[int | None, str]:
    """Pick a core to pin to. Returns (cpu_id, description).

    Prefers the fastest class, and within it the first thread of a physical
    core so the SMT sibling stays free. cpu0 is avoided when there is a choice
    because it typically absorbs more interrupt work.
    """
    if not hasattr(os, "sched_getaffinity"):
        return None, "unsupported-platform"
    allowed = os.sched_getaffinity(0)
    cpus = [c for c in _linux_cpus() if c[0] in allowed]
    if not cpus:
        return None, "no-topology"
    ranks, signal = _speed_ranks(cpus)
    best_rank = max(ranks[c[0]] for c in cpus)
    fastest = [c for c in cpus if ranks[c[0]] == best_rank]
    klass = "performance" if signal != "uniform" else "uniform"

    def is_first_thread(entry) -> bool:
        cpu_id, _, _, siblings = entry
        first = siblings.replace(",", "-").split("-")[0]
        try:
            return int(first) == cpu_id
        except ValueError:
            return True

    primary = [c for c in fastest if is_first_thread(c)] or fastest
    non_zero = [c for c in primary if c[0] != 0] or primary
    chosen = non_zero[0]
    return chosen[0], f"{klass} core via {signal}"


def apply_pin(core: int) -> bool:
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {core})
            return True
        except OSError:
            return False
    if platform.system() == "Windows":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            return bool(
                ctypes.windll.kernel32.SetProcessAffinityMask(handle, 1 << core)
            )
        except Exception:
            return False
    return False


def _collect_cpu_env(pinned: int | None) -> dict[str, str]:
    """Environment facts that change results but are invisible in the numbers.

    Without these recorded, results contributed from different machines are not
    comparable and nobody can tell why.
    """
    env: dict[str, str] = {}
    governors = set()
    for cpu_id, _, _, _ in _linux_cpus():
        gov = _read_sys(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_governor")
        if gov:
            governors.add(gov)
    env["governor"] = ",".join(sorted(governors)) if governors else "unknown"

    no_turbo = _read_sys("/sys/devices/system/cpu/intel_pstate/no_turbo")
    boost = _read_sys("/sys/devices/system/cpu/cpufreq/boost")
    if no_turbo is not None:
        env["turbo"] = "off" if no_turbo == "1" else "on"
    elif boost is not None:
        env["turbo"] = "on" if boost == "1" else "off"
    else:
        env["turbo"] = "unknown"

    smt = _read_sys("/sys/devices/system/cpu/smt/active")
    env["smt"] = {"1": "on", "0": "off"}.get(smt or "", "unknown")

    cpus = _linux_cpus()
    tiers = sorted({freq for _, _, freq, _ in cpus if freq}, reverse=True)
    if tiers:
        env["cpu_tiers"] = ", ".join(
            "{}MHz x{}".format(freq // 1000, sum(1 for _, _, f, _ in cpus if f == freq))
            for freq in tiers
        )

    if pinned is None:
        env["pinned_core"] = "none"
        # Unpinned on a hybrid part is the single biggest reproducibility hole:
        # the same comparison inverts between core classes.
        env["pinned_core_class"] = "unpinned-hybrid" if len(tiers) > 1 else "unpinned"
    else:
        freq = _read_sys_int(
            f"/sys/devices/system/cpu/cpu{pinned}/cpufreq/cpuinfo_max_freq"
        )
        siblings = _read_sys(
            f"/sys/devices/system/cpu/cpu{pinned}/topology/thread_siblings_list"
        )
        env["pinned_core"] = str(pinned)
        env["pinned_core_max_mhz"] = str(freq // 1000) if freq else "unknown"
        env["pinned_core_siblings"] = siblings or "unknown"
        if len(tiers) <= 1 or not freq:
            env["pinned_core_class"] = "uniform"
        elif freq == tiers[0]:
            env["pinned_core_class"] = "fastest"
        elif freq == tiers[-1]:
            env["pinned_core_class"] = "efficiency"
        else:
            env["pinned_core_class"] = "performance"

    try:
        env["loadavg"] = "{:.2f} {:.2f} {:.2f}".format(*os.getloadavg())
    except (OSError, AttributeError):
        env["loadavg"] = "unknown"
    env["hash_seed"] = os.environ.get("PYTHONHASHSEED") or (
        "randomized" if sys.flags.hash_randomization else "disabled"
    )
    return env


def calibrate_timer_overhead(samples: int = 20000) -> int:
    """Median nanoseconds the harness itself adds to one measured call.

    Recorded rather than subtracted: it is an additive constant on every
    library, so it compresses ratios slightly, and the reader deserves to see
    how big it is relative to the fastest case (~1.4us).
    """

    def noop(_obj):
        return None

    ring = [None]
    gc_was_enabled = _gc_prepare()
    try:
        _total, times = internal.benchmark_run(
            func=noop, ring=ring, repeat=samples, warmup=200, factory=None
        )
    finally:
        if gc_was_enabled:
            gc.enable()
    times.sort()
    return int(times[len(times) // 2])


def spin_up(seconds: float = _SPIN_UP_SECONDS) -> None:
    """Keep the pinned core busy before anything is measured.

    An idle core can need tens of milliseconds of sustained load to reach full
    clock (a Ryzen 9 9900X under amd-pstate-epp ran 24% slow for the first
    75ms), far longer than the per-measurement warmup of a small input.
    """
    doc = b'{"a":[1,2.5,"x",true,null],"b":{"c":"d"}}'
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        json.loads(doc)


def _estimate_call_ns(func: "BenchmarkFunction", sample) -> float:
    """Time of one call through the same C path the measurement uses (a
    Python loop would add a few hundred ns), enough to decide on a batch.
    At most 16 calls, since a batch holds every result until it ends and
    hundreds of them would spill the cache and inflate the estimate."""
    kwargs = func.run_kwargs()
    ring = [sample]
    _, (one,) = internal.benchmark_run(**kwargs, ring=ring, repeat=1, warmup=1)
    calls = min(16, 20_000 // max(one, 1))
    if calls <= 1:
        return float(one)
    _, (many,) = internal.benchmark_run(
        **kwargs, ring=ring, repeat=1, warmup=0, batch=calls
    )
    return many / calls


def choose_batch(funcs: list["BenchmarkFunction"], sample, resolution_ns: int) -> int:
    """Calls per sample, the same for every library in a group.

    A sample must span _BATCH_TARGET_STEPS clock steps, because the median of
    samples rounded to a coarse clock (100ns QueryPerformanceCounter, slow ARM
    generic timers) snaps to a whole step: rounded to a 1us clock, a 750ns and
    a 960ns call come out tied. The fastest library decides, so every library
    carries the same per-call share of the timer overhead.
    """
    target = _BATCH_TARGET_STEPS * resolution_ns
    fastest = min(_estimate_call_ns(f, sample) for f in funcs)
    if fastest <= 0:
        return 1
    return max(1, math.ceil(target / fastest))


# ---------------------------------------------------------------------------
# Last level cache detection
# ---------------------------------------------------------------------------


def _parse_cache_size(text: str) -> int:
    """Parse a sysfs cache size such as '30720K' or '8M' into bytes."""
    text = text.strip().upper()
    mult = 1
    if text.endswith("K"):
        mult, text = 1024, text[:-1]
    elif text.endswith("M"):
        mult, text = 1024 * 1024, text[:-1]
    elif text.endswith("G"):
        mult, text = 1024 * 1024 * 1024, text[:-1]
    return int(float(text) * mult)


def _llc_from_sysfs() -> int:
    """Largest unified cache reported by Linux sysfs for cpu0."""
    best = 0
    base = "/sys/devices/system/cpu/cpu0/cache"
    if not os.path.isdir(base):
        return 0
    for entry in sorted(os.listdir(base)):
        size_path = os.path.join(base, entry, "size")
        type_path = os.path.join(base, entry, "type")
        if not os.path.exists(size_path):
            continue
        try:
            if os.path.exists(type_path):
                with open(type_path) as f:
                    if f.read().strip().lower() not in ("unified", "data"):
                        continue
            with open(size_path) as f:
                best = max(best, _parse_cache_size(f.read()))
        except (OSError, ValueError):
            continue
    return best


def _llc_from_sysctl() -> int:
    """Largest unified cache reported by macOS sysctl."""
    for key in ("hw.l3cachesize", "hw.perflevel0.l2cachesize", "hw.l2cachesize"):
        try:
            out = subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True, timeout=5
            )
        except (OSError, subprocess.SubprocessError):
            return 0
        if out.returncode == 0 and out.stdout.strip().isdigit():
            value = int(out.stdout.strip())
            if value > 0:
                return value
    return 0


def _llc_from_cpuinfo() -> int:
    if not _lib_available("cpuinfo"):
        return 0
    import cpuinfo

    info = cpuinfo.get_cpu_info()
    for key in ("l3_cache_size", "l2_cache_size"):
        value = info.get(key)
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str):
            try:
                return _parse_cache_size(value.replace("iB", "").replace("B", ""))
            except ValueError:
                continue
    return 0


def get_llc_bytes() -> tuple[int, str]:
    """Detect the last level cache size. Returns (bytes, source description).

    The cold ring is sized against this, so the source is recorded in the
    result file: a wrong or fallback value makes cold numbers incomparable
    across machines and the reader needs to be able to see that.
    """
    system = platform.system()
    if system == "Linux":
        value = _llc_from_sysfs()
        if value:
            return value, "linux-sysfs"
    elif system == "Darwin":
        value = _llc_from_sysctl()
        if value:
            return value, "darwin-sysctl"
    value = _llc_from_cpuinfo()
    if value:
        return value, "py-cpuinfo"
    return _FALLBACK_LLC_BYTES, "fallback"


# ---------------------------------------------------------------------------
# Ring construction and measurement
# ---------------------------------------------------------------------------


def _measure_object_bytes(obj) -> int:
    """Bytes one deep copy of *obj* occupies, via tracemalloc.

    Only used to size the cold ring, and only once per file.
    """
    import tracemalloc

    tracemalloc.start()
    try:
        copy = internal.copy_json(obj)
        current, _ = tracemalloc.get_traced_memory()
        del copy
        return int(current)
    finally:
        tracemalloc.stop()


def compute_ring_size(
    locality: Locality,
    copy_bytes: int,
    llc_bytes: int,
    cold_multiple: float,
) -> int:
    """Ring length K.

    HOT is always 1 (build, measure, free -- peak is one copy). COLD holds
    enough copies to overflow the last level cache. A single copy already
    larger than the target working set yields K == 1, which is correct: such
    an object cannot sit in cache anyway.
    """
    if locality is Locality.HOT:
        return 1
    if copy_bytes <= 0:
        return 1
    target = int(cold_multiple * llc_bytes)
    return max(1, math.ceil(target / copy_bytes))


def compute_warmup(repeat: int) -> int:
    """Warmup iterations. The old harness used a single call, which is far
    short of where frequency ramp and allocator state settle."""
    return min(max(repeat // 10, _WARMUP_MIN), _WARMUP_MAX)


class _RingSpec:
    """Everything needed to build the ring for one (file, group) pair."""

    __slots__ = ("input_kind", "base", "needs_fresh", "copy_bytes")

    def __init__(self, input_kind: InputKind, base, needs_fresh: bool, copy_bytes: int):
        self.input_kind = input_kind
        self.base = base
        self.needs_fresh = needs_fresh
        self.copy_bytes = copy_bytes

    def make_copy(self):
        if self.input_kind is InputKind.BYTES:
            return _copy_bytes(self.base)
        if self.input_kind is InputKind.STR:
            return internal.copy_unicode(self.base)
        return internal.copy_json(self.base)

    def factory(self):
        """The C-level per-iteration factory, or None when no fresh object is
        needed. Returned as (callable, arg) for PyObject_CallOneArg."""
        if not self.needs_fresh:
            return None, None
        if self.input_kind is InputKind.STR:
            return internal.copy_unicode, self.base
        return internal.copy_json, self.base

    def build_ring(self, ring_size: int) -> list:
        # Always distinct copies: a ring of K references to one object has no
        # working set and would make COLD identical to HOT.
        ring = [self.make_copy() for _ in range(ring_size)]
        if self.input_kind is InputKind.OBJECT_CACHED:
            for item in ring:
                ensure_utf8_cache(item)
            # Every entry comes off the same code path, so verifying one is
            # enough; walking all K would be O(K * strings) per measurement.
            assert _recursive_check_cache(ring[0], True)
        return ring


def _interleaved_measure(
    funcs: list[BenchmarkFunction],
    spec: _RingSpec,
    ring_size: int,
    repeat: int,
    warmup: int,
    rounds: int,
    batch: int = 1,
) -> dict[str, list[float]]:
    """Measure every library, cycling them across *rounds* chunks.

    Running each library to completion in turn makes slow drift (thermal
    throttling, frequency ramp) a systematic bias against whichever library
    runs last -- and ssrjson was last in every group. Interleaving spreads each
    library's samples over the whole wall-clock span, and rotating the order
    each round stops any library from owning a position.

    All libraries walk one shared ring with one running call count, so every
    measured object has been evicted by the same number of later calls
    whichever library made them, and peak memory is a single ring however
    many libraries take part.

    *repeat* and *warmup* count samples of *batch* calls; the returned times
    are per call.

    A cold ring of fresh objects is consumed front to back and rebuilt whole
    when the next chunk no longer fits, rather than refilled slot by slot. A
    copy built while its neighbours are still alive is carved from pymalloc's
    LIFO free lists, so its layout is reversed and shifts from one refill pass
    to the next: a cold github.json dump took 13us on a ring-built copy and
    30-40us on a refilled one, and call order decided which library got which.
    Freeing the whole ring first empties its pools, so every rebuild lays the
    copies out alike. Hot keeps the per-call factory, which likewise frees the
    old copy before building the next. The first calls after a rebuild run up
    to 1.6x slow, so a rebuild is always followed by _REBUILD_WARMUP unmeasured
    samples.
    """
    factory, factory_arg = spec.factory()
    consume = factory is not None and ring_size > batch
    # A consumed ring is built on first use.
    ring = [] if consume else spec.build_ring(ring_size)

    rounds = max(1, min(rounds, repeat))
    base, extra = divmod(repeat, rounds)
    chunks = [base + (1 if i < extra else 0) for i in range(rounds)]

    times: dict[str, list[float]] = {bf.library_name: [] for bf in funcs}
    calls = 0

    gc_was_enabled = _gc_prepare()
    try:
        for round_index, chunk in enumerate(chunks):
            shift = round_index % len(funcs)
            order = funcs[shift:] + funcs[:shift]
            # Full warmup once; later rounds only need a short re-settle since
            # the core has been busy continuously: a tenth of the chunk, capped
            # at _WARMUP_MIN, so it stays small next to the largest files'
            # ~20-40-call chunks.
            round_warmup = (
                warmup
                if round_index == 0
                else min(warmup, _WARMUP_MIN, max(2, math.ceil(chunk / 10)))
            )
            for bf in order:
                warm, todo = round_warmup, chunk
                while todo:
                    # Rebuild between chunks, or mid-chunk only when a copy is
                    # so large that the ring cannot hold a whole chunk.
                    if consume and (len(ring) - calls) // batch < min(
                        warm + todo, ring_size // batch
                    ):
                        # Drop the old ring before building, or its pools stay
                        # partly live and the new copies land in its free lists.
                        ring = None
                        ring = spec.build_ring(ring_size)
                        calls = 0
                        warm = max(warm, _REBUILD_WARMUP)
                    room = (len(ring) - calls) // batch if consume else warm + todo
                    w = min(warm, room - 1)
                    n = min(todo, room - w)
                    _total, part = internal.benchmark_run(
                        **bf.run_kwargs(),
                        ring=ring,
                        repeat=n,
                        warmup=w,
                        factory=None if consume else factory,
                        factory_arg=factory_arg,
                        start_slot=calls,
                        batch=batch,
                    )
                    calls += (w + n) * batch
                    warm, todo = 0, todo - n
                    if batch > 1:
                        part = [t / batch for t in part]
                    times[bf.library_name].extend(part)
    finally:
        if gc_was_enabled:
            gc.enable()
        del ring
    return times


def _verify_output(
    func: BenchmarkFunction, spec: _RingSpec, group: BenchmarkGroup, expected
) -> bool:
    """Check that a library actually produces the expected value.

    Without this a library that emits truncated or wrong output would simply be
    reported as the fastest one.
    """
    sample = spec.make_copy()
    try:
        output = func(sample)
        if group.model is not None:
            from .typed_models import same_typed_value

            return same_typed_value(output, expected)
        return (json.loads(output) if group.is_dumps else output) == expected
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Benchmark group definitions (with optional libraries)
# ---------------------------------------------------------------------------


def _get_benchmark_defs(localities: list[Locality]) -> tuple[BenchmarkGroup, ...]:
    available = _get_available_third_party_libs()
    if not available:
        raise RuntimeError(
            "No third-party JSON libraries are installed. "
            "Install at least one of: ujson, msgspec, orjson, ssrjson"
        )

    libs = {}
    for name in available:
        libs[name] = _import_lib(name)

    ujson = libs.get("ujson")
    pydantic_core = libs.get("pydantic_core")
    msgspec = libs.get("msgspec")
    orjson = libs.get("orjson")
    ssrjson = libs.get("ssrjson")
    fn = BenchmarkFunction

    def present(*funcs) -> list[BenchmarkFunction]:
        # `lib and fn(...)` yields None for a library that is not installed.
        return [f for f in funcs if f is not None]

    specs: list[tuple] = []

    def add(
        funcs,
        base_index: str,
        group_name: str,
        category: BenchmarkCategory,
        input_kind: InputKind,
        skip_when_ascii: bool = False,
        unfair_when_non_ascii: bool = False,
    ):
        specs.append(
            (
                funcs,
                base_index,
                group_name,
                category,
                input_kind,
                skip_when_ascii,
                unfair_when_non_ascii,
            )
        )

    # Every call below is what user code writes. Libraries that only produce
    # the other output type get one trailing decode/encode, timed with the call.
    loads_funcs = present(
        fn("json", json.loads),
        ujson and fn("ujson", ujson.loads),
        pydantic_core and fn("pydantic_core", pydantic_core.from_json),
        msgspec and fn("msgspec", msgspec.json.decode),
        orjson and fn("orjson", orjson.loads),
        ssrjson and fn("ssrjson", ssrjson.loads),
    )
    dumps_str_funcs = present(
        fn("json", json.dumps, ensure_ascii=False, separators=_COMPACT),
        ujson and fn("ujson", ujson.dumps, ensure_ascii=False),
        pydantic_core and fn("pydantic_core", pydantic_core.to_json, then="decode"),
        msgspec and fn("msgspec", msgspec.json.encode, then="decode"),
        orjson and fn("orjson", orjson.dumps, then="decode"),
        ssrjson and fn("ssrjson", ssrjson.dumps),
    )
    dumps_str_indent_funcs = present(
        fn("json", json.dumps, indent=2, ensure_ascii=False),
        ujson and fn("ujson", ujson.dumps, indent=2, ensure_ascii=False),
        pydantic_core
        and fn("pydantic_core", pydantic_core.to_json, then="decode", indent=2),
        orjson
        and fn("orjson", orjson.dumps, then="decode", option=orjson.OPT_INDENT_2),
        ssrjson and fn("ssrjson", ssrjson.dumps, indent=2),
    )
    dumps_bytes_funcs = present(
        fn("json", json.dumps, then="encode", ensure_ascii=False, separators=_COMPACT),
        ujson and fn("ujson", ujson.dumps, then="encode", ensure_ascii=False),
        pydantic_core and fn("pydantic_core", pydantic_core.to_json),
        msgspec and fn("msgspec", msgspec.json.encode),
        orjson and fn("orjson", orjson.dumps),
        ssrjson and fn("ssrjson", ssrjson.dumps_to_bytes),
    )
    dumps_bytes_indent_funcs = present(
        fn("json", json.dumps, then="encode", indent=2, ensure_ascii=False),
        ujson and fn("ujson", ujson.dumps, then="encode", indent=2, ensure_ascii=False),
        pydantic_core and fn("pydantic_core", pydantic_core.to_json, indent=2),
        orjson and fn("orjson", orjson.dumps, option=orjson.OPT_INDENT_2),
        ssrjson and fn("ssrjson", ssrjson.dumps_to_bytes, indent=2),
    )
    # Same calls as "dumps to bytes" except ssrJSON's, which is forced out of
    # its shipping default to isolate what the UTF-8 cache write costs. The
    # other libraries cannot be switched, so this group is NOT a like-for-like
    # product comparison and stays out of the aggregate summary; it answers
    # "how fast is the encoder without the cache tax", not "how fast is the
    # package you installed".
    dumps_bytes_nowrite_funcs = [
        fn("ssrjson", ssrjson.dumps_to_bytes, is_write_cache=False)
        if f.library_name == "ssrjson"
        else f
        for f in dumps_bytes_funcs
    ]

    add(loads_funcs, _NAME_LOADS, "loads str", BenchmarkCategory.LOADS, InputKind.STR)
    add(
        loads_funcs,
        _NAME_LOADS,
        "loads bytes",
        BenchmarkCategory.LOADS,
        InputKind.BYTES,
    )
    add(
        dumps_str_funcs,
        _NAME_DUMPSTOSTR,
        "dumps to str",
        BenchmarkCategory.DUMPS,
        InputKind.OBJECT,
    )
    add(
        dumps_str_indent_funcs,
        _NAME_DUMPSTOSTR,
        "dumps to str (indented2)",
        BenchmarkCategory.DUMPS,
        InputKind.OBJECT,
    )
    add(
        dumps_bytes_funcs,
        _NAME_DUMPSTOBYTES,
        "dumps to bytes",
        BenchmarkCategory.DUMPS_TO_BYTES,
        InputKind.OBJECT,
    )
    add(
        dumps_bytes_indent_funcs,
        _NAME_DUMPSTOBYTES,
        "dumps to bytes (indented2)",
        BenchmarkCategory.DUMPS_TO_BYTES,
        InputKind.OBJECT,
    )
    # Only relevant for non-ASCII: the parsed object's strings already carry a
    # UTF-8 cache, i.e. the steady-state cost of re-dumping the same object.
    add(
        dumps_bytes_funcs,
        _NAME_DUMPSTOBYTES,
        "dumps to bytes (cached)",
        BenchmarkCategory.DUMPS_TO_BYTES,
        InputKind.OBJECT_CACHED,
        skip_when_ascii=True,
    )
    add(
        dumps_bytes_nowrite_funcs,
        _NAME_DUMPSTOBYTES,
        "dumps to bytes (no cache write)",
        BenchmarkCategory.DUMPS_TO_BYTES,
        InputKind.OBJECT,
        skip_when_ascii=True,
        unfair_when_non_ascii=True,
    )

    groups = []
    for locality in localities:
        for funcs, base_index, name, category, input_kind, skip_ascii, unfair in specs:
            groups.append(
                BenchmarkGroup(
                    funcs,
                    base_index,
                    name,
                    category=category,
                    input_kind=input_kind,
                    locality=locality,
                    skip_when_ascii=skip_ascii,
                    unfair_when_non_ascii=unfair,
                )
            )
    return tuple(groups)


def _get_benchmark_libraries(localities: list[Locality]) -> list[BenchmarkGroup]:
    return list(_get_benchmark_defs(localities))


# ---------------------------------------------------------------------------
# Inspect helpers
# ---------------------------------------------------------------------------


def _update_inspect_result(old_kind, old_size, old_is_ascii, kind, str_size, is_ascii):
    return (
        max(old_kind, kind),
        old_size + str_size,
        old_is_ascii and is_ascii,
    )


def _inspect_pyunicode_in_json(obj):
    kind = 1
    str_size = 0
    is_ascii = True
    if isinstance(obj, dict):
        for k, v in obj.items():
            _kind, _str_size, _is_ascii, _ = internal.inspect_pyunicode(k)
            kind, str_size, is_ascii = _update_inspect_result(
                kind, str_size, is_ascii, _kind, _str_size, _is_ascii
            )
            _kind, _str_size, _is_ascii = _inspect_pyunicode_in_json(v)
            kind, str_size, is_ascii = _update_inspect_result(
                kind, str_size, is_ascii, _kind, _str_size, _is_ascii
            )
        return kind, str_size, is_ascii
    if isinstance(obj, list):
        for item in obj:
            _kind, _str_size, _is_ascii = _inspect_pyunicode_in_json(item)
            kind, str_size, is_ascii = _update_inspect_result(
                kind, str_size, is_ascii, _kind, _str_size, _is_ascii
            )
        return kind, str_size, is_ascii
    if isinstance(obj, str):
        return internal.inspect_pyunicode(obj)[:3]
    return kind, str_size, is_ascii


def _get_processed_size(func: Callable, sample, is_dumps):
    """Bytes of work one call represents, used only for the GB/s annotation.

    *sample* must be the same kind of object the measured calls were fed, so
    that `loads str` is charged its UCS byte size rather than the UTF-8 length
    of the source file.
    """
    if is_dumps:
        output = func(sample)
        if isinstance(output, bytes):
            return len(output)
        return internal.inspect_pyunicode(output)[1]
    if isinstance(sample, bytes):
        return len(sample)
    return internal.inspect_pyunicode(sample)[1]


# ---------------------------------------------------------------------------
# System info helpers
# ---------------------------------------------------------------------------


def _get_ssrjson_rev():
    if not _lib_available("ssrjson"):
        return "unknown"
    import ssrjson

    return (
        getattr(ssrjson, "__version__", None) or getattr(ssrjson, "ssrjson").__version__
    )


def _get_real_output_file_name(only: str | None = None):
    rev = _get_ssrjson_rev()
    version = f"_{rev}" if rev and rev != "unknown" else ""
    suffix = "_typed_loads" if only == _NAME_TYPED_LOADS else ""
    return f"benchmark_result{version}{suffix}.json"


def _elf_build_notes(path: str) -> list[str]:
    """What an ELF64 extension records about its own build: the compiler its
    .comment section names, and whether it imports __assert_fail, i.e. was
    built without NDEBUG as Debug builds are. Empty for Mach-O and PE.

    A clang build also carries the C runtime's "GCC: ..." tag in .comment,
    so a clang entry wins.
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return []
    if not data.startswith(b"\x7fELF\x02"):
        return []
    notes = [_elf_compiler(data)]
    if b"\0__assert_fail\0" in data:
        notes.append("assertions on: not a Release build")
    return [n for n in notes if n]


def _elf_compiler(data: bytes) -> str:
    try:
        end = "<" if data[5] == 1 else ">"
        (shoff,) = struct.unpack_from(end + "Q", data, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x3A)

        def section(i: int) -> tuple[int, int, int]:
            name, _, _, _, off, size = struct.unpack_from(
                end + "IIQQQQ", data, shoff + i * shentsize
            )
            return name, off, size

        names = section(shstrndx)[1]
        for i in range(shnum):
            name, off, size = section(i)
            if data.startswith(b".comment\0", names + name):
                raw = data[off : off + size].split(b"\0")
                entries = [e.decode(errors="replace") for e in raw if e]
                clang = [e for e in entries if "clang" in e]
                return (clang or entries or [""])[0]
    except struct.error:
        pass
    return ""


def _ssrjson_install_source(module_file: str) -> str:
    """How the imported ssrjson was installed, from its PEP 610 / INSTALLER
    metadata. Never includes a path or URL, since reports get published."""
    import importlib.metadata as md

    if "/nix/store/" in module_file:
        return "nix"
    try:
        dist = md.distribution("ssrjson")
    except md.PackageNotFoundError:
        return "not installed (on sys.path)"
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if direct.get("dir_info", {}).get("editable"):
        return "editable source"
    name = os.path.basename(module_file)
    try:
        installed = any(
            os.path.samefile(dist.locate_file(f), module_file)
            for f in dist.files or ()
            if f.name == name
        )
    except OSError:
        installed = False
    if not installed:
        # e.g. a build directory on PYTHONPATH shadowing the installed copy
        return "not installed (on sys.path)"
    if "vcs_info" in direct:
        vcs = direct["vcs_info"]
        return f"{vcs.get('vcs', 'vcs')} {vcs.get('commit_id', '?')[:12]}"
    if "dir_info" in direct:
        return "local source"
    if "archive_info" in direct:
        return "wheel file" if direct.get("url", "").endswith(".whl") else "sdist file"
    installer = (dist.read_text("INSTALLER") or "").strip()
    return f"package index ({installer})" if installer else "unknown"


def _get_ssrjson_build() -> str:
    """PGO, install source and compiler of the imported ssrJSON. The version
    alone cannot tell a release wheel from a local build of that version."""
    if not _lib_available("ssrjson"):
        return "N/A"
    import ssrjson

    pgo = ssrjson.get_current_features().get("pgo")  # reported since 0.0.20
    parts = [{True: "PGO", False: "no PGO"}.get(pgo, "PGO unknown")]
    parts.append(_ssrjson_install_source(ssrjson.__file__ or ""))
    ext = getattr(ssrjson, "ssrjson", ssrjson)
    parts += _elf_build_notes(getattr(ext, "__file__", None) or "")
    return ", ".join(parts)


def _get_cpu_name() -> str:
    cpuinfo_spec = find_spec("cpuinfo")
    if cpuinfo_spec is not None:
        import cpuinfo

        cpu_name = cpuinfo.get_cpu_info().get("brand_raw", "UnknownCPU")
    else:
        cpu_name: str = platform.processor()
        if cpu_name.strip() == "":
            if os.path.exists("/proc/cpuinfo"):
                with open(file="/proc/cpuinfo", mode="r") as file:
                    cpu_info_lines = file.readlines()
                    for line in cpu_info_lines:
                        if "model name" in line:
                            cpu_name = re.sub(
                                pattern=r"model name\s+:\s+", repl="", string=line
                            )
                            break
            else:
                cpu_name = "UnknownCPU"
    return re.sub(pattern=r"\s+", repl=" ", string=cpu_name).strip()


def _get_mem_total() -> str:
    if _lib_available("psutil"):
        import psutil

        mem_total = psutil.virtual_memory().total // 1024 / (1024**2)
        return f"{mem_total:.3f}GiB"
    return "Unknown"


def _collect_system_info(
    pinned_core: int | None = None, pin_note: str = "", *, typed_only: bool = False
) -> SystemInfo:
    """Collect system and environment information for the benchmark result."""
    from . import __version__

    info = SystemInfo()
    info.cpu_env = _collect_cpu_env(pinned_core)
    info.pin_note = pin_note
    info.timer_overhead_ns = calibrate_timer_overhead()
    info.timer_resolution_ns = int(internal.timer_resolution())
    info.rev = _get_ssrjson_rev()
    info.ssrjson_build = _get_ssrjson_build()
    print(f"ssrJSON build: {info.ssrjson_build}")
    info.benchmark_ver = __version__
    info.python = sys.version
    info.os_info = f"{platform.system()} {platform.machine()} {platform.release()} {platform.version()}"
    info.chipset = _get_cpu_name()
    info.memory = _get_mem_total()
    info.generated_time = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime())

    for lib_name in (
        ["msgspec"] if typed_only else ["orjson", "msgspec", "ujson", "pydantic_core"]
    ):
        if _lib_available(lib_name):
            mod = _import_lib(lib_name)
            ver = getattr(mod, "__version__", "?")
        else:
            ver = "N/A"
        setattr(info, f"{lib_name}_ver", ver)

    if _lib_available("ssrjson"):
        import ssrjson

        feats = ssrjson.get_current_features()
        info.simd_flags = str({k: feats[k] for k in ("multi_lib", "simd")})

    return info


def _short_os(os_info: str) -> str:
    """The OS line without the kernel build timestamp, which made it wrap and
    says nothing about speed. Darwin keeps only its xnu tag, whose SoC suffix
    (T8103 = M1) names the chip when Chipset detection fails. The JSON keeps
    the full string."""
    parts = os_info.split(" ", 3)
    if len(parts) < 4:
        return os_info
    version = parts[3]
    if version.startswith("Darwin Kernel Version"):
        xnu = re.search(r"xnu-\S+", version)
        version = xnu.group(0) if xnu else ""
    else:
        version = re.split(r"\s*\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b", version)[0]
        version = version.rstrip(" ,:")
    return " ".join(p for p in (*parts[:3], version) if p)


def fetch_header(result: BenchmarkFinalResult) -> str:
    """Format header text from system info stored in the benchmark result."""
    with open(os.path.join(_CUR_DIR, "template.md"), "r") as f:
        template = f.read()

    si = result.system_info
    if result.llc_bytes:
        llc = "{:.1f}MiB ({})".format(
            result.llc_bytes / 1024 / 1024, result.llc_source or "?"
        )
    else:
        llc = "N/A"

    env = si.cpu_env or {}
    core = env.get("pinned_core", "unknown")
    if core == "none":
        cpu_line = "NOT PINNED ({})".format(env.get("pinned_core_class", "unknown"))
    else:
        cpu_line = "core {} [{}] {}MHz siblings={}".format(
            core,
            env.get("pinned_core_class", "?"),
            env.get("pinned_core_max_mhz", "?"),
            env.get("pinned_core_siblings", "?"),
        )
    env_line = "governor={} turbo={} smt={} load={} hashseed={}".format(
        env.get("governor", "?"),
        env.get("turbo", "?"),
        env.get("smt", "?"),
        env.get("loadavg", "?"),
        env.get("hash_seed", "?"),
    )
    stat_line = "{} of {} rounds; timer overhead {}ns/call, resolution {}".format(
        result.statistic or "mean",
        result.rounds or 1,
        si.timer_overhead_ns,
        f"{si.timer_resolution_ns}ns" if si.timer_resolution_ns else "unknown",
    )
    runs = result.runs or 1
    if runs > 1:
        runs_line = f"{runs} processes; error bars are the run-to-run range"
    else:
        # The within-process interval cannot see binary and heap layout, which
        # move results between processes by several times its width.
        runs_line = (
            "1 process; error bars are the 95% CI within it and understate "
            "run-to-run spread (contributed results use --runs 5)"
        )
    if result.categories and all(
        split_index_name(key)[0] == _NAME_TYPED_LOADS for key in result.categories
    ):
        template = "".join(
            line
            for line in template.splitlines(keepends=True)
            if not line.startswith(("Orjson:", "Ujson:", "PydanticCore:"))
        )
    return template.format(
        REV=si.rev,
        SSRJSON_BUILD=si.ssrjson_build,
        BENCHMARK_VER=si.benchmark_ver,
        TIME=si.generated_time,
        OS=_short_os(si.os_info),
        PYTHON=si.python,
        ORJSON_VER=si.orjson_ver,
        MSGSPEC_VER=si.msgspec_ver,
        UJSON_VER=si.ujson_ver,
        PYDANTIC_CORE_VER=si.pydantic_core_ver,
        SIMD_FLAGS=si.simd_flags,
        CHIPSET=si.chipset,
        MEM=si.memory,
        PROCESS_MEM="{:.3f}GiB".format(result.processbytesgb),
        LOCALITY=(
            "{} (cold ring = {:g}x LLC)".format(
                ", ".join(result.locality_modes), result.cold_multiple
            )
            if result.locality_modes
            else "N/A"
        ),
        LLC=llc,
        MIN_ITERS=result.min_iterations,
        CPU=cpu_line,
        ENV=env_line,
        STATISTIC=stat_line,
        RUNS=runs_line,
    )


# ---------------------------------------------------------------------------
# Benchmark inputs
# ---------------------------------------------------------------------------

# A string literal (kept verbatim) or a run of JSON whitespace (dropped).
_JSON_STRING_OR_WS = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"|[ \t\n\r]+', re.DOTALL)


def minify_json_bytes(raw: bytes) -> bytes:
    """Drop insignificant whitespace and leave every other byte as written.

    Re-serializing would also be compact, but it would rewrite number spellings
    (canada.json's 43.420273000000009 becomes 43.42027300000001) and escapes
    (github.json's \\uXXXX become raw UTF-8, flipping its source to non-ASCII),
    so the result would no longer be the same document minus whitespace.
    """
    return _JSON_STRING_OR_WS.sub(
        lambda m: m.group() if m.group()[:1] == b'"' else b"", raw
    )


class BenchmarkInput:
    """One document to measure. ``compact_of`` names the source of a derived
    compact twin, and ``same_value_as`` an earlier file that parses to the
    same value (twitterescaped.json is twitter.json with its non-ASCII written
    as \\uXXXX). Both are loads-only: dumps would only repeat the other
    input's numbers under another name. In the loads summary a twin stands in
    for a source that ``has_twin``, while a same-value file is a document of
    its own, because its bytes are a different parse."""

    __slots__ = ("name", "raw_bytes", "compact_of", "same_value_as", "has_twin")

    def __init__(
        self,
        name: str,
        raw_bytes: bytes,
        compact_of: str = "",
        same_value_as: str = "",
    ):
        self.name = name
        self.raw_bytes = raw_bytes
        self.compact_of = compact_of
        self.same_value_as = same_value_as
        self.has_twin = False

    @property
    def loads_only(self) -> bool:
        return bool(self.compact_of or self.same_value_as)


def _value_digest(raw: bytes) -> bytes:
    """Identify a document by what dumps would emit for it, which tells 1,
    1.0 and true apart where comparing the parsed values with == does not."""
    text = json.dumps(json.loads(raw), separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).digest()


def load_inputs(
    files: list[pathlib.Path], compact: bool = True
) -> list[BenchmarkInput]:
    """Read every file and, when *compact*, follow each pretty-printed one with
    a whitespace-stripped twin named ``<stem>.min.json``, because most JSON on
    the wire is compact while the bundled files are not. A file that parses to
    the same value as an earlier one is marked ``same_value_as`` it."""
    names = {f.name for f in files}
    first_by_value: dict[bytes, str] = {}
    inputs: list[BenchmarkInput] = []
    for file in files:
        raw = file.read_bytes()
        if not raw:
            raise RuntimeError(f"File {file} is empty.")
        first = first_by_value.setdefault(_value_digest(raw), file.name)
        source = BenchmarkInput(
            file.name, raw, same_value_as="" if first == file.name else first
        )
        inputs.append(source)
        twin = f"{file.stem}.min{file.suffix}"
        # Skip when the dataset already ships its own compact copy by that name.
        if not compact or twin in names:
            continue
        packed = minify_json_bytes(raw)
        if len(raw) - len(packed) < COMPACT_MIN_WHITESPACE * len(raw):
            continue
        source.has_twin = True
        inputs.append(BenchmarkInput(twin, packed, compact_of=file.name))
    return inputs


# ---------------------------------------------------------------------------
# Core benchmark execution
# ---------------------------------------------------------------------------


class _FileContext:
    """Per-file measurement parameters shared by every group and library."""

    __slots__ = (
        "raw_bytes",
        "repeat",
        "warmup",
        "llc_bytes",
        "cold_multiple",
        "object_is_ascii",
        "input_is_ascii",
        "parsed",
        "_text",
        "_object_copy_bytes",
    )

    def __init__(
        self,
        raw_bytes: bytes,
        parsed,
        repeat: int,
        warmup: int,
        llc_bytes: int,
        cold_multiple: float,
        object_is_ascii: bool,
        input_is_ascii: bool,
    ):
        self.raw_bytes = raw_bytes
        self.repeat = repeat
        self.warmup = warmup
        self.llc_bytes = llc_bytes
        self.cold_multiple = cold_multiple
        self.object_is_ascii = object_is_ascii
        self.input_is_ascii = input_is_ascii
        # Parsed object and decoded text are only ever read from -- every ring
        # entry is a fresh copy -- so they are shared across all groups instead
        # of being rebuilt per group.
        self.parsed = parsed
        self._text = None
        self._object_copy_bytes = None

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = self.raw_bytes.decode("utf-8")
        return self._text

    @property
    def object_copy_bytes(self) -> int:
        # Loads-only inputs and index groups never need it.
        if self._object_copy_bytes is None:
            self._object_copy_bytes = _measure_object_bytes(self.parsed)
        return self._object_copy_bytes

    def make_spec(self, group: BenchmarkGroup) -> _RingSpec:
        """Decide the base object, whether fresh copies are required, and how
        big one copy is.

        Freshness is required only to defeat the UTF-8 cache, so it hinges on
        whether the *relevant* data is non-ASCII -- and the relevant data
        differs between loads and dumps. github.json is the proof: its source
        text is pure ASCII (it uses \\uXXXX escapes) while the parsed object
        holds non-ASCII strings, so the two predicates disagree.
        """
        kind = group.input_kind
        if kind is InputKind.BYTES:
            return _RingSpec(kind, self.raw_bytes, False, sys.getsizeof(self.raw_bytes))
        if kind is InputKind.STR:
            copy_bytes = sys.getsizeof(self.text)
            return _RingSpec(kind, self.text, not self.input_is_ascii, copy_bytes)
        needs_fresh = kind is InputKind.OBJECT and not self.object_is_ascii
        return _RingSpec(kind, self.parsed, needs_fresh, self.object_copy_bytes)


def _run_benchmark(
    cur_result_file: BenchmarkResultPerFile,
    ctx: _FileContext,
    benchmark_group: BenchmarkGroup,
    opts: "RunOptions",
):
    group_name = benchmark_group.group_name
    cur_target = cur_result_file[group_name]
    cur_target.baseline = benchmark_group.baseline
    cur_target.libraries = [bf.library_name for bf in benchmark_group.functions]

    spec = ctx.make_spec(benchmark_group)
    cur_target.fresh_per_iter = spec.needs_fresh
    cur_target.copy_bytes = spec.copy_bytes
    cur_target.in_summary = not (
        benchmark_group.unfair_when_non_ascii and not ctx.object_is_ascii
    )

    mismatched: set[str] = set()
    if opts.verify_output:
        for benchmark_target in benchmark_group.functions:
            if not _verify_output(benchmark_target, spec, benchmark_group, ctx.parsed):
                mismatched.add(benchmark_target.library_name)
        if mismatched and not opts.allow_output_mismatch:
            raise RuntimeError(
                f"[{group_name}] unexpected output for: "
                f"{', '.join(sorted(mismatched))}. Benchmarking libraries that "
                f"produce different results compares different work; pass "
                f"--allow-output-mismatch to record and continue anyway."
            )
        for name in sorted(mismatched):
            print(f"  WARNING: {name} output mismatch in [{group_name}]")

    batch = choose_batch(
        benchmark_group.functions, spec.make_copy(), opts.timer_resolution_ns
    )
    ring_size = compute_ring_size(
        benchmark_group.locality,
        spec.copy_bytes,
        ctx.llc_bytes,
        ctx.cold_multiple,
    )
    if spec.needs_fresh:
        # Every call of a sample needs its own fresh object.
        ring_size = max(ring_size, batch)
    cur_target.ring_size = ring_size
    cur_target.batch = batch

    prefix = f"[{group_name}]"
    print(
        prefix
        + (" " * max(0, 50 - len(prefix)))
        + f"repeat={ctx.repeat} warmup={ctx.warmup} batch={batch} ring={ring_size} "
        + f"fresh={'Y' if spec.needs_fresh else 'N'} rounds={opts.rounds} "
        + f"libs={len(benchmark_group.functions)}"
    )
    times_by_lib = _interleaved_measure(
        benchmark_group.functions,
        spec,
        ring_size,
        ctx.repeat,
        ctx.warmup,
        opts.rounds,
        batch,
    )

    for benchmark_target in benchmark_group.functions:
        name = benchmark_target.library_name
        times = times_by_lib[name]
        summary = summarize_times(times, opts.statistic)
        cur_lib = BenchmarkResultPerFileTargetLib()
        # Tiny synthetic documents can have millions of samples. Keep only
        # their statistics once computed, as in the serialized result.
        if benchmark_group.model is None:
            cur_lib.times = times
        cur_lib.repeat_count = len(times)
        cur_lib.speed = sum(times)
        cur_lib.std_dev = summary["std_dev"]
        cur_lib.stat = summary["stat"]
        cur_lib.stat_lo = summary["stat_lo"]
        cur_lib.stat_hi = summary["stat_hi"]
        cur_lib.minimum = summary["min"]
        cur_lib.median = summary["median"]
        cur_lib.mean = summary["mean"]
        cur_lib.p95 = summary["p95"]
        cur_lib.run_values = [summary["stat"]]
        cur_lib.output_ok = name not in mismatched
        cur_target[name] = cur_lib

    baseline_data = cur_target[cur_target.baseline]
    for benchmark_target in benchmark_group.functions:
        cur_lib = cur_target[benchmark_target.library_name]
        if (
            benchmark_group.model is not None
            and benchmark_target.library_name == cur_target.baseline
        ):
            cur_lib.ratio = cur_lib.ratio_lo = cur_lib.ratio_hi = 1.0
            continue
        if benchmark_target.library_name == "ssrjson":
            # Measure on a throwaway copy so that writing a UTF-8 cache here
            # (the write-cache group does exactly that) cannot touch the shared
            # base object other groups build their rings from.
            size = _get_processed_size(
                benchmark_target, spec.make_copy(), benchmark_group.is_dumps
            )
            if cur_lib.stat > 0:
                cur_target.ssrjson_bytes_per_sec = size / (cur_lib.stat / _NS_IN_ONE_S)
        cur_lib.ratio = (
            math.inf if cur_lib.stat == 0 else baseline_data.stat / cur_lib.stat
        )
        # Conservative interval: pair the baseline's low with this library's
        # high and vice versa.
        cur_lib.ratio_lo = (
            baseline_data.stat_lo / cur_lib.stat_hi if cur_lib.stat_hi else 0.0
        )
        cur_lib.ratio_hi = (
            baseline_data.stat_hi / cur_lib.stat_lo if cur_lib.stat_lo else 0.0
        )


def _run_file_benchmark(
    benchmark_groups: list[BenchmarkGroup],
    bench_input: BenchmarkInput,
    process_bytes: int,
    min_iterations: int,
    llc_bytes: int,
    cold_multiple: float,
    index_s: str,
    opts: RunOptions,
):
    print(f"Running benchmark for {bench_input.name}, index group: {index_s}")
    raw_bytes = bench_input.raw_bytes
    cur_result_file = BenchmarkResultPerFile()
    cur_result_file.byte_size = bytes_size = len(raw_bytes)
    parsed = json.loads(raw_bytes)
    kind, str_size, object_is_ascii = _inspect_pyunicode_in_json(parsed)
    assert isinstance(kind, int)
    assert isinstance(str_size, int)
    assert isinstance(object_is_ascii, bool)
    # The decoded document and the parsed object have independent ASCII-ness.
    input_is_ascii = bool(internal.inspect_pyunicode(raw_bytes.decode("utf-8"))[2])
    cur_result_file.pyunicode_size = str_size
    cur_result_file.pyunicode_kind = kind
    cur_result_file.pyunicode_is_ascii = object_is_ascii
    cur_result_file.input_is_ascii = input_is_ascii

    model = benchmark_groups[0].model
    if model is not None:
        cur_result_file.model = model.name
        cur_result_file.coverage = model.coverage
        if opts.verify_output:
            import msgspec

            # A plain dict isn't the expected result for a dataclass, and a
            # projection intentionally leaves some of the source behind.
            try:
                expected = msgspec.convert(parsed, type=model.annotation, strict=True)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{bench_input.name} does not match {model.name}: {exc}"
                ) from exc
            if model.coverage == "custom":
                from .typed_models import covers_input

                cur_result_file.coverage = (
                    "full" if covers_input(parsed, expected) else "partial"
                )
            parsed = expected

    # Equal-bytes budget, floored so that big files still get a usable sample
    # count: canada.json used to be measured 31 times.
    repeat = max(min_iterations, int((process_bytes + bytes_size - 1) // bytes_size))
    ctx = _FileContext(
        raw_bytes=raw_bytes,
        parsed=parsed,
        repeat=repeat,
        warmup=compute_warmup(repeat),
        llc_bytes=llc_bytes,
        cold_multiple=cold_multiple,
        object_is_ascii=object_is_ascii,
        input_is_ascii=input_is_ascii,
    )

    for benchmark_group in benchmark_groups:
        if not benchmark_group.skip_when_ascii or not object_is_ascii:
            _run_benchmark(cur_result_file, ctx, benchmark_group, opts)
            if bench_input.has_twin and not benchmark_group.is_dumps:
                # Its compact twin stands in for it in the loads summary.
                cur_result_file[benchmark_group.group_name].in_summary = False
    return cur_result_file


def is_unix_except_macos():
    system = platform.system()
    return system in ("Linux", "AIX", "FreeBSD")


def _filter_groups(
    benchmark_groups: list[BenchmarkGroup],
    only: str | None,
) -> list[BenchmarkGroup]:
    """Filter benchmark groups by the --only flag.

    Valid values match ``BenchmarkCategory`` members. ``None`` means no filtering.
    """
    if only is None:
        return benchmark_groups
    category = BenchmarkCategory(only)
    return [g for g in benchmark_groups if g.category == category]


def _typed_unavailable() -> str:
    """Older ssrJSON builds can silently ignore type= even with a valid call."""
    from .typed_models import User

    try:
        import msgspec
        import ssrjson

        sample = b'{"name":"probe","groups":[]}'
        expected = User("probe", [])
        if ssrjson.loads(sample, type=User) != expected:
            return "ssrjson.loads ignored type="
        if msgspec.json.Decoder(type=User).decode(sample) != expected:
            return "msgspec could not decode a dataclass"
        if not callable(getattr(msgspec, "convert", None)):
            return "msgspec.convert is unavailable"
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        return str(exc) or type(exc).__name__
    return ""


def _typed_groups(model: "Model", localities: list[Locality]):
    import msgspec
    import ssrjson

    # Both input kinds and localities share a prepared decoder.
    functions = [
        BenchmarkFunction(
            "msgspec", msgspec.json.Decoder(type=model.annotation).decode
        ),
        BenchmarkFunction("ssrjson", ssrjson.loads, type=model.annotation),
    ]
    for locality in localities:
        for kind in (InputKind.STR, InputKind.BYTES):
            yield BenchmarkGroup(
                functions,
                _NAME_TYPED_LOADS,
                f"typed loads {kind.value}",
                BenchmarkCategory.TYPED_LOADS,
                kind,
                locality,
                baseline="msgspec",
                model=model,
            )


def _schedule(
    files: list[pathlib.Path],
    localities: list[Locality],
    only: str | None,
    compact: bool,
    typed_models: dict[str, object],
    include_synthetic: bool,
):
    """Bind each document to its groups before starting any measurements."""
    typed_only = only == _NAME_TYPED_LOADS
    typed = only is None or typed_only
    if typed_models and not typed:
        raise ValueError("--typed-model requires typed loads")
    if typed and (reason := _typed_unavailable()):
        message = (
            f"Typed loads unavailable ({reason}). Install msgspec and an "
            "ssrjson build supporting loads(type=...) (0.0.27 or newer)."
        )
        if typed_only or typed_models:
            raise ValueError(message)
        print(f"{message} Skipping typed loads.")
        typed = False

    regular = (
        [] if typed_only else _filter_groups(_get_benchmark_libraries(localities), only)
    )
    inputs = load_inputs(
        files, compact and (typed or any(not g.is_dumps for g in regular))
    )
    schedule: dict[str, dict[BenchmarkInput, list[BenchmarkGroup]]] = {}

    def add(group: BenchmarkGroup, doc: BenchmarkInput):
        schedule.setdefault(group.index_name, {}).setdefault(doc, []).append(group)

    for group in regular:
        for doc in inputs:
            if group.accepts(doc):
                add(group, doc)

    if not typed:
        return inputs, schedule

    from .typed_models import MODELS, Model, synthetic_inputs

    # Don't apply a projection to an unrelated custom file with the same name.
    bundled = pathlib.Path(_CUR_DIR) / "_files"
    sources = {f.name: f for f in files}
    models = {}
    for name, annotation in typed_models.items():
        if name not in sources:
            raise ValueError(f"No input file for --typed-model {name}")
        models[name] = Model.custom(annotation)
    for doc in inputs:
        if doc.name in MODELS and doc.name not in models:
            original = bundled / doc.name
            if sources[doc.name] == original or doc.raw_bytes == original.read_bytes():
                models[doc.name] = MODELS[doc.name]

    if include_synthetic:
        for name, raw, model in synthetic_inputs():
            if name in sources:
                raise ValueError(f"Synthetic input conflicts with {name}")
            models[name] = model
            inputs.append(BenchmarkInput(name, raw))

    typed_inputs = []
    for doc in inputs:
        model = models.get(doc.compact_of or doc.name)
        if model is None:
            if not doc.compact_of:
                print(
                    f"Skipping typed loads for {doc.name}: no model. Use --typed-model."
                )
            continue
        typed_inputs.append(doc)
        try:
            for group in _typed_groups(model, localities):
                add(group, doc)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid model for {doc.name}: {exc}") from exc
    if typed_only and not typed_inputs:
        raise ValueError("No typed workloads. Use --typed-model FILE=MODULE:ATTRIBUTE.")
    return typed_inputs if typed_only else inputs, schedule


def run_benchmark(
    files: list[pathlib.Path],
    process_bytes: int,
    only: str | None = None,
    localities: list[Locality] | None = None,
    min_iterations: int = DEFAULT_MIN_ITERATIONS,
    cold_multiple: float = DEFAULT_COLD_MULTIPLE,
    llc_bytes: int | None = None,
    opts: RunOptions | None = None,
    pin_core: int | None = None,
    pin: bool = True,
    output_path: str | None = None,
    compact: bool = True,
    typed_models: dict[str, object] | None = None,
    include_synthetic: bool = False,
) -> tuple[BenchmarkFinalResult, str]:
    """Run benchmarks and return (result, filename).

    typed_models maps source filenames to Python type objects or aliases.
    include_synthetic adds the three built-in typed-only examples.
    """
    if localities is None:
        localities = [Locality.HOT, Locality.COLD]
    if opts is None:
        opts = RunOptions()
    if llc_bytes:
        llc_source = "user-specified"
    else:
        llc_bytes, llc_source = get_llc_bytes()

    # Pin before anything is measured. On a hybrid CPU an unpinned process can
    # be scheduled onto an efficiency core, or migrate mid-run, which changes
    # the answer rather than just adding noise.
    pinned_core: int | None = None
    pin_note = "disabled"
    if pin:
        candidate = pin_core if pin_core is not None else choose_pin_core()[0]
        if candidate is None:
            pin_note = "unavailable on this platform"
        elif apply_pin(candidate):
            pinned_core, pin_note = candidate, "ok"
        else:
            pin_note = "failed"
        if pinned_core is None:
            print(
                f"warning: could not pin to a CPU core ({pin_note}); "
                "results will be less reproducible"
            )

    # Run ssrJSON in its shipping configuration: the release wheel writes the
    # UTF-8 cache by default, and so do orjson, msgspec and pydantic_core --
    # which have no switch at all. Pinning the global to True is what makes the
    # default groups a like-for-like comparison. The one group that needs the
    # cache write off asks for it explicitly.
    ssrjson_available = _lib_available("ssrjson")
    old_write_cache_status = None
    if ssrjson_available:
        import ssrjson

        old_write_cache_status = ssrjson.get_current_features()["write_utf8_cache"]
        ssrjson.write_utf8_cache(True)

    try:
        file = output_path or _get_real_output_file_name(only)

        result = BenchmarkFinalResult()
        result.results = {}

        inputs, schedule = _schedule(
            files, localities, only, compact, typed_models or {}, include_synthetic
        )

        result.filenames = [i.name for i in inputs]
        result.processbytesgb = process_bytes / 1024 / 1024 / 1024
        result.locality_modes = [loc.value for loc in localities]
        result.min_iterations = min_iterations
        result.cold_multiple = cold_multiple
        result.llc_bytes = llc_bytes
        result.llc_source = llc_source
        result.statistic = opts.statistic
        result.rounds = opts.rounds
        spin_up()
        result.system_info = _collect_system_info(
            pinned_core, pin_note, typed_only=only == _NAME_TYPED_LOADS
        )
        opts.timer_resolution_ns = result.system_info.timer_resolution_ns

        # Ordered category names per index group, so the report can lay out
        # subplots without needing to rebuild the group registry.
        for index_s, by_input in schedule.items():
            result.categories[index_s] = list(
                dict.fromkeys(
                    g.group_name for groups in by_input.values() for g in groups
                )
            )
            result.results[index_s] = {}
            for bench_input, groups in by_input.items():
                result.results[index_s][bench_input.name] = _run_file_benchmark(
                    groups,
                    bench_input,
                    process_bytes,
                    min_iterations,
                    llc_bytes,
                    cold_multiple,
                    index_s,
                    opts,
                )
        output_result = result.dumps()

        if os.path.exists(file):
            os.remove(file)

        with open(file, "w", encoding="utf-8") as f:
            f.write(output_result)
        return result, file
    finally:
        if ssrjson_available and old_write_cache_status is not None:
            import ssrjson

            ssrjson.write_utf8_cache(old_write_cache_status)


def parse_file_result(j: dict) -> BenchmarkFinalResult:
    return BenchmarkFinalResult.parse(j)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def merge_run_results(results: list[BenchmarkFinalResult]) -> BenchmarkFinalResult:
    """Combine independent process runs into one result.

    Each library's numbers become the median across runs and its error bars
    the observed run-to-run range. That range is the honest measure of
    reproducibility: the within-run spread cannot see binary/heap layout,
    which is fixed for a process's lifetime and shifts between processes.

    Ratios come from each run's own baseline-to-library ratio, since the two were
    interleaved in one process: pairing the baseline's fastest run with another
    library's slowest would count a whole-process slowdown twice.
    """
    if not results:
        raise ValueError("no run results to merge")
    merged = results[0]
    merged.runs = len(results)

    for index_name, files_dict in merged.results.items():
        for filename, file_result in files_dict.items():
            run_files = [
                r.results[index_name][filename]
                for r in results
                if filename in r.results.get(index_name, {})
            ]
            for group_name, target in file_result.targets.items():
                run_targets = [
                    f.targets[group_name] for f in run_files if group_name in f.targets
                ]
                if any(t.baseline != target.baseline for t in run_targets) or any(
                    (f.model, f.coverage) != (file_result.model, file_result.coverage)
                    for f in run_files
                ):
                    raise ValueError(
                        f"Incompatible baseline or model for {filename} [{group_name}]"
                    )
                for lib_name, lib_result in target.lib_results.items():
                    # entries[0] is lib_result itself (merged is run 0), so
                    # every list is built before lib_result is overwritten.
                    entries = [t[lib_name] for t in run_targets if lib_name in t]
                    values = [e.stat for e in entries]
                    ratios = [e.ratio for e in entries]
                    lib_result.run_values = values
                    lib_result.stat = _median(values)
                    lib_result.stat_lo, lib_result.stat_hi = min(values), max(values)
                    lib_result.ratio = _median(ratios)
                    lib_result.ratio_lo, lib_result.ratio_hi = min(ratios), max(ratios)
                    for attr in ("minimum", "median", "mean", "p95"):
                        setattr(
                            lib_result,
                            attr,
                            _median([getattr(e, attr) for e in entries]),
                        )
                    lib_result.output_ok = all(e.output_ok for e in entries)

                # The throughput was run 0's bytes over run 0's time.
                ssr = target.lib_results.get("ssrjson")
                if ssr and ssr.stat:
                    target.ssrjson_bytes_per_sec *= ssr.run_values[0] / ssr.stat
    return merged
