"""Split a test run into duration-balanced groups of whole test files, and record per-file times.

CI runs each large test directory (tests/unit, tests/integration) on several runners at once:
each runner passes ``--file-group=I/N`` and keeps only the test files assigned to group I of N.
Whole files are assigned, never single tests, so each file's module-level setup and Firedrake
kernels are built on one runner only.

Within a runner, pytest-xdist keeps a file's tests on one worker (``--dist loadfile``, or
``--dist loadgroup`` with ``--spread-files-over=SECONDS``, which also groups by file but spreads
the functions of files that take longer than SECONDS over the workers; see xdist_group_name).

Files are assigned by the longest-processing-time rule: in order of decreasing recorded duration,
each file goes to the group with the smallest total so far. The recorded durations live in
``tests/test_durations.json`` (test file path -> seconds). A file missing from that table (a new
test file) is weighted by the median recorded duration, so it still runs in exactly one group.
Every runner computes the same assignment from the same collected files, so each test runs once.

Refreshing the table: run pytest with ``--file-durations=PATH`` (CI does, and uploads the files as
artifacts), then merge the per-run files, keeping the larger time of each file:

    python tests/file_groups.py merge run1.json run2.json ... > tests/test_durations.json

The hooks that call these functions are in tests/conftest.py.
"""
import functools
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Recorded per-file durations (seconds), keyed by the file part of the pytest node id.
DURATIONS_PATH = Path(__file__).with_name('test_durations.json')


def parse_file_group(spec):
    """Parse a ``--file-group`` value ``I/N`` into the 1-based group index I and group count N.

    Raises:
        ValueError: if the value is not of the form I/N with 1 <= I <= N.
    """
    try:
        index_text, count_text = spec.split('/')
        index, count = int(index_text), int(count_text)
    except ValueError:
        raise ValueError(f"--file-group must look like I/N (for example 2/3), got {spec!r}") from None
    if not 1 <= index <= count:
        raise ValueError(f"--file-group {spec!r}: need 1 <= I <= N")
    return index, count


def load_durations(path=DURATIONS_PATH):
    """Recorded per-file durations in seconds, or an empty dict if the table does not exist."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open() as fh:
        return {name: float(seconds) for name, seconds in json.load(fh).items()}


@functools.lru_cache(maxsize=1)
def load_durations_cached():
    """The recorded durations, read from tests/test_durations.json once per process.

    For hooks called once per test; callers must not modify the returned dict.
    """
    return load_durations()


def assign_file_groups(files, durations, count):
    """Assign each test file to one of ``count`` groups (0-based) with balanced total durations.

    Args:
        files: test file paths, as in pytest node ids (``tests/unit/test_x.py``).
        durations: recorded seconds per file; files missing from it get the median recorded time
            (or 1 s if nothing is recorded for any of ``files``).
        count: the number of groups.

    Returns:
        A dict mapping each file to its group index in ``range(count)``. The result depends only on
        the arguments (ties are broken by file name and group index), so every runner agrees.
    """
    files = sorted(set(files))
    known = [durations[name] for name in files if name in durations]
    default = statistics.median(known) if known else 1.0
    weight = {name: durations.get(name, default) for name in files}

    loads = [0.0] * count
    groups = {}
    # Longest first, each to the currently lightest group: within 4/3 of the optimal longest group.
    for name in sorted(files, key=lambda name: (-weight[name], name)):
        group = min(range(count), key=lambda i: (loads[i], i))
        groups[name] = group
        loads[group] += weight[name]
    return groups


def node_file(nodeid):
    """The test file part of a pytest node id (``tests/unit/test_x.py::test_y[a]`` -> the path)."""
    return nodeid.split('::', 1)[0]


def xdist_group_name(nodeid, durations, spread_over):
    """The pytest-xdist group of a test under ``--dist loadgroup`` (one group runs on one worker).

    A test normally belongs to its file's group, as with ``--dist loadfile``. A file whose
    recorded duration exceeds ``spread_over`` seconds is instead grouped per test function (all
    parametrizations of a function stay together), so its functions run on several workers: a
    long file would otherwise set a floor under its runner's time.

    Args:
        nodeid: the test's pytest node id.
        durations: recorded seconds per test file.
        spread_over: the duration above which a file is spread, or None to never spread.
    """
    path = node_file(nodeid)
    if spread_over is None or durations.get(path, 0.0) <= spread_over:
        return path
    # 'tests/x.py::test_f[a-b]' -> 'tests/x.py::test_f' (a class test keeps 'Class::method').
    return nodeid.split('[', 1)[0]


class FileDurationRecorder:
    """Sum the setup, call and teardown times of every test report per test file.

    Under pytest-xdist the controller receives every worker's reports, so the totals cover the
    whole run; they are the time spent in tests, which excludes collection and worker start-up.
    """

    def __init__(self):
        """Start with no recorded time."""
        self.seconds = defaultdict(float)

    def add(self, report):
        """Add the duration of one test report (one phase of one test) to its file's total."""
        self.seconds[node_file(report.nodeid)] += report.duration

    def write(self, path):
        """Write the totals as JSON (file path -> seconds, rounded to 0.1 s), longest first."""
        ordered = dict(sorted(self.seconds.items(), key=lambda item: (-item[1], item[0])))
        Path(path).write_text(json.dumps({name: round(seconds, 1) for name, seconds in ordered.items()},
                                         indent=1) + '\n')

    def summary_lines(self):
        """One line per file, longest first, for the terminal summary."""
        ordered = sorted(self.seconds.items(), key=lambda item: (-item[1], item[0]))
        return [f"{seconds:9.1f}s  {name}" for name, seconds in ordered]


def merge_duration_files(paths):
    """Merge per-run duration files, keeping the largest time of each file across runs.

    The largest time is kept because CI should be balanced for its slowest case (a runner that
    starts without a kernel cache), not for the fastest one.
    """
    merged = {}
    for path in paths:
        with open(path) as fh:
            for name, seconds in json.load(fh).items():
                merged[name] = max(merged.get(name, 0.0), float(seconds))
    return dict(sorted(merged.items()))


def main(argv):
    """Command line: ``merge FILE...`` prints the merged table; ``show N [PATH...]`` prints groups."""
    if len(argv) >= 2 and argv[0] == 'merge':
        json.dump(merge_duration_files(argv[1:]), sys.stdout, indent=1)
        sys.stdout.write('\n')
        return 0
    if len(argv) >= 2 and argv[0] == 'show':
        # Preview a split: the groups of the recorded files under the given path prefixes.
        count = int(argv[1])
        durations = load_durations()
        prefixes = argv[2:] or ['tests/']
        files = [name for name in durations if any(name.startswith(prefix) for prefix in prefixes)]
        groups = assign_file_groups(files, durations, count)
        for group in range(count):
            members = sorted((name for name in files if groups[name] == group),
                             key=lambda name: -durations[name])
            total = sum(durations[name] for name in members)
            print(f"group {group + 1}/{count}: {total:.0f}s in {len(members)} files")
            for name in members:
                print(f"  {durations[name]:9.1f}s  {name}")
        return 0
    print(__doc__)
    print("usage: python tests/file_groups.py merge FILE... | show N [PATH_PREFIX...]")
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
