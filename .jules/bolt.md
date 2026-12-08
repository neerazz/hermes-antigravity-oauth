## 2024-10-15 - [Pathlib vs OS Path]
**Learning:** `Path(path).is_file()` is significantly slower than `os.path.isfile(path)` because of the object instantiation overhead. For functions called frequently with string inputs during path scanning, checking `isinstance(path, Path)` and falling back to `os.path.isfile(path)` yields a ~4x speedup.
**Action:** Always prefer `os.path` functions for hot path file checks unless object-oriented path manipulation is required.

## 2024-10-15 - Unnecessary Spin Loop in stream reading
**Learning:** `subprocess.Popen.stdout.readline()` on a blocking pipe automatically blocks until a full line is received or EOF is reached. A spin loop checking `proc.poll()` with `time.sleep()` when `readline()` returns empty actually artificially delays EOF detection, because an empty string already exclusively indicates EOF on a blocking stream.
**Action:** Remove `time.sleep` and `proc.poll()` checks after `readline()`; just break when `readline()` returns an empty string.


## 2024-11-11 - Optimize string budget limit calculation
**Learning:** Repeatedly stringifying and encoding an entire context window within a loop to check if it fits within max character / byte prompt budget leads to an O(N^2) operation. When handling 150K char windows, this takes over 50 seconds to complete in high-turn chats.
**Action:** Avoid full string rebuilds in tight budget-checking loops. Incrementally update running counts using the deltas (`new_length - old_length`) when performing search-and-replace truncations. This reduces complexity from O(N^2) to O(N).
