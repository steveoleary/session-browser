"""What this package asks of Windows itself: about processes.

Signal 0 is how macOS and Linux ask whether a process is running, and on
Windows it is worse than missing: ``os.kill(pid, 0)`` there sends CTRL_C_EVENT,
whose value is 0, to the console instead of asking anything. So the question is
put to the documented Win32 call, through ctypes, with no dependency and no
subprocess.

Imported only on Windows, and only by a command that asks: ctypes is a few
milliseconds of import, and most commands ask nothing here.

Every function's argtypes and restype are declared before it is called. A
Windows handle is pointer-sized, ctypes' default return type is a 32-bit int,
and an undeclared call truncates one silently.
"""

from __future__ import annotations

import contextlib
import ctypes
from collections.abc import Iterator
from ctypes import POINTER, byref, c_int32, c_uint32, c_void_p
from functools import lru_cache

_ACCESS_DENIED = 5
_STILL_ACTIVE = 259

_QUERY_LIMITED_INFORMATION = 0x1000

# FILETIME counts 100 ns from 1601.
_FILETIME_EPOCH = 11_644_473_600


def _declare(dll, name: str, restype, *argtypes) -> None:
    function = getattr(dll, name)
    function.argtypes = argtypes
    function.restype = restype


@lru_cache(maxsize=1)
def _kernel32():
    # A WinDLL of our own, not ctypes.windll's shared one: argtypes are set on
    # the function object, and another library's would be overwritten.
    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    _declare(dll, "OpenProcess", c_void_p, c_uint32, c_int32, c_uint32)
    _declare(dll, "CloseHandle", c_int32, c_void_p)
    _declare(dll, "GetExitCodeProcess", c_int32, c_void_p, POINTER(c_uint32))
    _declare(dll, "GetProcessTimes", c_int32, c_void_p, *[POINTER(c_uint32 * 2)] * 4)
    return dll


# -- Processes ----------------------------------------------------------------


@contextlib.contextmanager
def _opened(pid: int, access: int) -> Iterator[int | None]:
    """A handle on *pid* with *access*, or None when it cannot be had."""
    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(access, False, pid) if 0 < pid < 2**32 else None
    try:
        yield handle
    finally:
        if handle:
            kernel32.CloseHandle(handle)


def pid_running(pid: int, begun_by: float | None = None) -> bool:
    """Whether *pid* is a running process: :func:`discovery.pid_running` here.

    *begun_by*, in epoch seconds, is when whoever recorded the pid did so. A
    process that started after that is another one under a reused number, and
    does not count. Windows gives a freed number out again soon, where macOS
    counts on through 99,999 first, so a file a crash left behind would
    otherwise come to name somebody else's process. A minute of slack allows
    for the clock being set.
    """
    with _opened(pid, _QUERY_LIMITED_INFORMATION) as handle:
        if not handle:
            # Refused is an answer: there is a process, and it is not ours to
            # open. Anything else means there is none by that number.
            return 0 < pid < 2**32 and ctypes.get_last_error() == _ACCESS_DENIED
        # A process that has exited still opens while anything holds a handle
        # on it, so the exit code is what says it is running.
        code = c_uint32()
        if (
            _kernel32().GetExitCodeProcess(handle, byref(code))
            and code.value != _STILL_ACTIVE
        ):
            return False
        started = _started(handle)
    return begun_by is None or started is None or started <= begun_by + 60


def _started(handle: int) -> float | None:
    """When a process began, in epoch seconds, or None if it will not say."""
    created, *rest = [(c_uint32 * 2)() for _ in range(4)]
    if not _kernel32().GetProcessTimes(
        handle, byref(created), *(byref(other) for other in rest)
    ):
        return None
    low, high = created
    return ((high << 32) | low) / 10_000_000 - _FILETIME_EPOCH
