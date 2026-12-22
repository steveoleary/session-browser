"""What this package asks of Windows itself: processes, the files they have
open, and the clipboard.

macOS and Linux answer the same questions with signal 0, ``sysctl``, ``/proc``,
``lsof`` and ``pbcopy``. None of those exist on Windows, and the first of them
is worse than missing: ``os.kill(pid, 0)`` there sends CTRL_C_EVENT, whose value
is 0, to the console instead of asking about a process. So each question is put
to the Win32 call for it, through ctypes, with no dependency and no subprocess.

Imported only on Windows, and only by a command that asks: ctypes is a few
milliseconds of import, and most commands ask nothing here. What cannot be read
is None or an OSError, never a guess, and the callers take either as marking
nothing.

Two rules keep the calls themselves honest:

- every function's argtypes and restype are declared before it is called. A
  Windows handle is pointer-sized, ctypes' default return type is a 32-bit int,
  and an undeclared call truncates one silently;
- the structures use fixed-width types, not ctypes.wintypes, whose DWORD is 8
  bytes off Windows. Their layouts can then be checked by a test on any 64-bit
  machine, which is where this module was written.
"""

from __future__ import annotations

import contextlib
import ctypes
import re
import time
from collections.abc import Collection, Iterator, Sequence
from ctypes import POINTER, byref, c_int32, c_size_t, c_uint16, c_uint32, c_void_p
from functools import lru_cache

_ACCESS_DENIED = 5
_NO_MORE_FILES = 18
_MORE_DATA = 234
_STILL_ACTIVE = 259
_SNAP_PROCESSES = 0x2
_INVALID_HANDLE = c_void_p(-1).value
_MAX_PATH = 260

_QUERY_LIMITED_INFORMATION = 0x1000
_VM_READ = 0x0010

# NtQueryInformationProcess classes. The command line one is from Windows 8.1
# and not in Microsoft's list, but psutil relies on it; it needs no more access
# than the handle asks for, which is why the command line is not read out of
# the process's memory the way older tools do it.
_BASIC_INFORMATION = 0
_COMMAND_LINE_INFORMATION = 60
# "No such question", which a sandbox or a very old Windows may answer.
_UNSUPPORTED = frozenset({0xC0000002, 0xC0000003})
# "Your buffer is too small", in the three spellings NT has for it.
_TOO_SMALL = frozenset({0xC0000004, 0xC0000023, 0x80000005})

# FILETIME counts 100 ns from 1601.
_FILETIME_EPOCH = 11_644_473_600


class _ProcessEntry(ctypes.Structure):
    """PROCESSENTRY32W."""

    _fields_ = (
        ("dwSize", c_uint32),
        ("cntUsage", c_uint32),
        ("th32ProcessID", c_uint32),
        ("th32DefaultHeapID", c_size_t),
        ("th32ModuleID", c_uint32),
        ("cntThreads", c_uint32),
        ("th32ParentProcessID", c_uint32),
        ("pcPriClassBase", c_int32),
        ("dwFlags", c_uint32),
        ("szExeFile", c_uint16 * _MAX_PATH),
    )


class _UnicodeString(ctypes.Structure):
    """UNICODE_STRING: a length in bytes, not characters, and no terminator."""

    _fields_ = (
        ("Length", c_uint16),
        ("MaximumLength", c_uint16),
        ("Buffer", c_void_p),
    )


class _BasicInformation(ctypes.Structure):
    """PROCESS_BASIC_INFORMATION."""

    _fields_ = (
        ("ExitStatus", c_void_p),
        ("PebBaseAddress", c_void_p),
        ("AffinityMask", c_void_p),
        ("BasePriority", c_void_p),
        ("UniqueProcessId", c_void_p),
        ("InheritedFromUniqueProcessId", c_void_p),
    )


# Where a 64-bit process keeps its working directory: the PEB's pointer to the
# process parameters, and the current directory's path inside those. Microsoft
# documents the first, but not the second: in its RTL_USER_PROCESS_PARAMETERS
# that is a reserved field, ahead of an ImagePathName at 0x60. The offset is
# the one psutil's declaration of the structure comes to (its ntextapi.h, read
# 2026-12-22).
_PEB_PARAMETERS = 0x20
_PARAMETERS_CURRENT_DIRECTORY = 0x38


class _HoldingProcess(ctypes.Structure):
    """RM_PROCESS_INFO, of which only the pid is read."""

    _fields_ = (
        ("dwProcessId", c_uint32),
        ("ProcessStartTime", c_uint32 * 2),
        ("strAppName", c_uint16 * 256),
        ("strServiceShortName", c_uint16 * 64),
        ("ApplicationType", c_int32),
        ("AppStatus", c_uint32),
        ("TSSessionId", c_uint32),
        ("bRestartable", c_int32),
    )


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
    _declare(dll, "IsWow64Process", c_int32, c_void_p, POINTER(c_int32))
    _declare(dll, "CreateToolhelp32Snapshot", c_void_p, c_uint32, c_uint32)
    _declare(dll, "Process32FirstW", c_int32, c_void_p, POINTER(_ProcessEntry))
    _declare(dll, "Process32NextW", c_int32, c_void_p, POINTER(_ProcessEntry))
    _declare(
        dll,
        "ReadProcessMemory",
        c_int32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
    )
    _declare(dll, "LocalFree", c_void_p, c_void_p)
    _declare(dll, "GlobalAlloc", c_void_p, c_uint32, c_size_t)
    _declare(dll, "GlobalFree", c_void_p, c_void_p)
    _declare(dll, "GlobalLock", c_void_p, c_void_p)
    _declare(dll, "GlobalUnlock", c_int32, c_void_p)
    return dll


@lru_cache(maxsize=1)
def _ntdll():
    dll = ctypes.WinDLL("ntdll")
    _declare(
        dll,
        "NtQueryInformationProcess",
        c_int32,
        c_void_p,
        c_int32,
        c_void_p,
        c_uint32,
        POINTER(c_uint32),
    )
    return dll


@lru_cache(maxsize=1)
def _shell32():
    dll = ctypes.WinDLL("shell32", use_last_error=True)
    _declare(
        dll,
        "CommandLineToArgvW",
        POINTER(ctypes.c_wchar_p),
        ctypes.c_wchar_p,
        POINTER(c_int32),
    )
    return dll


@lru_cache(maxsize=1)
def _restart_manager():
    dll = ctypes.WinDLL("rstrtmgr")
    _declare(
        dll,
        "RmStartSession",
        c_uint32,
        POINTER(c_uint32),
        c_uint32,
        ctypes.c_wchar_p,
    )
    _declare(
        dll,
        "RmRegisterResources",
        c_uint32,
        c_uint32,
        c_uint32,
        POINTER(ctypes.c_wchar_p),
        c_uint32,
        c_void_p,
        c_uint32,
        c_void_p,
    )
    _declare(
        dll,
        "RmGetList",
        c_uint32,
        c_uint32,
        POINTER(c_uint32),
        POINTER(c_uint32),
        POINTER(_HoldingProcess),
        POINTER(c_uint32),
    )
    _declare(dll, "RmEndSession", c_uint32, c_uint32)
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


def processes(wanted: Collection[str]) -> list[tuple[int, list[str]]]:
    """(pid, arguments) of every process whose program is one of *wanted*.

    The first of them is the program's own file, whatever it was started as:
    that is up to whoever started it, and one with a space in its path and no
    quotes round it is cut at the space.

    One this user may not look into is listed under its program's name alone:
    that it is running is known, and what it was told to do is not. That is
    another user's, or the system's, and so are the sessions it has open. A
    process run as administrator says what it was told, and not where it runs
    (of 247 on one machine, 148 of the system's and 11 of the user's own,
    2026-12-22). Raises OSError when the process table cannot be read at all.
    """
    found = []
    for pid, _parent, exe in _process_table():
        if program_name(exe) in wanted:
            found.append((pid, [exe, *_arguments(pid)[1:]]))
    return found


def processes_below(
    root: int, wanted: Collection[str]
) -> Iterator[tuple[int, list[str]]]:
    """:func:`processes`, of those that *root* started, or that they did,
    nearest first."""
    children: dict[int, list[tuple[int, str]]] = {}
    for pid, parent, exe in _process_table():
        children.setdefault(parent, []).append((pid, exe))
    below, seen = [root], {root}
    for started_by in below:  # which grows as it is read
        begun = _began(started_by)
        for pid, exe in children.get(started_by, ()):
            if pid in seen:
                continue  # the idle process is its own parent
            # A process keeps the number of the one that started it when that
            # has ended, and Windows gives the number out again.
            if begun is not None and (_began(pid) or begun) < begun:
                continue
            seen.add(pid)
            below.append(pid)
            if program_name(exe) in wanted:
                yield pid, [exe, *_arguments(pid)[1:]]


def program_name(path: str) -> str:
    """The bare name a program is known by: its file's, lowercased, less the
    extension a program has on Windows and nowhere else, as
    :func:`live.bare_name` has it."""
    from .live import bare_name

    name = re.split(r"[\\/]", path)[-1].lower()
    for extension in (".exe", ".cmd", ".bat", ".ps1"):
        name = name.removesuffix(extension)
    return bare_name(name)


def _process_table() -> Iterator[tuple[int, int, str]]:
    """(pid, parent's pid, program's file name) of every process."""
    kernel32 = _kernel32()
    snapshot = kernel32.CreateToolhelp32Snapshot(_SNAP_PROCESSES, 0)
    if snapshot in (None, _INVALID_HANDLE):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = _ProcessEntry(dwSize=ctypes.sizeof(_ProcessEntry))
        more = kernel32.Process32FirstW(snapshot, byref(entry))
        while more:
            raw = bytes(entry.szExeFile).decode("utf-16-le", "replace")
            name = raw.partition("\0")[0]
            yield entry.th32ProcessID, entry.th32ParentProcessID, name
            more = kernel32.Process32NextW(snapshot, byref(entry))
        # The walk ends by failing, and only this failure is the end. Any
        # other leaves a table cut short, and an agent missing from that would
        # be reported as not running.
        if (error := ctypes.get_last_error()) != _NO_MORE_FILES:
            raise ctypes.WinError(error)
    finally:
        kernel32.CloseHandle(snapshot)


def _arguments(pid: int) -> list[str]:
    """The arguments of *pid*, split as it splits them itself, or []."""
    with _opened(pid, _QUERY_LIMITED_INFORMATION) as handle:
        line = _command_line(handle) if handle else ""
    if not line:
        return []  # CommandLineToArgvW answers "" with THIS program's path
    count = c_int32()
    argv = _shell32().CommandLineToArgvW(line, byref(count))
    if not argv:
        return []
    try:
        return [argv[i] or "" for i in range(count.value)]
    finally:
        _kernel32().LocalFree(ctypes.cast(argv, c_void_p))


def _command_line(handle: int) -> str:
    query = _ntdll().NtQueryInformationProcess
    size = c_uint32(4096)
    for _ in range(4):  # a second pass at most, unless the line itself grows
        buffer = ctypes.create_string_buffer(size.value)
        status = query(
            handle, _COMMAND_LINE_INFORMATION, buffer, len(buffer), byref(size)
        )
        if status & 0xFFFFFFFF in _TOO_SMALL and size.value > len(buffer):
            continue
        if status & 0xFFFFFFFF in _UNSUPPORTED:
            # Then it goes for every process, and an agent running under node
            # would be reported as not running.
            raise OSError("this Windows does not say what a process was told")
        if status != 0:
            return ""
        # The string's own characters follow its header in the same buffer.
        text = _UnicodeString.from_buffer(buffer)
        if not text.Buffer:
            return ""
        raw = ctypes.string_at(text.Buffer, text.Length)
        return raw.decode("utf-16-le", "surrogatepass")
    return ""


def _started(handle: int) -> float | None:
    """When a process began, in epoch seconds, or None if it will not say."""
    created, *rest = [(c_uint32 * 2)() for _ in range(4)]
    if not _kernel32().GetProcessTimes(
        handle, byref(created), *(byref(other) for other in rest)
    ):
        return None
    low, high = created
    return ((high << 32) | low) / 10_000_000 - _FILETIME_EPOCH


def _began(pid: int) -> float | None:
    with _opened(pid, _QUERY_LIMITED_INFORMATION) as handle:
        return _started(handle) if handle else None


def process_place(pid: int) -> tuple[str, float] | None:
    """(working directory, start time in epoch seconds) of *pid*, or None.

    Windows has no call that names another process's directory, so it is read
    from where that process keeps it. Read only: nothing is written to it, and
    a process this user may not read, or a 32-bit one, whose directory is kept
    elsewhere, is None. Were the layout ever to change, what came back would be
    a string that matches no session's directory, which marks nothing.
    """
    if ctypes.sizeof(c_void_p) != 8:
        return None
    with _opened(pid, _QUERY_LIMITED_INFORMATION | _VM_READ) as handle:
        if not handle:
            return None
        narrow = c_int32()
        if not _kernel32().IsWow64Process(handle, byref(narrow)) or narrow.value:
            return None
        info = _BasicInformation()
        if _ntdll().NtQueryInformationProcess(
            handle, _BASIC_INFORMATION, byref(info), ctypes.sizeof(info), None
        ):
            return None
        started = _started(handle)
        parameters = _read(handle, info.PebBaseAddress, _PEB_PARAMETERS, c_void_p)
        if started is None or parameters is None:
            return None
        path = _read(
            handle, parameters.value, _PARAMETERS_CURRENT_DIRECTORY, _UnicodeString
        )
        if path is None or not path.Length:
            return None
        text = _read(handle, path.Buffer, 0, ctypes.c_char * path.Length)
        if text is None:
            return None
        return text.raw.decode("utf-16-le", "replace"), started


def _read(handle: int, base: int | None, offset: int, kind):
    """A *kind* copied out of another process's memory, or None."""
    if not base:
        return None
    value, got = kind(), c_size_t()
    ok = _kernel32().ReadProcessMemory(
        handle, base + offset, byref(value), ctypes.sizeof(value), byref(got)
    )
    return value if ok and got.value == ctypes.sizeof(value) else None


# -- Open files ---------------------------------------------------------------


def open_files(paths: Sequence[str], pids: Collection[int]) -> set[str]:
    """Which of *paths* one of *pids* has open. Raises OSError if unsaid.

    What lsof is asked elsewhere, the other way round: no call lists a
    process's files, but the Restart Manager, which installers ask what is in
    their way, says who has any of a list of files open. It only looks.

    So the whole list is one question, and only a yes is narrowed down. Give
    the likeliest paths first. A yes costs about 20 ms and a no 4, plus 0.1 a
    file (measured 2026-12-22), which is why a short list is asked one by one
    and a long one is not cut in half.
    """
    if not paths or _holders(paths).isdisjoint(pids):
        return set()
    if len(paths) <= 8:
        return {p for p in paths if not _holders([p]).isdisjoint(pids)}
    cut = max(8, len(paths) // 4)
    return open_files(paths[:cut], pids) | open_files(paths[cut:], pids)


def _holders(paths: Sequence[str]) -> set[int]:
    """The pids that have any of *paths* open."""
    manager = _restart_manager()

    def ask(name: str, *arguments) -> None:
        if error := getattr(manager, name)(*arguments):
            raise OSError(f"{name} failed with {error}")

    session = c_uint32()
    ask("RmStartSession", byref(session), 0, ctypes.create_unicode_buffer(33))
    try:
        names = (ctypes.c_wchar_p * len(paths))(*paths)
        ask("RmRegisterResources", session, len(paths), names, 0, None, 0, None)
        room = 16
        for _ in range(4):  # once, unless more processes than that have one
            needed, count, why = c_uint32(), c_uint32(room), c_uint32()
            found = (_HoldingProcess * room)()
            error = manager.RmGetList(
                session, byref(needed), byref(count), found, byref(why)
            )
            if error == 0:
                return {holder.dwProcessId for holder in found[: count.value]}
            if error != _MORE_DATA:
                break
            room = needed.value + 8
        raise OSError(f"RmGetList failed with {error}")
    finally:
        manager.RmEndSession(session)


# -- Clipboard ----------------------------------------------------------------

_UNICODE_TEXT = 13
_MOVEABLE = 0x2


@lru_cache(maxsize=1)
def _user32():
    dll = ctypes.WinDLL("user32", use_last_error=True)
    _declare(dll, "OpenClipboard", c_int32, c_void_p)
    _declare(dll, "CloseClipboard", c_int32)
    _declare(dll, "EmptyClipboard", c_int32)
    _declare(dll, "SetClipboardData", c_void_p, c_uint32, c_void_p)
    _declare(
        dll,
        "CreateWindowExW",
        c_void_p,
        c_uint32,
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        c_uint32,
        *[c_int32] * 4,
        *[c_void_p] * 4,
    )
    _declare(dll, "DestroyWindow", c_int32, c_void_p)
    return dll


# A fifth of a second. A clipboard history or a remote desktop opens it for an
# instant after every copy, so the second of two in a row can find it taken.
_CLIPBOARD_TRIES = 10


def copy_text(text: str) -> bool:
    """Put *text* on the clipboard. Whether it is there now.

    Not ``clip.exe``, which reads its input in the console's code page: this
    app writes UTF-8, and copies "›" and "×" out of its own screen.
    """
    user32, kernel32 = _user32(), _kernel32()
    data = (text.replace("\r\n", "\n").replace("\n", "\r\n") + "\0").encode(
        "utf-16-le", "surrogatepass"
    )
    # An owner is needed: SetClipboardData fails for a clipboard emptied by
    # nobody. A window of the built-in STATIC class, never shown, is enough.
    owner = user32.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, *[None] * 4)
    if not owner:
        return False
    try:
        for _ in range(_CLIPBOARD_TRIES):
            if user32.OpenClipboard(owner):
                break
            time.sleep(0.02)  # another program has it open this moment
        else:
            return False
        try:
            user32.EmptyClipboard()
            block = kernel32.GlobalAlloc(_MOVEABLE, len(data))
            if not block:
                return False
            address = kernel32.GlobalLock(block)
            if address:
                ctypes.memmove(address, data, len(data))
                kernel32.GlobalUnlock(block)
                if user32.SetClipboardData(_UNICODE_TEXT, block):
                    return True  # the block is the clipboard's now
            kernel32.GlobalFree(block)
            return False
        finally:
            user32.CloseClipboard()
    finally:
        user32.DestroyWindow(owner)
