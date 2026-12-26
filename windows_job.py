"""Make the lifetime of a Windows child process tree match its owner's handle."""

import ctypes as c
import subprocess
from contextlib import contextmanager
from ctypes import wintypes as w

kernel = c.WinDLL("kernel32", use_last_error=True)
kernel.CreateJobObjectW.restype = w.HANDLE
kernel.SetInformationJobObject.argtypes = [w.HANDLE, w.DWORD, c.c_void_p, w.DWORD]
kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
kernel.CloseHandle.argtypes = [w.HANDLE]
resume = c.WinDLL("ntdll").NtResumeProcess
resume.argtypes = [w.HANDLE]


class Limits(c.Structure):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, including IO_COUNTERS.
    _fields_ = [
        ("times", c.c_longlong * 2),
        ("flags", w.DWORD),
        ("working_sets", c.c_size_t * 2),
        ("active_limit", w.DWORD),
        ("affinity", c.c_size_t),
        ("priority", w.DWORD),
        ("scheduling", w.DWORD),
        ("io", c.c_ulonglong * 6),
        ("memory", c.c_size_t * 4),
    ]


@contextmanager
def job_process(cmd, **kwargs):
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    proc = None
    try:
        limits = Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        proc = subprocess.Popen(cmd, creationflags=0x4 | subprocess.CREATE_NO_WINDOW, **kwargs)
        if not kernel.AssignProcessToJobObject(job, int(proc._handle)):
            raise c.WinError(c.get_last_error())
        if resume(int(proc._handle)) != 0:
            raise OSError("Could not resume child process")
        yield proc
    finally:
        kernel.CloseHandle(job)
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=15)
            # Release pipes only after the job is gone. Closing a pipe before termination
            # can block behind the reader thread launched by communicate(timeout=...).
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None and not pipe.closed:
                    pipe.close()
