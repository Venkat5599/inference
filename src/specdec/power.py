"""Opt out of Windows power throttling."""

from __future__ import annotations

import sys


def disable_power_throttling() -> bool:
    """Ask Windows to run this process at full speed. Does nothing on other systems.

    Windows may put a process without a visible window in "efficiency mode": slow cores at a
    low clock. Launching a GPU operation is CPU work, so on the laptop this was written on
    each launch then took about 90 us instead of 12 us, which dominates decoding time.
    """
    if sys.platform != "win32":
        return False

    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = (
            ("version", wintypes.ULONG),
            ("control_mask", wintypes.ULONG),
            ("state_mask", wintypes.ULONG),
        )

    process_power_throttling = 4  # PROCESS_INFORMATION_CLASS
    execution_speed = 1  # Take control of this setting, and leave it switched off.
    state = PowerThrottlingState(1, execution_speed, 0)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    return bool(
        kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            process_power_throttling,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
    )
