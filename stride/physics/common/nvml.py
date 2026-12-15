"""
Device memory queries through NVML.

Devito asks for the free device memory on every ``Operator.apply`` by running
``nvidia-smi``, which takes about 0.25 s each time. This module answers the same
queries through NVML (``libnvidia-ml``, the library behind ``nvidia-smi``) in well under
a millisecond.

If NVML is not available (no NVIDIA driver, macOS, AMD) or a query fails, devito's own
``nvidia-smi`` queries are used, as before.

"""

import ctypes
import functools


__all__ = ['device_memory', 'use_nvml_memory_queries']


_MEMORY_KINDS = ('total', 'free', 'used')


class _MemoryInfoV2(ctypes.Structure):
    # nvmlMemory_v2_t: reports driver-reserved memory separately, so `used` matches nvidia-smi
    _fields_ = [('version', ctypes.c_uint),
                ('total', ctypes.c_ulonglong),
                ('reserved', ctypes.c_ulonglong),
                ('free', ctypes.c_ulonglong),
                ('used', ctypes.c_ulonglong)]


_MEMORY_INFO_V2_VERSION = ctypes.sizeof(_MemoryInfoV2) | (2 << 24)


@functools.lru_cache(maxsize=None)
def _nvml():
    """Load and initialise NVML once per process; None if it is not available."""
    try:
        nvml = ctypes.CDLL('libnvidia-ml.so.1')
        if nvml.nvmlInit_v2() != 0:
            return None
        # Make sure that the functions used below exist in this driver
        nvml.nvmlDeviceGetHandleByIndex_v2
        nvml.nvmlDeviceGetMemoryInfo_v2
    except (OSError, AttributeError):
        return None

    return nvml


def device_memory(kind, deviceid=0):
    """
    Total, free or used memory of a device, in bytes at MiB resolution (as ``nvidia-smi``).

    Parameters
    ----------
    kind : str
        ``'total'``, ``'free'`` or ``'used'``.
    deviceid : int, optional
        NVML device index (the ``nvidia-smi`` index), defaults to 0.

    Returns
    -------
    int or None
        The memory in bytes, or None if NVML is not available or the query fails.

    """
    nvml = _nvml()
    if nvml is None:
        return None

    handle = ctypes.c_void_p()
    memory = _MemoryInfoV2(version=_MEMORY_INFO_V2_VERSION)
    if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(deviceid), ctypes.byref(handle)) != 0 \
            or nvml.nvmlDeviceGetMemoryInfo_v2(handle, ctypes.byref(memory)) != 0:
        return None

    return (getattr(memory, kind) // 2**20) * 2**20


def _with_fallback(kind, fallback):
    def query(deviceid=0):
        value = device_memory(kind, deviceid)
        return fallback(deviceid) if value is None else value

    query._nvml = True
    return query


def use_nvml_memory_queries():
    """
    Answer devito's device memory queries (``get_gpu_info()['mem.*']``) through NVML,
    keeping devito's own queries as the fallback. Calling it again does nothing.

    """
    if _nvml() is None:
        return

    from devito.arch.archinfo import get_gpu_info

    try:
        gpu_info = get_gpu_info()
    except Exception:
        return
    if not isinstance(gpu_info, dict):
        return

    # get_gpu_info is memoised, so devito sees the new callbacks
    for kind in _MEMORY_KINDS:
        key = 'mem.%s' % kind
        if callable(gpu_info.get(key)) and not getattr(gpu_info[key], '_nvml', False):
            gpu_info[key] = _with_fallback(kind, gpu_info[key])
