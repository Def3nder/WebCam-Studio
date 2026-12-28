"""Graphics cards as DirectML counts them.

`dml_device_id` is the adapter's position in Windows' DXGI list. That is not necessarily the number the
Task Manager shows, and the list also contains a software adapter ("Microsoft Basic Render Driver") on
which DirectML cannot run. So the adapters are read from DXGI itself and offered by name.
"""
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from functools import lru_cache

_SOFTWARE = 2  # DXGI_ADAPTER_FLAG_SOFTWARE


@dataclass(frozen=True)
class Gpu:
    device_id: int  # value for DirectML / dml_device_id
    name: str


class _Guid(ctypes.Structure):
    _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]


class _AdapterDesc(ctypes.Structure):
    _fields_ = [("description", ctypes.c_wchar * 128), ("vendor_id", wintypes.UINT), ("device_id", wintypes.UINT),
                ("sub_sys_id", wintypes.UINT), ("revision", wintypes.UINT), ("video_memory", ctypes.c_size_t),
                ("system_memory", ctypes.c_size_t), ("shared_memory", ctypes.c_size_t),
                ("luid_low", wintypes.DWORD), ("luid_high", wintypes.LONG), ("flags", wintypes.UINT)]


def _method(com_object, index: int, restype, *argtypes):
    """The function at `index` in a COM object's method table."""
    table = ctypes.cast(com_object, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(table[index])


def _release(com_object) -> None:
    _method(com_object, 2, wintypes.ULONG)(com_object)


CPU = Gpu(-1, "Keine (Prozessor rechnet)")


@lru_cache(maxsize=1)
def list_gpus() -> tuple[Gpu, ...]:
    """Hardware graphics cards. Empty if Windows cannot be asked."""
    try:
        iid_factory1 = _Guid(0x770AAE78, 0xF26F, 0x4DBA,
                             (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        ctypes.oledll.dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
    except (AttributeError, OSError):
        return ()
    gpus = []
    try:
        enum_adapters = _method(factory, 12, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if enum_adapters(factory, index, ctypes.byref(adapter)) != 0:
                break
            try:
                desc = _AdapterDesc()
                get_desc = _method(adapter, 10, ctypes.c_long, ctypes.POINTER(_AdapterDesc))
                if get_desc(adapter, ctypes.byref(desc)) == 0 and not desc.flags & _SOFTWARE:
                    name = desc.description.replace("(R)", "").replace("(TM)", "").strip()
                    gpus.append(Gpu(index, name))
            finally:
                _release(adapter)
            index += 1
    finally:
        _release(factory)
    return tuple(gpus)


def gpu_choices(device_id: int) -> tuple[Gpu, ...]:
    """What can be picked for the AI: every graphics card, and none at all."""
    fallback = Gpu(max(device_id, 0), f"Grafikkarte {max(device_id, 0)}")
    return (*(list_gpus() or (fallback,)), CPU)


def select_gpu(device_id: int) -> Gpu:
    """The choice for a configured dml_device_id: -1 is no card; an unknown number means the first card."""
    if device_id < 0:
        return CPU
    gpus = list_gpus()
    if not gpus:
        return Gpu(device_id, f"Grafikkarte {device_id}")
    return next((gpu for gpu in gpus if gpu.device_id == device_id), gpus[0])
