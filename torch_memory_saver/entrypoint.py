import atexit
import ctypes

import numpy as np
import logging
import os
from collections import defaultdict
from contextlib import contextmanager
from typing import Literal, NamedTuple, Optional
import torch

from .binary_wrapper import BinaryWrapper, SharedAllocationStruct
from .hooks.base import HookUtilBase, HookMode
from .utils import is_xpu

logger = logging.getLogger(__name__)

_TAG_DEFAULT = "default"
CpuBackupBackend = Literal["mmap", "pinned"]

# TmsExportStatus of csrc/core.h.
_EXPORT_TAG_PAUSED = -1
_EXPORT_TAG_PARTLY_PAUSED = -2
_EXPORT_NOT_SHAREABLE = -3
_EXPORT_DRIVER_REFUSED = -4


class SharedAllocation(NamedTuple):
    """One allocation of a tag, as export_handles() returns it."""

    # The order in which the process made its allocations. Never changes, never reused.
    id: int
    # The CUDA device ordinal in this process.
    device: int
    # The allocation's range in this process; a tensor of it is at data_ptr() - address.
    address: int
    size: int
    # A descriptor of the allocation's device memory, owned by the caller.
    fd: int


class TorchMemorySaver:
    def __init__(self):
        self._impl_ctor_kwargs = {}
        self._impl: Optional[_TorchMemorySaverImpl] = None

    @contextmanager
    def region(
        self,
        tag: str = _TAG_DEFAULT,
        enable_cpu_backup: bool = False,
        enable_disk_backup: bool = False,
        cpu_backup_backend: Optional[CpuBackupBackend] = None,
        shareable: bool = False,
    ):
        """Context manager for memory saving with optional tag.

        enable_disk_backup spills paused memory to files instead of a CPU
        buffer; mutually exclusive with enable_cpu_backup. The target directory is
        process-global (TMS_DISK_BACKUP_DIR or set_disk_backup_dir()), not
        region-scoped, and must be a real disk mount (not tmpfs).

        cpu_backup_backend selects the host shadow when enable_cpu_backup is True:
        "pinned" (default; cudaMallocHost/hipHostMalloc) or "mmap" (reclaimable
        RSS on CUDA). ROCm is pinned-only. XPU uses pageable malloc and does not
        take cpu_backup_backend.

        shareable makes the region's device memory exportable to another process
        (see export_handles). CUDA only.
        """
        self._validate_cpu_backup_backend(enable_cpu_backup, cpu_backup_backend)
        self._ensure_initialized()
        assert not (enable_cpu_backup and enable_disk_backup), \
            "enable_cpu_backup and enable_disk_backup are mutually exclusive"
        with self._impl.region(
            tag=tag,
            enable_cpu_backup=enable_cpu_backup,
            enable_disk_backup=enable_disk_backup,
            cpu_backup_backend=cpu_backup_backend,
            shareable=shareable,
        ):
            yield

    @contextmanager
    def cuda_graph(
            self,
            cuda_graph, pool=None, stream=None, capture_error_mode='global',
            tag: str = _TAG_DEFAULT, enable_cpu_backup: bool = False,
            cpu_backup_backend: Optional[CpuBackupBackend] = None,
    ):
        """Similar to `torch.cuda.graph`, but ensures memory in it to be pauseable."""
        self._validate_cpu_backup_backend(enable_cpu_backup, cpu_backup_backend)
        self._ensure_initialized()
        with self._impl.cuda_graph(
                cuda_graph=cuda_graph,
                pool=pool, stream=stream, capture_error_mode=capture_error_mode,
                tag=tag, enable_cpu_backup=enable_cpu_backup,
                cpu_backup_backend=cpu_backup_backend,
        ):
            yield

    @contextmanager
    def disable(self):
        self._ensure_initialized()
        with self._impl.disable():
            yield

    def pause(self, tag: Optional[str] = None):
        """Pause memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.pause(tag=tag)

    def resume(self, tag: Optional[str] = None):
        """Resume memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.resume(tag=tag)

    def export_handles(self, tag: str) -> tuple[int, list[SharedAllocation]]:
        """Export the device memory of a tag's allocations to another process. CUDA only.

        Returns the tag's epoch and one SharedAllocation for every allocation of the tag,
        in the order the allocations were made. Every allocation has to come from a
        region with shareable=True, and the tag must not be paused. On an error nothing
        is exported.

        The other process imports each descriptor (cuMemImportFromShareableHandle) and
        maps it into a range of its own (cuMemMap). The caller owns the descriptors and
        closes them once the other process has imported them. They are close-on-exec;
        a forked child that does not exec still inherits them. One descriptor per
        allocation is open until then, within the process's limit of open files.

        The descriptors name the memory the tag holds until its next pause(). That pause
        releases the device memory only when the other process has unmapped it and
        released its imported handles and every descriptor is closed, so the other
        process lets go first. A resume() gives the tag new memory at the same addresses
        and raises its epoch by one: export again.
        """
        self._ensure_initialized()
        return self._impl.export_handles(tag)

    def get_tag_epoch(self, tag: str) -> int:
        """The number of resume() calls that gave the tag new memory. CUDA only."""
        self._ensure_initialized()
        return self._impl.get_tag_epoch(tag)

    def get_tag_bytes(self, tag: str) -> int:
        """The device memory of the tag's allocations, paused or not. CUDA only.

        A pause() of the tag releases this much once nothing else holds the memory.
        """
        self._ensure_initialized()
        return self._impl.get_tag_bytes(tag)

    # for compatibility
    @property
    def enabled(self):
        return True

    @property
    def hook_mode(self):
        raise AttributeError

    @hook_mode.setter
    def hook_mode(self, hook_mode: HookMode):
        assert self._impl_ctor_kwargs is not None, "Cannot configure after initialization"
        self._impl_ctor_kwargs["hook_mode"] = hook_mode

    @property
    def memory_margin_bytes(self):
        raise NotImplementedError("Only setter is supported")

    @memory_margin_bytes.setter
    def memory_margin_bytes(self, value: int):
        self._ensure_initialized()
        if self._impl._is_xpu:
            raise NotImplementedError(
                "TorchMemorySaver.memory_margin_bytes is not supported on Intel "
                "XPU: the OOM-margin guard needs a device-wide free-bytes "
                "reading, which the Intel GPU driver does not provide reliably "
                "(free-bytes telemetry is frozen). Manage device memory headroom "
                "outside torch_memory_saver instead."
            )
        self._impl._binary_wrapper.cdll.set_memory_margin_bytes(value)

    @property
    def retain_cpu_backup(self) -> bool:
        self._ensure_initialized()
        return self._impl._binary_wrapper.cdll.tms_get_retain_cpu_backup()

    @retain_cpu_backup.setter
    def retain_cpu_backup(self, value: bool):
        self._ensure_initialized()
        self._impl._binary_wrapper.cdll.tms_set_retain_cpu_backup(value)

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        self._ensure_initialized()
        return self._impl.get_cpu_backup(x, zero_copy=zero_copy)

    def set_disk_backup_dir(self, path: str):
        """Set the directory for disk backup files (created if needed)."""
        self._ensure_initialized()
        os.makedirs(path, exist_ok=True)
        self._impl._binary_wrapper.cdll.tms_set_disk_backup_dir(path.encode("utf-8"))

    def _validate_cpu_backup_backend(
        self,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
    ) -> None:
        if cpu_backup_backend is None:
            return
        if not enable_cpu_backup:
            raise ValueError("cpu_backup_backend requires enable_cpu_backup=True")
        if is_xpu():
            raise ValueError(
                "cpu_backup_backend is not supported on XPU; host shadows use malloc"
            )
        if cpu_backup_backend == "mmap" and torch.version.hip:
            raise ValueError("cpu_backup_backend='mmap' is not supported on ROCm")

    def _ensure_initialized(self):
        if self._impl is not None:
            return
        self._impl = _TorchMemorySaverImpl(**self._impl_ctor_kwargs)
        del self._impl_ctor_kwargs


class _TorchMemorySaverImpl:
    def __init__(self, hook_mode: HookMode = "preload"):
        self._is_xpu = is_xpu()
        if self._is_xpu:
            assert hook_mode == "torch", (
                "XPU only supports hook_mode='torch' (in-process pluggable "
                "allocator); preload/LD_PRELOAD is CUDA-only."
            )
        self._hook_mode = hook_mode
        self._hook_util = HookUtilBase.create(hook_mode=hook_mode)
        self._binary_wrapper = BinaryWrapper(path_binary=self._hook_util.get_path_binary())

        self._device_module = torch.get_device_module()

        if self._is_xpu:
            # Prewarm per-device SYCL contexts before registering the allocator.
            if hasattr(self._binary_wrapper.cdll, "tms_xpu_prewarm_devices"):
                self._binary_wrapper.cdll.tms_xpu_prewarm_devices(
                    self._device_module.device_count()
                )

        self._mem_pools = defaultdict(
            lambda: self._device_module.MemPool(allocator=self._hook_util.get_allocator())
        )

        _sanity_checks()
        if torch.version.hip or self._is_xpu:
            # HIP/SYCL runtime static dtors may run before MemPool's at exit
            # (destruction-order fiasco); free pools via atexit while runtime alive.
            atexit.register(self._mem_pools.clear)

    @contextmanager
    def region(
        self,
        tag: str,
        enable_cpu_backup: bool,
        enable_disk_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
        shareable: bool = False,
    ):
        if self._is_xpu and enable_disk_backup:
            raise NotImplementedError(
                "TorchMemorySaver disk backup (enable_disk_backup=True) is not "
                "supported on Intel XPU; use enable_cpu_backup=True instead."
            )
        # See https://github.com/fzyzcjy/torch_memory_saver/pull/20#issuecomment-3047099047
        # Key by device too: a MemPool is bound to its creation device, so a
        # multi-device process must not reuse one device's pool on another.
        # Include backend so torch-mode pool reuse cannot stick the first kind.
        # Include shareable: a segment's handle is created for the region that made it.
        device = self._current_device()
        if shareable:
            self._require_shareable_support("region(shareable=True)")
            if not self._binary_wrapper.cdll.tms_device_supports_shareable(device):
                raise NotImplementedError(
                    f"TorchMemorySaver.region(shareable=True): device {device} cannot "
                    "export memory as a file descriptor."
                )
        resolved_cpu_backup_backend = ""
        if enable_cpu_backup:
            resolved_cpu_backup_backend = (
                cpu_backup_backend
                or self._binary_wrapper.cdll.tms_get_cpu_backup_backend().decode("utf-8")
            )
        key = (
            tag,
            enable_cpu_backup,
            enable_disk_backup,
            resolved_cpu_backup_backend,
            device,
            shareable,
        )
        mem_pool = self._mem_pools[key]
        with self._device_module.use_mem_pool(mem_pool):
            with self._with_region_config(
                tag=tag,
                enable_cpu_backup=enable_cpu_backup,
                enable_disk_backup=enable_disk_backup,
                cpu_backup_backend=cpu_backup_backend,
                shareable=shareable,
            ):
                yield

    def _current_device(self) -> int:
        return self._device_module.current_device()

    @contextmanager
    def cuda_graph(
        self,
        cuda_graph,
        pool,
        stream,
        capture_error_mode,
        tag: str,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
    ):
        assert self._hook_mode == "preload", "Only hook_mode=preload supports pauseable CUDA Graph currently"
        with torch.cuda.graph(cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode):
            with self._with_region_config(
                tag=tag,
                enable_cpu_backup=enable_cpu_backup,
                cpu_backup_backend=cpu_backup_backend,
            ):
                yield

    @contextmanager
    def _with_region_config(
        self,
        tag: str,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
        enable_disk_backup: bool = False,
        shareable: bool = False,
    ):
        cdll = self._binary_wrapper.cdll
        orig_tag = cdll.tms_get_current_tag().decode("utf-8")
        orig_interesting_region = cdll.tms_get_interesting_region()
        orig_enable_cpu_backup = cdll.tms_get_enable_cpu_backup()
        orig_cpu_backup_backend = cdll.tms_get_cpu_backup_backend().decode("utf-8")
        orig_enable_disk_backup = cdll.tms_get_enable_disk_backup()
        orig_shareable = self._binary_wrapper.get_shareable()
        expected_cpu_backup_backend = cpu_backup_backend or orig_cpu_backup_backend

        self._binary_wrapper.set_config(
            tag=tag,
            interesting_region=True,
            enable_cpu_backup=enable_cpu_backup,
            cpu_backup_backend=cpu_backup_backend,
            enable_disk_backup=enable_disk_backup,
            shareable=shareable,
        )
        try:
            yield
        finally:
            assert cdll.tms_get_interesting_region()
            assert cdll.tms_get_enable_cpu_backup() == enable_cpu_backup
            assert (
                cdll.tms_get_cpu_backup_backend().decode("utf-8")
                == expected_cpu_backup_backend
            )
            assert cdll.tms_get_enable_disk_backup() == enable_disk_backup
            assert self._binary_wrapper.get_shareable() == shareable
            assert cdll.tms_get_current_tag().decode("utf-8") == tag
            self._binary_wrapper.set_config(
                tag=orig_tag,
                interesting_region=orig_interesting_region,
                enable_cpu_backup=orig_enable_cpu_backup,
                cpu_backup_backend=orig_cpu_backup_backend,
                enable_disk_backup=orig_enable_disk_backup,
                shareable=orig_shareable,
            )

    @contextmanager
    def disable(self, dispose_mem_pool_after_use: bool = True):
        if self._is_xpu:
            raise NotImplementedError(
                "TorchMemorySaver.disable() is not supported on Intel XPU. "
                "Allocate outside a region() instead of using disable()."
            )

        assert dispose_mem_pool_after_use, "Only dispose_mem_pool_after_use=true is supported now"
        assert self._binary_wrapper.cdll.tms_get_interesting_region(), "disable() should be called only when tms is active"

        self._binary_wrapper.cdll.tms_set_interesting_region(False)
        try:
            # We can either reuse the pool or delete it immediately, and we implement the latter currently since Slime uses it.
            # About why we need a pool: https://github.com/fzyzcjy/torch_memory_saver/pull/20#issuecomment-3047099047
            pool = torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(pool):
                yield
            del pool
        finally:
            self._binary_wrapper.cdll.tms_set_interesting_region(True)

    def pause(self, tag: Optional[str]):
        if self._is_xpu:
            self._xpu_sync_affected_devices(tag)
        tag_bytes = tag.encode("utf-8") if tag else None
        ret = self._binary_wrapper.cdll.tms_pause(tag_bytes)
        if self._is_xpu and ret != 0:
            raise RuntimeError(
                f"torch_memory_saver.pause(tag={tag!r}) partially failed "
                f"(code {ret}); some allocations could not be released and are "
                "retained. Retry after resolving the failure."
            )

    def resume(self, tag: Optional[str]):
        tag_bytes = tag.encode("utf-8") if tag else None
        ret = self._binary_wrapper.cdll.tms_resume(tag_bytes)
        if self._is_xpu:
            if ret != 0:
                raise RuntimeError(
                    f"torch_memory_saver.resume(tag={tag!r}) partially failed "
                    f"(code {ret}); some allocations remain paused. Retry after "
                    "resolving the failure (e.g. free device memory)."
                )
            self._xpu_sync_affected_devices(tag)

    def _require_shareable_support(self, what: str) -> None:
        if not self._binary_wrapper.supports_shareable:
            raise NotImplementedError(f"TorchMemorySaver.{what} is supported on CUDA only.")

    def export_handles(self, tag: str) -> tuple[int, list[SharedAllocation]]:
        self._require_shareable_support("export_handles()")
        epoch = ctypes.c_uint64()
        failed_address = ctypes.c_uint64()
        driver_result = ctypes.c_int()
        capacity = 0
        while True:
            buf = (SharedAllocationStruct * capacity)()
            count = self._binary_wrapper.cdll.tms_export_handles(
                tag.encode("utf-8"),
                buf,
                capacity,
                ctypes.byref(epoch),
                ctypes.byref(failed_address),
                ctypes.byref(driver_result),
            )
            if count == _EXPORT_TAG_PAUSED:
                raise RuntimeError(
                    f"torch_memory_saver.export_handles: tag '{tag}' is paused: its "
                    "allocations hold no device memory to share. Resume it, then export; "
                    "nothing was exported."
                )
            if count == _EXPORT_TAG_PARTLY_PAUSED:
                raise RuntimeError(
                    f"torch_memory_saver.export_handles: tag '{tag}' has paused and active "
                    "allocations; nothing was exported."
                )
            if count == _EXPORT_NOT_SHAREABLE:
                raise ValueError(
                    "torch_memory_saver.export_handles: the allocation at "
                    f"{failed_address.value:#x} of tag '{tag}' was made in a region without "
                    "shareable=True; nothing was exported."
                )
            if count == _EXPORT_DRIVER_REFUSED:
                raise RuntimeError(
                    "torch_memory_saver.export_handles: the driver refused to export the "
                    f"allocation at {failed_address.value:#x} (CUresult {driver_result.value}); "
                    "nothing was exported."
                )
            assert count >= 0, f"unknown tms_export_handles status {count}"
            # More allocations than the buffer holds: nothing was exported; size it and repeat.
            if count <= capacity:
                return epoch.value, [
                    SharedAllocation(
                        id=entry.id,
                        device=entry.device,
                        address=entry.address,
                        size=entry.size,
                        fd=entry.fd,
                    )
                    for entry in buf[:count]
                ]
            capacity = count

    def get_tag_epoch(self, tag: str) -> int:
        self._require_shareable_support("get_tag_epoch()")
        return int(self._binary_wrapper.cdll.tms_get_tag_epoch(tag.encode("utf-8")))

    def get_tag_bytes(self, tag: str) -> int:
        self._require_shareable_support("get_tag_bytes()")
        return int(self._binary_wrapper.cdll.tms_get_tag_bytes(tag.encode("utf-8")))

    def _xpu_sync_affected_devices(self, tag: Optional[str]):
        for device in self._xpu_affected_devices(tag):
            self._device_module.synchronize(device)

    def _xpu_affected_devices(self, tag: Optional[str]) -> list[int]:
        """Device ids the XPU backend will unmap/remap for `tag` (authoritative).

        XPU only (callers guard on _is_xpu). Queries tms_xpu_affected_devices,
        which reads the live allocation map under the allocator lock -- exactly
        what xpu_pause/xpu_resume iterate.
        """
        cdll = self._binary_wrapper.cdll
        tag_bytes = tag.encode("utf-8") if tag else None
        capacity = 0
        while True:
            buf = (ctypes.c_int * capacity)() if capacity else None
            count = int(cdll.tms_xpu_affected_devices(tag_bytes, buf, capacity))
            if count <= capacity:
                return [int(buf[i]) for i in range(count)] if capacity else []
            capacity = count

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        assert x.is_cuda or x.is_xpu, f"{x.device=}"
        assert x.is_contiguous(), f"{x.shape=} {x.stride()=} {x.dtype=}"

        nbytes = x.nbytes
        gpu_ptr = ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
        cpu_ptr = self._binary_wrapper.cdll.tms_get_cpu_backup_pointer(gpu_ptr, nbytes)
        if not cpu_ptr:
            return None

        np_untyped = np.ctypeslib.as_array(cpu_ptr, shape=(nbytes,))
        assert np_untyped.dtype == np.uint8, f"{np_untyped.dtype=} {np_untyped.shape=}"

        ans_untyped = torch.from_numpy(np_untyped)
        ans = ans_untyped.view(x.dtype).view(x.shape)

        # For simplicity and safety
        if not zero_copy:
            ans = ans.clone()

        assert ans.device == torch.device("cpu"), f"{ans.device=}"
        assert ans.dtype == x.dtype, f"{ans.dtype=} {x.dtype=}"
        assert ans.shape == x.shape, f"{ans.shape=} {x.shape=}"
        assert ans.stride() == x.stride(), f"{ans.stride()=} {x.stride()=}"
        return ans

def _sanity_checks():
    if "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        raise RuntimeError(
            "TorchMemorySaver is disabled for the current process because expandable_segments is not supported yet."
        )
