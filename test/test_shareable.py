"""The Python layer of shareable regions, against a stand-in for the binary (no device)."""
from collections import defaultdict
from contextlib import contextmanager

import pytest

from torch_memory_saver.binary_wrapper import BinaryWrapper
from torch_memory_saver.entrypoint import SharedAllocation, _TorchMemorySaverImpl


class _Binary:
    """The thread-local region config of csrc/entrypoint.cpp, as every build has it."""

    def __init__(self):
        self.tag = b"default"
        self.interesting_region = False
        self.enable_cpu_backup = False
        self.cpu_backup_backend = b"pinned"
        self.enable_disk_backup = False

    def tms_set_current_tag(self, tag):
        self.tag = tag

    def tms_get_current_tag(self):
        return self.tag

    def tms_set_interesting_region(self, value):
        self.interesting_region = value

    def tms_get_interesting_region(self):
        return self.interesting_region

    def tms_set_enable_cpu_backup(self, value):
        self.enable_cpu_backup = value

    def tms_get_enable_cpu_backup(self):
        return self.enable_cpu_backup

    def tms_set_cpu_backup_backend(self, value):
        self.cpu_backup_backend = value

    def tms_get_cpu_backup_backend(self):
        return self.cpu_backup_backend

    def tms_set_enable_disk_backup(self, value):
        self.enable_disk_backup = value

    def tms_get_enable_disk_backup(self):
        return self.enable_disk_backup


class _CudaBinary(_Binary):
    """A CUDA build: the shareable calls of csrc/entrypoint.cpp over a list of allocations."""

    def __init__(self, allocations=(), epoch=0, status=None, shareable_devices=(0,)):
        super().__init__()
        self.shareable = False
        self.allocations = list(allocations)
        self.epoch = epoch
        # (status, failed address, driver result) that the export answers instead of exporting.
        self.status = status
        self.shareable_devices = shareable_devices
        self.export_capacities = []

    def tms_set_shareable(self, value):
        self.shareable = value

    def tms_get_shareable(self):
        return self.shareable

    def tms_device_supports_shareable(self, device):
        return device in self.shareable_devices

    def tms_export_handles(self, tag, out, capacity, out_epoch, out_address, out_result):
        assert tag == b"weights"
        self.export_capacities.append(capacity)
        out_epoch._obj.value = self.epoch
        if self.status is not None:
            status, address, result = self.status
            out_address._obj.value = address
            out_result._obj.value = result
            return status
        if len(self.allocations) <= capacity:
            for i, allocation in enumerate(self.allocations):
                out[i].id, out[i].device, out[i].address, out[i].size, out[i].fd = allocation
        return len(self.allocations)

    def tms_get_tag_epoch(self, tag):
        assert tag == b"weights"
        return self.epoch

    def tms_get_tag_bytes(self, tag):
        assert tag == b"weights"
        return sum(allocation.size for allocation in self.allocations)


class _DeviceModule:
    def __init__(self):
        self.pools_in_use = []

    def current_device(self):
        return 0

    def MemPool(self, allocator=None):
        return object()

    @contextmanager
    def use_mem_pool(self, pool):
        self.pools_in_use.append(pool)
        yield


def _impl(cdll):
    impl = object.__new__(_TorchMemorySaverImpl)
    impl._is_xpu = False
    impl._binary_wrapper = object.__new__(BinaryWrapper)
    impl._binary_wrapper.cdll = cdll
    impl._device_module = _DeviceModule()
    impl._mem_pools = defaultdict(impl._device_module.MemPool)
    return impl


def _region(impl, **kwargs):
    return impl.region(
        tag="weights",
        enable_cpu_backup=False,
        enable_disk_backup=False,
        cpu_backup_backend=None,
        **kwargs,
    )


_ALLOCATIONS = [
    SharedAllocation(id=3, device=0, address=0x7F0000000000, size=2 << 20, fd=11),
    SharedAllocation(id=8, device=0, address=0x7F0040000000, size=64 << 20, fd=12),
]


@pytest.mark.parametrize("allocations", [[], _ALLOCATIONS], ids=["unused_tag", "two"])
def test_export_handles_returns_the_epoch_and_every_allocation(allocations):
    cdll = _CudaBinary(allocations=allocations, epoch=4)
    impl = _impl(cdll)

    assert impl.export_handles("weights") == (4, allocations)
    # The first call only counts; a tag without allocations needs no second one.
    assert cdll.export_capacities == ([0, 2] if allocations else [0])
    assert impl.get_tag_epoch("weights") == 4
    assert impl.get_tag_bytes("weights") == sum(a.size for a in allocations)


def test_export_handles_sizes_again_when_the_tag_grew_between_the_calls():
    cdll = _CudaBinary(allocations=_ALLOCATIONS[:1])
    impl = _impl(cdll)
    counted = cdll.tms_export_handles

    def grow_after_the_count(tag, out, capacity, *outputs):
        count = counted(tag, out, capacity, *outputs)
        if capacity == 0:
            cdll.allocations = list(_ALLOCATIONS)
        return count

    cdll.tms_export_handles = grow_after_the_count

    assert impl.export_handles("weights") == (0, _ALLOCATIONS)
    assert cdll.export_capacities == [0, 1, 2]


@pytest.mark.parametrize(
    "status, error, message",
    [
        (
            (-1, 0, 0),
            RuntimeError,
            "torch_memory_saver.export_handles: tag 'weights' is paused: its allocations hold "
            "no device memory to share. Resume it, then export; nothing was exported.",
        ),
        (
            (-2, 0, 0),
            RuntimeError,
            "torch_memory_saver.export_handles: tag 'weights' has paused and active "
            "allocations; nothing was exported.",
        ),
        (
            (-3, 0x7F0040000000, 0),
            ValueError,
            "torch_memory_saver.export_handles: the allocation at 0x7f0040000000 of tag "
            "'weights' was made in a region without shareable=True; nothing was exported.",
        ),
        (
            (-4, 0x7F0040000000, 801),
            RuntimeError,
            "torch_memory_saver.export_handles: the driver refused to export the allocation "
            "at 0x7f0040000000 (CUresult 801); nothing was exported.",
        ),
    ],
    ids=["paused", "partly_paused", "not_shareable", "driver_refused"],
)
def test_export_handles_says_why_nothing_was_exported(status, error, message):
    cdll = _CudaBinary(allocations=_ALLOCATIONS, status=status)

    with pytest.raises(error) as raised:
        _impl(cdll).export_handles("weights")

    assert str(raised.value) == message
    assert cdll.export_capacities == [0]


def test_shareable_calls_need_a_cuda_build():
    impl = _impl(_Binary())

    for call in (impl.export_handles, impl.get_tag_epoch, impl.get_tag_bytes):
        with pytest.raises(NotImplementedError, match="supported on CUDA only"):
            call("weights")
    with pytest.raises(NotImplementedError, match="supported on CUDA only"):
        with _region(impl, shareable=True):
            pass
    assert impl._device_module.pools_in_use == []


def test_shareable_region_needs_a_device_that_exports_descriptors():
    cdll = _CudaBinary(shareable_devices=(1,))
    impl = _impl(cdll)

    with pytest.raises(NotImplementedError, match="device 0 cannot export memory"):
        with _region(impl, shareable=True):
            pass

    assert impl._device_module.pools_in_use == []
    assert cdll.shareable is False and cdll.interesting_region is False


def test_region_sets_the_flag_for_its_allocations_only():
    cdll = _CudaBinary()
    impl = _impl(cdll)

    assert cdll.shareable is False
    with _region(impl, shareable=True):
        assert cdll.shareable is True and cdll.interesting_region is True
        with _region(impl):
            assert cdll.shareable is False
        assert cdll.shareable is True
    assert cdll.shareable is False and cdll.interesting_region is False

    # A tag's shareable and plain allocations never come from one pool.
    shareable_pool, plain_pool = impl._device_module.pools_in_use
    assert shareable_pool is not plain_pool
    with _region(impl, shareable=True):
        pass
    assert impl._device_module.pools_in_use[-1] is shareable_pool


def test_region_without_the_flag_runs_on_a_build_without_the_calls():
    cdll = _Binary()
    impl = _impl(cdll)

    with _region(impl):
        assert cdll.interesting_region is True and cdll.tag == b"weights"
    assert cdll.interesting_region is False and cdll.tag == b"default"
