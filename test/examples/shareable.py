"""
Usage:
pytest test_examples.py -k shareable -v -s

A shareable region mapped by a second process, across a pause and a resume.

The owner is the process the saver runs in. The peer (shareable_peer.py) is a second
process on the same device that does not use the saver: it imports the exported
descriptors with the CUDA driver's calls and maps them into address ranges of its own.
The device has to let a second process open it (compute mode Default, or MPS).
"""

import gc
import os
import socket
import subprocess
import sys
from contextlib import contextmanager

import torch

from torch_memory_saver import torch_memory_saver
from torch_memory_saver.testing_utils import empty_cache

try:
    from examples import shareable_peer
except ImportError:  # run as a script, from this directory
    import shareable_peer

_MIB = 1 << 20
_PEER_TIMEOUT_SECONDS = 300


def run(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    _run_cycle(enable_cpu_backup=False)


def run_with_cpu_backup(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    _run_cycle(enable_cpu_backup=True)


def _run_cycle(enable_cpu_backup: bool):
    device = torch.cuda.current_device()
    tag = "shared"
    with torch_memory_saver.region(
        tag=tag, enable_cpu_backup=enable_cpu_backup, shareable=True
    ):
        big = torch.full((64 * _MIB,), 1, dtype=torch.uint8, device="cuda")
        small_a = torch.arange(0, 1024, dtype=torch.int64, device="cuda")
        small_b = torch.arange(1024, 2048, dtype=torch.int64, device="cuda")
    small_b_expected = small_b.cpu()

    assert torch_memory_saver.get_tag_epoch(tag) == 0
    epoch, allocations = torch_memory_saver.export_handles(tag)
    assert epoch == 0
    ids = [allocation.id for allocation in allocations]
    assert ids == sorted(set(ids))
    assert all(allocation.device == device for allocation in allocations)
    assert not any(os.get_inheritable(allocation.fd) for allocation in allocations)
    tag_bytes = torch_memory_saver.get_tag_bytes(tag)
    assert tag_bytes == sum(allocation.size for allocation in allocations)
    assert tag_bytes >= big.nbytes + small_a.nbytes + small_b.nbytes

    # A tensor is named to the peer by its allocation and its offset there. The two small
    # tensors are parts of one allocation.
    where_big = _locate(allocations, big)
    where_a = _locate(allocations, small_a)
    where_b = _locate(allocations, small_b)
    assert where_a[0] == where_b[0] != where_big[0]
    assert where_a[1] != where_b[1]

    # Every export makes new descriptors of the same memory.
    same_epoch, again = torch_memory_saver.export_handles(tag)
    assert same_epoch == epoch
    assert [a[:4] for a in again] == [a[:4] for a in allocations]
    assert not {a.fd for a in again} & {a.fd for a in allocations}
    for allocation in again:
        os.close(allocation.fd)

    with _start_peer(device) as peer:
        peer_addresses = peer.map(allocations)
        assert peer.read(where_big, 16) == bytes([1] * 16)
        assert peer.read(where_a, small_a.nbytes) == _to_bytes(small_a)
        assert peer.read(where_b, small_b.nbytes) == _to_bytes(small_b)
        peer.write(where_big, bytes(range(16)))
        assert big[:16].tolist() == list(range(16))

        # The peer lets go first: then the pause releases the tag's device memory.
        peer.release()
        released = _pause(tag)
        assert released >= 0.9 * tag_bytes, f"{released=} {tag_bytes=}"
        try:
            torch_memory_saver.export_handles(tag)
            raise AssertionError("a paused tag was exported")
        except RuntimeError as e:
            assert "is paused" in str(e) and "nothing was exported" in str(e), str(e)
        assert torch_memory_saver.get_tag_epoch(tag) == 0

        torch_memory_saver.resume(tag)
        assert torch_memory_saver.get_tag_epoch(tag) == 1
        if enable_cpu_backup:
            assert big[:16].tolist() == list(range(16))
            assert torch.equal(small_b.cpu(), small_b_expected)
        big.fill_(7)
        small_b.fill_(-3)

        # The tag holds new memory at the owner's addresses. A new export names it, and
        # the peer maps it at the addresses it had.
        epoch, resumed = torch_memory_saver.export_handles(tag)
        assert epoch == 1
        assert [a[:4] for a in resumed] == [a[:4] for a in allocations]
        assert peer.map(resumed) == peer_addresses
        assert peer.read(where_big, 16) == bytes([7] * 16)
        assert peer.read(where_b, small_b.nbytes) == _to_bytes(small_b)
        peer.release()

    del big, small_a, small_b
    empty_cache()


def run_pause_while_mapped(hook_mode: str):
    """A pause while the peer still maps the memory succeeds and releases nothing."""
    torch_memory_saver.hook_mode = hook_mode
    tag = "shared_still_mapped"
    with torch_memory_saver.region(tag=tag, shareable=True):
        big = torch.full((64 * _MIB,), 5, dtype=torch.uint8, device="cuda")
    _, allocations = torch_memory_saver.export_handles(tag)
    where = _locate(allocations, big)
    tag_bytes = torch_memory_saver.get_tag_bytes(tag)

    with _start_peer(torch.cuda.current_device()) as peer:
        peer.map(allocations)
        released = _pause(tag)
        assert released <= 0.1 * tag_bytes, f"{released=} {tag_bytes=}"
        assert peer.read(where, 16) == bytes([5] * 16)

        # The memory returns once the peer lets go.
        free = torch.cuda.mem_get_info()[0]
        peer.release()
        returned = torch.cuda.mem_get_info()[0] - free
        print(f"the peer's release returned {returned} of {tag_bytes} bytes")
        assert released + returned >= 0.9 * tag_bytes, f"{released=} {returned=} {tag_bytes=}"

    torch_memory_saver.resume(tag)
    big.fill_(6)
    assert big[:16].tolist() == [6] * 16
    del big
    empty_cache()


def run_pause_with_open_descriptor(hook_mode: str):
    """An exported descriptor that is still open keeps the memory as a mapping does."""
    torch_memory_saver.hook_mode = hook_mode
    tag = "shared_open_descriptor"
    with torch_memory_saver.region(tag=tag, shareable=True):
        big = torch.full((64 * _MIB,), 5, dtype=torch.uint8, device="cuda")
    _, allocations = torch_memory_saver.export_handles(tag)
    tag_bytes = torch_memory_saver.get_tag_bytes(tag)

    released = _pause(tag)
    assert released <= 0.1 * tag_bytes, f"{released=} {tag_bytes=}"

    free = torch.cuda.mem_get_info()[0]
    for allocation in allocations:
        os.close(allocation.fd)
    returned = torch.cuda.mem_get_info()[0] - free
    print(f"closing the descriptors returned {returned} of {tag_bytes} bytes")
    assert released + returned >= 0.9 * tag_bytes, f"{released=} {returned=} {tag_bytes=}"

    # A resume of every tag counts for this one too.
    torch_memory_saver.resume()
    assert torch_memory_saver.get_tag_epoch(tag) == 1
    epoch, allocations = torch_memory_saver.export_handles(tag)
    assert epoch == 1
    for allocation in allocations:
        os.close(allocation.fd)
    del big
    empty_cache()


def run_refusals(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    device = torch.cuda.current_device()

    assert torch_memory_saver.export_handles("shared_by_nobody") == (0, [])
    assert torch_memory_saver.get_tag_bytes("shared_by_nobody") == 0
    assert torch_memory_saver.get_tag_epoch("shared_by_nobody") == 0

    # One allocation of the tag comes from a region without shareable=True.
    tag = "shared_in_part"
    with torch_memory_saver.region(tag=tag, shareable=True):
        shareable = torch.zeros(4 * _MIB, dtype=torch.uint8, device="cuda")
    with torch_memory_saver.region(tag=tag):
        plain = torch.zeros(4 * _MIB, dtype=torch.uint8, device="cuda")
    descriptors = len(os.listdir("/proc/self/fd"))
    try:
        torch_memory_saver.export_handles(tag)
        raise AssertionError("an allocation of a region without shareable=True was exported")
    except ValueError as e:
        assert f"the allocation at {plain.data_ptr():#x} of tag '{tag}'" in str(e), str(e)
        assert "without shareable=True; nothing was exported" in str(e), str(e)
    assert len(os.listdir("/proc/self/fd")) == descriptors

    # Some allocations of the tag are paused and one is not.
    torch_memory_saver.pause(tag)
    with torch_memory_saver.region(tag=tag, enable_cpu_backup=True, shareable=True):
        late = torch.zeros(4 * _MIB, dtype=torch.uint8, device="cuda")
    try:
        torch_memory_saver.export_handles(tag)
        raise AssertionError("a partly paused tag was exported")
    except RuntimeError as e:
        assert "has paused and active allocations; nothing was exported" in str(e), str(e)
    assert len(os.listdir("/proc/self/fd")) == descriptors

    # resume() takes a tag whose allocations are all paused: free the late one first.
    pool = torch_memory_saver._impl._mem_pools.pop((tag, True, False, "pinned", device, True))
    with torch_memory_saver._impl._with_region_config(
        tag=tag, enable_cpu_backup=True, cpu_backup_backend="pinned", shareable=True
    ):
        del late, pool
        gc.collect()
        torch.cuda.empty_cache()
    torch_memory_saver.resume(tag)

    del shareable, plain
    empty_cache()


def run_free_and_allocate_again(hook_mode: str):
    """An allocation's id is not given to a later one, and a freed tag exports nothing."""
    torch_memory_saver.hook_mode = hook_mode
    device = torch.cuda.current_device()
    tag = "shared_freed"

    with torch_memory_saver.region(tag=tag, shareable=True):
        first = torch.zeros(4 * _MIB, dtype=torch.uint8, device="cuda")
    _, (before,) = torch_memory_saver.export_handles(tag)
    os.close(before.fd)

    pool = torch_memory_saver._impl._mem_pools.pop((tag, False, False, "", device, True))
    with torch_memory_saver._impl._with_region_config(
        tag=tag, enable_cpu_backup=False, cpu_backup_backend=None, shareable=True
    ):
        del first, pool
        gc.collect()
        torch.cuda.empty_cache()
    assert torch_memory_saver.export_handles(tag) == (0, [])
    assert torch_memory_saver.get_tag_bytes(tag) == 0

    with torch_memory_saver.region(tag=tag, shareable=True):
        second = torch.zeros(4 * _MIB, dtype=torch.uint8, device="cuda")
    _, (after,) = torch_memory_saver.export_handles(tag)
    os.close(after.fd)
    assert after.id > before.id

    del second
    empty_cache()


def _locate(allocations, tensor):
    """(allocation id, offset in the allocation) of a tensor."""
    address = tensor.data_ptr()
    (allocation,) = [a for a in allocations if a.address <= address < a.address + a.size]
    return allocation.id, address - allocation.address


def _to_bytes(tensor):
    return tensor.cpu().numpy().tobytes()


def _pause(tag):
    """Pause the tag and return the device memory that the pause released."""
    torch.cuda.synchronize()
    free = torch.cuda.mem_get_info()[0]
    torch_memory_saver.pause(tag)
    released = torch.cuda.mem_get_info()[0] - free
    print(f"the pause of '{tag}' released {released} of {torch_memory_saver.get_tag_bytes(tag)} bytes")
    return released


class _Peer:
    def __init__(self, device):
        ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        # A peer that hangs in the driver fails the test instead of blocking it.
        ours.settimeout(_PEER_TIMEOUT_SECONDS)
        # The peer is a plain CUDA process: the saver's preload hook stays out of it.
        env = {key: value for key, value in os.environ.items() if key != "LD_PRELOAD"}
        self._process = subprocess.Popen(
            [sys.executable, os.path.abspath(shareable_peer.__file__), str(theirs.fileno()), str(device)],
            pass_fds=[theirs.fileno()],
            env=env,
        )
        theirs.close()
        self._sock = ours

    def wait_until_ready(self):
        reply, _ = shareable_peer.recv(self._sock)
        assert reply == {"ready": True}, reply

    def _ask(self, message, fds=()):
        shareable_peer.send(self._sock, message, fds)
        reply, _ = shareable_peer.recv(self._sock)
        assert reply is not None and "error" not in reply, reply
        return reply

    def map(self, allocations):
        """The peer imports and maps every allocation; both sides close the descriptors.

        Returns the peer's address of each allocation by id.
        """
        reply = self._ask(
            {"cmd": "map", "allocations": [[a.id, a.size] for a in allocations]},
            fds=[a.fd for a in allocations],
        )
        for allocation in allocations:
            os.close(allocation.fd)
        return {int(allocation_id): address for allocation_id, address in reply["addresses"].items()}

    def read(self, where, count):
        torch.cuda.synchronize()
        reply = self._ask({"cmd": "read", "id": where[0], "offset": where[1], "count": count})
        return bytes.fromhex(reply["data"])

    def write(self, where, data):
        self._ask({"cmd": "write", "id": where[0], "offset": where[1], "data": data.hex()})

    def release(self):
        """The peer unmaps every allocation and releases its handles; it keeps its ranges."""
        self._ask({"cmd": "release"})

    def exit(self):
        self._ask({"cmd": "exit"})
        assert self._process.wait(timeout=_PEER_TIMEOUT_SECONDS) == 0

    def kill(self):
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._sock.close()


@contextmanager
def _start_peer(device):
    peer = _Peer(device)
    try:
        peer.wait_until_ready()
        yield peer
        peer.exit()
    finally:
        peer.kill()


if __name__ == "__main__":
    run(hook_mode=sys.argv[1])
