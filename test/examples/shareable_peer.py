"""
The second process of shareable.py: it maps another process's device memory.

It uses neither PyTorch nor the saver, only the CUDA driver: it imports the descriptors it
is sent, maps them into address ranges of its own, and reads and writes there.

Usage: python shareable_peer.py <socket descriptor> <device ordinal>
"""

import ctypes
import json
import os
import socket
import struct
import sys

_CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3


def send(sock, message, fds=()):
    data = json.dumps(message).encode()
    packet = struct.pack("!I", len(data)) + data
    if fds:
        socket.send_fds(sock, [packet], list(fds))
    else:
        sock.sendall(packet)


def recv(sock):
    """(message, descriptors) of one packet; (None, []) when the other side is gone."""
    data, fds, _, _ = socket.recv_fds(sock, 4, 64)
    if not data:
        return None, []
    header = _recv_exactly(sock, 4, data)
    (length,) = struct.unpack("!I", header)
    return json.loads(_recv_exactly(sock, length)), list(fds)


def _recv_exactly(sock, count, data=b""):
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        assert chunk, "the other process closed the socket"
        data += chunk
    return data


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


class Driver:
    """The CUDA driver calls of a process that maps another process's memory."""

    _ARGTYPES = {
        "cuInit": [ctypes.c_uint],
        "cuDeviceGet": [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
        "cuDevicePrimaryCtxRetain": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
        "cuCtxSetCurrent": [ctypes.c_void_p],
        "cuMemImportFromShareableHandle": [
            ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_void_p, ctypes.c_int,
        ],
        "cuMemAddressReserve": [
            ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_ulonglong, ctypes.c_ulonglong,
        ],
        "cuMemMap": [
            ctypes.c_ulonglong, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulonglong,
            ctypes.c_ulonglong,
        ],
        "cuMemSetAccess": [
            ctypes.c_ulonglong, ctypes.c_size_t, ctypes.POINTER(_CUmemAccessDesc), ctypes.c_size_t,
        ],
        "cuMemUnmap": [ctypes.c_ulonglong, ctypes.c_size_t],
        "cuMemRelease": [ctypes.c_ulonglong],
        "cuMemcpyDtoH_v2": [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t],
        "cuMemcpyHtoD_v2": [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_size_t],
    }

    def __init__(self, device):
        self._lib = ctypes.CDLL("libcuda.so.1")
        for name, argtypes in self._ARGTYPES.items():
            getattr(self._lib, name).argtypes = argtypes
            getattr(self._lib, name).restype = ctypes.c_int
        self._call("cuInit", 0)
        cu_device = ctypes.c_int()
        self._call("cuDeviceGet", ctypes.byref(cu_device), device)
        context = ctypes.c_void_p()
        self._call("cuDevicePrimaryCtxRetain", ctypes.byref(context), cu_device)
        self._call("cuCtxSetCurrent", context)
        self._access = _CUmemAccessDesc(
            _CUmemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, cu_device.value),
            _CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        )

    def _call(self, name, *args):
        result = getattr(self._lib, name)(*args)
        if result != 0:
            raise RuntimeError(f"{name} returned CUresult {result}")

    def import_descriptor(self, fd):
        handle = ctypes.c_ulonglong()
        self._call(
            "cuMemImportFromShareableHandle",
            ctypes.byref(handle), ctypes.c_void_p(fd), _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        )
        return handle.value

    def reserve(self, size):
        address = ctypes.c_ulonglong()
        self._call("cuMemAddressReserve", ctypes.byref(address), size, 0, 0, 0)
        return address.value

    def map(self, address, size, handle):
        self._call("cuMemMap", address, size, 0, handle, 0)
        self._call("cuMemSetAccess", address, size, ctypes.byref(self._access), 1)

    def unmap(self, address, size):
        self._call("cuMemUnmap", address, size)

    def release(self, handle):
        self._call("cuMemRelease", handle)

    def read(self, address, count):
        data = ctypes.create_string_buffer(count)
        self._call("cuMemcpyDtoH_v2", data, address, count)
        return data.raw

    def write(self, address, data):
        self._call("cuMemcpyHtoD_v2", address, data, len(data))


def main(sock_fd, device):
    sock = socket.socket(fileno=sock_fd)
    driver = Driver(device)
    # By allocation id. A range is reserved once and kept; a handle lives from a map to
    # the next release.
    ranges = {}
    handles = {}
    send(sock, {"ready": True})
    while True:
        message, fds = recv(sock)
        if message is None:
            return
        try:
            reply = _answer(driver, ranges, handles, message, fds)
        except Exception as e:
            reply = {"error": f"{type(e).__name__}: {e}"}
            for fd in fds:
                os.close(fd)
        send(sock, reply)
        if message["cmd"] == "exit":
            return


def _answer(driver, ranges, handles, message, fds):
    cmd = message["cmd"]
    if cmd == "map":
        for allocation_id, size in message["allocations"]:
            # A descriptor that stays open keeps the owner's memory: close it at once.
            fd = fds.pop(0)
            try:
                handle = driver.import_descriptor(fd)
            finally:
                os.close(fd)
            if allocation_id not in ranges:
                ranges[allocation_id] = (driver.reserve(size), size)
            address, reserved_size = ranges[allocation_id]
            assert reserved_size == size
            driver.map(address, size, handle)
            handles[allocation_id] = handle
        return {"addresses": {allocation_id: address for allocation_id, (address, _) in ranges.items()}}
    if cmd == "read":
        address = ranges[message["id"]][0] + message["offset"]
        return {"data": driver.read(address, message["count"]).hex()}
    if cmd == "write":
        address = ranges[message["id"]][0] + message["offset"]
        driver.write(address, bytes.fromhex(message["data"]))
        return {}
    if cmd == "release":
        for allocation_id, handle in handles.items():
            driver.unmap(*ranges[allocation_id])
            driver.release(handle)
        handles.clear()
        return {}
    assert cmd == "exit", cmd
    return {}


if __name__ == "__main__":
    main(sock_fd=int(sys.argv[1]), device=int(sys.argv[2]))
