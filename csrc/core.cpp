#include "core.h"
#include "utils.h"
#include "macro.h"
#include "api_forwarder.h"
#if defined(USE_CUDA)
#include <algorithm>
#include <fcntl.h>
#include <set>
#include <unistd.h>
#endif

TorchMemorySaver::TorchMemorySaver()
    : disk_backend_(compute_disk_backup_dir_from_env(), compute_disk_chunk_bytes_from_env()) {
#ifdef USE_CUDA
    retain_cpu_backup_.store(get_bool_env_var("TMS_RETAIN_CPU_BACKUP"));
#endif
}

TorchMemorySaver &TorchMemorySaver::instance() {
    static TorchMemorySaver instance;
    return instance;
}

cudaError_t TorchMemorySaver::malloc(
    void **ptr,
    CUdevice device,
    size_t raw_size,
    const std::string& tag,
    const bool enable_cpu_backup,
    const CpuBackupKind cpu_backup_kind,
    const bool enable_disk_backup,
    const bool shareable) {
    // Enforce here, not only in the Python layer: an assert is stripped under
    // python -O and bypassed by direct C-API / env-var use.
    SIMPLE_CHECK(!(enable_cpu_backup && enable_disk_backup),
                 "cpu_backup and disk_backup are mutually exclusive");
#if !defined(USE_CUDA)
    SIMPLE_CHECK(!shareable, "shareable regions are CUDA-only");
#endif
#if TMS_ROCM_LEGACY_CHUNKED
    SIMPLE_CHECK(!enable_disk_backup, "disk backup is not supported on the ROCm 6.x legacy chunked path");
    return ROCmHIPImplementation::rocm_malloc(
        ptr,
        device,
        raw_size,
        tag,
        enable_cpu_backup,
        cpu_backup_kind,
        allocation_metadata_,
        allocator_metadata_mutex_);

#elif defined(USE_XPU)
    SIMPLE_CHECK(!enable_disk_backup, "disk backup is not supported on Intel XPU");
    return XPUImplementation::xpu_malloc(ptr, device, raw_size, tag, enable_cpu_backup, allocation_metadata_, allocator_metadata_mutex_);

#else
#if defined(USE_CUDA)
    const size_t allocation_size = CUDAUtils::cu_mem_get_allocation_size(raw_size, device, shareable);
#else
    const size_t allocation_size = CUDAUtils::cu_mem_get_allocation_size(raw_size, device);
#endif
    const uint64_t memory_margin_bytes = memory_margin_bytes_.load();
    if (memory_margin_bytes > 0) {
        size_t free_bytes, total_bytes;
        CUDA_ERROR_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (memory_margin_bytes + allocation_size > free_bytes) {
            std::cout << "[torch_memory_saver.cpp] TorchMemorySaver::malloc return OOM since"
                << " memory_margin_bytes=" << memory_margin_bytes
                << " allocation_size=" << allocation_size
                << " free_bytes=" << free_bytes
                << std::endl;
            return cudaErrorMemoryAllocation;
        }
    }

    CUmemGenericAllocationHandle allocHandle;

#if defined(USE_CUDA)
    cudaError_t ret = CUDAUtils::cu_mem_create(&allocHandle, allocation_size, device, shareable);
#else
    cudaError_t ret = CUDAUtils::cu_mem_create(&allocHandle, allocation_size, device);
#endif
    if (ret != cudaSuccess) {
        return ret;
    }

    CURESULT_CHECK(cuMemAddressReserve((CUdeviceptr *) ptr, allocation_size, 0, 0, 0));
    CURESULT_CHECK(cuMemMap((CUdeviceptr) * ptr, allocation_size, 0, allocHandle, 0));
    CUDAUtils::cu_mem_set_access(*ptr, allocation_size, device);

    {
        const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
        AllocationMetadata metadata{
            raw_size, device, tag, AllocationState::ACTIVE,
            enable_cpu_backup, CpuBackupSlot{cpu_backup_kind, nullptr, 0},
            enable_disk_backup, DiskBackupSlot{}, allocation_size, allocHandle};
#if defined(USE_CUDA)
        metadata.shareable = shareable;
        metadata.id = next_allocation_id_++;
#endif
        allocation_metadata_.emplace(*ptr, std::move(metadata));
    }

#ifdef TMS_DEBUG_LOG
    std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.malloc "
              << " ptr=" << ptr << " *ptr=" << *ptr << " raw_size=" << raw_size
              << " allocation_size=" << allocation_size
              << " allocHandle=" << allocHandle << " tag=" << tag
              << std::endl;
#endif

#endif
    return cudaSuccess;
}

cudaError_t TorchMemorySaver::free(void *ptr) {
#if TMS_ROCM_LEGACY_CHUNKED
    return ROCmHIPImplementation::rocm_free(ptr, allocation_metadata_, allocator_metadata_mutex_);

#elif defined(USE_XPU)
    return XPUImplementation::xpu_free(ptr, allocation_metadata_, allocator_metadata_mutex_);

#else
    AllocationMetadata metadata;
    {
        const std::lock_guard <std::mutex> lock(allocator_metadata_mutex_);
        if (allocation_metadata_.count(ptr) == 0) {
            return APIForwarder::call_real_cuda_free(ptr);
        }

        metadata = allocation_metadata_[ptr];
        allocation_metadata_.erase(ptr);
    }

    CUDA_ERROR_CHECK(cudaDeviceSynchronize());

    if (AllocationState::ACTIVE == metadata.state) {
        CURESULT_CHECK(cuMemUnmap((CUdeviceptr) ptr, metadata.allocation_size));
        CURESULT_CHECK(cuMemRelease(metadata.allocHandle));
    }
    CURESULT_CHECK(cuMemAddressFree((CUdeviceptr) ptr, metadata.allocation_size));

    cpu_backuper::release(metadata.cpu_backup);

    if (metadata.enable_disk_backup) {
        disk_backend_.release(metadata.disk);
    }

#ifdef TMS_DEBUG_LOG
    std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.free "
              << " ptr=" << ptr << " metadata.raw_size=" << metadata.raw_size
              << " metadata.allocation_size=" << metadata.allocation_size
              << " metadata.allocHandle=" << metadata.allocHandle << " tag=" << metadata.tag
              << std::endl;
#endif

#endif
    return cudaSuccess;
}

#if defined(USE_XPU)
uint64_t TorchMemorySaver::xpu_committed_bytes(int device_id) {
    return XPUImplementation::xpu_committed_bytes(
        device_id, allocation_metadata_, allocator_metadata_mutex_);
}

uint64_t TorchMemorySaver::xpu_leaked_bytes(int device_id) {
    return XPUImplementation::xpu_leaked_bytes(
        device_id, allocation_metadata_, allocator_metadata_mutex_);
}

uint64_t TorchMemorySaver::xpu_tracked_bytes(int device_id) {
    return XPUImplementation::xpu_tracked_bytes(
        device_id, allocation_metadata_, allocator_metadata_mutex_);
}

uint32_t TorchMemorySaver::xpu_affected_devices(const char* tag, int* out_device_ids, uint32_t capacity) {
    return XPUImplementation::xpu_affected_devices(
        tag, out_device_ids, capacity, allocation_metadata_, allocator_metadata_mutex_);
}
#endif

cudaError_t TorchMemorySaver::pause(const std::string& tag) {
#if TMS_ROCM_LEGACY_CHUNKED
    ROCmHIPImplementation::rocm_pause(tag, allocation_metadata_, allocator_metadata_mutex_);
    return cudaSuccess;

#elif defined(USE_XPU)
    return XPUImplementation::xpu_pause(tag, allocation_metadata_, allocator_metadata_mutex_);

#else
    const std::lock_guard <std::mutex> lock(allocator_metadata_mutex_);

    for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end(); ++it) {
        void *ptr = it->first;
        AllocationMetadata& metadata = it->second;

        if (!tag.empty() && metadata.tag != tag) {
            continue;
        }

        if (metadata.state != AllocationState::ACTIVE) {
            std::cerr << "[torch_memory_saver.cpp] Cannot pause allocation that is not active."
                      << " tag=" << metadata.tag << " ptr=" << std::to_string((uintptr_t)ptr)
                      << " file=" << __FILE__ << " func=" << __func__ << " line=" << __LINE__
                      << std::endl;
            exit(1);
        }

        if (metadata.enable_cpu_backup) {
            cpu_backuper::offload(ptr, metadata.raw_size, metadata.cpu_backup);
        } else if (metadata.enable_disk_backup) {
            disk_backend_.offload(ptr, metadata.raw_size, metadata.disk);
        }

        CURESULT_CHECK(cuMemUnmap((CUdeviceptr) ptr, metadata.allocation_size));
        CURESULT_CHECK(cuMemRelease(metadata.allocHandle));

        metadata.state = AllocationState::PAUSED;

#ifdef TMS_DEBUG_LOG
        std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.pause"
                  << " ptr=" << ptr << " metadata.raw_size=" << metadata.raw_size
                  << " metadata.allocation_size=" << metadata.allocation_size << " metadata.allocHandle="
                  << metadata.allocHandle << " tag=" << metadata.tag << " filter_tag=" << tag
                  << " metadata.enable_cpu_backup=" << metadata.enable_cpu_backup
                  << std::endl;
#endif
    }
    return cudaSuccess;
#endif
}

cudaError_t TorchMemorySaver::resume(const std::string& tag) {
#if TMS_ROCM_LEGACY_CHUNKED
    ROCmHIPImplementation::rocm_resume(tag, allocation_metadata_, allocator_metadata_mutex_);
    return cudaSuccess;

#elif defined(USE_XPU)
    return XPUImplementation::xpu_resume(tag, allocation_metadata_, allocator_metadata_mutex_);

#else
    const std::lock_guard <std::mutex> lock(allocator_metadata_mutex_);
    const bool retain_cpu_backup = retain_cpu_backup_.load();
#if defined(USE_CUDA)
    std::set<std::string> resumed_tags;
#endif

    for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end(); ++it) {
        void *ptr = it->first;
        AllocationMetadata &metadata = it->second;

        if (!tag.empty() && metadata.tag != tag) {
            continue;
        }

        if (metadata.state != AllocationState::PAUSED) {
            std::cerr << "[torch_memory_saver.cpp] Cannot resume allocation that is not paused. "
                      << " tag=" << metadata.tag << " ptr=" << std::to_string((uintptr_t)ptr)
                      << " file=" << __FILE__ << " func=" << __func__ << " line=" << __LINE__
                      << std::endl;
            exit(1);
        }

        CUmemGenericAllocationHandle newAllocHandle;
#if defined(USE_CUDA)
        CUDA_ERROR_CHECK(CUDAUtils::cu_mem_create(
            &newAllocHandle, metadata.allocation_size, metadata.device, metadata.shareable));
        resumed_tags.insert(metadata.tag);
#else
        CUDA_ERROR_CHECK(CUDAUtils::cu_mem_create(
            &newAllocHandle, metadata.allocation_size, metadata.device));
#endif

        CURESULT_CHECK(cuMemMap(
            (CUdeviceptr) ptr, metadata.allocation_size, 0, newAllocHandle, 0));

        CUDAUtils::cu_mem_set_access(ptr, metadata.allocation_size, metadata.device);

        if (metadata.enable_cpu_backup) {
            cpu_backuper::onload(
                ptr, metadata.raw_size, metadata.device, metadata.cpu_backup);
            if (!retain_cpu_backup) {
                cpu_backuper::release(metadata.cpu_backup);
            }
        } else if (metadata.enable_disk_backup) {
            disk_backend_.onload(ptr, metadata.raw_size, metadata.disk);
        }

#ifdef TMS_DEBUG_LOG
        std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.resume"
                  << " ptr=" << ptr << " metadata.raw_size=" << metadata.raw_size
                  << " metadata.allocation_size=" << metadata.allocation_size
                  << " (old)metadata.allocHandle=" << metadata.allocHandle
                  << " (new)newAllocHandle=" << newAllocHandle << " tag=" << metadata.tag << " filter_tag=" << tag
                  << " metadata.enable_cpu_backup=" << metadata.enable_cpu_backup
                  << std::endl;
#endif

        metadata.state = AllocationState::ACTIVE;
        metadata.allocHandle = newAllocHandle;
    }
#if defined(USE_CUDA)
    for (const std::string &resumed_tag : resumed_tags) {
        ++tag_epochs_[resumed_tag];
    }
#endif
    return cudaSuccess;
#endif
}

#if defined(USE_CUDA)
int64_t TorchMemorySaver::export_handles(
    const std::string& tag, TmsSharedAllocation* out_allocations, const size_t capacity,
    uint64_t* out_epoch, uint64_t* out_failed_address, int* out_driver_result) {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);

    std::vector<std::pair<void*, const AllocationMetadata*>> allocations;
    size_t paused = 0;
    for (const auto &kv : allocation_metadata_) {
        if (kv.second.tag != tag) {
            continue;
        }
        allocations.emplace_back(kv.first, &kv.second);
        paused += kv.second.state == AllocationState::PAUSED;
    }
    std::sort(allocations.begin(), allocations.end(), [](const auto &a, const auto &b) {
        return a.second->id < b.second->id;
    });

    const auto epoch = tag_epochs_.find(tag);
    *out_epoch = epoch == tag_epochs_.end() ? 0 : epoch->second;

    if (paused != 0) {
        return paused == allocations.size() ? TMS_EXPORT_TAG_PAUSED : TMS_EXPORT_TAG_PARTLY_PAUSED;
    }
    for (const auto &allocation : allocations) {
        if (!allocation.second->shareable) {
            *out_failed_address = (uint64_t) allocation.first;
            return TMS_EXPORT_NOT_SHAREABLE;
        }
    }
    if (allocations.size() > capacity) {
        return static_cast<int64_t>(allocations.size());
    }

    for (size_t i = 0; i < allocations.size(); ++i) {
        const AllocationMetadata &metadata = *allocations[i].second;
        int fd = -1;
        const CUresult result = cuMemExportToShareableHandle(
            &fd, metadata.allocHandle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
        if (result != CUDA_SUCCESS) {
            for (size_t j = 0; j < i; ++j) {
                close(out_allocations[j].fd);
            }
            *out_failed_address = (uint64_t) allocations[i].first;
            *out_driver_result = static_cast<int>(result);
            return TMS_EXPORT_DRIVER_REFUSED;
        }
        // An open descriptor keeps the device memory after pause(): a process started
        // by exec must not inherit one.
        SIMPLE_CHECK(fcntl(fd, F_SETFD, FD_CLOEXEC) == 0, "fcntl(FD_CLOEXEC) failed on an exported descriptor");
        out_allocations[i] = TmsSharedAllocation{
            metadata.id, (uint64_t) allocations[i].first, metadata.allocation_size,
            static_cast<int32_t>(metadata.device), fd};
    }
    return static_cast<int64_t>(allocations.size());
}

uint64_t TorchMemorySaver::get_tag_epoch(const std::string& tag) {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
    const auto epoch = tag_epochs_.find(tag);
    return epoch == tag_epochs_.end() ? 0 : epoch->second;
}

uint64_t TorchMemorySaver::get_tag_bytes(const std::string& tag) {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
    uint64_t bytes = 0;
    for (const auto &kv : allocation_metadata_) {
        if (kv.second.tag == tag) {
            bytes += kv.second.allocation_size;
        }
    }
    return bytes;
}
#endif

uint8_t* TorchMemorySaver::get_cpu_backup_pointer(const uint8_t* query_gpu_ptr, uint64_t query_size) {
    const std::lock_guard <std::mutex> lock(allocator_metadata_mutex_);

    for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end(); ++it) {
        uint8_t *ptr = (uint8_t*) it->first;
        AllocationMetadata &metadata = it->second;

#if TMS_ROCM_LEGACY_CHUNKED || defined(USE_XPU)
        size_t total_size = metadata.aligned_size;
#else
        size_t total_size = metadata.raw_size;
#endif

        if ((ptr <= query_gpu_ptr) && (query_gpu_ptr + query_size <= ptr + total_size)) {
            const size_t offset = query_gpu_ptr - ptr;
            // Disk-backed allocations have no CPU-resident copy; callers must use the resumed GPU tensor.
            if (metadata.enable_disk_backup) {
                return nullptr;
            }
            if (metadata.state == AllocationState::ACTIVE) {
                return metadata.cpu_backup.data == nullptr
                    ? nullptr
                    : (uint8_t*) metadata.cpu_backup.data + offset;
            } else {
                SIMPLE_CHECK(nullptr != metadata.cpu_backup.data,
                    "get_cpu_backup_pointer: found paused allocation but cpu_backup does not exist, do you forget to enable cpu backup");
                return (uint8_t*) metadata.cpu_backup.data + offset;
            }
        }
    }

    std::cerr << "[torch_memory_saver.cpp] get_cpu_backup_pointer fail to find backup "
              << " query_gpu_ptr=" << query_gpu_ptr << " query_size=" << query_size
              << std::endl;
    exit(1);
}
