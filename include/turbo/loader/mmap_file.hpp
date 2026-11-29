#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace turbo {

// Read-only RAII memory map of a whole file. Weights are never copied to the
// heap: tensors bind directly to pointers inside this mapping.
//   POSIX : open + mmap(PROT_READ, MAP_SHARED)
//   Win32 : CreateFileW + CreateFileMappingW + MapViewOfFile(FILE_MAP_READ)
class MmapFile {
private:
    void* data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif

    void release() {
#ifdef _WIN32
        if (data_) UnmapViewOfFile(data_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        mapping_ = nullptr;
        file_ = INVALID_HANDLE_VALUE;
#else
        if (data_) munmap(data_, size_);
        if (fd_ != -1) close(fd_);
        fd_ = -1;
#endif
        data_ = nullptr;
        size_ = 0;
    }

public:
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    explicit MmapFile(const std::string& filepath) {
#ifdef _WIN32
        // Convert UTF-8 path to UTF-16 so non-ASCII paths work.
        int wlen = MultiByteToWideChar(CP_UTF8, 0, filepath.c_str(), -1, nullptr, 0);
        std::wstring wpath(wlen > 0 ? wlen - 1 : 0, L'\0');
        if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, filepath.c_str(), -1, wpath.data(), wlen);

        file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("Failed to open file: " + filepath);
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(file_, &sz)) {
            release();
            throw std::runtime_error("Failed to stat file: " + filepath);
        }
        size_ = static_cast<size_t>(sz.QuadPart);
        if (size_ == 0) {
            release();
            throw std::runtime_error("File is empty: " + filepath);
        }
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            release();
            throw std::runtime_error("Failed to create file mapping: " + filepath);
        }
        data_ = MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
        if (!data_) {
            release();
            throw std::runtime_error("Failed to map view of file: " + filepath);
        }
#else
        fd_ = open(filepath.c_str(), O_RDONLY);
        if (fd_ == -1) {
            throw std::runtime_error("Failed to open file: " + filepath);
        }
        struct stat sb;
        if (fstat(fd_, &sb) == -1) {
            release();
            throw std::runtime_error("Failed to stat file: " + filepath);
        }
        size_ = static_cast<size_t>(sb.st_size);
        if (size_ == 0) {
            release();
            throw std::runtime_error("File is empty: " + filepath);
        }
        void* p = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            release();
            throw std::runtime_error("Failed to mmap file: " + filepath);
        }
        data_ = p;
#ifdef MADV_WILLNEED
        madvise(data_, size_, MADV_WILLNEED);
#endif
#endif
    }

    ~MmapFile() { release(); }

    const void* data() const { return data_; }
    size_t size() const { return size_; }
};

} // namespace turbo
