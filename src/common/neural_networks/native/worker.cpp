// Dedicated evaluation-only LibTorch process. stdout is exclusively framed IPC.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/core/InferenceMode.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(THETA_CUDA_MEMORY_STATS) && __has_include(<cuda_runtime_api.h>)
#include <c10/cuda/CUDACachingAllocator.h>
#define THETA_HAS_CUDA_MEMORY_STATS 1
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <bcrypt.h>
#include <fcntl.h>
#include <io.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <cerrno>
#include <openssl/sha.h>
#include <signal.h>
#endif

namespace {
using Bytes = std::vector<uint8_t>;
constexpr uint64_t maxFrameBytes = 1024ULL * 1024 * 1024;
constexpr size_t maxErrorBytes = 4096;

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

uint64_t product(uint64_t first, uint64_t second) {
    require(!second || first <= static_cast<uint64_t>(INT64_MAX) / second,
            "Tensor dimensions exceed supported size");
    return first * second;
}

void watchParent(int argc, char** argv) {
    if (argc == 1) return;
    require(argc == 3 && std::string(argv[1]) == "--parent-pid", "Invalid native worker arguments");
    uint64_t pid = 0;
    const std::string encoded(argv[2]);
    require(!encoded.empty() && encoded.size() <= 10, "Invalid native parent process ID");
    for (const char digit : encoded) {
        require(digit >= '0' && digit <= '9', "Invalid native parent process ID");
        pid = pid * 10 + uint64_t(digit - '0');
    }
    require(pid && pid <= UINT32_MAX, "Invalid native parent process ID");
#ifdef _WIN32
    HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    require(process != nullptr, "Could not monitor native worker parent");
    std::thread([process]() {
        while (WaitForSingleObject(process, 100) == WAIT_TIMEOUT) {}
        CloseHandle(process);
        std::_Exit(3);
    }).detach();
#else
    require(pid <= uint64_t(std::numeric_limits<pid_t>::max()), "Invalid native parent process ID");
    std::thread([pid]() {
        while (true) {
            if (kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH) std::_Exit(3);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }).detach();
#endif
}

struct Reader {
    const Bytes& data;
    size_t position = 0;

    const uint8_t* take(size_t count) {
        require(count <= data.size() - position, "Truncated request payload");
        const uint8_t* result = data.data() + position;
        position += count;
        return result;
    }
    uint32_t u32() {
        const auto* value = take(4);
        return uint32_t(value[0]) | (uint32_t(value[1]) << 8) |
               (uint32_t(value[2]) << 16) | (uint32_t(value[3]) << 24);
    }
    uint64_t u64() {
        const uint64_t low = u32();
        return low | (uint64_t(u32()) << 32);
    }
    void finish() const { require(position == data.size(), "Unexpected request payload bytes"); }
};

void append32(Bytes& target, uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) target.push_back(uint8_t(value >> shift));
}
void append64(Bytes& target, uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) target.push_back(uint8_t(value >> shift));
}
void respond(uint32_t status, const Bytes& payload) {
    require(payload.size() <= UINT32_MAX, "Response exceeds protocol size");
    Bytes header;
    append32(header, status);
    append32(header, static_cast<uint32_t>(payload.size()));
    std::cout.write(reinterpret_cast<const char*>(header.data()), header.size());
    if (!payload.empty()) std::cout.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    std::cout.flush();
    require(bool(std::cout), "Response pipe closed");
}

void readFile(std::ifstream& stream, void* target, uint64_t bytes) {
    require(bytes <= uint64_t(std::numeric_limits<std::streamsize>::max()), "File read exceeds supported size");
    stream.read(static_cast<char*>(target), static_cast<std::streamsize>(bytes));
    require(bool(stream), "Incomplete model file read");
}

std::array<uint8_t, 32> hashFile(std::ifstream& stream, uint64_t fileSize) {
    std::array<uint8_t, 32> result{};
    Bytes buffer(1024 * 1024);
#ifdef _WIN32
    struct HashHandles {
        BCRYPT_ALG_HANDLE algorithm = nullptr;
        BCRYPT_HASH_HANDLE hash = nullptr;
        Bytes object;
        ~HashHandles() {
            if (hash) BCryptDestroyHash(hash);
            if (algorithm) BCryptCloseAlgorithmProvider(algorithm, 0);
        }
    } handles;
    require(BCryptOpenAlgorithmProvider(&handles.algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) >= 0,
            "Could not initialize SHA256 provider");
    ULONG objectBytes = 0, returned = 0;
    require(BCryptGetProperty(handles.algorithm, BCRYPT_OBJECT_LENGTH,
                             reinterpret_cast<PUCHAR>(&objectBytes), sizeof(objectBytes), &returned, 0) >= 0,
            "Could not query SHA256 provider");
    handles.object.resize(objectBytes);
    require(BCryptCreateHash(handles.algorithm, &handles.hash, handles.object.data(), objectBytes,
                            nullptr, 0, 0) >= 0, "Could not initialize SHA256 hash");
#else
    SHA256_CTX hash;
    require(SHA256_Init(&hash) == 1, "Could not initialize SHA256 hash");
#endif
    stream.seekg(0);
    uint64_t remaining = fileSize;
    while (remaining) {
        const auto amount = static_cast<size_t>(std::min<uint64_t>(remaining, buffer.size()));
        readFile(stream, buffer.data(), amount);
#ifdef _WIN32
        require(BCryptHashData(handles.hash, buffer.data(), static_cast<ULONG>(amount), 0) >= 0,
                "Could not hash model file");
#else
        require(SHA256_Update(&hash, buffer.data(), amount) == 1, "Could not hash model file");
#endif
        remaining -= amount;
    }
#ifdef _WIN32
    require(BCryptFinishHash(handles.hash, result.data(), result.size(), 0) >= 0,
            "Could not complete SHA256 hash");
#else
    require(SHA256_Final(result.data(), &hash) == 1, "Could not complete SHA256 hash");
#endif
    return result;
}

void finite(const float* values, uint64_t count) {
    for (uint64_t index = 0; index < count; ++index)
        require(std::isfinite(values[index]), "Tensor contains non-finite values");
}

struct Model {
    uint32_t kind = 0, nKlines = 0, width = 0, hidden = 0;
    c10::Device device{c10::kCPU};
    std::vector<at::Tensor> weights;
    at::Tensor flatRnnWeights;

    at::Tensor forward(const at::Tensor& input) const {
        at::Tensor features;
        size_t outputIndex;
        if (kind == 1) {
            features = at::relu(at::linear(input.flatten(1), weights[0], weights[1]));
            outputIndex = 2;
        } else if (kind == 2) {
            features = at::relu(at::conv1d(input.transpose(1, 2), weights[0], weights[1],
                                         {1}, {1}, {1}, 1)).mean(2);
            outputIndex = 2;
        } else {
            auto initial = at::zeros({1, input.size(0), int64_t(hidden)}, input.options());
            auto sequence = std::get<0>(at::rnn_tanh(input, initial,
                at::TensorList(weights.data(), 4), true, 1, 0.0, false, false, true));
            features = sequence.select(1, sequence.size(1) - 1);
            outputIndex = 4;
        }
        return at::sigmoid(at::linear(features, weights[outputIndex], weights[outputIndex + 1]));
    }
};

struct Owner {
    uint32_t modelId;
    at::Tensor input;
};

class Worker {
    std::unordered_map<uint32_t, Model> models;
    std::unordered_map<uint32_t, Owner> owners;

    Model& model(uint32_t id) {
        auto found = models.find(id);
        require(found != models.end(), "Model is not loaded");
        return found->second;
    }

    Bytes load(Reader& reader) {
        const auto id = reader.u32();
        require(models.find(id) == models.end(), "Model ID is already loaded");
        Model loaded;
        loaded.kind = reader.u32();
        const auto requestedDevice = reader.u32();
        loaded.nKlines = reader.u32();
        loaded.width = reader.u32();
        loaded.hidden = reader.u32();
        const auto pathLength = reader.u32();
        require(loaded.kind >= 1 && loaded.kind <= 3, "Unsupported model architecture");
        require(requestedDevice <= 2, "Unsupported execution device");
        require(loaded.nKlines && loaded.width && loaded.hidden, "Model dimensions must be positive");
        require(pathLength && pathLength <= 32768 * 4, "Invalid model path length");
        const auto* pathBytes = reader.take(pathLength);
        std::string path(reinterpret_cast<const char*>(pathBytes), pathLength);
        require(path.find('\0') == std::string::npos, "Model path contains a null byte");
        auto filePath = std::filesystem::u8path(path);
        require(filePath.is_absolute(), "Model path must be absolute");
        std::array<uint8_t, 32> expectedHash{};
        std::memcpy(expectedHash.data(), reader.take(expectedHash.size()), expectedHash.size());

        std::vector<std::vector<int64_t>> shapes;
        const auto hidden = int64_t(loaded.hidden), width = int64_t(loaded.width);
        if (loaded.kind == 1) shapes = {{hidden, int64_t(product(loaded.nKlines, loaded.width))}, {hidden}};
        else if (loaded.kind == 2) shapes = {{hidden, width, 3}, {hidden}};
        else shapes = {{hidden, width}, {hidden, hidden}, {hidden}, {hidden}};
        shapes.push_back({1, hidden});
        shapes.push_back({1});
        struct Region { uint64_t offset, bytes; };
        std::vector<Region> regions;
        for (const auto& shape : shapes) {
            Region region{reader.u64(), reader.u64()};
            uint64_t expectedBytes = sizeof(float);
            for (auto dimension : shape) expectedBytes = product(expectedBytes, uint64_t(dimension));
            require(region.bytes == expectedBytes, "Model tensor byte count does not match architecture");
            regions.push_back(region);
        }
        reader.finish();

#ifdef _WIN32
        // Keep writers and renames excluded through both hashing and tensor reads.
        struct FileReadLock {
            HANDLE handle;
            ~FileReadLock() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }
        } readLock{CreateFileW(filePath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)};
        require(readLock.handle != INVALID_HANDLE_VALUE, "Could not lock explicit model file for reading");
#endif
        std::ifstream stream(filePath, std::ios::binary | std::ios::ate);
        require(bool(stream), "Could not open explicit model file");
        const auto end = stream.tellg();
        require(end >= 8, "Model file is too short");
        const auto fileSize = uint64_t(end);
        stream.seekg(0);
        std::array<uint8_t, 8> headerBytes{};
        readFile(stream, headerBytes.data(), headerBytes.size());
        uint64_t headerLength = 0;
        for (unsigned index = 0; index < 8; ++index) headerLength |= uint64_t(headerBytes[index]) << (index * 8);
        require(headerLength >= 2 && headerLength <= fileSize - 8 && headerLength <= 100ULL * 1024 * 1024,
                "Invalid safetensors header length");
        auto ordered = regions;
        std::sort(ordered.begin(), ordered.end(), [](const Region& a, const Region& b) { return a.offset < b.offset; });
        uint64_t previousEnd = 8 + headerLength;
        for (const auto& region : ordered) {
            require(region.offset >= previousEnd && region.offset <= fileSize && region.bytes <= fileSize - region.offset,
                    "Model tensor file regions overlap or exceed file bounds");
            previousEnd = region.offset + region.bytes;
        }
        require(hashFile(stream, fileSize) == expectedHash, "Model SHA256 digest changed before native load");

        const bool cudaAvailable = at::detail::getCUDAHooks().getNumGPUs() > 0;
        require(requestedDevice != 1 || cudaAvailable, "CUDA was explicitly requested but is unavailable");
        const bool useCuda = requestedDevice == 1 || (requestedDevice == 2 && cudaAvailable);
        loaded.device = useCuda ? c10::Device(c10::kCUDA, 0) : c10::Device(c10::kCPU);
        for (size_t index = 0; index < regions.size(); ++index) {
            auto tensor = at::empty(shapes[index], at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
            stream.seekg(static_cast<std::streamoff>(regions[index].offset));
            readFile(stream, tensor.data_ptr<float>(), regions[index].bytes);
            finite(tensor.data_ptr<float>(), tensor.numel());
            loaded.weights.push_back(tensor.to(loaded.device));
        }
        // RNNBase.flatten_parameters uses the same mode (RNN_TANH=1), four
        // parameters per layer and one non-bidirectional, unprojected layer.
        if (useCuda && loaded.kind == 3 && at::_use_cudnn_rnn_flatten_weight())
            loaded.flatRnnWeights = at::_cudnn_rnn_flatten_weight(
                at::TensorList(loaded.weights.data(), 4), 4, loaded.width, 1,
                loaded.hidden, 0, 1, true, false);
        models.emplace(id, std::move(loaded));
        Bytes response;
        append32(response, useCuda ? 1 : 0);
        return response;
    }

    Bytes update(Reader& reader) {
        const auto modelId = reader.u32(), ownerId = reader.u32();
        const auto batch = reader.u32(), kind = reader.u32(), count = reader.u32();
        auto& selected = model(modelId);
        require(batch && kind <= 1, "Invalid owner batch or transfer kind");
        const auto elements = product(product(batch, selected.nKlines), selected.width);
        require(uint64_t(count) * (kind == 1 ? 8 : 4) == reader.data.size() - reader.position,
                "Tensor transfer byte count does not match payload");
        auto previous = owners.find(ownerId);
        require(previous == owners.end() || previous->second.modelId == modelId, "Owner belongs to another model");
        std::vector<int64_t> indices;
        if (kind == 1) {
            require(previous != owners.end() && previous->second.input.size(0) == batch,
                    "Persistent tensor requires a complete synchronization");
            require(count <= elements, "Tensor patch exceeds owner size");
            indices.reserve(count);
            std::unordered_set<uint32_t> seen;
            seen.reserve(count);
            for (uint32_t index = 0; index < count; ++index) {
                const auto position = reader.u32();
                require(position < elements && seen.insert(position).second, "Invalid or duplicate tensor patch index");
                indices.push_back(position);
            }
        } else require(count == elements, "Complete tensor byte count does not match owner shape");
        const auto* encoded = reader.take(size_t(count) * sizeof(float));
        reader.finish();
        auto values = at::empty({int64_t(count)}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
        if (count) std::memcpy(values.data_ptr<float>(), encoded, size_t(count) * sizeof(float));
        finite(values.data_ptr<float>(), count);
        try {
            if (kind == 0) {
                auto source = values.view({int64_t(batch), int64_t(selected.nKlines), int64_t(selected.width)});
                if (previous != owners.end() && previous->second.input.size(0) == batch)
                    previous->second.input.copy_(source);
                else owners.insert_or_assign(ownerId, Owner{modelId, source.to(selected.device)});
            } else if (count) {
                auto positions = at::empty({int64_t(count)}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
                std::memcpy(positions.data_ptr<int64_t>(), indices.data(), size_t(count) * sizeof(int64_t));
                previous->second.input.view({-1}).index_copy_(0, positions.to(selected.device), values.to(selected.device));
            }
        } catch (...) {
            owners.erase(ownerId);
            throw;
        }
        return {};
    }

    Bytes infer(Reader& reader) {
        const auto modelId = reader.u32(), count = reader.u32();
        auto& selected = model(modelId);
        require(count && count <= 1024, "Inference owner batch must contain 1 to 1024 owners");
        std::vector<at::Tensor> inputs;
        inputs.reserve(count);
        uint64_t rows = 0;
        for (uint32_t index = 0; index < count; ++index) {
            auto found = owners.find(reader.u32());
            require(found != owners.end() && found->second.modelId == modelId,
                    "Inference owner is not synchronized to this model");
            require(rows <= UINT32_MAX - uint64_t(found->second.input.size(0)), "Inference batch exceeds protocol size");
            rows += found->second.input.size(0);
            inputs.push_back(found->second.input);
        }
        reader.finish();
        require(rows <= (UINT32_MAX - sizeof(double)) / sizeof(float), "Inference response exceeds protocol size");
        auto input = inputs.size() == 1 ? inputs[0] : at::cat(inputs, 0);
        // Finish input copies and concatenation before timing the actual forward.
        if (selected.device.is_cuda()) at::detail::getCUDAHooks().deviceSynchronize(0);
        const auto started = std::chrono::steady_clock::now();
        auto scores = selected.forward(input).to(at::kCPU).contiguous();
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        require(scores.scalar_type() == at::kFloat && scores.numel() == int64_t(rows), "Invalid native score shape");
        finite(scores.data_ptr<float>(), rows);
        Bytes response(sizeof(double) + rows * sizeof(float));
        std::memcpy(response.data(), &elapsed, sizeof(elapsed));
        std::memcpy(response.data() + sizeof(elapsed), scores.data_ptr<float>(), rows * sizeof(float));
        return response;
    }

public:
    Bytes execute(uint32_t opcode, const Bytes& payload) {
        Reader reader{payload};
        if (opcode == 1) return load(reader);
        if (opcode == 2) return update(reader);
        if (opcode == 3) return infer(reader);
        if (opcode == 4) {
            const auto id = reader.u32();
            reader.finish();
            owners.erase(id);
        } else if (opcode == 5) {
            const auto id = reader.u32();
            reader.finish();
            for (const auto& item : owners) require(item.second.modelId != id, "Model still has active owners");
            models.erase(id);
        } else if (opcode == 6) {
            reader.finish();
            owners.clear();
            models.clear();
        } else if (opcode == 7) {
            reader.finish();
            uint64_t allocated = 0, reserved = 0;
#ifdef THETA_HAS_CUDA_MEMORY_STATS
            if (at::detail::getCUDAHooks().hasPrimaryContext(0)) {
                const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
                allocated = stats.allocated_bytes[0].current;
                reserved = stats.reserved_bytes[0].current;
            }
#endif
            Bytes response;
            append64(response, allocated);
            append64(response, reserved);
            return response;
        } else throw std::runtime_error("Unsupported native inference operation");
        return {};
    }
};
} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    static_assert(sizeof(float) == 4 && sizeof(double) == 8, "Protocol requires IEEE float sizes");
    const uint32_t byteOrder = 1;
    if (*reinterpret_cast<const uint8_t*>(&byteOrder) != 1) return 2;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        watchParent(argc, argv);
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
        c10::InferenceMode inferenceMode;
        Worker worker;
        while (true) {
            Bytes header(8);
            std::cin.read(reinterpret_cast<char*>(header.data()), header.size());
            if (std::cin.gcount() == 0 && std::cin.eof()) return 0;
            require(bool(std::cin), "Truncated native request header");
            Reader reader{header};
            const auto opcode = reader.u32(), size = reader.u32();
            require(size <= maxFrameBytes, "Native request exceeds maximum frame size");
            Bytes payload(size);
            if (size) std::cin.read(reinterpret_cast<char*>(payload.data()), payload.size());
            require(bool(std::cin), "Truncated native request body");
            try {
                auto response = worker.execute(opcode, payload);
                respond(0, response);
                if (opcode == 6) return 0;
            } catch (const std::exception& error) {
                std::string message = error.what();
                message.resize(std::min(message.size(), maxErrorBytes));
                respond(1, Bytes(message.begin(), message.end()));
            }
        }
    } catch (const std::exception& error) {
        std::string message = error.what();
        message.resize(std::min(message.size(), maxErrorBytes));
        try { respond(1, Bytes(message.begin(), message.end())); } catch (...) {}
        return 1;
    }
}
