#pragma once
#include "checkpoint.hpp"
#include "dense.hpp"
#include "numeric.hpp"
#include "thread_pool.hpp"
#ifdef _WIN32
#include <windows.h>
#include <wincodec.h>
#else
#include <cstdio>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace inkling {

constexpr int VISION_HIDDEN = 1024;
constexpr int VISION_LAYERS = 23;
constexpr int VISION_HEADS = 16;
constexpr int VISION_HEAD_DIM = 64;
constexpr int VISION_MLP_DIM = 4096;
constexpr int VISION_PATCH_SIZE = 20;
constexpr int VISION_MERGE_SIZE = 2;
constexpr int VISION_TOKEN_SIZE = VISION_PATCH_SIZE * VISION_MERGE_SIZE; // 40
constexpr int VISION_PATCH_DIM = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE; // 1200
constexpr int VISION_POSEMB_GRID = 32;
constexpr int VISION_PROJ_HIDDEN = 4096;
constexpr int VISION_TEXT_HIDDEN = 2304;
constexpr float VISION_LN_EPS = 1e-5f;
constexpr float VISION_ROPE_THETA = 10000.0f;

struct DecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba; // width * height * 4
};

struct PreprocessedImage {
    int rows = 0; // height in LLM image tokens
    int cols = 0; // width in LLM image tokens
    std::vector<float> patches; // [rows * cols * 4, 1200]
};

inline std::vector<uint8_t> decode_base64(const std::string& in) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = kDec[c];
        if (d == -1) continue;
        val = (val << 6) + uint32_t(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(uint8_t((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

#ifndef _WIN32
// ffmpeg turns any image it knows into PAM: a short text header and RGBA bytes. The input goes through an unnamed memory file.
inline DecodedImage decode_image_bytes(const uint8_t* data, size_t size) {
    require(data && size > 0, "Empty image data");
    struct Input { int fd; ~Input() { if (fd >= 0) ::close(fd); } } in{memfd_create("inkling-image", 0)};
    require(in.fd >= 0, "memfd_create failed for image");
    for (size_t done = 0; done < size;) {
        const ssize_t n = ::write(in.fd, data + done, size - done);
        require(n > 0, "Cannot buffer image data");
        done += size_t(n);
    }
    const std::string cmd = "ffmpeg -v error -nostdin -threads 1 -i /proc/self/fd/" + std::to_string(in.fd) +
                            " -frames:v 1 -f image2pipe -c:v pam -pix_fmt rgba - 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    require(pipe != nullptr, "Cannot start ffmpeg (needed to decode images)");
    constexpr size_t kMaxBytes = size_t(512) * 1024 * 1024;
    std::string out;
    std::vector<char> buf(1 << 16);
    for (size_t n; out.size() < kMaxBytes && (n = fread(buf.data(), 1, buf.size(), pipe)) > 0;) out.append(buf.data(), n);
    const int status = pclose(pipe);
    const size_t end = out.find("ENDHDR\n");
    require(status == 0 && end != std::string::npos, "ffmpeg could not decode the image");
    DecodedImage img;
    const size_t w = out.find("WIDTH "), h = out.find("HEIGHT ");
    require(w < end && h < end, "Invalid decoded image header");
    img.width = std::stoi(out.substr(w + 6)); img.height = std::stoi(out.substr(h + 7));
    require(img.width > 0 && img.height > 0 && out.size() - (end + 7) == size_t(img.width) * img.height * 4, "Invalid decoded image size");
    img.rgba.assign(out.begin() + ptrdiff_t(end + 7), out.end());
    return img;
}

inline DecodedImage decode_image_file(const std::filesystem::path& path) {
    FILE* f = fopen(path.c_str(), "rb");
    require(f != nullptr, "Cannot open image file: " + path.string());
    std::vector<uint8_t> buf;
    std::error_code ec;
    const auto len = std::filesystem::file_size(path, ec);
    bool ok = !ec && len > 0 && len <= 128ULL * 1024 * 1024;
    if (ok) { buf.resize(size_t(len)); ok = fread(buf.data(), 1, buf.size(), f) == buf.size(); }
    fclose(f);
    require(ok, "Failed to read image file: " + path.string());
    return decode_image_bytes(buf.data(), buf.size());
}
#else
inline DecodedImage decode_image_bytes(const uint8_t* data, size_t size) {
    require(data && size > 0, "Empty image data");
    HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr_com);

    struct ComGuard {
        bool init;
        IWICImagingFactory* factory = nullptr;
        IWICBitmapDecoder* decoder = nullptr;
        IWICBitmapFrameDecode* frame = nullptr;
        IWICFormatConverter* conv = nullptr;
        IStream* stream = nullptr;
        HGLOBAL hmem = nullptr;
        ~ComGuard() {
            if (conv) conv->Release();
            if (frame) frame->Release();
            if (decoder) decoder->Release();
            if (stream) stream->Release();
            if (factory) factory->Release();
            if (init) CoUninitialize();
        }
    } g{did_init};

    require(SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                       IID_PPV_ARGS(&g.factory))),
            "Failed to create WICImagingFactory");

    g.hmem = GlobalAlloc(GMEM_MOVEABLE, size);
    require(g.hmem != nullptr, "GlobalAlloc failed for image stream");
    void* ptr = GlobalLock(g.hmem);
    require(ptr != nullptr, "GlobalLock failed");
    std::memcpy(ptr, data, size);
    GlobalUnlock(g.hmem);

    if (FAILED(CreateStreamOnHGlobal(g.hmem, TRUE, &g.stream))) {
        GlobalFree(g.hmem);
        throw std::runtime_error("CreateStreamOnHGlobal failed");
    }
    require(SUCCEEDED(g.factory->CreateDecoderFromStream(g.stream, nullptr, WICDecodeMetadataCacheOnDemand, &g.decoder)),
            "WIC failed to decode image");
    require(SUCCEEDED(g.decoder->GetFrame(0, &g.frame)), "WIC failed to get image frame");
    UINT w = 0, h = 0;
    require(SUCCEEDED(g.frame->GetSize(&w, &h)) && w > 0 && h > 0, "Invalid image dimensions");

    require(SUCCEEDED(g.factory->CreateFormatConverter(&g.conv)), "WIC failed to create format converter");
    require(SUCCEEDED(g.conv->Initialize(g.frame, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone,
                                         nullptr, 0.0, WICBitmapPaletteTypeCustom)),
            "WIC failed to convert image to RGBA");

    DecodedImage img;
    img.width = int(w);
    img.height = int(h);
    img.rgba.resize(size_t(w) * size_t(h) * 4);
    require(SUCCEEDED(g.conv->CopyPixels(nullptr, w * 4, UINT(img.rgba.size()), img.rgba.data())),
            "WIC CopyPixels failed");
    return img;
}

inline DecodedImage decode_image_file(const std::filesystem::path& path) {
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    require(f != INVALID_HANDLE_VALUE, "Cannot open image file: " + path.string());
    LARGE_INTEGER len{};
    bool ok = GetFileSizeEx(f, &len) && len.QuadPart > 0 && len.QuadPart <= 128LL * 1024 * 1024;
    std::vector<uint8_t> buf(ok ? size_t(len.QuadPart) : 0);
    DWORD rd = 0;
    if (ok) ok = ReadFile(f, buf.data(), DWORD(buf.size()), &rd, nullptr) && rd == buf.size();
    CloseHandle(f);
    require(ok, "Failed to read image file: " + path.string());
    return decode_image_bytes(buf.data(), buf.size());
}

#endif

inline DecodedImage decode_image_url(const std::string& url) {
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        require(comma != std::string::npos, "Invalid data URL");
        std::string meta = url.substr(0, comma);
        require(meta.find(";base64") != std::string::npos, "Only base64 data URLs are supported");
        auto bytes = decode_base64(url.substr(comma + 1));
        return decode_image_bytes(bytes.data(), bytes.size());
    }
    return decode_image_file(std::filesystem::path(url));
}

// Reproduces Inkling2ImageProcessor + Inkling2VisionEmbeddings patchification:
// - Composites RGBA over 8x8 (204/153) checkerboard
// - Pads right/bottom to multiples of 40 with -1.0 on 0..255 scale
// - Rescales by 1/255 and normalizes with mean=0.5, std=0.5
// - Emits 20x20x3 patches in 2x2 spatial-merge-block order
inline PreprocessedImage preprocess_rgba_image(const DecodedImage& img) {
    require(img.width > 0 && img.height > 0 && img.rgba.size() == size_t(img.width) * img.height * 4,
            "Invalid RGBA image");
    PreprocessedImage out;
    out.rows = (img.height + VISION_TOKEN_SIZE - 1) / VISION_TOKEN_SIZE;
    out.cols = (img.width + VISION_TOKEN_SIZE - 1) / VISION_TOKEN_SIZE;
    const int num_patches = out.rows * out.cols * VISION_MERGE_SIZE * VISION_MERGE_SIZE;
    out.patches.resize(size_t(num_patches) * VISION_PATCH_DIM);

    constexpr float kRescale = 1.0f / 255.0f;
    constexpr float kPadNorm = (-1.0f * kRescale - 0.5f) / 0.5f;

    for (int br = 0; br < out.rows; ++br) {
        for (int bc = 0; bc < out.cols; ++bc) {
            const int tok_idx = br * out.cols + bc;
            for (int ir = 0; ir < VISION_MERGE_SIZE; ++ir) {
                for (int ic = 0; ic < VISION_MERGE_SIZE; ++ic) {
                    const int patch_idx = tok_idx * 4 + ir * 2 + ic;
                    float* dst = out.patches.data() + size_t(patch_idx) * VISION_PATCH_DIM;
                    const int y0 = (br * 2 + ir) * VISION_PATCH_SIZE;
                    const int x0 = (bc * 2 + ic) * VISION_PATCH_SIZE;
                    for (int py = 0; py < VISION_PATCH_SIZE; ++py) {
                        const int y = y0 + py;
                        for (int px = 0; px < VISION_PATCH_SIZE; ++px) {
                            const int x = x0 + px;
                            float* pdst = dst + (py * VISION_PATCH_SIZE + px) * 3;
                            if (y < img.height && x < img.width) {
                                const uint8_t* p = img.rgba.data() + (size_t(y) * img.width + x) * 4;
                                const int a = p[3];
                                if (a == 255) {
                                    pdst[0] = (float(p[0]) * kRescale - 0.5f) / 0.5f;
                                    pdst[1] = (float(p[1]) * kRescale - 0.5f) / 0.5f;
                                    pdst[2] = (float(p[2]) * kRescale - 0.5f) / 0.5f;
                                } else {
                                    const int bg = (((y >> 3) + (x >> 3)) & 1) == 0 ? 204 : 153;
                                    const int r = (int(p[0]) * a + bg * (255 - a) + 127) / 255;
                                    const int g = (int(p[1]) * a + bg * (255 - a) + 127) / 255;
                                    const int b = (int(p[2]) * a + bg * (255 - a) + 127) / 255;
                                    pdst[0] = (float(r) * kRescale - 0.5f) / 0.5f;
                                    pdst[1] = (float(g) * kRescale - 0.5f) / 0.5f;
                                    pdst[2] = (float(b) * kRescale - 0.5f) / 0.5f;
                                }
                            } else {
                                pdst[0] = kPadNorm;
                                pdst[1] = kPadNorm;
                                pdst[2] = kPadNorm;
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

struct VisionLayerWeights {
    const uint16_t* ln1_w = nullptr;
    const uint16_t* ln1_b = nullptr;
    const uint16_t* ln2_w = nullptr;
    const uint16_t* ln2_b = nullptr;
    const uint16_t* ls1_g = nullptr;
    const uint16_t* ls2_g = nullptr;

    const uint8_t* q_w = nullptr;
    const uint16_t* q_b = nullptr;
    const uint8_t* k_w = nullptr;
    const uint16_t* k_b = nullptr;
    const uint8_t* v_w = nullptr;
    const uint16_t* v_b = nullptr;
    const uint8_t* out_w = nullptr;
    const uint16_t* out_b = nullptr;

    const uint8_t* fc1_w = nullptr;
    const uint16_t* fc1_b = nullptr;
    const uint8_t* fc2_w = nullptr;
    const uint16_t* fc2_b = nullptr;
};

class VisionModel {
    const uint8_t* patch_embed_w_ = nullptr;   // BF16 [1024, 1200]
    const uint16_t* pos_embed_w_ = nullptr;    // BF16 [1024, 1024]
    std::vector<float> cls_embed_;             // F32 [1024] = class_embedding + cls_position_embedding
    const uint16_t* ln_pre_w_ = nullptr;       // BF16 [1024]
    const uint16_t* ln_pre_b_ = nullptr;       // BF16 [1024]
    std::array<VisionLayerWeights, VISION_LAYERS> layers_{};
    const uint8_t* proj_in_w_ = nullptr;       // BF16 [4096, 4096]
    const uint8_t* proj_out_w_ = nullptr;      // BF16 [2304, 4096]
    std::array<float, 16> inv_freq_{};

    static const uint16_t* bf16_ptr(const Checkpoint& c, const std::string& name) {
        auto it = c.tensors.find(name);
        require(it != c.tensors.end(), "Missing vision tensor: " + name);
        require(it->second.dtype == "BF16", "Expected BF16 tensor: " + name);
        return reinterpret_cast<const uint16_t*>(it->second.data);
    }

    static const uint8_t* bf16_bytes(const Checkpoint& c, const std::string& name) {
        auto it = c.tensors.find(name);
        require(it != c.tensors.end(), "Missing vision tensor: " + name);
        require(it->second.dtype == "BF16", "Expected BF16 tensor: " + name);
        return it->second.data;
    }

    static void layer_norm_batch(const float* x, const uint16_t* w, const uint16_t* b,
                                 float* out, int tokens, int dim, ThreadPool& pool) {
        auto run = [&](int begin, int end) {
            for (int t = begin; t < end; ++t) {
                const float* src = x + size_t(t) * dim;
                float* dst = out + size_t(t) * dim;
                float32x4_t s = vdupq_n_f32(0.f);
                for (int i = 0; i < dim; i += 4) s = vaddq_f32(s, vld1q_f32(src + i));
                const float mean = vaddvq_f32(s) / float(dim);
                const float32x4_t mv = vdupq_n_f32(mean);
                float32x4_t v = vdupq_n_f32(0.f);
                for (int i = 0; i < dim; i += 4) {
                    float32x4_t d = vsubq_f32(vld1q_f32(src + i), mv);
                    v = vmlaq_f32(v, d, d);
                }
                const float inv_std = 1.0f / std::sqrt(vaddvq_f32(v) / float(dim) + VISION_LN_EPS);
                const float32x4_t iv = vdupq_n_f32(inv_std);
                for (int i = 0; i < dim; i += 4) {
                    float32x4_t norm = vmulq_f32(vsubq_f32(vld1q_f32(src + i), mv), iv);
                    float32x4_t wv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w + i), 16));
                    float32x4_t bv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + i), 16));
                    vst1q_f32(dst + i, vmlaq_f32(bv, norm, wv));
                }
            }
        };
        if (tokens < 8) run(0, tokens);
        else pool.parallel_for(0, tokens, run);
    }

    static void add_bias_batch(float* out, const uint16_t* bias, int tokens, int dim) {
        for (int t = 0; t < tokens; ++t) {
            float* dst = out + size_t(t) * dim;
            for (int i = 0; i < dim; i += 4) {
                float32x4_t bv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(bias + i), 16));
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), bv));
            }
        }
    }

    static void gelu_exact_batch(float* x, size_t n, ThreadPool& pool) {
        constexpr float kInvSqrt2 = 0.70710678118654752440f;
        auto run = [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                float v = x[i];
                x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
            }
        };
        if (n < 4096) run(0, int(n));
        else pool.parallel_for(0, int(n), run);
    }

    static void apply_axial_rope(float* q, float* k, const int* pos_h, const int* pos_w,
                                 int seq_len, const std::array<float, 16>& inv_freq) {
        for (int t = 0; t < seq_len; ++t) {
            float cw[16], sw[16], ch[16], sh[16];
            const float fw_base = float(pos_w[t]);
            const float fh_base = float(pos_h[t]);
            for (int j = 0; j < 16; ++j) {
                const float aw = fw_base * inv_freq[j];
                const float ah = fh_base * inv_freq[j];
                cw[j] = std::cos(aw); sw[j] = std::sin(aw);
                ch[j] = std::cos(ah); sh[j] = std::sin(ah);
            }
            for (int h = 0; h < VISION_HEADS; ++h) {
                float* qh = q + (size_t(t) * VISION_HEADS + h) * VISION_HEAD_DIM;
                float* kh = k + (size_t(t) * VISION_HEADS + h) * VISION_HEAD_DIM;
                for (int j = 0; j < 16; ++j) {
                    const int i0 = 2 * j, i1 = 2 * j + 1;
                    const float q0 = qh[i0], q1 = qh[i1];
                    qh[i0] = q0 * cw[j] - q1 * sw[j];
                    qh[i1] = q1 * cw[j] + q0 * sw[j];
                    const float k0 = kh[i0], k1 = kh[i1];
                    kh[i0] = k0 * cw[j] - k1 * sw[j];
                    kh[i1] = k1 * cw[j] + k0 * sw[j];

                    const int j0 = 32 + 2 * j, j1 = 32 + 2 * j + 1;
                    const float q2 = qh[j0], q3 = qh[j1];
                    qh[j0] = q2 * ch[j] - q3 * sh[j];
                    qh[j1] = q3 * ch[j] + q2 * sh[j];
                    const float k2 = kh[j0], k3 = kh[j1];
                    kh[j0] = k2 * ch[j] - k3 * sh[j];
                    kh[j1] = k3 * ch[j] + k2 * sh[j];
                }
            }
        }
    }

public:
    void init(const Checkpoint& ckpt) {
        patch_embed_w_ = bf16_bytes(ckpt, "model.visual.backbone.embeddings.patch_embedding.weight");
        pos_embed_w_ = bf16_ptr(ckpt, "model.visual.backbone.embeddings.position_embedding");
        const uint16_t* cls_w = bf16_ptr(ckpt, "model.visual.backbone.embeddings.class_embedding");
        const uint16_t* cls_pos = bf16_ptr(ckpt, "model.visual.backbone.embeddings.cls_position_embedding");
        cls_embed_.resize(VISION_HIDDEN);
        for (int i = 0; i < VISION_HIDDEN; ++i) cls_embed_[i] = bf16(cls_w[i]) + bf16(cls_pos[i]);

        ln_pre_w_ = bf16_ptr(ckpt, "model.visual.backbone.ln_pre.weight");
        ln_pre_b_ = bf16_ptr(ckpt, "model.visual.backbone.ln_pre.bias");

        for (int L = 0; L < VISION_LAYERS; ++L) {
            auto& lw = layers_[L];
            const std::string p = "model.visual.backbone.layers." + std::to_string(L) + ".";
            lw.ln1_w = bf16_ptr(ckpt, p + "ln_1.weight");
            lw.ln1_b = bf16_ptr(ckpt, p + "ln_1.bias");
            lw.ln2_w = bf16_ptr(ckpt, p + "ln_2.weight");
            lw.ln2_b = bf16_ptr(ckpt, p + "ln_2.bias");
            lw.ls1_g = bf16_ptr(ckpt, p + "ls_1.gamma");
            lw.ls2_g = bf16_ptr(ckpt, p + "ls_2.gamma");

            lw.q_w = bf16_bytes(ckpt, p + "self_attn.q_proj.weight");
            lw.q_b = bf16_ptr(ckpt, p + "self_attn.q_proj.bias");
            lw.k_w = bf16_bytes(ckpt, p + "self_attn.k_proj.weight");
            lw.k_b = bf16_ptr(ckpt, p + "self_attn.k_proj.bias");
            lw.v_w = bf16_bytes(ckpt, p + "self_attn.v_proj.weight");
            lw.v_b = bf16_ptr(ckpt, p + "self_attn.v_proj.bias");
            lw.out_w = bf16_bytes(ckpt, p + "self_attn.out_proj.weight");
            lw.out_b = bf16_ptr(ckpt, p + "self_attn.out_proj.bias");

            lw.fc1_w = bf16_bytes(ckpt, p + "mlp.c_fc.weight");
            lw.fc1_b = bf16_ptr(ckpt, p + "mlp.c_fc.bias");
            lw.fc2_w = bf16_bytes(ckpt, p + "mlp.c_proj.weight");
            lw.fc2_b = bf16_ptr(ckpt, p + "mlp.c_proj.bias");
        }

        proj_in_w_ = bf16_bytes(ckpt, "model.visual.proj_in.weight");
        proj_out_w_ = bf16_bytes(ckpt, "model.visual.proj_out.weight");

        const int spatial_dim = VISION_HEAD_DIM / 2; // 32
        for (int j = 0; j < 16; ++j) {
            inv_freq_[j] = 1.0f / std::pow(VISION_ROPE_THETA, float(2 * j) / float(spatial_dim));
        }
    }

    // Encodes one preprocessed image into [rows * cols, 2304] LLM input embeddings.
    std::vector<float> encode(const PreprocessedImage& img, ThreadPool& pool) const {
        const int num_img_tokens = img.rows * img.cols;
        const int num_patches = num_img_tokens * 4;
        const int seq_len = 1 + num_patches;
        const int grid_h = img.rows * VISION_MERGE_SIZE;
        const int grid_w = img.cols * VISION_MERGE_SIZE;

        std::vector<float> hidden(size_t(seq_len) * VISION_HIDDEN);
        std::memcpy(hidden.data(), cls_embed_.data(), VISION_HIDDEN * sizeof(float));

        // 1. Patch embedding: [num_patches, 1200] -> [num_patches, 1024]
        dense_bf16_batch(patch_embed_w_, img.patches.data(), hidden.data() + VISION_HIDDEN,
                         num_patches, VISION_HIDDEN, VISION_PATCH_DIM, pool);

        // 2. Bilinear position embedding interpolation + 1-indexed 2D RoPE coords
        std::vector<int> pos_h(seq_len, 0), pos_w(seq_len, 0);
        for (int br = 0; br < img.rows; ++br) {
            for (int bc = 0; bc < img.cols; ++bc) {
                for (int ir = 0; ir < 2; ++ir) {
                    for (int ic = 0; ic < 2; ++ic) {
                        const int p_idx = (br * img.cols + bc) * 4 + ir * 2 + ic;
                        const int r = br * 2 + ir;
                        const int c = bc * 2 + ic;
                        pos_h[1 + p_idx] = r + 1;
                        pos_w[1 + p_idx] = c + 1;

                        const float src_r = (float(r) + 0.5f) * float(VISION_POSEMB_GRID) / float(grid_h) - 0.5f;
                        const float src_c = (float(c) + 0.5f) * float(VISION_POSEMB_GRID) / float(grid_w) - 0.5f;
                        const float fr = std::floor(src_r);
                        const float fc = std::floor(src_c);
                        const int r0 = std::clamp(int(fr), 0, VISION_POSEMB_GRID - 1);
                        const int r1 = std::clamp(int(fr) + 1, 0, VISION_POSEMB_GRID - 1);
                        const int c0 = std::clamp(int(fc), 0, VISION_POSEMB_GRID - 1);
                        const int c1 = std::clamp(int(fc) + 1, 0, VISION_POSEMB_GRID - 1);
                        const float wr0 = std::max(0.0f, 1.0f - std::fabs(src_r - fr));
                        const float wr1 = std::max(0.0f, 1.0f - std::fabs(src_r - fr - 1.0f));
                        const float wc0 = std::max(0.0f, 1.0f - std::fabs(src_c - fc));
                        const float wc1 = std::max(0.0f, 1.0f - std::fabs(src_c - fc - 1.0f));

                        const uint16_t* e00 = pos_embed_w_ + size_t(r0 * VISION_POSEMB_GRID + c0) * VISION_HIDDEN;
                        const uint16_t* e01 = pos_embed_w_ + size_t(r0 * VISION_POSEMB_GRID + c1) * VISION_HIDDEN;
                        const uint16_t* e10 = pos_embed_w_ + size_t(r1 * VISION_POSEMB_GRID + c0) * VISION_HIDDEN;
                        const uint16_t* e11 = pos_embed_w_ + size_t(r1 * VISION_POSEMB_GRID + c1) * VISION_HIDDEN;
                        const float w00 = wr0 * wc0, w01 = wr0 * wc1, w10 = wr1 * wc0, w11 = wr1 * wc1;

                        float* dst = hidden.data() + size_t(1 + p_idx) * VISION_HIDDEN;
                        for (int d = 0; d < VISION_HIDDEN; ++d) {
                            dst[d] += w00 * bf16(e00[d]) + w01 * bf16(e01[d]) +
                                      w10 * bf16(e10[d]) + w11 * bf16(e11[d]);
                        }
                    }
                }
            }
        }

        // 3. Pre-LayerNorm
        layer_norm_batch(hidden.data(), ln_pre_w_, ln_pre_b_, hidden.data(), seq_len, VISION_HIDDEN, pool);

        // Scratch buffers for encoder layers
        std::vector<float> norm_buf(size_t(seq_len) * VISION_HIDDEN);
        std::vector<float> q(size_t(seq_len) * VISION_HIDDEN);
        std::vector<float> k(size_t(seq_len) * VISION_HIDDEN);
        std::vector<float> v(size_t(seq_len) * VISION_HIDDEN);
        std::vector<float> attn_out(size_t(seq_len) * VISION_HIDDEN);
        std::vector<float> proj_out(size_t(seq_len) * VISION_HIDDEN);
        std::vector<float> mlp_mid(size_t(seq_len) * VISION_MLP_DIM);

        // 4. 23 Vision Encoder Layers
        for (int L = 0; L < VISION_LAYERS; ++L) {
            const auto& lw = layers_[L];

            layer_norm_batch(hidden.data(), lw.ln1_w, lw.ln1_b, norm_buf.data(), seq_len, VISION_HIDDEN, pool);
            dense_bf16_batch(lw.q_w, norm_buf.data(), q.data(), seq_len, VISION_HIDDEN, VISION_HIDDEN, pool);
            dense_bf16_batch(lw.k_w, norm_buf.data(), k.data(), seq_len, VISION_HIDDEN, VISION_HIDDEN, pool);
            dense_bf16_batch(lw.v_w, norm_buf.data(), v.data(), seq_len, VISION_HIDDEN, VISION_HIDDEN, pool);
            add_bias_batch(q.data(), lw.q_b, seq_len, VISION_HIDDEN);
            add_bias_batch(k.data(), lw.k_b, seq_len, VISION_HIDDEN);
            add_bias_batch(v.data(), lw.v_b, seq_len, VISION_HIDDEN);
            apply_axial_rope(q.data(), k.data(), pos_h.data(), pos_w.data(), seq_len, inv_freq_);

            // Non-causal multi-head self-attention across all seq_len tokens
            const float attn_scale = 1.0f / std::sqrt(float(VISION_HEAD_DIM));
            pool.parallel_for(0, VISION_HEADS * seq_len, [&](int begin, int end) {
                std::vector<float> scores(seq_len);
                for (int idx = begin; idx < end; ++idx) {
                    const int h = idx / seq_len;
                    const int qt = idx % seq_len;
                    const float* qvec = q.data() + (size_t(qt) * VISION_HEADS + h) * VISION_HEAD_DIM;
                    float max_s = -1e30f;
                    for (int kt = 0; kt < seq_len; ++kt) {
                        const float* kvec = k.data() + (size_t(kt) * VISION_HEADS + h) * VISION_HEAD_DIM;
                        float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
                        for (int d = 0; d < VISION_HEAD_DIM; d += 8) {
                            acc0 = vmlaq_f32(acc0, vld1q_f32(qvec + d), vld1q_f32(kvec + d));
                            acc1 = vmlaq_f32(acc1, vld1q_f32(qvec + d + 4), vld1q_f32(kvec + d + 4));
                        }
                        const float s = vaddvq_f32(vaddq_f32(acc0, acc1)) * attn_scale;
                        scores[kt] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.f;
                    for (int kt = 0; kt < seq_len; ++kt) {
                        scores[kt] = std::exp(scores[kt] - max_s);
                        sum_e += scores[kt];
                    }
                    const float inv_sum = 1.0f / sum_e;
                    float* out_h = attn_out.data() + (size_t(qt) * VISION_HEADS + h) * VISION_HEAD_DIM;
                    std::fill(out_h, out_h + VISION_HEAD_DIM, 0.f);
                    for (int kt = 0; kt < seq_len; ++kt) {
                        const float32x4_t wv = vdupq_n_f32(scores[kt] * inv_sum);
                        const float* vvec = v.data() + (size_t(kt) * VISION_HEADS + h) * VISION_HEAD_DIM;
                        for (int d = 0; d < VISION_HEAD_DIM; d += 4) {
                            vst1q_f32(out_h + d, vmlaq_f32(vld1q_f32(out_h + d), vld1q_f32(vvec + d), wv));
                        }
                    }
                }
            });

            dense_bf16_batch(lw.out_w, attn_out.data(), proj_out.data(), seq_len, VISION_HIDDEN, VISION_HIDDEN, pool);
            add_bias_batch(proj_out.data(), lw.out_b, seq_len, VISION_HIDDEN);
            for (int t = 0; t < seq_len; ++t) {
                float* hdst = hidden.data() + size_t(t) * VISION_HIDDEN;
                const float* psrc = proj_out.data() + size_t(t) * VISION_HIDDEN;
                for (int d = 0; d < VISION_HIDDEN; ++d) hdst[d] += bf16(lw.ls1_g[d]) * psrc[d];
            }

            layer_norm_batch(hidden.data(), lw.ln2_w, lw.ln2_b, norm_buf.data(), seq_len, VISION_HIDDEN, pool);
            dense_bf16_batch(lw.fc1_w, norm_buf.data(), mlp_mid.data(), seq_len, VISION_MLP_DIM, VISION_HIDDEN, pool);
            add_bias_batch(mlp_mid.data(), lw.fc1_b, seq_len, VISION_MLP_DIM);
            gelu_exact_batch(mlp_mid.data(), size_t(seq_len) * VISION_MLP_DIM, pool);
            dense_bf16_batch(lw.fc2_w, mlp_mid.data(), proj_out.data(), seq_len, VISION_HIDDEN, VISION_MLP_DIM, pool);
            add_bias_batch(proj_out.data(), lw.fc2_b, seq_len, VISION_HIDDEN);
            for (int t = 0; t < seq_len; ++t) {
                float* hdst = hidden.data() + size_t(t) * VISION_HIDDEN;
                const float* psrc = proj_out.data() + size_t(t) * VISION_HIDDEN;
                for (int d = 0; d < VISION_HIDDEN; ++d) hdst[d] += bf16(lw.ls2_g[d]) * psrc[d];
            }
        }

        // 5. Merger: skip CLS token (index 0), project [num_img_tokens, 4096] -> [num_img_tokens, 2304]
        std::vector<float> merger_mid(size_t(num_img_tokens) * VISION_PROJ_HIDDEN);
        dense_bf16_batch(proj_in_w_, hidden.data() + VISION_HIDDEN, merger_mid.data(),
                         num_img_tokens, VISION_PROJ_HIDDEN, VISION_PROJ_HIDDEN, pool);
        gelu_exact_batch(merger_mid.data(), merger_mid.size(), pool);

        std::vector<float> out_embeds(size_t(num_img_tokens) * VISION_TEXT_HIDDEN);
        dense_bf16_batch(proj_out_w_, merger_mid.data(), out_embeds.data(),
                         num_img_tokens, VISION_TEXT_HIDDEN, VISION_PROJ_HIDDEN, pool);
        return out_embeds;
    }
};

} // namespace inkling
