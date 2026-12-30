#pragma once

#include <mcblas/mcblas.h>
#include <mcr/mc_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

enum CBLAS_LAYOUT { CblasRowMajor };
enum CBLAS_TRANSPOSE { CblasNoTrans, CblasTrans };

static void maca_check(mcError_t status) {
    if (status != mcSuccess) {
        throw std::runtime_error("MACA runtime error: " + std::to_string(status));
    }
}

static void maca_check_blas(mcblasStatus_t status) {
    if (status != MCBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("mcBLAS error: " + std::to_string(status));
    }
}

struct maca_buffer {
    void * data = nullptr;
    size_t capacity = 0;

    void reserve(size_t bytes) {
        if (bytes > capacity) {
            if (data) {
                maca_check(mcFree(data));
                data = nullptr;
                capacity = 0;
            }
            maca_check(mcMalloc(&data, bytes));
            capacity = bytes;
        }
    }

    ~maca_buffer() { if (data) { mcFree(data); } }
};

struct maca_blas_workspace {
    mcblasHandle_t handle = nullptr;
    maca_buffer a, b, c;
    maca_blas_workspace() { maca_check_blas(mcblasCreate(&handle)); }
    ~maca_blas_workspace() { mcblasDestroy(handle); }
};

static bool maca_blas_available() {
    static const bool available = [] {
        int devices = 0;
        return !std::getenv("GGML_MACA_BLAS_DISABLE") && mcGetDeviceCount(&devices) == mcSuccess && devices > 0;
    }();
    return available;
}

static size_t maca_matrix_bytes(int rows, int cols, int stride) {
    if (rows < 1 || cols < 1 || stride < cols ||
        size_t(rows) > std::numeric_limits<size_t>::max() / sizeof(float) / stride) {
        throw std::runtime_error("Invalid mcBLAS dimensions");
    }
    return ((size_t(rows) - 1) * stride + cols) * sizeof(float);
}

static void cblas_sgemm(CBLAS_LAYOUT, CBLAS_TRANSPOSE trans_a, CBLAS_TRANSPOSE trans_b,
                        int m, int n, int k, float alpha, const float * a, int lda,
                        const float * b, int ldb, float beta, float * c, int ldc) {
    static thread_local maca_blas_workspace workspace;
    const auto a_bytes = trans_a == CblasNoTrans ? maca_matrix_bytes(m, k, lda) : maca_matrix_bytes(k, m, lda);
    const auto b_bytes = trans_b == CblasNoTrans ? maca_matrix_bytes(k, n, ldb) : maca_matrix_bytes(n, k, ldb);
    const auto c_bytes = maca_matrix_bytes(m, n, ldc);
    workspace.a.reserve(a_bytes);
    workspace.b.reserve(b_bytes);
    workspace.c.reserve(c_bytes);
    maca_check(mcMemcpy(workspace.a.data, a, a_bytes, mcMemcpyHostToDevice));
    maca_check(mcMemcpy(workspace.b.data, b, b_bytes, mcMemcpyHostToDevice));
    if (beta != 0.0f || ldc != n) {
        maca_check(mcMemcpy(workspace.c.data, c, c_bytes, mcMemcpyHostToDevice));
    }
    // Column-major view of the row-major result: C^T = B^T A^T.
    maca_check_blas(mcblasSgemm(workspace.handle,
        trans_b == CblasNoTrans ? MCBLAS_OP_N : MCBLAS_OP_T,
        trans_a == CblasNoTrans ? MCBLAS_OP_N : MCBLAS_OP_T,
        n, m, k, &alpha, static_cast<const float *>(workspace.b.data), ldb,
        static_cast<const float *>(workspace.a.data), lda, &beta, static_cast<float *>(workspace.c.data), ldc));
    maca_check(mcMemcpy(c, workspace.c.data, c_bytes, mcMemcpyDeviceToHost));
    if (std::getenv("GGML_MACA_BLAS_TRACE")) {
        std::fprintf(stderr, "MXPILOT_MCBLAS_SGEMM %d %d %d\n", m, n, k);
    }
}
