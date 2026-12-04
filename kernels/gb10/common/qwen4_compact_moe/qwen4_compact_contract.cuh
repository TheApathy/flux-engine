// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace flash_next_orig_i640_prefill {

constexpr uint64_t MAGIC = 0x4f52494749363430ULL;
constexpr uint32_t VERSION = 1;
#ifndef OI640_HIDDEN
#define OI640_HIDDEN 2560
#endif
#ifndef OI640_INTER
#define OI640_INTER 640
#endif
#ifndef OI640_EXPERTS
#define OI640_EXPERTS 512
#endif
#ifndef OI640_TOP_K
#define OI640_TOP_K 10
#endif
constexpr uint32_t HIDDEN = OI640_HIDDEN;
constexpr uint32_t INTER = OI640_INTER;
constexpr uint32_t EXPERTS = OI640_EXPERTS;
constexpr uint32_t TOP_K = OI640_TOP_K;
constexpr uint32_t TILE_M = 64;
constexpr uint32_t TILE_N = 64;
#ifndef OI640_STEP_K
#define OI640_STEP_K 16
#endif
#ifndef OI640_TRANSPOSED
#define OI640_TRANSPOSED 0
#endif
static_assert(OI640_TRANSPOSED == 0 || OI640_TRANSPOSED == 1);
constexpr uint32_t STEP_K = OI640_STEP_K;
static_assert(STEP_K == 16 || STEP_K == 32);
constexpr uint32_t PAD_K = 2;
constexpr uint32_t GROUP_K = 16;
constexpr uint32_t FIXED_GRID = 4096;
constexpr uint32_t M_SMALL = 2013;
constexpr uint32_t M_GATE_LARGE = 8192;
constexpr uint32_t M_LARGE = 65536;
constexpr uint32_t MAX_EXPANDED = M_LARGE * TOP_K;
// Fixed 10,752-item ABI capacity so `sizeof(Workspace) == 86064` across all Qwen4 shapes.
constexpr uint32_t MAX_WORK_ITEMS = 10752;
static_assert((MAX_EXPANDED + TILE_M - 1) / TILE_M + EXPERTS <= MAX_WORK_ITEMS);

enum Status : int {
    PENDING = -1,
    BUILDING = -2,
    PLANNED = 1,
    ERR_ABI = 10,
    ERR_ALIGNMENT = 11,
    ERR_ALIAS = 12,
    ERR_OFFSETS = 13,
    ERR_TOKEN = 14,
    ERR_CAPACITY = 15,
    ERR_PLAN = 16,
    ERR_GEOMETRY = 17,
    ERR_POINTER = 18,
};

struct alignas(16) Contract {
    uint64_t magic;
    uint32_t version;
    uint32_t rows;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t experts;
    uint32_t top_k;
    uint32_t expanded;
    uint32_t m_tile;
    uint32_t n_tile;
    uint32_t fixed_grid;
    uint32_t max_work_items;
    uint32_t workspace_bytes;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct WorkItem {
    uint32_t expert;
    uint32_t m_tile;
};

struct alignas(16) Workspace {
    uint64_t ready_magic;
    uint32_t version;
    uint32_t rows;
    uint32_t expanded;
    uint32_t work_count;
    uint32_t active_experts;
    uint32_t max_rows;
    union {
        uint32_t reserved;
        uint32_t next_task_gu;
    };
    uint32_t next_task_dn;
    uint64_t census_hash;
    WorkItem items[MAX_WORK_ITEMS];
};

static_assert(MAX_WORK_ITEMS == 10752);
static_assert(sizeof(Contract) == 64);
static_assert(sizeof(WorkItem) == 8);
static_assert(sizeof(Workspace) == 86064);
static_assert(offsetof(Workspace, next_task_gu) == 32);
static_assert(offsetof(Workspace, next_task_dn) == 36);
static_assert(offsetof(Workspace, census_hash) == 40);
static_assert(offsetof(Workspace, items) == 48);

__host__ __device__ __forceinline__ bool supported_rows(uint32_t rows) {
#ifdef ATLAS_QWEN4_MOE_COMPACT_CONTRACT
    return rows >= 2 && rows <= M_LARGE;
#else
    if (rows == M_GATE_LARGE) return true;
    return rows == M_SMALL || rows == M_LARGE;
#endif
}

__host__ __device__ __forceinline__ bool contract_ok(const Contract* c) {
    return c != nullptr && c->magic == MAGIC && c->version == VERSION &&
        supported_rows(c->rows) && c->hidden == HIDDEN && c->intermediate == INTER &&
        c->experts == EXPERTS && c->top_k == TOP_K && c->expanded == c->rows * TOP_K &&
        c->m_tile == TILE_M && c->n_tile == TILE_N && c->fixed_grid == FIXED_GRID &&
        c->max_work_items == MAX_WORK_ITEMS && c->workspace_bytes == sizeof(Workspace) &&
        c->reserved0 == 0 && c->reserved1 == 0;
}

__device__ __forceinline__ bool workspace_ok(const Workspace* w, const Contract* c) {
    return w != nullptr && w->ready_magic == MAGIC && w->version == VERSION &&
        w->rows == c->rows && w->expanded == c->expanded &&
        w->work_count <= MAX_WORK_ITEMS &&
        w->active_experts <= EXPERTS &&
        (w->work_count == 0) == (w->active_experts == 0) && w->reserved == 0;
}

__device__ __forceinline__ bool workspace_ok_worksteal(const Workspace* w, const Contract* c) {
    return w != nullptr && w->ready_magic == MAGIC && w->version == VERSION &&
        w->rows == c->rows && w->expanded == c->expanded &&
        w->work_count <= MAX_WORK_ITEMS &&
        w->active_experts <= EXPERTS &&
        (w->work_count == 0) == (w->active_experts == 0);
}

__device__ __forceinline__ void fail(int* status, int code) {
    if (status != nullptr) atomicCAS(status, PLANNED, code);
}

} // namespace flash_next_orig_i640_prefill
