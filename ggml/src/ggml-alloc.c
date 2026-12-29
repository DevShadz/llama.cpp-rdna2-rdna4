#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// GGML_GLU_INPLACE (on unless 0): a GLU may take the memory of its gate, so an FFN's gate, up and GLU output
// are not all live at once.  The allocator's own preconditions do the gating -- the parent must have the same
// layout (the two-input form: the one-input form halves ne[0] and never qualifies) and exactly one reader with
// no views -- so the saving is the gate buffer itself: Qwen3.8-27B UD-Q4_K_XL, 1 GPU, -ub 2048, -fa 1, -c 16384:
// 624.97 -> 475.37 MiB of compute buffer, and +7.1 % greedy decode on the 35B-A3B host-expert shape at
// -ncmoe 40 --host-experts pool (see WORKLOG.md r323 and benchmarks/2026-11-19-glu-inplace.md).  The kernels
// that write a GLU read the element at index i of BOTH operands before writing index i of the output, so
// dst == src0 is safe on the CPU (ggml_vec_*glu_*, no restrict), CUDA/HIP (unary_gated_op_kernel), Metal
// (kernel_*glu), Vulkan/SYCL/WebGPU/OpenCL (one element per invocation).  Only the GATE is ever taken (see
// ggml_gallocr_allocate_node): a backend whose gated GLU is a chain would break on the up operand.
// The switch exists for A/B and bisection; text and prefill logits are bit-identical with it on and off
// (KLD 0.000000 / same-top-p 100.000 % on the canonical point).
static bool ggml_glu_inplace(void) {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("GGML_GLU_INPLACE");
        on = e == NULL || atoi(e) != 0;
    }
    return on != 0;
}

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        case GGML_OP_GLU:
            return ggml_glu_inplace();

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define GGML_VBUFFER_MAX_CHUNKS 16

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= GGML_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == GGML_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    // a zero-size alloc takes no space; an empty block inserted inside a free block would stop it from merging with its neighbours
    if (size == 0) {
        return;
    }

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_max_size(struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

// TODO #42: let a buffer type opt in to allocating each compute chunk with a small "reasonable overhead"
// so that a later graph whose layout needs a little more room does not force a grow-in-place
// reallocation.
//
// `ggml_gallocr_reserve_n_impl` sizes the compute buffer from a *measure* graph.  A runtime graph can
// carry a different live-tensor set (the host-expert staging table, the MTP taps), so it can need a
// little more: measured 6564 MiB -> 6780 MiB (+3.3 %) on a 2-GPU server, and a 11765.52 MiB allocation
// in the failing cli case.  The growth is a `ggml_vbuffer_free` immediately followed by a larger
// allocation, so it needs a *contiguous* block BIGGER than the one it just gave back -- free VRAM
// elsewhere does not help, which is why handing the leftover VRAM to the MoE expert-cache arena made
// this fail, and why freeing arena tables fixes it.
//
// Padding the allocation (not the layout) is what makes the difference: the realloc trigger is
// `new_chunk_size > cur_chunk_size`, and `cur_chunk_size` is the *allocated* size, so a growth inside
// the slack simply does not trigger.  Note this is NOT the same as reserving more tokens -- a token
// slack adds tensors to the layout and moves the peak with it, whereas this only enlarges the buffer
// underneath the layout's existing offsets.  (An earlier session tested the token slack, concluded
// "a headroom does not help", and that conclusion does not apply here.)
//
// The slack is **opt-in per buffer type** (`get_compute_margin_pct`), so a backend that does not set it
// gets byte-for-byte the allocation size it always got: the default is 0 and only the RDNA/ROCm path
// opts in (see the note in `common.cuh`).  It is also compute-only by construction -- `ggml_vbuffer_alloc`
// has a single call site and it always passes `GGML_BACKEND_BUFFER_USAGE_COMPUTE`; model weights go
// through `ggml_backend_buft_alloc_buffer_n_plan` instead, so they are untouched.
static size_t ggml_vbuffer_chunk_alloc_size(ggml_backend_buffer_type_t buft, size_t chunk_size, enum ggml_backend_buffer_usage usage) {
    if (usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE || chunk_size == 0 || chunk_size > SIZE_MAX / 2) {
        return chunk_size;
    }
    // OPEN 2: chunk-quantized allocation.  Round the chunk up to whole `chunk` units and add ONE spare
    // unit, so the grow-in-place realloc only fires when the layout crosses the next high-water mark
    // instead of on every few-percent growth.  The allocated size is what the realloc trigger compares
    // against (`new_chunk_size > cur_chunk_size`), so growth inside the spare costs nothing, and the
    // spare unit is also the mapped over-read guard at the end of the buffer.  Uniform units are what
    // lets the VMM pool treat workspace and arena memory as interchangeable.
    const size_t chunk = ggml_backend_buft_get_compute_chunk_bytes(buft);
    if (chunk > 0) {
        const size_t n_units = (chunk_size + chunk - 1) / chunk + 1;
        return n_units * chunk;
    }
    const size_t margin_pct = ggml_backend_buft_get_compute_margin_pct(buft);
    if (margin_pct == 0) {
        return chunk_size;   // no opt-in (the default): exactly the size that has always been used
    }
    return chunk_size + chunk_size / 100 * margin_pct;
}

// with min_sizes, every chunk n is at least min_sizes[n] bytes
static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, const size_t * min_sizes, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < GGML_VBUFFER_MAX_CHUNKS; n++) {
        size_t layout_size = n < talloc->n_chunks ? talloc->chunks[n]->max_size : 0;
        // Reserve the layout's size plus the compute-buffer margin, so a later, slightly larger layout
        // reuses this buffer instead of freeing it and asking for a bigger contiguous block.
        size_t chunk_size = ggml_vbuffer_chunk_alloc_size(buft, layout_size, usage);
        if (min_sizes != NULL && min_sizes[n] > chunk_size) {
            chunk_size = min_sizes[n];
        }
        if (n >= talloc->n_chunks && chunk_size == 0) {
            break;
        }
        buf->chunks[n] = ggml_backend_buft_alloc_buffer_usage(buft, chunk_size, usage);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}

// true if a reset frees state of the tensors in the buffer (e.g. tensor extras)
static bool ggml_vbuffer_has_reset(struct vbuffer * buf) {
    return buf->chunks[0] != NULL && buf->chunks[0]->iface.reset != NULL;
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    size_t alloc_size;
    bool allocated;
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

// the compute buffers of an allocator and of its children, see ggml_gallocr_new_child
struct ggml_gallocr_buf_pool {
    int n_users; // the allocators that use the buffers
    struct vbuffer ** buffers; // [n_buffers]
    int n_buffers;
    uint64_t gen; // incremented when an allocator reallocates a buffer, or resets a buffer whose reset frees tensor state
};

#define GGML_GALLOCR_MAX_CACHED_LAYOUTS 4

struct ggml_gallocr_layout {
    struct node_alloc * node_allocs; // [cap_nodes]
    int n_nodes;
    int cap_nodes;

    struct leaf_alloc * leaf_allocs; // [cap_leafs]
    int n_leafs;
    int cap_leafs;

    uint64_t fp;
    uint64_t buft_fp;

    // true when node_allocs/leaf_allocs describe a layout that the currently allocated buffers can
    // actually hold.  Cleared when a reserve fails to allocate one of the buffers (or when another
    // reserve grows and reallocates a buffer), because reusing stale offsets or chunk indices against
    // resized/missing buffers would be invalid.
    bool valid;
    bool probe_pending;
};

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct ggml_gallocr_buf_pool * pool;
    struct vbuffer ** buffers; // [n_buffers], pool->buffers
    uint64_t alloc_gen; // pool->gen at the last ggml_gallocr_alloc_graph, UINT64_MAX if none
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct ggml_gallocr_layout layouts[GGML_GALLOCR_MAX_CACHED_LAYOUTS];
    int active_layout;
    int next_evict;
};

static struct ggml_gallocr_buf_pool * ggml_gallocr_buf_pool_new(int n_bufs) {
    struct ggml_gallocr_buf_pool * pool = (struct ggml_gallocr_buf_pool *)calloc(1, sizeof(struct ggml_gallocr_buf_pool));
    GGML_ASSERT(pool != NULL);

    pool->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(pool->buffers != NULL);

    pool->n_buffers = n_bufs;
    pool->n_users   = 1;

    return pool;
}

static void ggml_gallocr_buf_pool_release(struct ggml_gallocr_buf_pool * pool) {
    if (--pool->n_users > 0) {
        return;
    }
    for (int i = 0; i < pool->n_buffers; i++) {
        // skip if already freed
        bool freed = false;
        for (int j = 0; j < i; j++) {
            if (pool->buffers[j] == pool->buffers[i]) {
                freed = true;
                break;
            }
        }
        if (!freed) {
            ggml_vbuffer_free(pool->buffers[i]);
        }
    }
    free(pool->buffers);
    free(pool);
}

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->pool = ggml_gallocr_buf_pool_new(n_bufs);
    galloc->buffers = galloc->pool->buffers;
    galloc->alloc_gen = UINT64_MAX;

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

ggml_gallocr_t ggml_gallocr_new_child(ggml_gallocr_t parent) {
    ggml_gallocr_t galloc = ggml_gallocr_new_n(parent->bufts, parent->n_buffers);

    ggml_gallocr_buf_pool_release(galloc->pool);

    galloc->pool = parent->pool;
    galloc->pool->n_users++;
    galloc->buffers = galloc->pool->buffers;

    return galloc;
}

bool ggml_gallocr_buf_pool_shared(ggml_gallocr_t galloc) {
    return galloc->pool->n_users > 1;
}

bool ggml_gallocr_can_reuse(ggml_gallocr_t galloc) {
    return galloc->alloc_gen == galloc->pool->gen;
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    if (galloc->pool != NULL) {
        ggml_gallocr_buf_pool_release(galloc->pool);
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    free(galloc->bufts);
    free(galloc->buf_tallocs);
    for (int s = 0; s < GGML_GALLOCR_MAX_CACHED_LAYOUTS; s++) {
        free(galloc->layouts[s].node_allocs);
        free(galloc->layouts[s].leaf_allocs);
    }
    free(galloc);
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static uint64_t ggml_gallocr_buft_fp(
        ggml_gallocr_t galloc, const struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < graph->n_nodes; i++) {
        const uintptr_t p = (uintptr_t) galloc->bufts[get_node_buffer_id(node_buffer_ids, i)];
        h = (h ^ (uint64_t) p) * 1099511628211ull;
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        const uintptr_t p = (uintptr_t) galloc->bufts[get_node_buffer_id(leaf_buffer_ids, i)];
        h = (h ^ (uint64_t) p) * 1099511628211ull;
    }
    h = (h ^ ((uint64_t) graph->n_nodes << 32 | (uint32_t) graph->n_leafs)) * 1099511628211ull;
    return h;
}

// FNV-1a over a per-tensor descriptor: a fingerprint of everything the linear-scan layout depends
// on -- the node/leaf order, the op (which decides in-place eligibility), the element type and shape
// (which decide the sizes) and the input/output/compute flags (outputs are never freed, and inputs
// are allocated up front, so both change the plan).  Two graphs with the same fingerprint get the
// same layout; a different one must not reuse node_allocs positionally -- that would hand a tensor
// the address the plan gave to some unrelated tensor, which may be a block the plan recycles.
//
// This is not hypothetical: a graph built by ggml_build_forward_select (in-graph sampling, one chain
// per sequence x output row) keeps its node count but changes both its node order and which tensors
// are outputs when a different chain is selected, e.g. when another sequence starts drafting.
static uint64_t ggml_gallocr_graph_fp(const struct ggml_cgraph * graph) {
    uint64_t h = 1469598103934665603ull;

    const uint32_t flags_mask = GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_COMPUTE;

    const int n_tensors = graph->n_nodes + graph->n_leafs;
    for (int i = 0; i < n_tensors; ++i) {
        const struct ggml_tensor * t = i < graph->n_nodes ? graph->nodes[i] : graph->leafs[i - graph->n_nodes];

        uint64_t v = (uint64_t) t->op;
        v = v*0x100000001b3ull ^ (uint64_t) t->type;
        // NOTE: the exact shape (ne[]) is intentionally NOT hashed.  Tensors that shrink/grow within the
        // reserved size_max (KV views and kq masks across prefill ubatches, where n_kv changes every ubatch)
        // must reuse the plan without a mismatch, because a mismatch forces a full multi-device synchronize.
        // ggml_gallocr_needs_realloc() enforces node_size <= size_max for every node, src and leaf, and the
        // in-place mask below guards the one shape-dependent decision of the planner (in-place reuse).
        uint64_t inplace_mask = 0;
        if (i < graph->n_nodes && ggml_op_can_inplace(t->op)) {
            const int n_src_inplace = t->op == GGML_OP_GLU ? 1 : GGML_MAX_SRC;
            for (int j = 0; j < n_src_inplace; ++j) {
                const struct ggml_tensor * src = t->src[j];
                if (src == NULL) {
                    continue;
                }
                // mirror ggml_gallocr_allocate_node: external data and outputs are never reused in place
                const struct ggml_tensor * base = src->view_src != NULL ? src->view_src : src;
                if (base->data != NULL) {
                    continue;
                }
                if ((src->flags & GGML_TENSOR_FLAG_OUTPUT) || (base->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    continue;
                }
                if (ggml_are_same_layout(t, src)) {
                    inplace_mask |= (1ull << j);
                }
            }
        }
        v = v*0x100000001b3ull ^ inplace_mask;
        v = v*0x100000001b3ull ^ (uint64_t) (t->view_src != NULL);
        v = v*0x100000001b3ull ^ (uint64_t) (t->flags & flags_mask);

        h = (h ^ v) * 1099511628211ull;
    }

    // the node/leaf split itself is part of the plan
    h = (h ^ ((uint64_t) graph->n_nodes << 32 | (uint32_t) graph->n_leafs)) * 1099511628211ull;

    return h;
}

static bool ggml_gallocr_pad_kv_inputs_enabled(void) {
    static int pad_kv_inputs = -1;
    if (pad_kv_inputs < 0) {
        const char * e = getenv("GGML_GALLOCR_PAD_KV_INPUTS");
        pad_kv_inputs = (e == NULL || atoi(e) != 0) ? 1 : 0;
    }
    return pad_kv_inputs != 0;
}

static size_t ggml_gallocr_get_alloc_size(ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buft_get_alloc_size(buft, tensor);
    if (ggml_gallocr_pad_kv_inputs_enabled() && size > 0 && (tensor->flags & GGML_TENSOR_FLAG_INPUT) && tensor->name[0] != '\0') {
        size_t min_pad = 0;
        if (strstr(tensor->name, "attn_inp_kq_cell_pos") != NULL) {
            min_pad = 65536;
        } else if ((strstr(tensor->name, "attn_inp_kq_mask") != NULL || strstr(tensor->name, "attn_inp_kv_rows") != NULL) && size >= 65536) {
            min_pad = 2u << 20;
        }
        if (min_pad > 0) {
            size_t p = min_pad;
            while (p < size && p < (SIZE_MAX >> 1)) {
                p <<= 1;
            }
            if (p >= size) {
                size = p;
            }
        }
    }
    return size;
}

static size_t ggml_gallocr_node_alloc_size(ggml_gallocr_t galloc, ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, tensor);
    size_t base = ggml_gallocr_get_alloc_size(buft, tensor);
    if (hn->alloc_size < base) {
        hn->alloc_size = base;
    }
    return hn->alloc_size;
}

static void ggml_gallocr_seed_tensor_alloc_size(
        ggml_gallocr_t galloc, const struct tensor_alloc * prev_ta, struct ggml_tensor * t) {
    if (t == NULL || t->view_src != NULL || t->data != NULL ||
        prev_ta->buffer_id < 0 || prev_ta->buffer_id >= galloc->n_buffers || prev_ta->size_max == 0) {
        return;
    }
    size_t cur = ggml_backend_buft_get_alloc_size(galloc->bufts[prev_ta->buffer_id], t);
    size_t prev_max = prev_ta->size_max;
    size_t want = cur;
    if (cur > prev_max) {
        size_t target = cur <= (SIZE_MAX / 4) ? cur * 4 : cur;
        size_t p = 65536;
        while (p < target && p < (SIZE_MAX >> 1)) {
            p <<= 1;
        }
        size_t cap = 32u << 20;
        if (cur > cap) {
            cap = cur;
        }
        want = (p < cap) ? p : cap;
        if (want < cur) {
            want = cur;
        }
    } else if (prev_max > cur) {
        want = prev_max;
    }
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, t);
    if (hn->alloc_size < want) {
        hn->alloc_size = want;
    }
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_gallocr_node_alloc_size(galloc, galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_gallocr_node_alloc_size(galloc, galloc->bufts[hn->buffer_id], node);

    GGML_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op)) {
            // GGML_OP_GLU may take only its FIRST operand (the gate).  The streaming GLU kernels read both
            // operands before they write, so either would be safe there, but the gate and the up are symmetric
            // in an FFN and a backend whose gated GLU is a chain must not see the up aliased: CANN runs
            // `aclnn Silu` into dst and then `aclnnInplaceMul(dst, src1)`, which would multiply the destroyed
            // up operand by itself and lose the gate.  dst == src0 there is the in-place UNARY path CANN
            // already runs for GGML_OP_UNARY.  See ggml_glu_inplace() above.
            const int n_src_inplace = node->op == GGML_OP_GLU ? 1 : GGML_MAX_SRC;
            for (int i = 0; i < n_src_inplace; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent->view_src ? parent->view_src : parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && parent->view_offs == 0) {
                            size_t parent_size = ggml_gallocr_node_alloc_size(galloc, galloc->bufts[view_src_hn->buffer_id], view_src);
                            size_t node_want = ggml_gallocr_get_alloc_size(galloc->bufts[view_src_hn->buffer_id], node);
                            if (hn->alloc_size > node_want) {
                                node_want = hn->alloc_size;
                            }
                            if (parent_size < node_want) {
                                continue;
                            }
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            hn->buffer_id = view_src_hn->buffer_id;
                            hn->addr = view_src_hn->addr;
                            view_src_hn->allocated = false; // avoid freeing the parent
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        size_t parent_size = ggml_gallocr_node_alloc_size(galloc, galloc->bufts[p_hn->buffer_id], parent);
                        size_t node_want = ggml_gallocr_get_alloc_size(galloc->bufts[p_hn->buffer_id], node);
                        if (hn->alloc_size > node_want) {
                            node_want = hn->alloc_size;
                        }
                        if (parent_size < node_want) {
                            continue;
                        }
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        p_hn->allocated = false; // avoid freeing the parent
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_gallocr_node_alloc_size(galloc, buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_gallocr_node_alloc_size(galloc, buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

static void ggml_gallocr_alloc_graph_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids,
        const struct ggml_gallocr_layout * prev_lay) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);

    // seed geometric size_max growth from previous layout with matching fingerprint
    if (prev_lay != NULL && ggml_gallocr_pad_kv_inputs_enabled() &&
        prev_lay->n_nodes == graph->n_nodes && prev_lay->n_leafs == graph->n_leafs) {
        for (int i = 0; i < graph->n_leafs; i++) {
            ggml_gallocr_seed_tensor_alloc_size(galloc, &prev_lay->leaf_allocs[i].leaf, graph->leafs[i]);
        }
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            const struct node_alloc * prev_na = &prev_lay->node_allocs[i];
            ggml_gallocr_seed_tensor_alloc_size(galloc, &prev_na->dst, node);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                ggml_gallocr_seed_tensor_alloc_size(galloc, &prev_na->src[j], node->src[j]);
            }
        }
    }

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // a view node that is never used as a source keeps its view source's n_views count elevated
    // forever: the free pass below only decrements that count when the view itself is released, which
    // never happens for a node with no consumers (e.g. a ggml_cpy expanded into the graph purely for
    // its side effect - the "copy into a view of preallocated memory" idiom). The inflated count
    // blocks both the view source's release and its in-place reuse, so the buffer grows by the size of
    // every such view source. Fold those contributions in here, while the child counts are final.
    // Graph outputs are exempt: they are never freed and may alias the view source, which must stay
    // allocated for the application to read it.
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        if (!ggml_impl_is_view(node) || node->op == GGML_OP_NONE) {
            continue;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            continue;
        }

        struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
        if (hn->n_children != 0) {
            continue;
        }

        struct ggml_tensor * view_src = node->view_src;
        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
        view_src_hn->n_views -= 1;

        AT_PRINTF("unused view %s: view_src %s: %d children, %d views\n",
            node->name, view_src->name, view_src_hn->n_children, view_src_hn->n_views);

        if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
            ggml_gallocr_free_node(galloc, view_src);
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc, bool * buffers_grown) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_values != NULL);
    }

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // pick a layout slot: reuse a matching entry, else fill an invalid slot, else evict round-robin
    const uint64_t fp      = ggml_gallocr_graph_fp(graph);
    const uint64_t buft_fp = ggml_gallocr_buft_fp(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    int s = -1;
    int match_s = -1;
    for (int k = 0; k < GGML_GALLOCR_MAX_CACHED_LAYOUTS; k++) {
        const struct ggml_gallocr_layout * lk = &galloc->layouts[k];
        if ((lk->valid || lk->probe_pending) && lk->fp == fp && lk->buft_fp == buft_fp &&
            lk->n_nodes == graph->n_nodes && lk->n_leafs == graph->n_leafs) {
            s = k;
            match_s = k;
            break;
        }
    }
    const struct ggml_gallocr_layout * prev_lay = (match_s >= 0) ? &galloc->layouts[match_s] : NULL;

    // allocate in hash table
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, prev_lay);

    if (s < 0) {
        for (int k = 0; k < GGML_GALLOCR_MAX_CACHED_LAYOUTS; k++) {
            if (!galloc->layouts[k].valid) {
                s = k;
                break;
            }
        }
    }
    if (s < 0) {
        s = galloc->next_evict;
        if (s == galloc->active_layout) {
            s = (s + 1) % GGML_GALLOCR_MAX_CACHED_LAYOUTS;
        }
        galloc->next_evict = (s + 1) % GGML_GALLOCR_MAX_CACHED_LAYOUTS;
    }

    struct ggml_gallocr_layout * lay = &galloc->layouts[s];
    lay->fp      = fp;
    lay->buft_fp = buft_fp;
    galloc->active_layout = s;

    // set the node_allocs from the hash table
    if (lay->cap_nodes < graph->n_nodes) {
        free(lay->node_allocs);
        lay->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(lay->node_allocs != NULL);
        lay->cap_nodes = graph->n_nodes;
    }
    lay->n_nodes = graph->n_nodes;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &lay->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_gallocr_node_alloc_size(galloc, galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_gallocr_node_alloc_size(galloc, galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    if (lay->cap_leafs < graph->n_leafs) {
        free(lay->leaf_allocs);
        lay->leaf_allocs = calloc(graph->n_leafs, sizeof(lay->leaf_allocs[0]));
        GGML_ASSERT(lay->leaf_allocs != NULL);
        lay->cap_leafs = graph->n_leafs;
    }
    lay->n_leafs = graph->n_leafs;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            lay->leaf_allocs[i].leaf.buffer_id = -1;
            lay->leaf_allocs[i].leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            lay->leaf_allocs[i].leaf.size_max = 0;
        } else {
            lay->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            lay->leaf_allocs[i].leaf.addr = hn->addr;
            lay->leaf_allocs[i].leaf.size_max = ggml_gallocr_node_alloc_size(galloc, galloc->bufts[hn->buffer_id], leaf);
        }
    }

    bool any_buffer_realloc = false;
    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        bool realloc = galloc->buffers[i] == NULL;
        size_t new_size = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
            size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            new_size += new_chunk_size;
            if (new_chunk_size > cur_chunk_size) {
                realloc = true;
            }
        }
        const bool shared = ggml_gallocr_buf_pool_shared(galloc);
        if (realloc) {
            if (buffers_grown != NULL) {
                *buffers_grown = true;
            }
            const size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
            if (!no_alloc && cur_size > 0) {
                // Growing an already-reserved compute buffer is rare (the reserve sizes for the
                // worst-case graph) and is exactly what runs a nearly-full device out of memory, so
                // keep the old size in the log at INFO level: this used to be a GGML_LOG_DEBUG inside
                // `#ifndef NDEBUG`, so in a Release build a failed growth was unattributable.
                GGML_LOG_INFO("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                    __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
            }
            if (no_alloc) {
                // sizing/probe path: leave the existing buffers untouched so that the layout can be
                // computed (and whether a reallocation would be needed) without disturbing the memory
                // of any in-flight graph
            } else {
                // reallocate the buffers to fit the new layout; this moves the tensor addresses of the
                // previous layout, so any work queued on the backends must have completed before calling
                // this function in the case the buffers are grown
                // a shared buffer keeps the size of every chunk, the other allocators may need it
                // free the old buffer first, so that growing it does not need room for both
                size_t prev_sizes[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
                if (shared && galloc->buffers[i] != NULL) {
                    for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
                        prev_sizes[c] = ggml_vbuffer_chunk_size(galloc->buffers[i], c);
                    }
                }
                any_buffer_realloc = true;
                ggml_vbuffer_free(galloc->buffers[i]);
                galloc->buffers[i] = NULL;
                // the tensors allocated in the old buffer are no longer valid
                galloc->pool->gen++;
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], shared ? prev_sizes : NULL, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (galloc->buffers[i] == NULL) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    // invalidate every cached layout so stale offsets/vbuffers cannot be reused
                    for (int k = 0; k < GGML_GALLOCR_MAX_CACHED_LAYOUTS; k++) {
                        galloc->layouts[k].valid = false;
                        galloc->layouts[k].probe_pending = false;
                    }
                    return false;
                }
            }
        }
    }

    if (any_buffer_realloc) {
        // another layout cached before this buffer realloc may reference old chunk layouts
        for (int k = 0; k < GGML_GALLOCR_MAX_CACHED_LAYOUTS; k++) {
            if (k != s) {
                galloc->layouts[k].valid = false;
                galloc->layouts[k].probe_pending = false;
            }
        }
    }

    // the layout matches the buffers that are now allocated (for the no_alloc/probe path this is
    // only true when nothing had to grow, which is what *buffers_grown reports; reserve_n_size calls
    // with no_alloc=true and buffers_grown=NULL and must not leave an unallocated layout marked valid)
    lay->valid = !(buffers_grown != NULL && *buffers_grown) && !(no_alloc && buffers_grown == NULL);
    lay->probe_pending = (no_alloc && buffers_grown != NULL && *buffers_grown);

    return true;
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true, NULL));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

// compute the layout of graph without modifying the existing buffers, and report whether the buffers
// would need to be grown (reallocated) to hold it. the layout is stored regardless, so when this
// returns false ggml_gallocr_alloc_graph can be called directly: only the tensor addresses change and
// the compute of the graph is ordered after the compute of any previous graph on the backend streams.
bool ggml_gallocr_reserve_n_probe(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    bool buffers_grown = false;
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true, &buffers_grown));
    return buffers_grown;
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false, NULL);
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

void ggml_gallocr_drop_buffers(ggml_gallocr_t galloc) {
    // WIP r42 (TODO #42): release every compute buffer so a later reserve can size the layout DOWN,
    // not just up (the buffers are otherwise grow-only).  Used to release a wide-prefill layout before
    // the MoE expert cache arena is sized, so a big -ub and a big arena can coexist.  Buffer ids can
    // alias one buffer (same pointer), so free each distinct pointer once: NULL the later aliases
    // first, then free the first.
    if (galloc == NULL || galloc->buffers == NULL) {
        return;
    }
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            continue;
        }
        for (int j = i + 1; j < galloc->n_buffers; j++) {
            if (galloc->buffers[j] == galloc->buffers[i]) {
                galloc->buffers[j] = NULL;
            }
        }
        ggml_vbuffer_free(galloc->buffers[i]);
        galloc->buffers[i] = NULL;
    }
    // the tensors allocated in the freed buffers are no longer valid for every user of the pool
    galloc->pool->gen++;
    // force the next ggml_gallocr_alloc_graph() to re-reserve from the current graph
    for (int s = 0; s < GGML_GALLOCR_MAX_CACHED_LAYOUTS; s++) {
        galloc->layouts[s].valid = false;
        galloc->layouts[s].probe_pending = false;
    }
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

static bool ggml_gallocr_node_needs_realloc(ggml_gallocr_t galloc, struct ggml_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (!node->data && !node->view_src) {
        // If we previously had data but don't now then reallocate
        if (talloc->buffer_id < 0) {
            return false;
        }
        node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

static bool ggml_gallocr_layout_fits(
        ggml_gallocr_t galloc, const struct ggml_gallocr_layout * lay, struct ggml_cgraph * graph,
        uint64_t fp, bool check_buft_fp, uint64_t buft_fp) {
    if (!lay->valid) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: layout is not valid (a previous reserve failed)\n", __func__);
#endif
        return false;
    }

    // an allocator that shares the buffers frees a buffer before it grows it, and leaves it freed if the growth fails
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return false;
        }
    }

    // the layout must still fit the buffers: another user of a shared pool can have dropped them
    // (ggml_gallocr_drop_buffers) and re-reserved them smaller for its own graph, which leaves this
    // allocator's layout_valid set and its buffers non-NULL while its offsets point past their end
    // (a draft context after the target's post-prefill drop: ggml_backend_tensor_alloc's bounds assert)
    for (int i = 0; i < galloc->n_buffers; i++) {
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            if (ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c) > ggml_vbuffer_chunk_size(galloc->buffers[i], c)) {
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: buffer %d chunk %d is smaller than the layout (shrunk by another allocator)\n", __func__, i, c);
#endif
                return false;
            }
        }
    }

    if (lay->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return false;
    }

    if (lay->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return false;
    }

    // node_allocs/leaf_allocs are applied positionally, so the layout only holds for a graph with the
    // same node order, ops, in-place eligibility and output/input markings (see ggml_gallocr_graph_fp)
    if (lay->fp != fp) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph topology changed (fingerprint mismatch)\n", __func__);
#endif
        return false;
    }

    if (check_buft_fp && lay->buft_fp != buft_fp) {
        return false;
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &lay->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return false;
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!ggml_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return false;
            }
        }
    }

    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &lay->leaf_allocs[i];
        if (!ggml_gallocr_node_needs_realloc(galloc, leaf, &leaf_alloc->leaf)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: leaf %s is not valid\n", __func__, leaf->name);
#endif
            return false;
        }
    }

    return true;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    return !ggml_gallocr_layout_fits(
        galloc, &galloc->layouts[galloc->active_layout], graph, ggml_gallocr_graph_fp(graph), false, 0);
}

bool ggml_gallocr_try_switch_layout(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph,
        const int * node_buffer_ids, const int * leaf_buffer_ids) {
    const uint64_t fp      = ggml_gallocr_graph_fp(graph);
    const uint64_t buft_fp = ggml_gallocr_buft_fp(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    for (int s = 0; s < GGML_GALLOCR_MAX_CACHED_LAYOUTS; s++) {
        if (ggml_gallocr_layout_fits(galloc, &galloc->layouts[s], graph, fp, true, buft_fp)) {
            galloc->active_layout = s;
            return true;
        }
    }
    return false;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
        if (galloc->n_buffers == 1) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
            if (ggml_gallocr_buf_pool_shared(galloc) && ggml_vbuffer_has_reset(galloc->buffers[i])) {
                // the reset also freed the state of the tensors of the other allocators
                galloc->pool->gen++;
            }
        }
    }
    galloc->alloc_gen = galloc->pool->gen;

    struct ggml_gallocr_layout * lay = &galloc->layouts[galloc->active_layout];

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &lay->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &lay->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static struct ggml_tensor ** ggml_backend_alloc_ctx_tensors_from_buft_collect(
        struct ggml_context * ctx, int * n_tensors) {
    int n = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        n++;
    }
    *n_tensors = n;
    if (n == 0) {
        return NULL;
    }

    struct ggml_tensor ** tensors = (struct ggml_tensor **) malloc(n * sizeof(struct ggml_tensor *));
    if (tensors == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n * sizeof(struct ggml_tensor *));
        return NULL;
    }
    int i = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors[i++] = t;
    }
    return tensors;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return NULL;
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, n_tensors);
    free(tensors);
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return 0;
    }

    size_t nbytes_total = ggml_backend_buft_get_alloc_size_n(buft, tensors, n_tensors);
    free(tensors);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
