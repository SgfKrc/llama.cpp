// One context, two layer_inp slots of *different* row widths, one ubatch that gets reordered.
//
// This is the regression check for output_reorder() permuting layer_inp rows at a per-slot width
// instead of at n_embd_out for every slot.
//
// Why the widths can differ inside one context: a per-layer tap (slots 0..n_layer-1) is the
// collapsed residual, n_embd wide, because that is what the DFlash drafters read; the
// segment-boundary exit (slot n_layer) is the whole residual, n_embd_out = n_embd * hc wide, because
// that is what the next segment reconstructs. qwen4exp is the architecture where those differ
// (n_embd = 2048, n_embd_out = 8192); for every earlier model they are the same number and the
// distinction is invisible, which is how a single-stride permutation survived.
//
// Why the ubatch has to be reordered at all: output_reorder() only swaps rows when its accumulated
// row map is not the identity, i.e. when the ubatch builder picked batch rows out of order. A chain
// head always has cparams.embeddings = true (every token is an output row), and for a hybrid model
// with "all tokens are outputs" the ubatch splitter is llama_batch_allocr::split_seq, which walks the
// batch in order and only emits a reordered ubatch when one sequence's rows are *not* contiguous in
// the batch. So the batch below interleaves the sequences:
//
//   batch row 0 = s0 p0 (token A)
//   batch row 1 = s1 p0 (token C)
//   batch row 2 = s0 p1 (token B)
//
// n_ubatch = 2 -> split_seq emits ubatches {row 0, row 2} and {row 1}, i.e. the layer_inp rows are
// written in the order {A, B, C} while the batch order is {A, C, B}: output_reorder() must swap rows
// 1 and 2. Contiguous per-sequence rows ({A, B} then {C}) are *not* reordered, which is why the
// existing single-sequence smoke tests could not reach this.
//
// What is compared: the same three rows, decoded in three contexts over one model.
//   pass R: the one interleaved batch above -> extraction order {A, B, C}, then permuted;
//   pass E: each token alone -> the token embedding, which is what the layer-0 tap is;
//   pass N: the reference {A, C, B}, assembled so that every row is produced by the same sequence
//           history it has in pass R ({A, B} in one call, {C} in its own call).
//
// Two independent checks, because they need different ground truth:
//   1. the layer-0 tap is hc identical copies of the token embedding averaged back together, i.e. the
//      embedding itself (see the note at pass E). That is a table lookup: it is the same bits no
//      matter how the batch was shaped, so it says *which token sits in which row* exactly.
//   2. the boundary slot is 32 layers of residual and has no such shortcut, so it is compared against
//      pass N, and the check is two-sided: the rows that should match must match, and the rows a
//      missing permutation would leave in their place must measurably differ. Without the second
//      half the test could not tell a correct row order from an untouched buffer.
//
// Needs a model whose boundary residual is wider than its decoder input (qwen4exp). Any other model
// prints [SKIP]. Model path = argv[1], else QLH_SPLIT_MODEL; without either it prints [SKIP] and
// exits 0, like tests/split-smoke.cpp and tests/dflash-taps.cpp. Not registered with ctest: it needs
// a real GGUF (22 GB) and a few minutes to load it.
//
// Usage: layer-inp-reorder.exe [model.gguf]

#include "llama.h"
#include "../src/llama-ext.h"   // llama_set_embeddings_layer_inp / llama_get_embeddings_layer_inp

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// The chain cut every local-split test in this tree uses for the 40-block Qwen4: head [0,32). Only
// the *range* matters here (it makes the boundary slot a real boundary and keeps the load small);
// the model itself decides the widths.
static const int32_t HEAD_END = 32;

static void silent_log(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// One decode of `toks`, each row carrying its own sequence id and position. Every row is flagged as
// an output: that is the chain head's contract ("every token is an output row"), and with it
// inp_out_ids is null so the last layer is not cropped (see the note in src/models/qwen4exp.cpp).
static int decode_rows(llama_context * ctx, llama_batch & batch,
                       const std::vector<llama_token>  & toks,
                       const std::vector<llama_seq_id> & seqs,
                       const std::vector<llama_pos>    & poss) {
    batch.n_tokens = (int32_t) toks.size();
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = poss[i];
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seqs[i];
        batch.logits[i]    = 1;
    }
    return llama_decode(ctx, batch);
}

// Copy `n_tok` rows of width `w` out of a layer_inp slot.
static bool read_slot(llama_context * ctx, uint32_t lid, int32_t n_tok, uint32_t w,
                      std::vector<float> & out) {
    const float * p = llama_get_embeddings_layer_inp(ctx, lid);
    if (p == nullptr) {
        printf("  slot %u: null\n", lid);
        return false;
    }
    out.assign(p, p + (size_t) n_tok * w);
    return true;
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

// One slot's three rows from both passes.
struct slot_run {
    uint32_t           lid = 0;
    uint32_t           row_w = 0;
    std::vector<float> reordered; // pass R, after the permutation
    std::vector<float> reference; // pass N, assembled in batch order
};

int main(int argc, char ** argv) {
    const char * path = (argc > 1 && argv[1][0]) ? argv[1] : getenv("QLH_SPLIT_MODEL");
    if (path == nullptr || path[0] == '\0') {
        printf("[SKIP] layer-inp-reorder: no model path given; pass a GGUF as argv[1] or set "
               "QLH_SPLIT_MODEL\n");
        return 0;
    }

    llama_log_set(silent_log, nullptr);
    llama_backend_init();

    // Load a chain head: [0, HEAD_END). Two reasons: the working set is only the head's layers, and a
    // range load is the configuration whose boundary slot this test is about. A source model shallower
    // than the cut is loaded whole instead -- the boundary slot is then the model's last layer, still
    // the same channel and still n_embd_out wide, because what is checked is the permutation stride,
    // not which layer the range ends at.
    //
    // There is deliberately no cheaper metadata-only probe before this: no_alloc is not usable here
    // (the loader asserts), and a vocab_only load reports n_embd / n_embd_out / n_layer as 0 -- they
    // are trunk hparams, not vocabulary ones.
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers   = 0;
    mp.split_layer_lo = 0;
    mp.split_layer_hi = HEAD_END;

    llama_model * model = llama_model_load_from_file(path, mp);
    bool ranged = model != nullptr;
    if (!model) {
        mp.split_layer_lo = -1;
        mp.split_layer_hi = -1;
        model = llama_model_load_from_file(path, mp);
    }
    if (model == nullptr) {
        printf("[FAIL] could not load %s\n", path);
        return 1;
    }

    const int32_t n_embd     = llama_model_n_embd    (model);
    // the boundary residual width: after upstream 77ea610b2 the wide (hyper-connection) residual
    // is n_embd_nextn(), n_embd_out() is the folded embedding output width
    const int32_t n_embd_out = llama_model_n_embd_nextn(model);
    const int32_t n_layer    = llama_model_n_layer   (model);
    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof(desc));
    printf("model: %s\n  loaded %s, n_embd = %d, n_embd_out = %d, n_layer = %d\n", desc,
           ranged ? "as a head range [0,32)" : "whole", n_embd, n_embd_out, n_layer);

    if (n_embd_out == n_embd) {
        printf("[SKIP] layer-inp-reorder: this model's boundary residual is n_embd wide "
               "(n_embd_out == n_embd), so one context cannot hold two row widths. Needs an "
               "architecture whose LM head folds a wider residual (qwen4exp).\n");
        return 0;
    }
    if (n_layer < 3) {
        printf("[FAIL] n_layer = %d is too small for a head range\n", n_layer);
        return 1;
    }

    const uint32_t lid_tap = 0;
    const uint32_t lid_bnd = (uint32_t) n_layer;

    llama_context_params cp = llama_context_default_params();
    // Small on purpose: n_ubatch = 2 is half of what makes split_seq pick rows out of order for the
    // three-row batch below. n_ctx only has to hold the two positions used here.
    cp.n_ctx           = 64;
    cp.n_batch         = 8;
    cp.n_ubatch        = 2;
    cp.n_seq_max       = 2;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;
    // The chain-head contract: every token is an output row (output_all), which is what keeps the
    // last layer from being cropped to n_outputs rows. A head always sets this (common.cpp).
    cp.embeddings = true;

    // Three contexts over one model, one per pass. Each pass must start from an empty memory, and
    // they must not share the layer_inp buffer either: the buffer accumulates rows across decodes and
    // output_reorder() consumes the accumulated row map, so "the same context twice" is not a
    // reference. Sharing the model makes the extra contexts cheap (no weights are copied).
    //
    // A pass also does not reuse a context via llama_memory_clear(): on a hybrid model that resets the
    // KV, but whether the recurrent state is reset with it is a property of the memory module this
    // test has no business depending on. A fresh context has no such question.
    llama_context * ctx_e = llama_init_from_model(model, cp); // pass E: the embeddings
    llama_context * ctx_r = llama_init_from_model(model, cp); // pass R: the reordered batch
    llama_context_params cpn = cp;
    cpn.n_ubatch = 8;
    llama_context * ctx_n = llama_init_from_model(model, cpn); // pass N: the reference
    if (ctx_e == nullptr || ctx_r == nullptr || ctx_n == nullptr) {
        printf("[FAIL] could not create the contexts\n");
        return 1;
    }

    // Arm both channels on every context: a 2048-wide per-layer tap and the 8192-wide boundary exit
    // in one context is the whole point.
    llama_context * all[] = { ctx_e, ctx_r, ctx_n };
    for (llama_context * c : all) {
        llama_set_embeddings_layer_inp(c, lid_tap, true);
        llama_set_embeddings_layer_inp(c, lid_bnd, true);
    }

    // The three rows: token A at s0 p0, token C at s1 p0, token B at s0 p1. Batch rows are
    // {A, C, B}; the extraction order is {A, B, C}; so rows 1 and 2 have to be swapped back.
    const llama_token  tok_a = 1000;
    const llama_token  tok_b = 2000;
    const llama_token  tok_c = 3000;
    const std::vector<llama_token>  row_toks = {tok_a, tok_c, tok_b};
    const std::vector<llama_seq_id> row_seqs = {0, 1, 0};
    const std::vector<llama_pos>    row_poss = {0, 0, 1};
    // Pass N assembles the same rows in batch order: {A} and {B} in one call (seq 0 is contiguous
    // there, so no reorder), then {C} in its own call.
    const std::vector<llama_seq_id> ref_seqs = {0, 0};
    const std::vector<llama_pos>    ref_poss = {0, 1};

    const int32_t n_tok = 3;
    llama_batch batch = llama_batch_init(8, 0, 2);

    // ---- pass E: the token embeddings, one token per decode ----
    //
    // The layer-0 tap is the collapsed residual before layer 0 runs, and the residual starts as hc
    // identical copies of the token embedding, so tap[0] row 0 is that embedding. (The mean is a sum
    // of hc equal float32 values scaled by 1/hc, i.e. the same bits up to the rounding of that sum --
    // see the tolerance below.) This is the ground truth the row order is checked against: a table
    // lookup does not depend on the batch shape, a 32-layer residual does.
    printf("\n[P1] pass E: token embeddings, one token per decode\n");
    const llama_token etoks[3] = {tok_a, tok_c, tok_b};
    std::vector<std::vector<float>> embed(3);
    uint32_t w_tap = 0;
    uint32_t w_bnd = 0;
    for (size_t k = 0; k < 3; ++k) {
        // Cleared between tokens: one sequence cannot start at position 0 twice. This is the one
        // place a clear is safe -- a single-token decode reads a table lookup, so nothing here
        // depends on how a hybrid memory resets its recurrent state.
        llama_memory_clear(llama_get_memory(ctx_e), true);
        if (decode_rows(ctx_e, batch, {etoks[k]}, {0}, {0}) != 0) {
            printf("[FAIL] decode (embedding %zu) failed\n", k);
            return 1;
        }
        if (k == 0) {
            w_tap = llama_get_embeddings_layer_inp_row_width(ctx_e, lid_tap);
            w_bnd = llama_get_embeddings_layer_inp_row_width(ctx_e, lid_bnd);
        }
        if (w_tap == 0 || !read_slot(ctx_e, lid_tap, 1, w_tap, embed[k])) {
            printf("[FAIL] slot %u: no rows for the embedding pass\n", lid_tap);
            return 1;
        }
    }

    // ---- pass R: the interleaved batch, one decode, two ubatches ----
    printf("\n[P1] pass R: one batch {s0p0, s1p0, s0p1}, n_ubatch = %u\n", cp.n_ubatch);
    if (decode_rows(ctx_r, batch, row_toks, row_seqs, row_poss) != 0) {
        printf("[FAIL] decode (reordered) failed\n");
        return 1;
    }

    std::vector<slot_run> slots(2);
    slots[0].lid = lid_tap;
    slots[1].lid = lid_bnd;
    for (auto & s : slots) {
        s.row_w = llama_get_embeddings_layer_inp_row_width(ctx_r, s.lid);
        if (s.row_w == 0) {
            printf("[FAIL] slot %u reports no row width; it was not extracted\n", s.lid);
            return 1;
        }
        if (!read_slot(ctx_r, s.lid, n_tok, s.row_w, s.reordered)) {
            printf("[FAIL] slot %u: no rows after the reordered decode\n", s.lid);
            return 1;
        }
    }

    // ---- pass N: the reference, assembled per parent batch ----
    //
    // decode_plain() numbers the layer_inp rows from 0 at every decode() call and only accumulates
    // across the ubatches *inside* one call, so a reference cannot "decode the rows one at a time and
    // keep appending". It has to be assembled per call, and each row must be produced from the same
    // sequence history it has in pass R.
    printf("[P1] pass N: reference context, {s0p0, s0p1} in one call then {s1p0}\n");
    {
        std::vector<float> ab, c;
        if (decode_rows(ctx_n, batch, {tok_a, tok_b}, ref_seqs, ref_poss) != 0) {
            printf("[FAIL] reference decode A failed\n");
            return 1;
        }
        for (auto & sl : slots) {
            if (!read_slot(ctx_n, sl.lid, 2, sl.row_w, ab)) { // rows {A, B}
                printf("[FAIL] slot %u: no rows in the reference context (A)\n", sl.lid);
                return 1;
            }
            const size_t w = sl.row_w;
            sl.reference.resize((size_t) 3 * w);
            std::copy(ab.begin(),     ab.begin() + w,     sl.reference.begin());       // batch row 0: A
            std::copy(ab.begin() + w, ab.begin() + 2 * w, sl.reference.begin() + 2 * w); // batch row 2: B
        }
        if (decode_rows(ctx_n, batch, {tok_c}, {1}, {0}) != 0) {
            printf("[FAIL] reference decode B failed\n");
            return 1;
        }
        for (auto & sl : slots) {
            if (!read_slot(ctx_n, sl.lid, 1, sl.row_w, c)) { // row 0 of this call is C
                printf("[FAIL] slot %u: no rows in the reference context (B)\n", sl.lid);
                return 1;
            }
            std::copy(c.begin(), c.begin() + sl.row_w, sl.reference.begin() + sl.row_w); // batch row 1: C
        }
    }

    llama_batch_free(batch);

    bool ok = true;

    // ---- check 0: the two widths, in one context ----
    printf("\n[P1] row widths: slot %u = %u (want n_embd = %d), slot %u = %u (want n_embd_out = %d)\n",
           lid_tap, slots[0].row_w, n_embd, lid_bnd, slots[1].row_w, n_embd_out);
    {
        const bool w_ok = slots[0].row_w == (uint32_t) n_embd && w_bnd == (uint32_t) n_embd_out &&
                          slots[1].row_w == (uint32_t) n_embd_out;
        printf("  %s widths\n", w_ok ? "[PASS]" : "[FAIL]");
        ok = ok && w_ok;
    }

    // ---- check 1: the tap slot against the embeddings, row by row ----
    printf("\n[P1] tap slot %u (2048-wide) against the token embeddings\n", lid_tap);
    {
        float scale = 0.0f;
        for (const auto & e : embed) {
            for (const float v : e) {
                scale = std::max(scale, std::fabs(v));
            }
        }
        const float tol = 1e-5f * scale + 1e-6f;
        const llama_token want[3] = {tok_a, tok_c, tok_b}; // batch order
        bool tap_ok = scale > 0.0f;
        for (int32_t r = 0; r < n_tok; ++r) {
            const float * row = slots[0].reordered.data() + (size_t) r * slots[0].row_w;
            float own = std::numeric_limits<float>::max();
            int   own_k = -1;
            for (int k = 0; k < 3; ++k) {
                const float d = max_abs_diff(row, embed[k].data(), (size_t) n_embd);
                if (d < own) {
                    own = d;
                    own_k = k;
                }
            }
            const int want_k = etoks[0] == want[r] ? 0 : (etoks[1] == want[r] ? 1 : 2);
            const bool row_ok = own_k == want_k && own <= tol;
            printf("  row %d (token %d): nearest embedding is token %d at max|diff| = %.3e "
                   "(want token %d, <= %.3e)  %s\n",
                   r, (int) want[r], (int) etoks[own_k], own, (int) want[r], tol,
                   row_ok ? "ok" : "WRONG ROW");
            tap_ok = tap_ok && row_ok;
        }
        printf("  %s tap rows carry the token their batch row was given\n",
               tap_ok ? "[PASS]" : "[FAIL]");
        ok = ok && tap_ok;
    }

    // ---- check 2: the boundary slot against the reference ----
    printf("\n[P1] boundary slot %u (8192-wide) against the reference\n", lid_bnd);
    {
        const uint32_t w = slots[1].row_w;
        const float * R = slots[1].reordered.data();
        const float * N = slots[1].reference.data();

        float scale = 0.0f;
        for (size_t k = 0; k < (size_t) n_tok * w; ++k) {
            scale = std::max(scale, std::fabs(N[k]));
        }
        // Bit-identical is expected (same shapes, same order, same model); the tolerance is only
        // there so a different backend's kernel choice does not turn this into a flaky test.
        const float tol = 1e-3f * scale + 1e-5f;

        bool bnd_ok = scale > 0.0f;
        printf("  row scale (max|value|) = %.3e, tolerance = %.3e\n", scale, tol);
        for (int32_t r = 0; r < n_tok; ++r) {
            const float d = max_abs_diff(R + (size_t) r * w, N + (size_t) r * w, w);
            printf("  row %d (token %d): max|diff| vs the reference row = %.3e  %s\n",
                   r, (int) row_toks[r], d, d <= tol ? "ok" : "WRONG ROW");
            bnd_ok = bnd_ok && d <= tol;
        }
        // What an unpermuted buffer would hold: the extraction order {A, B, C} instead of the batch
        // order {A, C, B}, i.e. rows 1 and 2 exchanged. Both must differ clearly, or this check could
        // not tell a correct order from an untouched buffer.
        const float sw1 = max_abs_diff(R + 1 * (size_t) w, N + 2 * (size_t) w, w);
        const float sw2 = max_abs_diff(R + 2 * (size_t) w, N + 1 * (size_t) w, w);
        const float swapped = std::min(sw1, sw2);
        const bool sharp = swapped > 100.0f * tol;
        printf("  an unpermuted buffer would have differed by %.3e (rows 1/2 swapped), %s\n",
               swapped, sharp ? "so the rows really were permuted" : "TOO CLOSE TO TELL");
        printf("  %s boundary rows are in batch order\n", (bnd_ok && sharp) ? "[PASS]" : "[FAIL]");
        ok = ok && bnd_ok && sharp;
    }

    llama_free(ctx_e);
    llama_free(ctx_r);
    llama_free(ctx_n);
    llama_model_free(model);

    printf("\n%s\n", ok ? "[PASS] layer-inp-reorder: both slots permuted at their own width"
                        : "[FAIL] layer-inp-reorder");
    return ok ? 0 : 1;
}
