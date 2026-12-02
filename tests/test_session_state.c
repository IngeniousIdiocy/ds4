/* Exercise private session bookkeeping without loading a model. The GPU build
 * also runs speculative rollback through the real pooled-indexer kernel. */
#include "../ds4.c"
#include <assert.h>

/* The ignore-EOS speculative suffix uses this same predicate, then leaves
 * the rejected row's logits intact for this selector at the next frontier.
 * Exercise that contract without loading a model or initializing a GPU. */
static void test_ignore_eos_frontier(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    g_ds4_shape.n_vocab = 16;
    ds4_engine e = { .backend = DS4_BACKEND_CPU };
    e.vocab.eos_id = 1;
    e.vocab.system_id = 2;
    e.vocab.user_id = 3;
    e.vocab.assistant_id = 4;
    e.vocab.observation_id = 5;
    e.vocab.think_start_id = 6;
    e.vocab.think_end_id = 7;
    float logits[16], original[16];
    ds4_session s = { .engine = &e, .checkpoint_valid = true,
                      .logits = logits };
    const ds4_think_mode modes[] = {
        DS4_THINK_NONE, DS4_THINK_HIGH, DS4_THINK_MAX
    };
    for (unsigned m = 0; m < sizeof(modes) / sizeof(*modes); m++) {
        for (int control = 1; control <= 7; control++) {
            for (unsigned i = 0; i < 16; i++) logits[i] = -10.0f;
            logits[control] = 30.0f;
            logits[10] = logits[11] = 20.0f;
            memcpy(original, logits, sizeof(logits));
            const bool excluded = control <= 5 || modes[m] == DS4_THINK_NONE;
            assert(ds4_token_is_stop_for_think_mode(&e, control, modes[m]) == excluded);
            assert(ds4_session_argmax(&s) == control);
            assert(ds4_session_argmax_ignoring_eos(&s, modes[m]) ==
                   (excluded ? 10 : control));
            /* No residual mask may leak into a later normal selection.
             * Equal permitted logits retain the ordinary lower-ID tie. */
            assert(memcmp(logits, original, sizeof(logits)) == 0);
            assert(ds4_session_argmax(&s) == control);
        }
    }
    assert(!ds4_token_is_stop_for_think_mode(&e, 10, DS4_THINK_NONE));
    s.checkpoint_valid = false;
    assert(ds4_session_argmax_ignoring_eos(&s, DS4_THINK_NONE) == -1);
    g_ds4_shape = saved_shape;
}

static void test_rewind(void) {
    ds4_engine e = { .backend = DS4_BACKEND_CPU };
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 1024;
    for (int i = 0; i < 260; i++) ds4_tokens_push(&s->checkpoint, i);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = true;
    s->checkpoint_images = calloc(1, sizeof(*s->checkpoint_images));
    assert(s->checkpoint_images);
    s->checkpoint_image_count = 1;
    ds4_vision_identity *images = s->checkpoint_images;

    ds4_session_rewind(s, 260);
    assert(s->checkpoint_valid && s->mtp_draft_valid);
    ds4_session_rewind(s, 300);
    assert(s->checkpoint.len == 260 && s->checkpoint_valid);
    const int boundaries[] = {259, 256, 255, 128, 127, 4, 3, 0};
    for (size_t i = 0; i < sizeof(boundaries) / sizeof(*boundaries); i++) {
        s->checkpoint_valid = true;
        ds4_session_rewind(s, boundaries[i]);
        assert(s->checkpoint.len == boundaries[i]);
        assert(!s->checkpoint_valid && !s->mtp_draft_valid);
        assert(s->checkpoint_images == images && s->checkpoint_image_count == 1);
        assert(ds4_session_common_prefix(s, &s->checkpoint) == 0);
        assert(ds4_session_argmax(s) == -1);
        assert(ds4_session_argmax_excluding(s, 1) == -1);
        assert(ds4_session_argmax_ignoring_eos(s, DS4_THINK_NONE) == -1);
        uint64_t rng = 1;
        assert(ds4_session_sample(s, 1, 0, 1, 0, &rng) == -1);
        char err[256] = "";
        int accepted[2];
        assert(ds4_session_eval(s, 1, err, sizeof(err)) != 0);
        assert(strstr(err, "synchronized checkpoint"));
        assert(ds4_session_eval_speculative(s, 1, 2, -1, 1, 0, 1, 0,
                    &rng, accepted, 2, err, sizeof(err)) == -1);
    }
    ds4_session_rewind(s, -1);
    ds4_session_rewind(NULL, 0);
    ds4_session_free(s);
}

static void test_session_memory(void) {
    const uint64_t gib = UINT64_C(1) << 30;
    ds4_engine e = { .backend = DS4_BACKEND_METAL,
                     .placement_session_count_hint = 4 };
    assert(ds4_engine_glm_graph_budget(&e, 2*gib) == 8*gib);
    e.glm_session_count = 1;
    e.glm_session_graph_bytes = 3*gib;
    assert(ds4_engine_glm_graph_budget(&e, 2*gib) == 9*gib);
    e.glm_session_count = 4;
    e.glm_session_graph_bytes = 8*gib;
    assert(ds4_engine_glm_graph_budget(&e, 3*gib) == 11*gib);
    e.placement_session_count_hint = 0;
    assert(ds4_engine_glm_graph_budget(&e, 3*gib) == 11*gib);
    assert(ds4_engine_glm_graph_budget(&e, UINT64_MAX) == UINT64_MAX);
    e.backend = DS4_BACKEND_CUDA;
    assert(ds4_engine_glm_graph_budget(&e, 3*gib) == 3*gib);

    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    e.backend = DS4_BACKEND_CPU;
    s->engine = &e;
    s->glm_reserved_graph_bytes = 2*gib;
    ds4_session_free(s);
    assert(e.glm_session_count == 3 && e.glm_session_graph_bytes == 6*gib);
    e.backend = DS4_BACKEND_METAL;
    e.placement_session_count_hint = 4;
    assert(ds4_engine_glm_graph_budget(&e, 2*gib) == 8*gib);
}

static void test_payload_tokens(void) {
    FILE *fp = tmpfile();
    assert(fp);
    char err[256] = "";
    const uint32_t ids[] = {71, 19, 900, 4};
    for (size_t i = 0; i < 4; i++)
        assert(payload_write_u32(fp, ids[i], err, sizeof(err)) == 0);
    /* Opaque cache bytes are skipped, but the caller's trailer stays unread. */
    for (int i = 0; i < 65539; i++) assert(fputc('x', fp) != EOF);
    const long end = ftell(fp);
    assert(fputs("TRAILER", fp) >= 0);
    rewind(fp);
    ds4_tokens tokens = {0};
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) == 0);
    assert(tokens.len == 4);
    for (int i = 0; i < 4; i++) assert(tokens.v[i] == (int)ids[i]);
    assert(ftell(fp) == end && fgetc(fp) == 'T');
    ds4_tokens_free(&tokens);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, 15,
                                           &tokens, err, sizeof(err)) != 0);
    assert(ftell(fp) == 0 && tokens.len == 0);
    assert(payload_read_tokens_for_rebuild(fp, 0, end,
                                           &tokens, err, sizeof(err)) != 0);
    rewind(fp);
    assert(payload_write_u32(fp, DS4_N_VOCAB, err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) != 0);
    assert(tokens.len == 0);
    rewind(fp);
    assert(payload_write_u32(fp, ids[0], err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end + 8,
                                           &tokens, err, sizeof(err)) != 0);
    ds4_tokens_free(&tokens);
    fclose(fp);
}

#ifndef DS4_NO_GPU
static void test_glm_attention_budget(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    assert(g);
    g->glm53 = true;
    g->compact_cache_cap = 16384;
    const uint32_t capacities[] = {1024, 4096, 8192, 16384};
    for (size_t i = 0; i < sizeof(capacities) / sizeof(*capacities); i++) {
        g->ctx_cap = capacities[i];
        assert(glm_graph_dense_compact_attention_limit(g) == 2051);
        g->full_kv_cache = true;
        assert(glm_graph_dense_compact_attention_limit(g) == 2051);
        g->full_kv_cache = false;
    }
    free(g);
    g_ds4_shape = saved_shape;
}

enum { POOL_DIM = 128, POOL_ROWS = 12, MODEL_BYTES = 16384 };
static float pool_raw[POOL_ROWS * POOL_DIM], pool_gates[POOL_ROWS * POOL_DIM];

static void pool_update(ds4_glm_gpu_graph *g, ds4_gpu_tensor *x,
                         ds4_gpu_tensor *gate, void *model, int pos, int rows) {
    assert(ds4_gpu_tensor_write(x, 0, pool_raw + pos * POOL_DIM,
                                rows * POOL_DIM * sizeof(float)));
    assert(ds4_gpu_tensor_write(gate, 0, pool_gates + pos * POOL_DIM,
                                rows * POOL_DIM * sizeof(float)));
    assert(ds4_gpu_glm53_indexer_pool_update_tensor(
        g->layer_indexer_key_cache[3], g->layer_indexer_tail_k[3],
        g->layer_indexer_tail_gate[3], x, gate, model, MODEL_BYTES,
        0, 4096, 8192, pos, rows, 16, POOL_DIM, 4, 1e-6f, false));
    assert(ds4_gpu_synchronize());
}

static void test_glm_spec_rollback(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    void *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(model != MAP_FAILED);
    for (int d = 0; d < POOL_DIM; d++) ((float *)model)[d] = 1;
    for (int t = 0; t < POOL_ROWS; t++) for (int d = 0; d < POOL_DIM; d++) {
        pool_raw[t * POOL_DIM + d] = sinf((t + 1) * (d + 1) * 0.1f);
        pool_gates[t * POOL_DIM + d] = cosf((t + 2) * (d + 1) * 0.03f);
    }
    assert(ds4_gpu_init());
    assert(ds4_gpu_set_model_map(model, MODEL_BYTES));
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    assert(g);
    g->glm53 = true;
    g->layer_end = 3;
    for (int il = 0; il < 3; il++) {
        g->layer_kda_conv_state[il] = ds4_gpu_tensor_alloc(64*sizeof(float));
        g->layer_kda_recurrent_state[il] = ds4_gpu_tensor_alloc(128*sizeof(float));
        assert(g->layer_kda_conv_state[il] && g->layer_kda_recurrent_state[il]);
        assert(ds4_gpu_tensor_fill_f32(g->layer_kda_conv_state[il], 7, 64));
        assert(ds4_gpu_tensor_fill_f32(g->layer_kda_recurrent_state[il], 11, 128));
    }
    const uint64_t tail_bytes = 4 * POOL_DIM * sizeof(float);
    g->layer_indexer_key_cache[3] = ds4_gpu_tensor_alloc(tail_bytes);
    g->layer_indexer_tail_k[3] = ds4_gpu_tensor_alloc(2 * tail_bytes);
    g->layer_indexer_tail_gate[3] = ds4_gpu_tensor_view(
        g->layer_indexer_tail_k[3], tail_bytes, tail_bytes);
    const uint64_t bytes = glm53_graph_spec_state_bytes(g);
    assert(bytes == 3*(64+128)*sizeof(float) + 2*tail_bytes);
    g->mtp_state_backup = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(POOL_ROWS*POOL_DIM*sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(POOL_ROWS*POOL_DIM*sizeof(float));
    assert(g->layer_indexer_key_cache[3] && g->layer_indexer_tail_gate[3] &&
           g->mtp_state_backup && x && gate);

    for (int start = 3; start < 7; start++) {
        assert(ds4_gpu_tensor_fill_f32(g->layer_indexer_tail_k[3], 0, 8*POOL_DIM));
        for (int p = 0; p < start; p++) pool_update(g, x, gate, model, p, 1);
        assert(glm53_graph_copy_spec_state(g, true));
        for (int p = start; p < POOL_ROWS; p++) pool_update(g, x, gate, model, p, 1);
        float expected[3*POOL_DIM], replay[3*POOL_DIM];
        assert(ds4_gpu_tensor_read(g->layer_indexer_key_cache[3], 0,
                                   expected, sizeof(expected)));
        assert(glm53_graph_copy_spec_state(g, false));
        pool_update(g, x, gate, model, start, 2);
        for (int il = 0; il < 3; il++) {
            assert(ds4_gpu_tensor_fill_f32(g->layer_kda_conv_state[il], -1, 64));
            assert(ds4_gpu_tensor_fill_f32(g->layer_kda_recurrent_state[il], -1, 128));
        }
        assert(glm53_graph_copy_spec_state(g, false));
        for (int p = start; p < POOL_ROWS; p++) pool_update(g, x, gate, model, p, 1);
        assert(ds4_gpu_tensor_read(g->layer_indexer_key_cache[3], 0,
                                   replay, sizeof(replay)));
        assert(memcmp(expected, replay, sizeof(expected)) == 0);
        for (int il = 0; il < 3; il++) {
            float state[128];
            assert(ds4_gpu_tensor_read(g->layer_kda_conv_state[il], 0,
                                       state, 64*sizeof(float)));
            for (int j = 0; j < 64; j++) assert(state[j] == 7);
            assert(ds4_gpu_tensor_read(g->layer_kda_recurrent_state[il], 0,
                                       state, sizeof(state)));
            for (int j = 0; j < 128; j++) assert(state[j] == 11);
        }
    }
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(gate);
    glm_graph_free(g);
    free(g);
    ds4_gpu_cleanup();
    munmap(model, MODEL_BYTES);
    g_ds4_shape = saved_shape;
}

static void snapshot_fill(ds4_session *s, float conv, float rec, float logit) {
    for (int il = 0; il < 3; il++) {
        assert(ds4_gpu_tensor_fill_f32(s->glm_graph.layer_kda_conv_state[il], conv, 64));
        assert(ds4_gpu_tensor_fill_f32(s->glm_graph.layer_kda_recurrent_state[il], rec, 128));
    }
    assert(ds4_gpu_tensor_fill_f32(s->glm_graph.layer_indexer_tail_k[3], conv + rec, 8*POOL_DIM));
    for (int i = 0; i < 16; i++) s->logits[i] = logit + (float)i;
}

static void snapshot_check(ds4_session *s, float conv, float rec, float logit) {
    float state[8*POOL_DIM];
    for (int il = 0; il < 3; il++) {
        assert(ds4_gpu_tensor_read(s->glm_graph.layer_kda_conv_state[il], 0,
                                   state, 64*sizeof(float)));
        for (int j = 0; j < 64; j++) assert(state[j] == conv);
        assert(ds4_gpu_tensor_read(s->glm_graph.layer_kda_recurrent_state[il], 0,
                                   state, 128*sizeof(float)));
        for (int j = 0; j < 128; j++) assert(state[j] == rec);
    }
    assert(ds4_gpu_tensor_read(s->glm_graph.layer_indexer_tail_k[3], 0,
                               state, sizeof(state)));
    for (int j = 0; j < 8*POOL_DIM; j++) assert(state[j] == conv + rec);
    for (int i = 0; i < 16; i++) assert(s->logits[i] == logit + (float)i);
}

static void snapshot_generate(ds4_session *s, int n) {
    for (int i = 0; i < n; i++) ds4_tokens_push(&s->checkpoint, 100 + i);
    snapshot_fill(s, -1, -2, -50);
}

/* The GLM-5.3 prompt-boundary snapshot: a rewind to the end of the synced
 * prompt brings back its recurrent state and logits and keeps the session
 * valid, repeatably; every other rewind and every state replacement drops it,
 * and tensor-parallel sessions never take one. */
static void test_glm_prompt_snapshot(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    g_ds4_shape.n_vocab = 16;
    void *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(model != MAP_FAILED);
    assert(ds4_gpu_init());
    assert(ds4_gpu_set_model_map(model, MODEL_BYTES));
    ds4_engine e = { .backend = DS4_BACKEND_METAL };
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 1024;
    s->logits = calloc(16, sizeof(float));
    assert(s->logits);
    ds4_glm_gpu_graph *g = &s->glm_graph;
    g->glm53 = true;
    g->layer_end = 3;
    for (int il = 0; il < 3; il++) {
        g->layer_kda_conv_state[il] = ds4_gpu_tensor_alloc(64*sizeof(float));
        g->layer_kda_recurrent_state[il] = ds4_gpu_tensor_alloc(128*sizeof(float));
        assert(g->layer_kda_conv_state[il] && g->layer_kda_recurrent_state[il]);
    }
    const uint64_t tail_bytes = 4 * POOL_DIM * sizeof(float);
    g->layer_indexer_tail_k[3] = ds4_gpu_tensor_alloc(2 * tail_bytes);
    assert(g->layer_indexer_tail_k[3]);
    s->glm_graph_ready = true;
    for (int i = 0; i < 10; i++) ds4_tokens_push(&s->checkpoint, i);
    s->checkpoint_valid = true;

    /* Tensor-parallel sessions keep the old behaviour: no snapshot. */
    e.tp.active = true;
    ds4_session_glm_boundary_capture(s);
    assert(s->glm_boundary_pos == 0 && !s->glm_boundary_state);
    e.tp.active = false;

    snapshot_fill(s, 7, 11, 3);
    ds4_session_glm_boundary_capture(s);
    assert(s->glm_boundary_pos == 10 && s->glm_boundary_state);
    /* Nothing generated yet: nothing to rewind to. */
    assert(ds4_session_prompt_snapshot_pos(s) == -1);

    /* Exact replay after one token, then a regenerate after many: each
     * restores the prompt-end state and logits and keeps the session valid. */
    const int generated[] = {1, 48, 2};
    for (size_t k = 0; k < sizeof(generated) / sizeof(*generated); k++) {
        snapshot_generate(s, generated[k]);
        assert(ds4_session_prompt_snapshot_pos(s) == 10);
        ds4_session_rewind(s, 10);
        assert(s->checkpoint.len == 10 && s->checkpoint_valid);
        assert(ds4_session_common_prefix(s, &s->checkpoint) == 10);
        snapshot_check(s, 7, 11, 3);
    }

    /* A rewind past the boundary (no MTP cycle to undo) invalidates the
     * session but keeps the snapshot of the untouched prefix. */
    snapshot_generate(s, 5);
    ds4_session_rewind(s, 12);
    assert(!s->checkpoint_valid && s->glm_boundary_pos == 10);
    assert(ds4_session_prompt_snapshot_pos(s) == -1);

    /* A rewind below the boundary drops it: those rows will be rewritten. */
    s->checkpoint.len = 15;
    s->checkpoint_valid = true;
    ds4_session_rewind(s, 9);
    assert(!s->checkpoint_valid && s->glm_boundary_pos == 0);

    /* Agent loop: restore, then continue with a different suffix.  The
     * session is valid at the boundary, a prompt that keeps those tokens
     * extends it, evaluating the suffix does not move the snapshot, and only
     * an explicit save after the whole prompt does. */
    s->checkpoint.len = 10;
    s->checkpoint_valid = true;
    snapshot_fill(s, 7, 11, 3);
    ds4_session_save_prompt_snapshot(s);
    assert(s->glm_boundary_pos == 10);
    snapshot_generate(s, 30);
    assert(ds4_session_prompt_snapshot_pos(s) == 10);
    ds4_session_rewind(s, 10);
    assert(s->checkpoint_valid && s->checkpoint.len == 10);
    snapshot_check(s, 7, 11, 3);
    ds4_tokens next = {0};
    for (int i = 0; i < 10; i++) ds4_tokens_push(&next, i);
    for (int i = 0; i < 6; i++) ds4_tokens_push(&next, 200 + i);
    assert(ds4_session_common_prefix(s, &next) == 10);
    for (int i = 10; i < next.len; i++) ds4_tokens_push(&s->checkpoint, next.v[i]);
    snapshot_fill(s, 5, 6, 9);
    assert(s->glm_boundary_pos == 10);
    ds4_session_save_prompt_snapshot(s);
    assert(s->glm_boundary_pos == 16);
    snapshot_generate(s, 3);
    ds4_session_rewind(s, 16);
    assert(s->checkpoint_valid && s->checkpoint.len == 16);
    snapshot_check(s, 5, 6, 9);
    /* A save at the same frontier (the replay after a restore) is a no-op. */
    snapshot_fill(s, -3, -4, -5);
    ds4_session_save_prompt_snapshot(s);
    snapshot_generate(s, 2);
    ds4_session_rewind(s, 16);
    snapshot_check(s, 5, 6, 9);
    ds4_tokens_free(&next);

    /* A sync keeps the snapshot only when it extends the live checkpoint
     * from at or past it: the replay, or text appended after a turn (a
     * closing </think> after a reply cut mid-reasoning). */
    s->checkpoint.len = 16;
    s->checkpoint_valid = true;
    ds4_tokens sync = {0};
    for (int i = 0; i < 16; i++) ds4_tokens_push(&sync, s->checkpoint.v[i]);
    assert(ds4_session_sync_keeps_prompt_snapshot(s, &sync));
    snapshot_generate(s, 4);
    ds4_tokens_copy(&sync, &s->checkpoint);
    ds4_tokens_push(&sync, 7);
    assert(ds4_session_sync_keeps_prompt_snapshot(s, &sync));
    sync.len = 18;
    assert(!ds4_session_sync_keeps_prompt_snapshot(s, &sync));
    ds4_tokens_copy(&sync, &s->checkpoint);
    sync.v[17] = 999;
    assert(!ds4_session_sync_keeps_prompt_snapshot(s, &sync));
    ds4_tokens_copy(&sync, &s->checkpoint);
    s->checkpoint_valid = false;
    assert(!ds4_session_sync_keeps_prompt_snapshot(s, &sync));
    ds4_tokens_free(&sync);

    /* Invalidate (and every other dense-cache reset) drops it. */
    s->checkpoint.len = 10;
    s->checkpoint_valid = true;
    snapshot_fill(s, 7, 11, 3);
    ds4_session_glm_boundary_capture(s);
    assert(s->glm_boundary_pos == 10);
    ds4_session_invalidate(s);
    assert(s->glm_boundary_pos == 0 && ds4_session_prompt_snapshot_pos(s) == -1);

    ds4_session_free(s);
    ds4_gpu_cleanup();
    munmap(model, MODEL_BYTES);
    g_ds4_shape = saved_shape;
}
#endif

int main(void) {
    test_ignore_eos_frontier();
    test_rewind();
    test_session_memory();
    test_payload_tokens();
#ifndef DS4_NO_GPU
    test_glm_attention_budget();
    test_glm_spec_rollback();
    test_glm_prompt_snapshot();
#endif
    puts("session state tests: ok");
    return 0;
}
