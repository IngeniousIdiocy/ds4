/* GLM-5.3 prompt-snapshot logit oracle (model-backed, Metal).
 *
 * For a prompt A (P tokens) and its extension AS, compares the logits after
 * AS is synced through different histories:
 *   cold      one sync of AS from an empty session
 *   splitP    sync A, then sync AS (fresh, nothing ever past P)
 *   splitP1   sync A, sync AS[0..P+1] (one decoded token), sync AS
 *   candN     sync A, snapshot, decode N greedy tokens, rewind to P
 *             (snapshot restore), sync AS            -- compare to splitP
 *   candP1_N  as candN but the suffix goes P+1 then AS -- compare to splitP1
 *   candS     as candN but the decoded tokens are AS's own suffix tokens
 *   fdec/rdec decode the greedy token at P from a fresh A vs after a restore
 *             that followed N decoded tokens (the exact-replay path)
 * Every restored history must be bitwise equal to the fresh one with the same
 * prefill split (exit 1 otherwise).  cold and splitP1 against splitP are
 * printed for information only: a different split changes the arithmetic.
 *
 * Prompts are rendered chat text, e.g. the "rendered prompt" of a --trace.
 * usage: glm_snapshot_logits <model.gguf> <ctx> {full|deep A.txt AS.txt N1,N2,...}...
 * Run from the repository root (Metal sources are compiled at load).
 */

#include "ds4.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static ds4_engine *E;
static ds4_session *S;
static int V;
static int P;
static ds4_tokens A, AS;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { perror(path); exit(2); }
    b[n] = 0;
    fclose(f);
    return b;
}

static void sync_to(const ds4_tokens *t, int n) {
    ds4_tokens p = *t;
    p.len = n;
    char err[256];
    if (ds4_session_sync(S, &p, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: sync to %d: %s\n", n, err);
        exit(1);
    }
}

static void eval_tok(int tok) {
    char err[256];
    if (ds4_session_eval(S, tok, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: eval: %s\n", err);
        exit(1);
    }
}

static float *grab(void) {
    float *l = malloc((size_t)V * sizeof(float));
    if (ds4_session_copy_logits(S, l, V) != V) { fprintf(stderr, "FAIL: logits\n"); exit(1); }
    return l;
}

static void top2(const float *l, int *t1, float *margin) {
    int a = 0, b = -1;
    for (int i = 1; i < V; i++) {
        if (l[i] > l[a]) { b = a; a = i; }
        else if (b < 0 || l[i] > l[b]) b = i;
    }
    *t1 = a;
    *margin = l[a] - l[b];
}

static int n_fail;

static void cmp(const char *set, const char *an, const float *a, const char *bn, const float *b,
                bool must_match) {
    float mx = 0.0f;
    int nd = 0;
    for (int i = 0; i < V; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (a[i] != b[i]) nd++;
        if (d > mx) mx = d;
    }
    int ta, tb;
    float ma, mb;
    top2(a, &ta, &ma);
    top2(b, &tb, &mb);
    if (nd == 0) {
        printf("%s %-12s vs %-12s IDENTICAL argmax %d margin %.4f\n", set, an, bn, ta, ma);
    } else {
        printf("%s %-12s vs %-12s DIFFER n=%d maxabs %.6g argmax %d/%d margin %.4f/%.4f%s\n",
               set, an, bn, nd, mx, ta, tb, ma, mb, must_match ? "  FAIL" : "");
        if (must_match) n_fail++;
    }
    fflush(stdout);
}

static float *LA;
static int T0;

/* sync A from empty, keep the snapshot, return with the session at P */
static void fresh_A(void) {
    ds4_session_invalidate(S);
    sync_to(&A, P);
    ds4_session_save_prompt_snapshot(S);
}

static void gen_greedy(int n, const char *tag) {
    printf("  %s gen:", tag);
    for (int i = 0; i < n; i++) {
        float *l = grab();
        int t;
        float m;
        top2(l, &t, &m);
        free(l);
        printf(" %d", t);
        eval_tok(t);
    }
    printf("\n");
}

static void restore_to_P(const char *tag) {
    if (ds4_session_prompt_snapshot_pos(S) != P) {
        fprintf(stderr, "FAIL: %s: no snapshot at %d (pos %d)\n", tag, P, ds4_session_pos(S));
        exit(1);
    }
    ds4_session_rewind(S, P);
    float *l = grab();
    const bool ok = ds4_session_pos(S) == P && memcmp(l, LA, (size_t)V * sizeof(float)) == 0;
    free(l);
    if (!ok) {
        fprintf(stderr, "FAIL: %s: rewind to %d did not restore the snapshot\n", tag, P);
        exit(1);
    }
}

static void run_set(bool full, const char *afile, const char *asfile, const char *ns_arg) {
    double t = now();
    char *at = slurp(afile), *ast = slurp(asfile);
    A.len = 0;
    AS.len = 0;
    ds4_tokenize_rendered_chat(E, at, &A);
    ds4_tokenize_rendered_chat(E, ast, &AS);
    free(at);
    free(ast);
    P = A.len;
    if (!ds4_tokens_starts_with(&AS, &A) || AS.len <= P + 1) {
        fprintf(stderr, "FAIL: AS (%d) does not extend A (%d)\n", AS.len, A.len);
        exit(1);
    }
    int ns[16], nn = 0;
    for (const char *c = ns_arg; *c && nn < 16; ) {
        ns[nn++] = atoi(c);
        while (*c && *c != ',') c++;
        if (*c == ',') c++;
    }
    char set[32];
    snprintf(set, sizeof set, "[%d]", AS.len);
    printf("%s P=%d AS=%d suffix=%d\n", set, P, AS.len, AS.len - P);

    /* splitP: the fresh append reference at P; also the greedy token at P */
    fresh_A();
    LA = grab();
    {
        float m;
        top2(LA, &T0, &m);
    }
    sync_to(&AS, AS.len);
    float *splitP = grab();
    printf("  splitP %.1fs\n", now() - t);

    /* fdec: decode T0 at P from a fresh A; then cand1 (one leftover row) */
    fresh_A();
    eval_tok(T0);
    float *fdec = grab();
    restore_to_P("cand1");
    sync_to(&AS, AS.len);
    float *cand1 = grab();
    cmp(set, "cand1", cand1, "splitP", splitP, true);
    free(cand1);

    /* candN + rdec for each requested N */
    for (int k = 0; k < nn; k++) {
        const int n = ns[k];
        char nm[32], rn[32];
        snprintf(nm, sizeof nm, "cand%d", n);
        snprintf(rn, sizeof rn, "rdec%d", n);
        fresh_A();
        gen_greedy(n, nm);
        restore_to_P(nm);
        eval_tok(T0);
        float *rdec = grab();
        cmp(set, rn, rdec, "fdec", fdec, true);
        restore_to_P(nm);
        sync_to(&AS, AS.len);
        float *cand = grab();
        cmp(set, nm, cand, "splitP", splitP, true);
        free(rdec);
        free(cand);
    }

    if (full) {
        /* cold one-batch reference */
        ds4_session_invalidate(S);
        sync_to(&AS, AS.len);
        float *cold = grab();
        cmp(set, "splitP", splitP, "cold", cold, false);

        /* split at P+1 (one decoded suffix token) fresh, and after a restore */
        fresh_A();
        sync_to(&AS, P + 1);
        sync_to(&AS, AS.len);
        float *splitP1 = grab();
        cmp(set, "splitP1", splitP1, "cold", cold, false);
        cmp(set, "splitP1", splitP1, "splitP", splitP, false);

        const int n = nn ? ns[nn - 1] : 4;
        fresh_A();
        gen_greedy(n, "candP1");
        restore_to_P("candP1");
        sync_to(&AS, P + 1);
        sync_to(&AS, AS.len);
        float *candP1 = grab();
        cmp(set, "candP1", candP1, "splitP1", splitP1, true);

        /* the decoded tokens are AS's own suffix: same values, then re-prefill */
        int nsuf = AS.len - P - 1;
        if (nsuf > n) nsuf = n;
        fresh_A();
        for (int i = 0; i < nsuf; i++) eval_tok(AS.v[P + i]);
        restore_to_P("candS");
        sync_to(&AS, AS.len);
        float *candS = grab();
        cmp(set, "candS", candS, "splitP", splitP, true);

        /* determinism: the splitP sequence again */
        fresh_A();
        sync_to(&AS, AS.len);
        float *again = grab();
        cmp(set, "splitP-rep", again, "splitP", splitP, true);
        free(cold);
        free(splitP1);
        free(candP1);
        free(candS);
        free(again);
    }
    printf("%s done in %.1fs\n", set, now() - t);
    fflush(stdout);
    free(LA);
    free(splitP);
    free(fdec);
}

int main(int argc, char **argv) {
    if (argc < 7 || (argc - 3) % 4 != 0) {
        fprintf(stderr, "usage: %s model ctx {full|deep A.txt AS.txt N1,N2,...}...\n", argv[0]);
        return 2;
    }
    ds4_engine_options opt = {
        .model_path = argv[1],
        .backend = DS4_BACKEND_METAL,
        .n_threads = 1,
        .context_size = atoi(argv[2]),
    };
    const double t = now();
    if (ds4_engine_open(&E, &opt) != 0) { fprintf(stderr, "FAIL: engine open\n"); return 1; }
    if (ds4_session_create(&S, E, opt.context_size) != 0) { fprintf(stderr, "FAIL: session\n"); return 1; }
    V = ds4_engine_vocab_size(E);
    printf("loaded in %.1fs\n", now() - t);
    fflush(stdout);
    for (int i = 3; i + 3 < argc; i += 4) {
        run_set(strcmp(argv[i], "full") == 0, argv[i + 1], argv[i + 2], argv[i + 3]);
    }
    ds4_session_free(S);
    ds4_engine_close(E);
    printf("%s\n", n_fail ? "FAIL" : "ok");
    return n_fail ? 1 : 0;
}
