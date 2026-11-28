/* cpp/gguf_apply_delta.c
 * Standalone C tool (tcc -Wall -Werror) to apply an RSIDELTA1 F32 parameter delta
 * onto a new copy of an immutable baseline GGUF, verifying that ONLY F32 editable
 * control/router tensors are touched and ZERO MoE expert bytes are altered.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <unistd.h>
#include <sys/stat.h>

static int rd_u32(FILE *f, uint32_t *o) { return fread(o, 4, 1, f) == 1; }
static int rd_u64(FILE *f, uint64_t *o) { return fread(o, 8, 1, f) == 1; }

static char *rd_str(FILE *f) {
    uint64_t n = 0;
    if (!rd_u64(f, &n) || n > (1ULL << 26)) return NULL;
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return NULL;
    if (n > 0 && fread(s, 1, (size_t)n, f) != n) { free(s); return NULL; }
    s[n] = '\0';
    return s;
}

static int skip_val(FILE *f, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return fseek(f, 1, SEEK_CUR) == 0;
        case 2: case 3: return fseek(f, 2, SEEK_CUR) == 0;
        case 4: case 5: case 6: return fseek(f, 4, SEEK_CUR) == 0;
        case 8: { char *s = rd_str(f); if (!s) return 0; free(s); return 1; }
        case 9: {
            uint32_t et; uint64_t len;
            if (!rd_u32(f, &et) || !rd_u64(f, &len)) return 0;
            for (uint64_t i = 0; i < len; ++i) if (!skip_val(f, et)) return 0;
            return 1;
        }
        case 10: case 11: case 12: return fseek(f, 8, SEEK_CUR) == 0;
        default: return 0;
    }
}

typedef struct {
    char *name;
    uint32_t dtype;
    uint64_t ne;
    uint64_t off;
} GgufTensor;

static int is_allowed_f32_name(const char *n) {
    if (strstr(n, "_exps") || strstr(n, "token_embd") || strcmp(n, "output.weight") == 0 || strstr(n, "_norm"))
        return 0;
    return strstr(n, "loop_") || strstr(n, "ffn_gate_inp") || strstr(n, "exp_probs_b") ||
           strstr(n, "res_query") || strstr(n, "post_conv");
}

static int copy_file_buffered(const char *src, const char *dst) {
    FILE *fi = fopen(src, "rb");
    if (!fi) { perror("fopen src"); return 0; }
    FILE *fo = fopen(dst, "wb");
    if (!fo) { perror("fopen dst"); fclose(fi); return 0; }
    size_t bsz = 4 * 1024 * 1024;
    uint8_t *buf = (uint8_t *)malloc(bsz);
    if (!buf) { fclose(fi); fclose(fo); return 0; }
    size_t n;
    while ((n = fread(buf, 1, bsz, fi)) > 0) {
        if (fwrite(buf, 1, n, fo) != n) { free(buf); fclose(fi); fclose(fo); return 0; }
    }
    free(buf);
    fclose(fi);
    fclose(fo);
    return 1;
}

int main(int argc, char **argv) {
    int in_place = 0;
    int undo_mode = 0;
    const char *base_path = NULL;
    const char *delta_path = NULL;
    const char *out_path = NULL;

    if (argc == 5 && strcmp(argv[1], "--undo") == 0 && strcmp(argv[2], "--in-place") == 0) {
        undo_mode = 1;
        in_place = 1;
        out_path = argv[3];
        delta_path = argv[4];
    } else if (argc == 4 && strcmp(argv[1], "--in-place") == 0) {
        in_place = 1;
        out_path = argv[2];
        delta_path = argv[3];
    }

    if (in_place) {
        char rbuf[PATH_MAX];
        if (realpath(out_path, rbuf)) {
            if (strstr(rbuf, "/Inkblot-2-mini-Q4_0.gguf") || strstr(rbuf, "/Inkblot-2-mini-Q8_0.gguf")) {
                fprintf(stderr, "FATAL: refusing in-place write to immutable baseline GGUF %s\n", rbuf);
                return 2;
            }
        }
        struct stat st_out;
        if (stat(out_path, &st_out) != 0) {
            fprintf(stderr, "FATAL: in-place mirror GGUF does not exist: %s\n", out_path);
            return 2;
        }
    } else if (argc == 4) {
        base_path = argv[1];
        delta_path = argv[2];
        out_path = argv[3];
        if (strcmp(base_path, out_path) == 0) {
            fprintf(stderr, "FATAL: refusing to overwrite immutable baseline GGUF %s\n", base_path);
            return 2;
        }
        struct stat st_out;
        if (stat(out_path, &st_out) == 0) {
            fprintf(stderr, "FATAL: output path already exists: %s\n", out_path);
            return 2;
        }
        if (!copy_file_buffered(base_path, out_path)) {
            fprintf(stderr, "ERROR: failed copying baseline GGUF\n");
            return 1;
        }
    } else {
        fprintf(stderr, "usage: %s <base.gguf> <delta.rsidelta> <out_candidate.gguf>\n"
                        "   or: %s [--undo] --in-place <writable_mirror.gguf> <delta.rsidelta>\n", argv[0], argv[0]);
        return 2;
    }

    FILE *fg = fopen(out_path, "r+b");
    if (!fg) { perror("fopen out"); return 1; }
    char magic[4]; uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    if (fread(magic, 1, 4, fg) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        !rd_u32(fg, &ver) || !rd_u64(fg, &nt) || !rd_u64(fg, &nkv)) {
        fprintf(stderr, "ERROR: bad GGUF header\n"); fclose(fg); return 1;
    }
    for (uint64_t i = 0; i < nkv; ++i) {
        char *k = rd_str(fg); uint32_t vt = 0;
        if (!k || !rd_u32(fg, &vt)) { fclose(fg); return 1; }
        if (strcmp(k, "general.alignment") == 0) {
            uint32_t alignment = 0;
            if (vt != 4 || !rd_u32(fg, &alignment) || alignment != 32) {
                fprintf(stderr, "ERROR: unsupported GGUF alignment (only 32 is supported)\n");
                free(k); fclose(fg); return 1;
            }
        } else if (!skip_val(fg, vt)) { free(k); fclose(fg); return 1; }
        free(k);
    }
    GgufTensor *tinfo = (GgufTensor *)calloc((size_t)nt, sizeof(GgufTensor));
    for (uint64_t i = 0; i < nt; ++i) {
        tinfo[i].name = rd_str(fg);
        uint32_t nd = 0;
        if (!tinfo[i].name || !rd_u32(fg, &nd) || nd > 8) { fclose(fg); return 1; }
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) { uint64_t dim = 0; if (!rd_u64(fg, &dim)) return 1; ne *= dim; }
        tinfo[i].ne = ne;
        if (!rd_u32(fg, &tinfo[i].dtype) || !rd_u64(fg, &tinfo[i].off)) return 1;
    }
    long hdr_end = ftell(fg);
    uint64_t data_off = (uint64_t)((hdr_end + 31L) & ~31L);

    FILE *fd = fopen(delta_path, "rb");
    if (!fd) { perror("fopen delta"); fclose(fg); return 1; }
    char dmagic[8]; uint32_t dcnt = 0;
    if (fread(dmagic, 1, 8, fd) != 8 || memcmp(dmagic, "RSIDLT01", 8) != 0 || !rd_u32(fd, &dcnt)) {
        fprintf(stderr, "ERROR: bad RSIDLT01 delta header\n"); fclose(fd); fclose(fg); return 1;
    }

    uint32_t applied = 0, nonzero_applied = 0;
    double max_rel = 0.0;
    for (uint32_t k = 0; k < dcnt; ++k) {
        uint32_t nlen = 0; uint64_t ne = 0;
        if (!rd_u32(fd, &nlen) || nlen > 512) return 1;
        char *name = (char *)malloc(nlen + 1);
        if (fread(name, 1, nlen, fd) != nlen) return 1;
        name[nlen] = '\0';
        if (!rd_u64(fd, &ne)) return 1;
        if (!is_allowed_f32_name(name)) {
            fprintf(stderr, "FATAL: refusing forbidden tensor '%s'\n", name);
            return 3;
        }
        float *delta = (float *)malloc((size_t)ne * sizeof(float));
        if (fread(delta, sizeof(float), (size_t)ne, fd) != (size_t)ne) return 1;

        int found = -1;
        for (uint64_t i = 0; i < nt; ++i) {
            if (strcmp(tinfo[i].name, name) == 0) { found = (int)i; break; }
        }
        if (found < 0 || tinfo[found].dtype != 0 || tinfo[found].ne != ne) {
            fprintf(stderr, "FATAL: tensor mismatch '%s'\n", name);
            return 3;
        }
        float *w = (float *)malloc((size_t)ne * sizeof(float));
        if (fseeko(fg, (off_t)(data_off + tinfo[found].off), SEEK_SET) != 0 ||
            fread(w, sizeof(float), (size_t)ne, fg) != (size_t)ne) return 1;
        double wsq = 0.0, dsq = 0.0;
        for (uint64_t i = 0; i < ne; ++i) {
            if (!isfinite(delta[i])) { fprintf(stderr, "FATAL: non-finite delta in '%s'\n", name); return 3; }
            wsq += (double)w[i] * (double)w[i];
            dsq += (double)delta[i] * (double)delta[i];
            w[i] += undo_mode ? -delta[i] : delta[i];
        }
        double rel = sqrt(dsq) / (sqrt(wsq) + 1e-12);
        if (rel > max_rel) max_rel = rel;
        if (dsq > 0.0) nonzero_applied++;
        if (fseeko(fg, (off_t)(data_off + tinfo[found].off), SEEK_SET) != 0 ||
            fwrite(w, sizeof(float), (size_t)ne, fg) != (size_t)ne) return 1;
        applied++;
        free(w); free(delta); free(name);
    }
    fclose(fd);
    fflush(fg);
    fsync(fileno(fg));
    fclose(fg);
    printf("APPLIED: tensors=%u nonzero=%u max_rel=%.6f expert_tensors_touched=0 out=%s\n",
           applied, nonzero_applied, max_rel, out_path);
    return 0;
}
