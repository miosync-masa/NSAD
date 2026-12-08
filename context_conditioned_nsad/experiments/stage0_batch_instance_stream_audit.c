/*
 * Stage 0 — Zero-copy, high-throughput (>600 MB/s) single-pass streaming auditor
 * & cohort filter for Alibaba Cluster Trace v2018 `batch_instance.csv` (~130 GB raw).
 *
 * Accepts either raw CSV on stdin or raw single-member USTAR stream from
 * `igzip -dc batch_instance.tar.gz` (automatically skips 512-byte tar header if
 * present and halts cleanly at the trailing zero-padded tar EOF blocks).
 *
 * Usage:
 *   igzip -dc batch_instance.tar.gz | ./stage0_batch_instance_stream_audit \
 *       <summary.json> <cohort_ids.txt> <cohort_out.csv>
 */
#include <ctype.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MACHINE_ID 5000
#define IO_BUF_SIZE (4 * 1024 * 1024)
#define LINE_BUF_SIZE 65536

static inline int64_t fast_parse_i64(const char *p, const char *end) {
    if (p >= end) return -1;
    int neg = 0;
    if (*p == '-') {
        neg = 1;
        p++;
        if (p >= end) return -1;
    }
    int64_t v = 0;
    while (p < end) {
        unsigned int d = (unsigned int)(*p - '0');
        if (d > 9U) break;
        v = v * 10 + (int64_t)d;
        p++;
    }
    return neg ? -v : v;
}

static inline int fast_parse_mid_span(const char *p, const char *end) {
    if (end - p < 3 || p[0] != 'm' || p[1] != '_') return -1;
    p += 2;
    int v = 0;
    while (p < end) {
        unsigned int d = (unsigned int)(*p - '0');
        if (d > 9U) return -1;
        v = v * 10 + (int)d;
        if (v >= MAX_MACHINE_ID) return -1;
        p++;
    }
    return v;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <summary.json> <cohort_ids.txt> <cohort_out.csv>\n", argv[0]);
        return 2;
    }
    const char *json_path = argv[1];
    const char *cohort_list_path = argv[2];
    const char *cohort_out_path = argv[3];

    static char in_iobuf[IO_BUF_SIZE];
    static char out_iobuf[IO_BUF_SIZE];
    setvbuf(stdin, in_iobuf, _IOFBF, sizeof(in_iobuf));

    uint8_t in_cohort[MAX_MACHINE_ID];
    static uint64_t m_inst_cnt[MAX_MACHINE_ID];
    memset(in_cohort, 0, sizeof(in_cohort));
    memset(m_inst_cnt, 0, sizeof(m_inst_cnt));

    FILE *cf = fopen(cohort_list_path, "r");
    if (!cf) {
        perror("fopen cohort_list_path");
        return 1;
    }
    char cbuf[256];
    int cohort_count = 0;
    while (fgets(cbuf, sizeof(cbuf), cf)) {
        size_t n = strlen(cbuf);
        while (n > 0 && (cbuf[n - 1] == '\n' || cbuf[n - 1] == '\r' || cbuf[n - 1] == ' ')) {
            cbuf[--n] = '\0';
        }
        if (n == 0) continue;
        int mid = fast_parse_mid_span(cbuf, cbuf + n);
        if (mid > 0 && mid <= 4034 && !in_cohort[mid]) {
            in_cohort[mid] = 1;
            cohort_count++;
        }
    }
    fclose(cf);

    FILE *out_csv = fopen(cohort_out_path, "w");
    if (!out_csv) {
        perror("fopen cohort_out_path");
        return 1;
    }
    setvbuf(out_csv, out_iobuf, _IOFBF, sizeof(out_iobuf));

    /* Auto-detect 512-byte USTAR header if piped directly from `igzip -dc *.tar.gz` */
    unsigned char peek512[512];
    size_t n_peek = fread(peek512, 1, 512, stdin);
    static char line[LINE_BUF_SIZE];
    size_t preload_len = 0;
    if (n_peek == 512 && memcmp(peek512 + 257, "ustar", 5) == 0) {
        /* 512-byte tar header consumed cleanly; next byte is line 1 of CSV! */
    } else if (n_peek > 0) {
        memcpy(line, peek512, n_peek);
        preload_len = n_peek;
    }

    uint64_t total_rows = 0;
    uint64_t malformed_rows = 0;
    uint64_t cohort_rows_written = 0;

    uint64_t empty_mid_rows = 0;
    uint64_t valid_mid_rows = 0;
    uint64_t orphan_mid_rows = 0;

    uint64_t st_terminated = 0, st_failed = 0, st_running = 0;
    uint64_t st_waiting = 0, st_cancelled = 0, st_interrupted = 0, st_other = 0;
    uint64_t tt_cnt[14] = {0};

    uint64_t start_le_zero = 0, end_le_zero = 0, end_lt_start = 0, end_eq_start = 0;
    int64_t min_pos_start = INT64_MAX;
    int64_t max_pos_end = -1;

    uint64_t seq_gt_1 = 0, total_seq_gt_seq = 0, total_seq_lt_seq = 0;
    uint64_t empty_cpu_avg = 0, neg_cpu_avg = 0;
    uint64_t empty_cpu_max = 0, neg_cpu_max = 0;
    uint64_t empty_mem_avg = 0, neg_mem_avg = 0;
    uint64_t empty_mem_max = 0, neg_mem_max = 0;

    const char *f_beg[16];
    const char *f_end[16];

    for (;;) {
        if (preload_len > 0) {
            /* Read rest of first line if preload did not end with '\n' */
            if (memchr(line, '\n', preload_len) == NULL) {
                if (!fgets(line + preload_len, (int)(sizeof(line) - preload_len), stdin)) {
                    line[preload_len] = '\0';
                }
                preload_len = 0;
            } else {
                /* Split preload buffer: process first line, shift remainder */
                char *nl = (char *)memchr(line, '\n', preload_len);
                size_t first_len = (size_t)(nl - line + 1);
                char saved[512];
                size_t rem = preload_len - first_len;
                if (rem > 0) memcpy(saved, nl + 1, rem);
                line[first_len] = '\0';
                /* We'll handle remainder by ungetc in reverse order (at most 511 bytes, once!) */
                for (size_t k = rem; k > 0; k--) {
                    ungetc((unsigned char)saved[k - 1], stdin);
                }
                preload_len = 0;
            }
        } else {
            if (!fgets(line, sizeof(line), stdin)) break;
        }

        /* Tar archive ends with 512-byte '\0' padding blocks */
        if (line[0] == '\0') break;
        /* Strip any leading '\0' couldn't happen before EOF; check trailing '\0' on final CSV line if no trailing newline */
        size_t raw_len = strlen(line);
        if (raw_len == 0) continue;

        size_t len = raw_len;
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            len--;
        }
        if (len == 0) continue;

        /* Zero-copy comma scan without mutating `line`! */
        int nf = 0;
        const char *cur = line;
        const char *stop = line + len;
        f_beg[0] = cur;
        while (cur < stop) {
            if (*cur == ',') {
                f_end[nf] = cur;
                nf++;
                if (nf >= 15) break;
                f_beg[nf] = cur + 1;
            }
            cur++;
        }
        f_end[nf] = stop;
        nf++;

        if (nf != 14) {
            malformed_rows++;
            continue;
        }
        total_rows++;

        /* 3: task_type */
        const char *tb = f_beg[3], *te = f_end[3];
        ptrdiff_t tlen = te - tb;
        if (tlen == 0) {
            tt_cnt[0]++;
        } else if (tlen == 1 && tb[0] >= '1' && tb[0] <= '9') {
            tt_cnt[tb[0] - '0']++;
        } else if (tlen == 2 && tb[0] == '1' && tb[1] >= '0' && tb[1] <= '2') {
            tt_cnt[10 + (tb[1] - '0')]++;
        } else {
            tt_cnt[13]++;
        }

        /* 4: status (fast first-char dispatch verified by exact length/memcmp) */
        const char *sb = f_beg[4];
        ptrdiff_t slen = f_end[4] - sb;
        if (slen == 10 && sb[0] == 'T' && memcmp(sb, "Terminated", 10) == 0) st_terminated++;
        else if (slen == 6 && sb[0] == 'F' && memcmp(sb, "Failed", 6) == 0) st_failed++;
        else if (slen == 7 && sb[0] == 'R' && memcmp(sb, "Running", 7) == 0) st_running++;
        else if (slen == 7 && sb[0] == 'W' && memcmp(sb, "Waiting", 7) == 0) st_waiting++;
        else if (slen == 9 && sb[0] == 'C' && memcmp(sb, "Cancelled", 9) == 0) st_cancelled++;
        else if (slen == 11 && sb[0] == 'I' && memcmp(sb, "Interrupted", 11) == 0) st_interrupted++;
        else st_other++;

        /* 5: start_time, 6: end_time */
        int64_t s_ts = fast_parse_i64(f_beg[5], f_end[5]);
        int64_t e_ts = fast_parse_i64(f_beg[6], f_end[6]);
        if (s_ts <= 0) start_le_zero++;
        else if (s_ts < min_pos_start) min_pos_start = s_ts;

        if (e_ts <= 0) end_le_zero++;
        else if (e_ts > max_pos_end) max_pos_end = e_ts;

        if (s_ts > 0 && e_ts > 0) {
            if (e_ts < s_ts) end_lt_start++;
            else if (e_ts == s_ts) end_eq_start++;
        }

        /* 7: machine_id */
        if (f_beg[7] == f_end[7]) {
            empty_mid_rows++;
        } else {
            int mid_n = fast_parse_mid_span(f_beg[7], f_end[7]);
            if (mid_n >= 1 && mid_n <= 4034) {
                valid_mid_rows++;
                m_inst_cnt[mid_n]++;
                if (in_cohort[mid_n]) {
                    fwrite(line, 1, len, out_csv);
                    fputc('\n', out_csv);
                    cohort_rows_written++;
                }
            } else {
                orphan_mid_rows++;
            }
        }

        /* 8: seq_no, 9: total_seq_no */
        int64_t seq = (f_beg[8] < f_end[8]) ? fast_parse_i64(f_beg[8], f_end[8]) : 0;
        int64_t tseq = (f_beg[9] < f_end[9]) ? fast_parse_i64(f_beg[9], f_end[9]) : 0;
        if (seq > 1) seq_gt_1++;
        if (tseq > seq) total_seq_gt_seq++;
        else if (tseq < seq) total_seq_lt_seq++;

        /* 10..13: ex-post cpu_avg, cpu_max, mem_avg, mem_max */
        if (f_beg[10] == f_end[10]) empty_cpu_avg++;
        else if (*f_beg[10] == '-') neg_cpu_avg++;

        if (f_beg[11] == f_end[11]) empty_cpu_max++;
        else if (*f_beg[11] == '-') neg_cpu_max++;

        if (f_beg[12] == f_end[12]) empty_mem_avg++;
        else if (*f_beg[12] == '-') neg_mem_avg++;

        if (f_beg[13] == f_end[13]) empty_mem_max++;
        else if (*f_beg[13] == '-') neg_mem_max++;
    }

    fclose(out_csv);

    int machines_with_batch = 0;
    for (int i = 1; i <= 4034; i++) {
        if (m_inst_cnt[i] > 0) machines_with_batch++;
    }

    FILE *jf = fopen(json_path, "w");
    if (!jf) {
        perror("fopen json_path");
        return 1;
    }
    fprintf(jf, "{\n");
    fprintf(jf, "  \"total_rows\": %llu,\n", (unsigned long long)total_rows);
    fprintf(jf, "  \"malformed_rows\": %llu,\n", (unsigned long long)malformed_rows);
    fprintf(jf, "  \"cohort_machines_requested\": %d,\n", cohort_count);
    fprintf(jf, "  \"cohort_rows_written\": %llu,\n", (unsigned long long)cohort_rows_written);
    fprintf(jf, "  \"machine_id_audit\": {\n");
    fprintf(jf, "    \"valid_in_machine_meta_rows\": %llu,\n", (unsigned long long)valid_mid_rows);
    fprintf(jf, "    \"empty_machine_id_rows\": %llu,\n", (unsigned long long)empty_mid_rows);
    fprintf(jf, "    \"orphan_machine_id_rows\": %llu,\n", (unsigned long long)orphan_mid_rows);
    fprintf(jf, "    \"distinct_machines_with_instances\": %d\n", machines_with_batch);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"status_counts\": {\n");
    fprintf(jf, "    \"Terminated\": %llu,\n", (unsigned long long)st_terminated);
    fprintf(jf, "    \"Failed\": %llu,\n", (unsigned long long)st_failed);
    fprintf(jf, "    \"Running\": %llu,\n", (unsigned long long)st_running);
    fprintf(jf, "    \"Waiting\": %llu,\n", (unsigned long long)st_waiting);
    fprintf(jf, "    \"Cancelled\": %llu,\n", (unsigned long long)st_cancelled);
    fprintf(jf, "    \"Interrupted\": %llu,\n", (unsigned long long)st_interrupted);
    fprintf(jf, "    \"Other\": %llu\n", (unsigned long long)st_other);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"task_type_counts\": {\n");
    fprintf(jf, "    \"empty\": %llu", (unsigned long long)tt_cnt[0]);
    for (int k = 1; k <= 12; k++) {
        fprintf(jf, ",\n    \"%d\": %llu", k, (unsigned long long)tt_cnt[k]);
    }
    fprintf(jf, ",\n    \"other\": %llu\n  },\n", (unsigned long long)tt_cnt[13]);
    fprintf(jf, "  \"timestamp_and_causality_audit\": {\n");
    fprintf(jf, "    \"min_positive_start_time\": %lld,\n",
            (long long)(min_pos_start == INT64_MAX ? -1 : min_pos_start));
    fprintf(jf, "    \"max_positive_end_time\": %lld,\n", (long long)max_pos_end);
    fprintf(jf, "    \"start_time_le_zero\": %llu,\n", (unsigned long long)start_le_zero);
    fprintf(jf, "    \"end_time_le_zero\": %llu,\n", (unsigned long long)end_le_zero);
    fprintf(jf, "    \"end_lt_start\": %llu,\n", (unsigned long long)end_lt_start);
    fprintf(jf, "    \"end_eq_start\": %llu,\n", (unsigned long long)end_eq_start);
    fprintf(jf, "    \"seq_no_gt_1_retried_attempts\": %llu,\n", (unsigned long long)seq_gt_1);
    fprintf(jf, "    \"total_seq_no_gt_seq_no_future_leak_rows\": %llu,\n",
            (unsigned long long)total_seq_gt_seq);
    fprintf(jf, "    \"total_seq_no_lt_seq_no\": %llu\n", (unsigned long long)total_seq_lt_seq);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"ex_post_metrics_missing_or_negative\": {\n");
    fprintf(jf, "    \"empty_cpu_avg\": %llu, \"neg_cpu_avg\": %llu,\n",
            (unsigned long long)empty_cpu_avg, (unsigned long long)neg_cpu_avg);
    fprintf(jf, "    \"empty_cpu_max\": %llu, \"neg_cpu_max\": %llu,\n",
            (unsigned long long)empty_cpu_max, (unsigned long long)neg_cpu_max);
    fprintf(jf, "    \"empty_mem_avg\": %llu, \"neg_mem_avg\": %llu,\n",
            (unsigned long long)empty_mem_avg, (unsigned long long)neg_mem_avg);
    fprintf(jf, "    \"empty_mem_max\": %llu, \"neg_mem_max\": %llu\n",
            (unsigned long long)empty_mem_max, (unsigned long long)neg_mem_max);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"per_machine_instance_counts\": {\n");
    for (int i = 1; i <= 4034; i++) {
        fprintf(jf, "    \"m_%d\": %llu%s\n", i,
                (unsigned long long)m_inst_cnt[i], (i == 4034) ? "" : ",");
    }
    fprintf(jf, "  }\n");
    fprintf(jf, "}\n");
    fclose(jf);
    return 0;
}
