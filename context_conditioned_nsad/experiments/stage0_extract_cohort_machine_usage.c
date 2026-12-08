/*
 * Stage 0 — Fast streaming cohort extractor for Alibaba v2018 `machine_usage.csv`.
 *
 * Reads `machine_usage.csv` from stdin and writes exact rows matching any
 * `machine_id` listed in `<cohort_ids.txt>` to `<cohort_machine_usage.csv>`.
 * Also computes exact sorted `dt` and duplicate-timestamp statistics per
 * cohort machine in a subsequent Python pass.
 */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MACHINE_ID 5000
#define LINE_BUF_SIZE 16384

static int parse_machine_num_prefix(const char *s) {
    if (s[0] != 'm' || s[1] != '_' || !isdigit((unsigned char)s[2])) {
        return -1;
    }
    long v = 0;
    const char *p = s + 2;
    while (*p && *p != ',' && *p != '\n' && *p != '\r') {
        if (!isdigit((unsigned char)*p)) return -1;
        v = v * 10 + (*p - '0');
        if (v >= MAX_MACHINE_ID) return -1;
        p++;
    }
    return (int)v;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <cohort_ids.txt> <cohort_machine_usage.csv>\n", argv[0]);
        return 2;
    }
    uint8_t in_cohort[MAX_MACHINE_ID];
    memset(in_cohort, 0, sizeof(in_cohort));

    FILE *cf = fopen(argv[1], "r");
    if (!cf) {
        perror("fopen cohort_ids");
        return 1;
    }
    char cbuf[256];
    while (fgets(cbuf, sizeof(cbuf), cf)) {
        int mid = parse_machine_num_prefix(cbuf);
        if (mid > 0 && mid < MAX_MACHINE_ID) {
            in_cohort[mid] = 1;
        }
    }
    fclose(cf);

    FILE *out = fopen(argv[2], "w");
    if (!out) {
        perror("fopen cohort_machine_usage");
        return 1;
    }

    static char line[LINE_BUF_SIZE];
    uint64_t kept = 0;
    while (fgets(line, sizeof(line), stdin)) {
        int mid = parse_machine_num_prefix(line);
        if (mid > 0 && mid < MAX_MACHINE_ID && in_cohort[mid]) {
            fputs(line, out);
            kept++;
        }
    }
    fclose(out);
    fprintf(stderr, "Extracted %llu machine_usage rows for cohort.\n", (unsigned long long)kept);
    return 0;
}
