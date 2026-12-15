/*
 * inspect_infr.c -- read a .infr image before running it.
 *
 * Usage:
 *   inspect_infr <model.blob>
 *   inspect_infr <model.blob> --csv <output-dir>
 *
 * The first form prints the raw counts and the translated plan. The second
 * form also writes `inspect_slots.csv` and `inspect_nodes.csv` into the given
 * directory; the Sphinx pages include those files directly with `csv-table`.
 *
 * This is EX-2 of the documentation plan. It uses only the public decoder and
 * plan API from `include/infinfer/format/blob_graph.h`.
 */
#include <infinfer/infinfer.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *dtype_name(infr_dtype dtype)
{
    switch (dtype) {
    case INFR_DTYPE_F32:
        return "f32";
    case INFR_DTYPE_I8:
        return "i8";
    case INFR_DTYPE_U8:
        return "u8";
    case INFR_DTYPE_I16:
        return "i16";
    case INFR_DTYPE_I32:
        return "i32";
    default:
        return "unknown";
    }
}

static const char *quant_name(infr_quant_kind kind)
{
    switch (kind) {
    case INFR_QUANT_NONE:
        return "none";
    case INFR_QUANT_PER_TENSOR:
        return "tensor";
    case INFR_QUANT_PER_CHANNEL:
        return "channel";
    case INFR_QUANT_PER_GROUP:
        return "group";
    default:
        return "unknown";
    }
}

static char *read_file(const char *path, uint32_t *length)
{
    FILE *stream = fopen(path, "rb");
    if (stream == NULL) {
        return NULL;
    }
    if (fseek(stream, 0L, SEEK_END) != 0) {
        fclose(stream);
        return NULL;
    }
    const long size = ftell(stream);
    if (size <= 0 || (unsigned long)size > 0xFFFFFFFFUL) {
        fclose(stream);
        return NULL;
    }
    rewind(stream);
    char *bytes = (char *)malloc((size_t)size);
    if (bytes == NULL) {
        fclose(stream);
        return NULL;
    }
    if (fread(bytes, 1U, (size_t)size, stream) != (size_t)size) {
        free(bytes);
        fclose(stream);
        return NULL;
    }
    fclose(stream);
    *length = (uint32_t)size;
    return bytes;
}

static void model_label(const char *path, char *out, size_t out_size)
{
    const char *file = strrchr(path, '/');
    if (file == NULL) {
        file = path;
    } else {
        const char *end = file;
        const char *start = end;
        while (start > path && start[-1] != '/') {
            --start;
        }
        if (end > start) {
            size_t n = (size_t)(end - start);
            if (n >= out_size) {
                n = out_size - 1U;
            }
            memcpy(out, start, n);
            out[n] = '\0';
            return;
        }
        file += 1;
    }
    snprintf(out, out_size, "%s", file);
}

static int write_slots_csv(const infr_blob_graph *blob, const char *out_dir)
{
    char path[1024];
    if (snprintf(path, sizeof path, "%s/inspect_slots.csv", out_dir) >= (int)sizeof path) {
        return 1;
    }
    FILE *stream = fopen(path, "wb");
    if (stream == NULL) {
        return 1;
    }
    fputs("slot,name,dtype,quant,bytes,flags\n", stream);
    for (uint32_t i = 0; i < blob->slot_count; ++i) {
        infr_blob_slot slot;
        memset(&slot, 0, sizeof slot);
        if (infr_blob_graph_slot(blob, i, &slot) != INFR_OK) {
            fclose(stream);
            return 1;
        }
        fprintf(stream, "%u,%s,%s,%s,%u,%u\n", i, slot.name, dtype_name(slot.dtype),
                quant_name(slot.quant_kind), slot.byte_len, (unsigned)slot.flags);
    }
    fclose(stream);
    return 0;
}

static int write_nodes_csv(const infr_blob_graph *blob, const char *out_dir)
{
    char path[1024];
    if (snprintf(path, sizeof path, "%s/inspect_nodes.csv", out_dir) >= (int)sizeof path) {
        return 1;
    }
    FILE *stream = fopen(path, "wb");
    if (stream == NULL) {
        return 1;
    }
    fputs("node,op,act,inputs,outputs\n", stream);
    for (uint32_t i = 0; i < blob->node_count; ++i) {
        infr_blob_node node;
        memset(&node, 0, sizeof node);
        if (infr_blob_graph_node(blob, i, &node) != INFR_OK) {
            fclose(stream);
            return 1;
        }
        fprintf(stream, "%u,%s,%s,", i, node.op, node.act);
        for (uint32_t j = 0; j < node.input_count; ++j) {
            fprintf(stream, "%s%u", j == 0U ? "" : " ", node.inputs[j]);
        }
        fputs(",", stream);
        for (uint32_t j = 0; j < node.output_count; ++j) {
            fprintf(stream, "%s%u", j == 0U ? "" : " ", node.outputs[j]);
        }
        fputc('\n', stream);
    }
    fclose(stream);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2 && !(argc == 4 && strcmp(argv[2], "--csv") == 0)) {
        fprintf(stderr, "usage: %s <model.blob> [--csv <output-dir>]\n", argv[0]);
        return 2;
    }
    const char *csv_dir = argc == 4 ? argv[3] : NULL;

    uint32_t length = 0U;
    char *bytes = read_file(argv[1], &length);
    if (bytes == NULL) {
        fprintf(stderr, "inspect_infr: cannot read %s\n", argv[1]);
        return 1;
    }

    infr_blob_graph blob;
    memset(&blob, 0, sizeof blob);
    infr_status status = infr_blob_graph_open(bytes, length, &blob);
    if (status != INFR_OK) {
        fprintf(stderr, "inspect_infr: infr_blob_graph_open failed: %d\n", (int)status);
        free(bytes);
        return 1;
    }

    infr_blob_plan plan;
    memset(&plan, 0, sizeof plan);
    status = infr_blob_graph_plan(&blob, &plan);
    if (status != INFR_OK) {
        fprintf(stderr, "inspect_infr: infr_blob_graph_plan failed: %d\n", (int)status);
        free(bytes);
        return 1;
    }

    char label[128];
    model_label(argv[1], label, sizeof label);
    printf("%s: %u raw slots, %u raw nodes, graph v%u\n", label, blob.slot_count,
           blob.node_count, blob.version);
    printf("translated plan: %u slots, %u nodes, %u edges; param_bytes=%u state_bytes=%u "
           "workspace_bytes=%u\n",
           plan.slot_count, plan.node_count, plan.edge_count, plan.param_bytes,
           plan.state_bytes, plan.workspace_bytes);

    int failed = 0;
    if (csv_dir != NULL) {
        failed = write_slots_csv(&blob, csv_dir) || write_nodes_csv(&blob, csv_dir);
        if (failed) {
            fprintf(stderr, "inspect_infr: cannot write CSV files into %s\n", csv_dir);
        }
    }
    free(bytes);
    return failed ? 1 : 0;
}
