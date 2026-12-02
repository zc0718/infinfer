// Conan::ImportStart
#include <llama.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
// Conan::ImportEnd

/*!
 * @brief [en] Run a GGUF through llama.cpp and dump **every position's** logits, for P6.4.
 * @brief [zh] 把一份 GGUF 交给 llama.cpp 跑，并把**每个位置**的 logits 倒出来，供 P6.4 用。
 * @note [en] The tokens are fed as **ids** through `llama_batch`, so no text and no tokenizer is
 *            involved: the comparison is between two engines' arithmetic, not between two
 *            tokenizers. That is also why the GGUF can carry 64 made-up token strings.
 * @note [zh] 词是经 `llama_batch` 以 **id** 喂进去的，所以不涉及任何文本与分词器：这是两个引擎的算术
 *            之间的比较，不是两个分词器之间的比较。GGUF 里能有 64 个编出来的 token 串也正是因为这个。
 * @note [en] `logits[i] = 1` on every token, because the claim in P6.4 is about **all rows**: a
 *            decoder that gets the last row right and the others wrong is a decoder with a causal
 *            mask defect, and only the full dump shows it.
 * @note [zh] 每个位置都置 `logits[i] = 1`，因为 P6.4 的主张是关于**每一行**的：一个最后一行对、其余行
 *            错的解码器，是一个因果掩码有缺陷的解码器，而只有完整倒出来才看得见。
 * @since 0.1.0
 */

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <tokens.csv> <logits.f32>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * token_path = argv[2];
    const char * out_path   = argv[3];

    std::vector<llama_token> tokens;
    if (std::FILE * in = std::fopen(token_path, "r")) {
        int value = 0;
        while (std::fscanf(in, "%d", &value) == 1) {
            tokens.push_back(static_cast<llama_token>(value));
        }
        std::fclose(in);
    }
    if (tokens.empty()) {
        std::fprintf(stderr, "probe_gguf: no tokens in %s\n", token_path);
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    // Everything on the CPU and read eagerly, so the answer comes from one code path on one device.
    // 全部在 CPU 上、按需读取关掉，于是答案来自一个设备上的一条代码路径。
    mparams.load_mode    = LLAMA_LOAD_MODE_NONE;
    mparams.lazy_mode    = LLAMA_LAZY_MODE_OFF;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "probe_gguf: llama.cpp refused to load %s\n", model_path);
        return 3;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_ctx   = static_cast<int32_t>(tokens.size()) + 8;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = static_cast<uint32_t>(n_ctx);
    cparams.n_batch   = static_cast<uint32_t>(n_ctx);
    cparams.n_ubatch  = static_cast<uint32_t>(n_ctx);
    cparams.n_threads = 1;
    cparams.no_perf   = true;
    // The comparison is arithmetic, so the context is pinned to the configuration that makes
    // llama.cpp's answer reproducible: one thread, no flash attention, fp32 activations. `flash_attn`
    // is off on purpose -- with it on, the attention kernel picks a different blocking and the two
    // engines would differ in the last bits for a reason that is not a defect.
    //
    // 这是算术比较，所以上下文钉在让 llama.cpp 的答案可复现的配置上：单线程、关 flash attention、
    // fp32 激活。关 `flash_attn` 是有意的——开着它，注意力内核会选另一种分块，两个引擎就会因为一个
    // 不是缺陷的原因在末位上不同。
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "probe_gguf: llama.cpp refused to create a context\n");
        return 3;
    }

    const int32_t count = static_cast<int32_t>(tokens.size());
    std::vector<llama_token>     token_buf = tokens;
    std::vector<llama_pos>       pos_buf(count);
    std::vector<int32_t>         seq_count(count, 1);
    std::vector<llama_seq_id>    seq_buf(count, 0);
    std::vector<llama_seq_id *>  seq_ptrs(count);
    std::vector<int8_t>          logits_flags(count, 1);
    for (int32_t i = 0; i < count; ++i) {
        pos_buf[i]  = i;
        seq_ptrs[i] = &seq_buf[static_cast<std::size_t>(i)];
    }
    llama_batch batch = llama_batch_init(count, 0, 1);
    std::memcpy(batch.token, token_buf.data(), sizeof(llama_token) * static_cast<std::size_t>(count));
    std::memcpy(batch.pos, pos_buf.data(), sizeof(llama_pos) * static_cast<std::size_t>(count));
    std::memcpy(batch.n_seq_id, seq_count.data(), sizeof(int32_t) * static_cast<std::size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        batch.seq_id[i][0] = 0;
    }
    std::memcpy(batch.logits, logits_flags.data(), static_cast<std::size_t>(count));
    batch.n_tokens = count;

    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "probe_gguf: llama_decode failed\n");
        return 4;
    }

    std::FILE * out = std::fopen(out_path, "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "probe_gguf: cannot write %s\n", out_path);
        return 2;
    }
    std::size_t written = 0;
    for (int32_t i = 0; i < count; ++i) {
        const float * row = llama_get_logits_ith(ctx, i);
        if (row == nullptr) {
            std::fprintf(stderr, "probe_gguf: no logits for token %d\n", i);
            return 4;
        }
        written += std::fwrite(row, sizeof(float), static_cast<std::size_t>(n_vocab), out);
    }
    std::fclose(out);

    std::printf("probe_gguf: %d tokens x %d logits = %zu floats written to %s\n", count, n_vocab,
                written, out_path);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
