// extern "C" shim over llama.cpp-omni, so Python can drive the engine in-process.
//
// Why this file exists: every symbol in libomni.dylib is C++-mangled and takes
// std::string / common_params, so ctypes cannot call them. This wraps the parts
// we need in a POD-only C ABI. No HTTP server, no subprocess.
//
// It deliberately exposes the *duplex* API rather than stream_prefill/decode:
//   session_begin -> push_frame (non-blocking) -> wait_frame (LISTEN or SPEAK)
// which is the surface that supports being interrupted mid-sentence (stop_speak).

#include "omni.h"
#include "common.h"
#include "llama.h"
#include "sampling.h"

#include <cstring>
#include <string>

// Defined in omni.cpp but missing from omni.h, so declare it here. Without it
// the engine keeps its CHINESE default system prompt and answers English
// speech in Chinese.
void omni_set_language(struct omni_context * ctx_omni, const std::string & lang);

// Global in omni.cpp. stream_decode blocks on it with NO timeout:
//     g_decode_cv.wait(lock, []{ return prefill_done; });
//     prefill_done = false;
// It is only ever set back to true by the *async* LLM worker thread. We prefill
// synchronously (the engine's own CLI does too), so nothing re-arms it: turn 0
// consumes the initial `true` and turn 1 deadlocks forever. Because our prefill
// has genuinely finished by the time decode is called, setting it is accurate
// rather than a workaround.
extern bool prefill_done;

namespace {

std::string parent_of(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

// Replicated from server-omni.cpp, where it is static. The engine derives every
// sub-model path from the LLM path, so the download layout must be preserved.
void derive_model_paths(common_params & p) {
    const std::string root = parent_of(p.model.path);
    if (p.vpm_model.empty())   p.vpm_model   = root + "/vision/MiniCPM-o-4_5-vision-F16.gguf";
    if (p.apm_model.empty())   p.apm_model   = root + "/audio/MiniCPM-o-4_5-audio-F16.gguf";
    if (p.tts_model.empty())   p.tts_model   = root + "/tts/MiniCPM-o-4_5-tts-F16.gguf";
    if (p.tts_bin_dir.empty()) p.tts_bin_dir = root + "/tts";
}

} // namespace

extern "C" {

// Mirrors OmniDuplexFrameResult, minus std::string.
struct omni_c_result {
    long long user_seq;
    long long frame_id;
    int       ok;
    int       is_speak;      // 0 = LISTEN, 1 = SPEAK
    double    ms_total;
    char      text[2048];
};

void omni_c_backend_init() {
    llama_backend_init();
}

// media_type: 1 = audio only, 2 = omni (audio + vision).
// n_ctx must be > 0 — the engine has no default and silently generates nothing at 0.
void * omni_c_init(const char * llm_path,
                   int          media_type,
                   int          use_tts,
                   int          duplex_mode,
                   int          n_ctx,
                   int          n_threads,
                   const char * output_dir) {
    static bool backend_ready = false;
    if (!backend_ready) { llama_backend_init(); backend_ready = true; }

    auto * params = new common_params();
    params->model.path = llm_path;
    params->n_ctx      = n_ctx > 0 ? n_ctx : 4096;
    params->n_gpu_layers = 99;
    if (n_threads > 0) {
        params->cpuparams.n_threads = n_threads;
    }
    derive_model_paths(*params);

    omni_context * ctx = omni_init(params,
                                   media_type,
                                   use_tts != 0,
                                   params->tts_bin_dir,
                                   /*tts_gpu_layers=*/100,
                                   /*token2wav_device=*/"gpu:0",
                                   duplex_mode != 0,
                                   /*existing_model=*/nullptr,
                                   /*existing_ctx=*/nullptr,
                                   output_dir ? std::string(output_dir) : std::string("./"));
    if (ctx == nullptr) {
        delete params;
        return nullptr;
    }
    // The duplex pipeline only spawns its worker threads when async is set.
    ctx->async = duplex_mode != 0;
    return ctx;
}

// Must be called before the cnt=0 prefill: it resets system_prompt_initialized.
void omni_c_set_language(void * ctx, const char * lang) {
    if (ctx == nullptr) return;
    omni_set_language(static_cast<omni_context *>(ctx),
                      lang ? std::string(lang) : std::string("en"));
}

int omni_c_duplex_begin(void * ctx, const char * voice_audio, const char * debug_dir) {
    if (ctx == nullptr) return 0;
    return omni_duplex_session_begin(static_cast<omni_context *>(ctx),
                                     voice_audio ? std::string(voice_audio) : std::string(),
                                     debug_dir ? std::string(debug_dir) : std::string("./")) ? 1 : 0;
}

// Returns the frame id (>=1), or <0 on failure. Does not wait for the LLM.
long long omni_c_push_frame(void * ctx, const char * wav_path, long long user_seq) {
    if (ctx == nullptr) return -1;
    OmniDuplexFrame f;
    f.aud_fname = wav_path ? wav_path : "";
    f.user_seq  = user_seq;
    return omni_duplex_push_frame(static_cast<omni_context *>(ctx), f);
}

// REPLACE the assistant prompt outright — for backbone experiments where the
// engine's Qwen-format template must be swapped for the substitute model's
// native chat format. Call after omni_c_set_language (which resets it).
void omni_c_set_system_prompt(void * ctx, const char * text) {
    if (ctx == nullptr || text == nullptr) return;
    static_cast<omni_context *>(ctx)->omni_assistant_prompt = text;
}

// Install a substitute backbone's native prompt around the raw audio
// embedding span. This avoids leaking MiniCPM/Qwen audio marker text into a
// tokenizer that does not define those tokens (for example Gemma 4).
void omni_c_set_audio_prompt_parts(void * ctx,
                                  const char * prefix,
                                  const char * suffix,
                                  int raw_audio_embeddings) {
    if (ctx == nullptr || prefix == nullptr || suffix == nullptr) return;
    auto * o = static_cast<omni_context *>(ctx);
    o->audio_voice_clone_prompt = prefix;
    o->audio_assistant_prompt.clear();
    o->omni_voice_clone_prompt = prefix;
    o->omni_assistant_prompt.clear();
    o->raw_audio_embedding_prompt = raw_audio_embeddings != 0;
    o->raw_audio_generation_prompt = suffix;
    o->system_prompt_initialized = false;
}

void omni_c_configure_decode(void * ctx, int max_tokens, float temperature) {
    if (ctx == nullptr) return;
    auto * o = static_cast<omni_context *>(ctx);
    if (max_tokens > 0) o->params->n_predict = max_tokens;
    o->params->sampling.temp = temperature;
    common_sampler_free(o->ctx_sampler);
    o->ctx_sampler = common_sampler_init(o->model, o->params->sampling);
}

// Inject extra instruction text into the session system prompt — the only
// text channel the duplex API has (OmniDuplexFrame carries audio+image only).
// Call after omni_c_set_language and BEFORE omni_c_duplex_begin. The prompt
// string embeds chat-template tokens, so the text is inserted before the
// closing <|im_end|> rather than appended.
void omni_c_append_system_prompt(void * ctx, const char * text) {
    if (ctx == nullptr || text == nullptr || !*text) return;
    auto * o = static_cast<omni_context *>(ctx);
    const std::string tag = "<|im_end|>";
    auto pos = o->omni_assistant_prompt.find(tag);
    if (pos == std::string::npos) {
        o->omni_assistant_prompt += text;
        return;
    }
    o->omni_assistant_prompt.insert(pos, std::string(" ") + text);
}

// Audio + optional image for the same 1s frame — the omnimodal duplex path.
// img_path may be null/empty (audio-only frame, same as omni_c_push_frame).
long long omni_c_push_frame_av(void * ctx, const char * wav_path,
                               const char * img_path, long long user_seq) {
    if (ctx == nullptr) return -1;
    OmniDuplexFrame f;
    f.aud_fname = wav_path ? wav_path : "";
    f.img_fname = img_path ? img_path : "";
    f.user_seq  = user_seq;
    return omni_duplex_push_frame(static_cast<omni_context *>(ctx), f);
}

// timeout_ms: <0 blocks, 0 polls, >0 waits. Returns 1 when out is filled.
int omni_c_wait_frame(void * ctx, int timeout_ms, omni_c_result * out) {
    if (ctx == nullptr || out == nullptr) return 0;
    OmniDuplexFrameResult r;
    if (!omni_duplex_wait_next_frame(static_cast<omni_context *>(ctx), &r, timeout_ms)) {
        return 0;
    }
    out->user_seq = r.user_seq;
    out->frame_id = r.frame_id;
    out->ok       = r.ok ? 1 : 0;
    out->is_speak = r.is_speak ? 1 : 0;
    out->ms_total = r.ms_total;
    std::snprintf(out->text, sizeof(out->text), "%s", r.text.c_str());
    return 1;
}

// Barge-in: cut the current utterance short. This is the primitive that makes
// "actually, the other direction" possible.
int omni_c_stop_speak(void * ctx) {
    if (ctx == nullptr) return 0;
    return stop_speek(static_cast<omni_context *>(ctx)) ? 1 : 0;
}

// -- simplex (turn-based) path ---------------------------------------------
// Kept alongside duplex because duplex only speaks when the model decides to,
// and that decision is still unproven on synthetic input. Simplex is the
// verified path, so the A/B harness has something that definitely works.
//
// cnt == 0 installs the system prompt and sets the voice-clone reference.

int omni_c_stream_prefill(void * ctx, const char * wav_path, int cnt) {
    if (ctx == nullptr) return 0;
    // Mirrors tools/omni/omni-cli.cpp test_case: prefill synchronously (async
    // prefill races), then decode with async on so the TTS/T2W threads spawn.
    static_cast<omni_context *>(ctx)->async = false;
    return stream_prefill(static_cast<omni_context *>(ctx),
                          wav_path ? std::string(wav_path) : std::string(),
                          std::string(), cnt, -1, std::string()) ? 1 : 0;
}

int omni_c_stream_decode(void * ctx, const char * debug_dir, int round_idx) {
    if (ctx == nullptr) return 0;
    static_cast<omni_context *>(ctx)->async = true;
    prefill_done = true;   // see the note above — this is what unblocks turn 2+
    return stream_decode(static_cast<omni_context *>(ctx),
                         debug_dir ? std::string(debug_dir) : std::string("./"),
                         round_idx) ? 1 : 0;
}

// Pop one text fragment produced by decode. Returns 0 when the queue is empty.
// "__IS_LISTEN__" / "__END_OF_TURN__" are passed through as-is.
int omni_c_pop_text(void * ctx, char * buf, int buflen) {
    if (ctx == nullptr || buf == nullptr || buflen <= 0) return 0;
    auto * octx = static_cast<omni_context *>(ctx);
    std::lock_guard<std::mutex> lk(octx->text_mtx);
    if (octx->text_queue.empty()) return 0;
    std::string frag = std::move(octx->text_queue.front());
    octx->text_queue.pop_front();
    std::snprintf(buf, buflen, "%s", frag.c_str());
    return 1;
}

// Make the engine treat the next prefill(0) as a fresh turn.
void omni_c_reset_turn(void * ctx) {
    if (ctx == nullptr) return;
    auto * octx = static_cast<omni_context *>(ctx);
    octx->system_prompt_initialized = false;
}

// Reset the text-only simplex state while retaining loaded model weights.
// The caller must not invoke this while a decode or TTS job is in flight.
void omni_c_reset_context(void * ctx) {
    if (ctx == nullptr) return;
    auto * o = static_cast<omni_context *>(ctx);
    std::lock_guard<std::mutex> llama_lock(o->llama_mtx);
    llama_memory_t memory = llama_get_memory(o->ctx_llama);
    if (memory != nullptr) llama_memory_clear(memory, /*data=*/false);
    common_sampler_reset(o->ctx_sampler);
    o->n_past = 0;
    o->n_keep = 0;
    o->system_prompt_initialized = false;
    o->round_start_positions.clear();
    sliding_window_reset(o);
    {
        std::lock_guard<std::mutex> text_lock(o->text_mtx);
        o->text_queue.clear();
        o->text_done_flag = false;
        o->text_streaming = false;
    }
}

int omni_c_drain_audio(void * ctx, int max_wait_ms, int idle_ms) {
    if (ctx == nullptr) return 0;
    return omni_duplex_drain_tts_audio(static_cast<omni_context *>(ctx), max_wait_ms, idle_ms) ? 1 : 0;
}

void omni_c_duplex_end(void * ctx) {
    if (ctx != nullptr) omni_duplex_session_end(static_cast<omni_context *>(ctx));
}

void omni_c_free(void * ctx) {
    if (ctx != nullptr) omni_free(static_cast<omni_context *>(ctx));
}

} // extern "C"
