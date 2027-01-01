#pragma once

#include "common.h"
#include "llama.h"
#include "server-common.h"
#include "server-task.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

inline size_t server_find_stopping_strings(
        const std::vector<std::string> & antiprompts,
        const std::string & text,
        size_t last_token_size,
        bool is_full_stop,
        std::string * matched_word = nullptr) {
    size_t stop_pos = std::string::npos;
    for (const std::string & word : antiprompts) {
        if (word.empty()) {
            continue;
        }
        size_t pos;
        if (is_full_stop) {
            const size_t tmp      = word.size() + last_token_size;
            const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;
            pos = text.find(word, from_pos);
        } else {
            pos = string_find_partial_stop(text, word);
        }
        if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
            if (is_full_stop && matched_word) {
                *matched_word = word;
            }
            stop_pos = pos;
        }
    }
    return stop_pos;
}

// Non-publishing shadow simulation of server_context_impl::process_token() for
// staging verified lookahead tokens up to the exact server stop boundary before
// round commit or SSE emission. Time-based newline stops (t_max_predict_ms > 0)
// must be gated out by the caller so staging remains deterministic.
class server_lookahead_stop_probe {
public:
    server_lookahead_stop_probe(
            const llama_vocab * vocab,
            std::string generated_text,
            size_t n_sent_text,
            bool has_new_line,
            size_t last_nl_pos,
            int32_t prompt_n_tokens,
            uint64_t n_gen,
            int32_t n_ctx,
            int32_t n_predict_max,
            int32_t min_indent,
            bool ctx_shift,
            std::vector<std::string> antiprompt)
        : vocab_(vocab),
          text_(std::move(generated_text)),
          n_sent_text_(n_sent_text),
          has_new_line_(has_new_line),
          last_nl_pos_(last_nl_pos),
          prompt_n_tokens_(prompt_n_tokens),
          n_gen_(n_gen),
          n_ctx_(n_ctx),
          n_predict_max_(n_predict_max),
          min_indent_(min_indent),
          ctx_shift_(ctx_shift),
          antiprompt_(std::move(antiprompt)) {}

    bool step(llama_token tok, const std::string & token_str) {
        prompt_n_tokens_ += 1;
        n_gen_           += 1;

        text_ += token_str;
        const bool is_eog   = vocab_ && llama_vocab_is_eog(vocab_, tok);
        bool has_next_token = true;
        stop_type stop      = STOP_TYPE_NONE;
        std::string text_to_send = token_str;

        const bool incomplete = validate_utf8(text_) < text_.size();
        if (!incomplete) {
            size_t pos = std::min(n_sent_text_, text_.size());
            const std::string str_test = text_.substr(pos);
            bool send_text = true;

            size_t stop_pos = server_find_stopping_strings(antiprompt_, str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                stop           = STOP_TYPE_WORD;
                has_next_token = false;
                text_.resize(pos + stop_pos);
                pos = std::min(n_sent_text_, text_.size());
            } else if (has_next_token && !is_eog) {
                stop_pos  = server_find_stopping_strings(antiprompt_, str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            if (send_text) {
                text_to_send = text_.substr(pos);
                n_sent_text_ += text_to_send.size();
            } else {
                text_to_send.clear();
            }
        }

        if (incomplete) {
            has_next_token = true;
        }

        if (!ctx_shift_ && prompt_n_tokens_ + 1 >= n_ctx_) {
            stop           = STOP_TYPE_LIMIT_CONTEXT;
            has_next_token = false;
        }

        const bool has_budget = n_predict_max_ == -1 || (n_predict_max_ - (int32_t) n_gen_) > 0;
        if (n_gen_ > 0 && has_next_token && !has_budget) {
            stop           = STOP_TYPE_LIMIT_TOKEN;
            has_next_token = false;
        }

        const bool hit_token_or_context_limit = stop == STOP_TYPE_LIMIT_TOKEN || stop == STOP_TYPE_LIMIT_CONTEXT;

        if (has_new_line_ && min_indent_ > 0) {
            if (last_nl_pos_ > 0) {
                size_t pos = last_nl_pos_;
                int n_indent = 0;
                while (pos < text_.size() && (text_[pos] == ' ' || text_[pos] == '\t')) {
                    n_indent++;
                    pos++;
                }
                if (pos < text_.size() && n_indent < min_indent_) {
                    if (!hit_token_or_context_limit) {
                        stop = STOP_TYPE_LIMIT_INDENTATION;
                    }
                    has_next_token = false;
                    text_.resize(pos);
                }
            }
            const size_t pos = text_.find('\n', last_nl_pos_);
            if (pos != std::string::npos) {
                last_nl_pos_ = pos + 1;
            }
        }

        if (text_to_send.find('\n') != std::string::npos) {
            has_new_line_ = true;
        }

        if (is_eog) {
            stop           = STOP_TYPE_EOS;
            has_next_token = false;
        }

        last_stop_ = stop;
        return has_next_token;
    }

    stop_type last_stop() const noexcept { return last_stop_; }
    const std::string & staged_text() const noexcept { return text_; }

private:
    const llama_vocab * vocab_;
    std::string text_;
    size_t n_sent_text_;
    bool has_new_line_;
    size_t last_nl_pos_;
    int32_t prompt_n_tokens_;
    uint64_t n_gen_;
    int32_t n_ctx_;
    int32_t n_predict_max_;
    int32_t min_indent_;
    bool ctx_shift_;
    std::vector<std::string> antiprompt_;
    stop_type last_stop_ = STOP_TYPE_NONE;
};
