/*
 * libembedding - detail/tokenizer_added.hpp
 * Added tokens of tokenizer.json cut out of the text, as HF `tokenizers` does.
 *
 * HF's AddedVocabulary splits the input on its added tokens before the model
 * sees it, in two passes: the tokens with `normalized: false` (most special
 * tokens) are found in the raw text, then each remaining piece is normalised
 * and the tokens with `normalized: true` are found in the normalised text.
 * Matching is leftmost-longest. `lstrip` / `rstrip` absorb the whitespace on
 * the token's left / right, `single_word` keeps a match only when it is not
 * glued to a word character.
 *
 * Before this module, only the byte-level path cut added tokens, special ones
 * only and in the raw text: ModernBERT's 109 non-special tokens (runs of 2 to
 * 24 spaces, |||IP_ADDRESS|||, normalized) were tokenized as plain text, and
 * every other family tokenized a literal "[SEP]" or "<mask>" character by
 * character (#206).
 *
 * Auteur: David Orel
 * Version: 2.1.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_TOKENIZER_ADDED_HPP
#define LIBEMBEDDING_DETAIL_TOKENIZER_ADDED_HPP

#include "cJSON.h"
#include "tokenizer_bytelevel.hpp"
#include "tokenizer_unicode.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lembed { namespace detail {

/* Regex `\w`: letter, number, underscore, combining mark (Mn approximation). */
inline bool is_regex_word_char(uint32_t cp) {
    return cp == '_' || unicode::is_letter(cp) || unicode::is_number(cp) ||
           unicode::bert_is_stripped(cp);
}

struct AddedToken {
    std::string content;
    int id = 0;
    bool lstrip = false;
    bool rstrip = false;
    bool single_word = false;
};

/* One set of added tokens (raw or normalised) and the HF matching rules. */
class AddedTokenMatcher {
public:
    void clear() {
        for (auto& b : by_first_byte_) b.clear();
        tokens_.clear();
    }
    bool empty() const { return tokens_.empty(); }

    void add(const AddedToken& t) {
        if (t.content.empty()) return;
        tokens_.push_back(t);
    }

    /* Index by first byte, longest first, after the last add(). */
    void finalize() {
        for (auto& b : by_first_byte_) b.clear();
        for (int i = 0; i < (int)tokens_.size(); i++)
            by_first_byte_[(unsigned char)tokens_[i].content[0]].push_back(i);
        for (auto& b : by_first_byte_)
            std::stable_sort(b.begin(), b.end(), [this](int x, int y) {
                return tokens_[x].content.size() > tokens_[y].content.size();
            });
    }

    /* Split `s`: on_text(begin, end) for each span between tokens (possibly
     * empty spans are not reported), on_token(id) for each token, in order. */
    template <class OnText, class OnToken>
    void split(const std::string& s, OnText on_text, OnToken on_token) const {
        if (tokens_.empty()) {
            if (!s.empty()) on_text(size_t(0), s.size());
            return;
        }
        size_t emitted = 0;   /* end of the last token, text before it is emitted */
        size_t i = 0;
        while (i < s.size()) {
            const AddedToken* hit = nullptr;
            for (int k : by_first_byte_[(unsigned char)s[i]]) {
                const AddedToken& t = tokens_[k];
                if (s.compare(i, t.content.size(), t.content) == 0) { hit = &t; break; }
            }
            if (!hit) { i++; continue; }
            size_t start = i, stop = i + hit->content.size();
            /* The longest match is consumed even when single_word rejects it,
             * as HF's non-overlapping leftmost-longest search does. */
            if (hit->single_word &&
                ((start > 0 && is_word_char_before(s, start)) ||
                 (stop < s.size() && is_word_char_at(s, stop)))) {
                i = stop;
                continue;
            }
            if (hit->lstrip) {
                while (start > emitted) {
                    const size_t p = prev_char(s, start);
                    if (!is_space_at(s, p)) break;
                    start = p;
                }
            }
            if (hit->rstrip) {
                while (stop < s.size() && is_space_at(s, stop)) stop += char_len(s, stop);
            }
            if (start > emitted) on_text(emitted, start);
            on_token(hit->id);
            emitted = stop;
            i = stop;
        }
        if (emitted < s.size()) on_text(emitted, s.size());
    }

private:
    std::vector<AddedToken> tokens_;
    std::vector<int> by_first_byte_[256];

    static size_t char_len(const std::string& s, size_t i) {
        const unsigned char c = (unsigned char)s[i];
        size_t n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return std::min(n, s.size() - i);
    }
    static size_t prev_char(const std::string& s, size_t i) {
        size_t p = i - 1;
        while (p > 0 && ((unsigned char)s[p] & 0xC0) == 0x80) p--;
        return p;
    }
    static uint32_t cp_at(const std::string& s, size_t i) {
        const unsigned char c = (unsigned char)s[i];
        const size_t n = char_len(s, i);
        if (n == 1) return c;
        uint32_t cp = c & (n == 2 ? 0x1Fu : n == 3 ? 0x0Fu : 0x07u);
        for (size_t k = 1; k < n; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3Fu);
        return cp;
    }
    static bool is_space_at(const std::string& s, size_t i) { return unicode::is_space(cp_at(s, i)); }
    static bool is_word_char_at(const std::string& s, size_t i) {
        return is_regex_word_char(cp_at(s, i));
    }
    static bool is_word_char_before(const std::string& s, size_t i) {
        return is_word_char_at(s, prev_char(s, i));
    }
};

/* Both passes of HF's AddedVocabulary, filled from tokenizer.json. */
struct AddedVocabulary {
    AddedTokenMatcher raw;          /* normalized: false */
    AddedTokenMatcher normalized;   /* normalized: true  */

    void clear() { raw.clear(); normalized.clear(); }

    /* `added` is the tokenizer.json "added_tokens" array. A missing
     * "normalized" defaults to !special, as in HF. `normalize` is the
     * tokenizer's normaliser: HF runs it on the content of the normalised
     * tokens too, so "<IP>" is found in a lowercased text. */
    template <class Normalize>
    void load(const cJSON* added, Normalize normalize) {
        clear();
        if (!cJSON_IsArray(added)) return;
        const cJSON* at = nullptr;
        cJSON_ArrayForEach(at, added) {
            auto get = [&](const char* k) { return cJSON_GetObjectItem(const_cast<cJSON*>(at), k); };
            const cJSON* content = get("content");
            const cJSON* id = get("id");
            if (!content || !content->valuestring || !content->valuestring[0] || !cJSON_IsNumber(id))
                continue;
            AddedToken t;
            t.content = content->valuestring;
            t.id = id->valueint;
            t.lstrip = cJSON_IsTrue(get("lstrip"));
            t.rstrip = cJSON_IsTrue(get("rstrip"));
            t.single_word = cJSON_IsTrue(get("single_word"));
            const cJSON* norm = get("normalized");
            const bool special = cJSON_IsTrue(get("special"));
            const bool is_normalized = norm ? cJSON_IsTrue(norm) : !special;
            if (is_normalized) t.content = normalize(t.content);
            (is_normalized ? normalized : raw).add(t);
        }
        raw.finalize();
        normalized.finalize();
    }
};

}} /* namespace lembed::detail */

#endif /* LIBEMBEDDING_DETAIL_TOKENIZER_ADDED_HPP */
