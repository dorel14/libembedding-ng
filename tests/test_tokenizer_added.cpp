/*
 * test_tokenizer_added.cpp - added tokens cut out of the text as HF `tokenizers`
 * does (#206): leftmost-longest matching, lstrip / rstrip / single_word, the
 * raw pass (normalized: false) before the normaliser and the normalised pass
 * (normalized: true) after it, single and pair encoding. Hermetic and offline;
 * the real tokenizers (ModernBERT's runs of spaces, literal [SEP] and <mask>)
 * are covered by test_tokenizer_fidelity against HF fixtures.
 *
 * Auteur: David Orel
 * Version: 2.1.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _WIN32
#define LIBEMBEDDING_IMPLEMENTATION
#endif
#include <libembedding/detail/tokenizer_impl.hpp>

#include <stdio.h>

#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } else { g_fail++; fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } \
} while (0)

using lembed::detail::AddedToken;
using lembed::detail::AddedTokenMatcher;

/* The split as a readable string: text spans in quotes, tokens as #id. */
static std::string trace(const AddedTokenMatcher& m, const std::string& s) {
    std::string out;
    m.split(
        s,
        [&](size_t a, size_t b) { out += "'" + s.substr(a, b - a) + "'"; },
        [&](int id) { out += "#" + std::to_string(id); });
    return out;
}

static AddedToken tok(const char* content, int id, bool lstrip = false, bool rstrip = false,
                      bool single_word = false) {
    AddedToken t;
    t.content = content;
    t.id = id;
    t.lstrip = lstrip;
    t.rstrip = rstrip;
    t.single_word = single_word;
    return t;
}

static void test_matcher(void) {
    AddedTokenMatcher m;
    m.add(tok("  ", 2));
    m.add(tok("    ", 4));
    m.add(tok("<m>", 10, /*lstrip=*/true));
    m.add(tok("<r>", 11, false, /*rstrip=*/true));
    m.add(tok("<w>", 12, false, false, /*single_word=*/true));
    m.finalize();

    CHECK(trace(m, "plain") == "'plain'", "no token: one span");
    CHECK(trace(m, "") == "", "empty text: nothing");
    CHECK(trace(m, "a    b") == "'a'#4'b'", "longest match wins (4 spaces, not 2 + 2)");
    CHECK(trace(m, "a     b") == "'a'#4' b'", "5 spaces: 4, then the rest is text");
    CHECK(trace(m, "a      b") == "'a'#4#2'b'", "6 spaces: 4 then 2");
    CHECK(trace(m, "x <m> y") == "'x'#10' y'", "lstrip absorbs the space on the left only");
    CHECK(trace(m, "x <r>  y") == "'x '#11'y'", "rstrip absorbs the spaces on the right");
    CHECK(trace(m, "<m>start") == "#10'start'", "lstrip at the start of the text");
    CHECK(trace(m, "a <w> b") == "'a '#12' b'", "single_word: standalone token is cut");
    CHECK(trace(m, "a<w>b") == "'a<w>b'", "single_word: glued to words, left as text");
    CHECK(trace(m, "a <w>b") == "'a <w>b'", "single_word: glued on the right only");
    /* HF tests the neighbours with \w, so an underscore glues too. */
    CHECK(trace(m, "_<w> b") == "'_<w> b'", "single_word: underscore on the left");
    CHECK(trace(m, "a <w>_") == "'a <w>_'", "single_word: underscore on the right");
    /* lstrip never reaches back over the previous token. */
    CHECK(trace(m, "<r> <m>") == "#11#10", "rstrip then lstrip share the space");
    /* UTF-8: a no-break space (U+00A0) is whitespace for lstrip, as in HF. */
    CHECK(trace(m, "x\xC2\xA0<m>") == "'x'#10", "lstrip over a multi-byte space");
}

/* WordPiece with BertNormalizer(lowercase). Added tokens:
 *   [CLS] 2, [SEP] 3          special, normalized: false (raw pass)
 *   [MASK] 4                  special, normalized: false, lstrip
 *   <ip> 12                   not special, normalized: true (after lowercasing)
 *   ab 15, abab 16            normalized: true, longest match
 *   <Raw> 17                  special, no "normalized" key: defaults to false
 *   <ENT> 18                  normalized: true, its content is lowercased too */
static std::string make_json() {
    return std::string("{") +
        "\"normalizer\":{\"type\":\"BertNormalizer\",\"lowercase\":true}," +
        "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\","
            "\"continuing_subword_prefix\":\"##\",\"vocab\":{"
            "\"[PAD]\":0,\"[UNK]\":1,\"[CLS]\":2,\"[SEP]\":3,\"[MASK]\":4,"
            "\"the\":5,\"fox\":6,\"x\":7,\"y\":8,\"<\":9,\">\":10,\"raw\":11}}," +
        "\"post_processor\":{\"type\":\"TemplateProcessing\"}," +
        "\"added_tokens\":["
            "{\"id\":0,\"content\":\"[PAD]\",\"special\":true,\"normalized\":false},"
            "{\"id\":1,\"content\":\"[UNK]\",\"special\":true,\"normalized\":false},"
            "{\"id\":2,\"content\":\"[CLS]\",\"special\":true,\"normalized\":false},"
            "{\"id\":3,\"content\":\"[SEP]\",\"special\":true,\"normalized\":false},"
            "{\"id\":4,\"content\":\"[MASK]\",\"special\":true,\"normalized\":false,\"lstrip\":true},"
            "{\"id\":12,\"content\":\"<ip>\",\"special\":false,\"normalized\":true},"
            "{\"id\":15,\"content\":\"ab\",\"special\":false,\"normalized\":true},"
            "{\"id\":16,\"content\":\"abab\",\"special\":false,\"normalized\":true},"
            "{\"id\":17,\"content\":\"<Raw>\",\"special\":true},"
            "{\"id\":18,\"content\":\"<ENT>\",\"special\":false,\"normalized\":true}]}";
}

static std::vector<int64_t> encode_one(lembed::detail::TokenizerWrapper& t, const std::string& text) {
    const lembed::detail::EncodingBatch b = t.encode_batch({text});
    return b.input_ids.empty() ? std::vector<int64_t>() : b.input_ids[0];
}

static std::vector<int64_t> ids(std::initializer_list<int> v) {
    return std::vector<int64_t>(v.begin(), v.end());
}

static void test_wordpiece_end_to_end(void) {
    lembed::detail::TokenizerWrapper t;
    t.load_from_blob(make_json(), 512);

    CHECK(encode_one(t, "the fox") == ids({2, 5, 6, 3}), "no added token in the text");
    CHECK(encode_one(t, "the [SEP] fox") == ids({2, 5, 3, 6, 3}),
          "literal [SEP] is one token, not [ sep ]");
    CHECK(encode_one(t, "the [sep] fox") == ids({2, 5, 1, 1, 1, 6, 3}),
          "raw pass is case-sensitive: [sep] is text ([, sep, ] are each [UNK] here)");
    CHECK(encode_one(t, "the   [MASK] fox") == ids({2, 5, 4, 6, 3}), "lstrip special token");
    CHECK(encode_one(t, "x <IP> y") == ids({2, 7, 12, 8, 3}),
          "normalized token matched after lowercasing");
    CHECK(encode_one(t, "x ababab y") == ids({2, 7, 16, 15, 8, 3}),
          "normalized tokens: longest first, abab then ab");
    CHECK(encode_one(t, "x <Raw> y") == ids({2, 7, 17, 8, 3}),
          "missing 'normalized' on a special token: raw pass");
    CHECK(encode_one(t, "x <raw> y") == ids({2, 7, 9, 11, 10, 8, 3}),
          "raw token not matched on other case: < raw > as text");

    CHECK(encode_one(t, "x <ENT> y") == ids({2, 7, 18, 8, 3}) &&
          encode_one(t, "x <ent> y") == ids({2, 7, 18, 8, 3}),
          "uppercase content of a normalized token is normalised too");

    /* Pairs go through the same cutting, on both segments. */
    std::vector<int> pi, pt;
    t.encode_pair("the [SEP]", "x <IP>", pi, pt);
    CHECK(pi == std::vector<int>({2, 5, 3, 3, 7, 12, 3}), "pair: tokens cut in both segments");
}

int main() {
    test_matcher();
    test_wordpiece_end_to_end();
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
