/*
 * test_tokenizer_spbpe.cpp - SentencePiece-style BPE (mmBERT, Gemma: spaces to
 * U+2581, Metaspace, byte fallback, fused unknowns) on a tiny synthetic
 * tokenizer.json. The expected ids come from HF `tokenizers` 0.23.3 on the same
 * JSON. Hermetic and offline (#206).
 *
 * Auteur: David Orel
 * Version: 2.2.0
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

static void check_ids(const char* name, const std::vector<int>& got, const std::vector<int>& want) {
    if (got == want) { g_pass++; return; }
    g_fail++;
    fprintf(stderr, "FAIL: %s\n  got ", name);
    for (int x : got) fprintf(stderr, "%d ", x);
    fprintf(stderr, "\n  want ");
    for (int x : want) fprintf(stderr, "%d ", x);
    fprintf(stderr, "\n");
}

#define META "\xE2\x96\x81"   /* U+2581 */
#define FLAGS "\"normalized\":false,\"lstrip\":false,\"rstrip\":false,\"single_word\":false"

static const char* const kMetaspace =
    "{\"type\":\"Metaspace\",\"replacement\":\"" META "\",\"prepend_scheme\":\"always\",\"split\":true}";
/* embeddinggemma: nothing left to split once the normalizer replaced the spaces */
static const char* const kSplit =
    "{\"type\":\"Split\",\"pattern\":{\"String\":\" \"},\"behavior\":\"MergedWithPrevious\",\"invert\":false}";

/* Bytes C3 and A9 (e acute) are in the vocabulary; E2 is, 82 and AC are not, so
 * the euro sign has no complete byte form and is unknown. "a U+2581" merges
 * only when the text is not split on U+2581. */
static std::string make_json(const char* pre, bool fuse_unk) {
    return std::string(
        "{\"added_tokens\":["
        "{\"id\":0,\"content\":\"<pad>\",\"special\":true," FLAGS "},"
        "{\"id\":1,\"content\":\"<eos>\",\"special\":true," FLAGS "},"
        "{\"id\":2,\"content\":\"<bos>\",\"special\":true," FLAGS "},"
        "{\"id\":3,\"content\":\"<unk>\",\"special\":true," FLAGS "},"
        "{\"id\":12,\"content\":\"\\n\",\"special\":false," FLAGS "},"
        "{\"id\":13,\"content\":\"\\n\\n\",\"special\":false," FLAGS "}],"
        "\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"" META "\"},"
        "\"pre_tokenizer\":") + pre + ","
        "\"post_processor\":{\"type\":\"TemplateProcessing\","
        "\"single\":[{\"SpecialToken\":{\"id\":\"<bos>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},"
        "{\"SpecialToken\":{\"id\":\"<eos>\",\"type_id\":0}}],"
        "\"pair\":[{\"SpecialToken\":{\"id\":\"<bos>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},"
        "{\"SpecialToken\":{\"id\":\"<eos>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"B\",\"type_id\":0}},"
        "{\"SpecialToken\":{\"id\":\"<eos>\",\"type_id\":0}}],"
        "\"special_tokens\":{\"<bos>\":{\"id\":\"<bos>\",\"ids\":[2],\"tokens\":[\"<bos>\"]},"
        "\"<eos>\":{\"id\":\"<eos>\",\"ids\":[1],\"tokens\":[\"<eos>\"]}}},"
        "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
        "\"end_of_word_suffix\":null,\"fuse_unk\":" + (fuse_unk ? "true" : "false") + ","
        "\"byte_fallback\":true,\"ignore_merges\":false,"
        "\"vocab\":{\"<pad>\":0,\"<eos>\":1,\"<bos>\":2,\"<unk>\":3,\"" META "\":4,\"a\":5,\"b\":6,\"ab\":7,"
        "\"" META "ab\":8,\"abab\":9,\"aa\":10,\"a" META "\":11,\"\\n\":12,\"\\n\\n\":13,"
        "\"<0xC3>\":14,\"<0xA9>\":15,\"<0xE2>\":16},"
        "\"merges\":[[\"a\",\"b\"],[\"" META "\",\"ab\"],[\"ab\",\"ab\"],[\"a\",\"a\"],[\"a\",\"" META "\"]]}}";
}

struct Case { const char* name; std::string text; std::vector<int> metaspace, split, no_fuse; };

int main(int argc, char** argv) {
    /* `--json metaspace|split|no_fuse` prints the JSON, to recompute the ids with HF. */
    if (argc == 3) {
        const std::string v = argv[2];
        printf("%s", make_json(v == "split" ? kSplit : kMetaspace, v != "no_fuse").c_str());
        return 0;
    }

    std::vector<int> run(1, 2);   /* 100 x "ab": one word above any small-size shortcut */
    run.push_back(8);
    std::string run_text;
    for (int i = 0; i < 100; i++) run_text += "ab";
    std::vector<int> run_split(1, 2);
    for (int i = 0; i < 49; i++) run.push_back(9);
    run.push_back(7);
    run.push_back(1);
    for (int i = 0; i < 50; i++) run_split.push_back(9);
    run_split.push_back(1);

    const std::string e_acute = "\xC3\xA9", euro = "\xE2\x82\xAC";
    const std::vector<Case> cases = {
        {"empty", "", {2, 1}, {2, 1}, {2, 1}},
        {"prepend and merge", "ab", {2, 8, 1}, {2, 7, 1}, {2, 8, 1}},
        {"two words", "ab ab", {2, 8, 8, 1}, {2, 7, 8, 1}, {2, 8, 8, 1}},
        {"leading space is not doubled", " ab", {2, 8, 1}, {2, 8, 1}, {2, 8, 1}},
        {"split before each U+2581", "aa  a", {2, 4, 10, 4, 4, 5, 1}, {2, 10, 4, 4, 5, 1}, {2, 4, 10, 4, 4, 5, 1}},
        {"merge across a space", "a b", {2, 4, 5, 4, 6, 1}, {2, 11, 6, 1}, {2, 4, 5, 4, 6, 1}},
        {"leftmost at equal rank", "aaa", {2, 4, 10, 5, 1}, {2, 10, 5, 1}, {2, 4, 10, 5, 1}},
        {"lowest rank first", "aab", {2, 4, 5, 7, 1}, {2, 5, 7, 1}, {2, 4, 5, 7, 1}},
        {"added tokens, longest first", "\n\n\nab\n", {2, 13, 12, 8, 12, 1}, {2, 13, 12, 7, 12, 1}, {2, 13, 12, 8, 12, 1}},
        {"byte fallback", e_acute, {2, 4, 14, 15, 1}, {2, 14, 15, 1}, {2, 4, 14, 15, 1}},
        {"incomplete bytes are unknown", euro, {2, 4, 3, 1}, {2, 3, 1}, {2, 4, 3, 1}},
        {"unknown run", euro + euro + "a", {2, 4, 3, 5, 1}, {2, 3, 5, 1}, {2, 4, 3, 3, 5, 1}},
        {"unknown then bytes (HF order)", euro + e_acute + "a", {2, 4, 14, 15, 3, 5, 1}, {2, 14, 15, 3, 5, 1},
         {2, 4, 14, 15, 3, 5, 1}},
        {"long word", run_text, run, run_split, run},
    };

    lembed::detail::TokenizerWrapper meta, split, no_fuse;
    meta.load_from_blob(make_json(kMetaspace, true), 1 << 20);
    split.load_from_blob(make_json(kSplit, true), 1 << 20);
    no_fuse.load_from_blob(make_json(kMetaspace, false), 1 << 20);
    for (const Case& c : cases) {
        check_ids((std::string(c.name) + " [metaspace]").c_str(), meta.encode(c.text), c.metaspace);
        check_ids((std::string(c.name) + " [split]").c_str(), split.encode(c.text), c.split);
        check_ids((std::string(c.name) + " [no fuse_unk]").c_str(), no_fuse.encode(c.text), c.no_fuse);
    }

    /* Pair template and truncation (the final <eos> is kept). */
    std::vector<int> ids, types;
    meta.encode_pair("ab", "a b", ids, types);
    check_ids("pair ids", ids, {2, 8, 1, 4, 5, 4, 6, 1});
    check_ids("pair types", types, std::vector<int>(8, 0));
    lembed::detail::TokenizerWrapper cut;
    cut.load_from_blob(make_json(kMetaspace, true), 4);
    check_ids("truncation", cut.encode("ab ab ab ab"), {2, 8, 8, 1});

    printf("%s: %d passed, %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
