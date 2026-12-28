# CHANGELOG


## v2.6.0 (2026-12-28)

### Bug Fixes

- **wheels**: Declare py3-none in the wheel metadata, not only in the file name
  ([`b4204de`](https://github.com/dorel14/libembedding-ng/commit/b4204dee532cbf9b36b150be5259c407c3e56893))

### Chores

- **release**: Sync version stamps to 2.6.0 [skip ci]
  ([`af5d206`](https://github.com/dorel14/libembedding-ng/commit/af5d206c76efe06ddfc1bf61e550882d53814e13))

### Documentation

- **roadmap**: Bring the roadmap up to 2.5.0
  ([`c338c2c`](https://github.com/dorel14/libembedding-ng/commit/c338c2ceda20bf1c90dec9987381cc8cf43be270))

### Features

- **registry**: Add the mMiniLMv2-L12 multilingual reranker (dynamic INT8)
  ([`d5fd26b`](https://github.com/dorel14/libembedding-ng/commit/d5fd26b43a53b4dfb60878044b1cd5fee77d7987))


## v2.5.0 (2026-12-27)

### Bug Fixes

- **sparse**: Bge-m3 sparse weights from its sparse head
  ([#223](https://github.com/dorel14/libembedding-ng/pull/223),
  [`e52c10a`](https://github.com/dorel14/libembedding-ng/commit/e52c10ae416cdfee37e39f82f9a8f0fd23662b13))

### Chores

- **release**: Sync version stamps to 2.5.0 [skip ci]
  ([`d7836ab`](https://github.com/dorel14/libembedding-ng/commit/d7836abe6002c5145682c16f88045a360ef8bc05))

### Features

- **sparse**: Inference-free queries and the INT8 OpenSearch multilingual model
  ([#220](https://github.com/dorel14/libembedding-ng/pull/220),
  [`dbc77f7`](https://github.com/dorel14/libembedding-ng/commit/dbc77f7e52c300d82421862a609cbe8e0050fd09))

### Testing

- **sparse**: No internal symbol on Windows, no tokenizers dependency in CI
  ([#220](https://github.com/dorel14/libembedding-ng/pull/220),
  [`c646169`](https://github.com/dorel14/libembedding-ng/commit/c646169b25477b9ba20d000930066d1704e8ef3b))


## v2.4.0 (2026-12-27)

### Chores

- **release**: Sync version stamps to 2.4.0 [skip ci]
  ([`38c1d78`](https://github.com/dorel14/libembedding-ng/commit/38c1d78a1754651f88a14afd29a42d180a06f12f))

### Features

- **registry**: Add the INT8 SPLADE++ v1 sparse model (dorel14/Splade_PP_en_v1-int8)
  ([`afd7d07`](https://github.com/dorel14/libembedding-ng/commit/afd7d070d84ed0ded26871e08cbf78b65e3b4985))


## v2.3.1 (2026-12-26)

### Bug Fixes

- **sparse**: Run a local dynamic int8 model one text at a time
  ([`11bde1e`](https://github.com/dorel14/libembedding-ng/commit/11bde1e38aa90b017597ad7ddfd1f6468f5cd42e))

### Chores

- **release**: Sync version stamps to 2.3.1 [skip ci]
  ([`ef1019a`](https://github.com/dorel14/libembedding-ng/commit/ef1019a39f546e322bbb6be5c540f34f325b6c14))

### Documentation

- **sparse**: SPLADE throughput on CPU and an INT8 recipe
  ([`38b98e2`](https://github.com/dorel14/libembedding-ng/commit/38b98e25c9c9c0dcfb1b5dec31c27fc871939608))

### Performance Improvements

- **reranker**: Score the pairs of a dynamic int8 model side by side on the CPU
  ([`511b5ac`](https://github.com/dorel14/libembedding-ng/commit/511b5ac948e72862fe0ee5d0ae08c55f45043a61))

### Testing

- **sparse**: Pin the config.json fallback of a local folder's max_length
  ([`335e1b5`](https://github.com/dorel14/libembedding-ng/commit/335e1b5b92ce6a70bac34a923a74691cbceff7d1))


## v2.3.0 (2026-12-26)

### Bug Fixes

- **info**: Report sparse vocabulary size, max pooling and resolved threads
  ([`16272fe`](https://github.com/dorel14/libembedding-ng/commit/16272fee7f2f0c7b0be6395daa36c1a0533654e1))

- **loading**: Honour the caller's max_length for a local reranker or sparse folder
  ([`85ed3d0`](https://github.com/dorel14/libembedding-ng/commit/85ed3d0c3084f1563def420aaa259c59bb7f944e))

### Chores

- **release**: Sync version stamps to 2.3.0 [skip ci]
  ([`1241522`](https://github.com/dorel14/libembedding-ng/commit/1241522d22392b4a276997562e7842a46752d4eb))

### Features

- **registry**: Add Horizon-Labs/multilingual-reranker-small
  ([`e5c5d78`](https://github.com/dorel14/libembedding-ng/commit/e5c5d78577d30b13e0972b6eb02d3bd1f8e63a83))

- **tokenizer**: Support SentencePiece-style BPE (mmBERT, Gemma)
  ([`2c0dfe1`](https://github.com/dorel14/libembedding-ng/commit/2c0dfe129ae92747c8893a9d030d2c25721543eb))

### Performance Improvements

- **memory**: Give the pages freed while loading back to the system on glibc
  ([`4d067da`](https://github.com/dorel14/libembedding-ng/commit/4d067da0454e296eb0be20b89b628e7a7b35b0be))


## v2.2.0 (2026-12-26)

### Bug Fixes

- **threads**: Count SMT sibling groups on Linux, correct the threads=0 comments
  ([`aae3a9c`](https://github.com/dorel14/libembedding-ng/commit/aae3a9c08f50ded6c247d51c406a9799b3dcde56))

- **threads**: Declare sysctlbyname instead of including <sys/sysctl.h> (iOS build)
  ([`dc97a54`](https://github.com/dorel14/libembedding-ng/commit/dc97a542b41c0db2c0448cc400c9226da3da42b3))

- **threads**: Resolve threads=0 to the usable physical cores on every backend
  ([`a6f3feb`](https://github.com/dorel14/libembedding-ng/commit/a6f3feb988e49bbe986bd860da29c21a2a849d59))

- **tokenizer**: Cut added tokens out of the text as HF does, for every family
  ([`841a8a1`](https://github.com/dorel14/libembedding-ng/commit/841a8a1be0604e93082d571428f1ff9edcefdbd4))

- **tokenizer**: Normalise added-token contents and test single_word with \w, as HF does
  ([`057e2fb`](https://github.com/dorel14/libembedding-ng/commit/057e2fb58b025bf1056bacc374d3e888a0e103fc))

### Chores

- **release**: Sync version stamps to 2.2.0 [skip ci]
  ([`c8e7a77`](https://github.com/dorel14/libembedding-ng/commit/c8e7a77da7794ade6674c10066f068bbd61cafac))

### Documentation

- Threads=0 on every backend (#202) and restricted models in the listings
  ([#201](https://github.com/dorel14/libembedding-ng/pull/201),
  [`e77bc0b`](https://github.com/dorel14/libembedding-ng/commit/e77bc0ba63eb936f83fe00202bbb5633dbdc5d33))

- **models**: Added tokens are cut as in HF
  ([#206](https://github.com/dorel14/libembedding-ng/pull/206),
  [`b197712`](https://github.com/dorel14/libembedding-ng/commit/b197712a3f06c00c242b8924d2964a515bdf24e7))

- **registry**: List gte-multilingual-reranker in the licence audit, API reference and README
  ([`33177c1`](https://github.com/dorel14/libembedding-ng/commit/33177c1a1cc5bbe27cca5f2d246105a22dc4c5b4))

### Features

- **registry**: Add Alibaba-NLP/gte-multilingual-reranker-base, a multilingual reranker for small
  CPUs
  ([`702ad49`](https://github.com/dorel14/libembedding-ng/commit/702ad49a4f68e3851a009d4bf0b6f8e8000b36d7))

- **registry**: Leave restricted-licence models out of the listings
  ([`c2c72e8`](https://github.com/dorel14/libembedding-ng/commit/c2c72e82c6c3c562c509ae1f67e6c67be0e7cd89))

### Performance Improvements

- **tokenizer**: Merge long BPE pieces with a heap, as HF does
  ([#206](https://github.com/dorel14/libembedding-ng/pull/206),
  [`0f8c71c`](https://github.com/dorel14/libembedding-ng/commit/0f8c71c1e5b03b0e1649e123e852f59c752347f5))

### Testing

- **reference**: List restricted models too, so listing positions stay registry indices
  ([`dc72b26`](https://github.com/dorel14/libembedding-ng/commit/dc72b263ff4a5faf42996db4dbfbb7ec9235fe52))

- **registry**: Restricted models are also above the mobile size limit
  ([#201](https://github.com/dorel14/libembedding-ng/pull/201),
  [`cde4b27`](https://github.com/dorel14/libembedding-ng/commit/cde4b2700da0bfa080136dc552d7568b901c6819))

- **sparse-gguf**: Compile the Windows-only autotune test on Windows only
  ([`2410ff8`](https://github.com/dorel14/libembedding-ng/commit/2410ff8d8bb3e4ecdaba39daa87ea5869d623f8d))


## v2.1.0 (2026-12-09)

### Bug Fixes

- **pool**: Accept preferred_quantization and backend
  ([`69c79dc`](https://github.com/dorel14/libembedding-ng/commit/69c79dce4657117da7a71aef85aa3018fbabccad))

### Chores

- **release**: Sync version stamps to 2.1.0 [skip ci]
  ([`d77e491`](https://github.com/dorel14/libembedding-ng/commit/d77e4911f4efd1c405d7ef9f21df7dd483be524b))

### Documentation

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`fc00bc3`](https://github.com/dorel14/libembedding-ng/commit/fc00bc3fbf5b3ea00c88e103e2311dee5e392631))

### Features

- **autotune**: Store and explain the auto model selection
  ([`7e9d227`](https://github.com/dorel14/libembedding-ng/commit/7e9d227cd20bddc3ce2abcd91aa505584b471ab5))

### Testing

- **progress**: Give the fake pool worker a quantization outcome
  ([`c0cfdb0`](https://github.com/dorel14/libembedding-ng/commit/c0cfdb0021749c8b8e50e211a90ecfe3a5a28911))


## v2.0.5 (2026-12-09)

### Chores

- **release**: Sync version stamps to 2.0.5 [skip ci]
  ([`c88693f`](https://github.com/dorel14/libembedding-ng/commit/c88693f4001327907ffcd4d9f81570f9e440af52))

### Continuous Integration

- Least-privilege tokens, pinned third-party actions, 75 % coverage gate
  ([`9796005`](https://github.com/dorel14/libembedding-ng/commit/9796005745a66381fbd40105412441a7a2aeade6))

- **release**: Push the version bump with a deploy key
  ([`25cda36`](https://github.com/dorel14/libembedding-ng/commit/25cda368f6997581ad3fa1824f4e83a0f1e36ffb))

### Documentation

- **compliance**: Document provenance, model and data licences
  ([`84e9145`](https://github.com/dorel14/libembedding-ng/commit/84e9145384011a278fea8c3ba279eee01a668af5))

- **compliance**: Name both Reuters files that were removed
  ([`c9fd74d`](https://github.com/dorel14/libembedding-ng/commit/c9fd74d1ecaccc552c73569fd6008e2254f88105))

- **license**: Add the copyright notice of David Orel
  ([`201e8cf`](https://github.com/dorel14/libembedding-ng/commit/201e8cf0ae0cb1c8005038db5ef0f5cd8a0a52da))

- **license**: Add the same notice to the LICENSE shipped in the wheels
  ([`afbf07d`](https://github.com/dorel14/libembedding-ng/commit/afbf07d0728702f671870c81a6d4d9ca938df9b5))

### Testing

- **python**: Cover the reranker binding without a model
  ([`50c3281`](https://github.com/dorel14/libembedding-ng/commit/50c32813dbfdfde4e8bce2d6b75b4f5c25b0a6a3))


## v2.0.4 (2026-12-08)

### Bug Fixes

- **onnx**: Bound protobuf tags by their enclosing message
  ([`24f8c3d`](https://github.com/dorel14/libembedding-ng/commit/24f8c3d388489ae65eed9a2ccc1e53dc5ef19d7c))

- **reranker**: Give the real reason for refusing jina v1 GGUF
  ([`fd9514d`](https://github.com/dorel14/libembedding-ng/commit/fd9514dc3576a2669fbc045afc80f19f7c030ec4))

- **tokenizer**: Read BPE merges written as pairs
  ([`3364cf7`](https://github.com/dorel14/libembedding-ng/commit/3364cf73185480edaf807185bf4f469f362fd461))

### Chores

- **release**: Sync version stamps to 2.0.4 [skip ci]
  ([`7b8deaa`](https://github.com/dorel14/libembedding-ng/commit/7b8deaa4b43630da435246e0e5890e8c317e604f))

### Documentation

- **bench**: Compare other bge-reranker-v2-m3 files on BEIR
  ([`bd68bcc`](https://github.com/dorel14/libembedding-ng/commit/bd68bccaf3b921b47963756b6c1fb5d3c4798e87))

### Performance Improvements

- **onnx**: Find dynamic quantization by walking the graph
  ([`3708c0e`](https://github.com/dorel14/libembedding-ng/commit/3708c0ee7a35491de247e63c59248c2554ca0884))

### Testing

- **models**: Add fidelity baselines for the large registry models
  ([`1ddfc98`](https://github.com/dorel14/libembedding-ng/commit/1ddfc9821c047d25ff27498f5eedd403ea21b53b))


## v2.0.3 (2026-12-06)

### Bug Fixes

- **python**: Keep the registry quantization tag in Reranker.info()
  ([`924ed0a`](https://github.com/dorel14/libembedding-ng/commit/924ed0a47260671fc36d2dfe298527b5ccf508fa))

### Chores

- **release**: Sync version stamps to 2.0.3 [skip ci]
  ([`76f4b9a`](https://github.com/dorel14/libembedding-ng/commit/76f4b9a50dcaea5bb27a17afd1548b6449ce64b2))

### Documentation

- **claude**: Roadmap state after 2.0.0, the 2.0.x train and T28
  ([`6114ac6`](https://github.com/dorel14/libembedding-ng/commit/6114ac6ce265d93beec5230bfef8212da0a7bc97))


## v2.0.2 (2026-12-06)

### Bug Fixes

- **python**: Show the download progress bar only on a terminal by default
  ([`4f64322`](https://github.com/dorel14/libembedding-ng/commit/4f643222e4621e8c6c7cd3bf9d1a9f45b92f67e1))

- **python**: Stamp _progress.py at the current version
  ([`91e0431`](https://github.com/dorel14/libembedding-ng/commit/91e0431a56d5e39a87c168cd708128efcf88d4db))

### Chores

- **release**: Sync version stamps to 2.0.2 [skip ci]
  ([`59e93af`](https://github.com/dorel14/libembedding-ng/commit/59e93af779d89c11077f366d483163b73a45324c))

### Documentation

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`52c3d6a`](https://github.com/dorel14/libembedding-ng/commit/52c3d6aa454d6fafccf8ea111e88bf27165c4a16))

- **python**: Embed_batched yields one vector per text
  ([`be27c33`](https://github.com/dorel14/libembedding-ng/commit/be27c339cf5f9ab34e3407891dec9312e70c2557))

### Testing

- **python**: Pin the shape of the vectors embed_batched yields
  ([`ac5a6fe`](https://github.com/dorel14/libembedding-ng/commit/ac5a6fe0c5be76c5523fae3454cc592c8098fd0f))


## v2.0.1 (2026-12-06)

### Bug Fixes

- **python**: Clear error after close() and a finalizer for native handles
  ([`f7b8ca9`](https://github.com/dorel14/libembedding-ng/commit/f7b8ca9e644cca49d499ee7087a5caa79c4e161e))

### Chores

- **release**: Sync version stamps to 2.0.1 [skip ci]
  ([`69fe37b`](https://github.com/dorel14/libembedding-ng/commit/69fe37b506c21f9ebe221c27929c684a870654c2))


## v2.0.0 (2026-12-05)

### Bug Fixes

- **image**: Follow each model's HF preprocessing recipe
  ([`5cd956f`](https://github.com/dorel14/libembedding-ng/commit/5cd956f4ecae3efe814e7adcca29e55463acbf3c))

- **image**: Run nomic-vision, keep dynamic INT8 CLIP batch-independent
  ([`705ba17`](https://github.com/dorel14/libembedding-ng/commit/705ba1762a48ca45e951b7370825ebd2fd0833f4))

- **reranker**: Refuse GGUF cross-encoders that need two token types
  ([`9346b42`](https://github.com/dorel14/libembedding-ng/commit/9346b4236e4e908f1ffcba9638d2bc587be4f92a))

### Chores

- **release**: Sync version stamps to 2.0.0 [skip ci]
  ([`9228692`](https://github.com/dorel14/libembedding-ng/commit/9228692b381894af9c2fb36e8c2a5a7695fb6206))

### Continuous Integration

- **asan**: Prefetch the bge-reranker-base GGUF
  ([`7e00a49`](https://github.com/dorel14/libembedding-ng/commit/7e00a4982652dcdee120cbf15991af8c63ce722c))

- **tests**: Check the CPU variant and MaxSim kernel under Intel SDE
  ([`a4fe24e`](https://github.com/dorel14/libembedding-ng/commit/a4fe24e9c489e66249cae422f88a534789aabf56))

### Documentation

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`2ed965f`](https://github.com/dorel14/libembedding-ng/commit/2ed965f9053808f801a6a60a46963bbbb52ec2a8))

- **bench**: Image throughput and cold load time against competitors
  ([`62660a0`](https://github.com/dorel14/libembedding-ng/commit/62660a0deaa2f8bbae93682223ef540646f23cda))

- **bench**: Reranker nDCG/MRR on BEIR SciFact and NFCorpus
  ([`b72dd4a`](https://github.com/dorel14/libembedding-ng/commit/b72dd4a5535f8a2fc58c27f74fc29705470ff872))

- **bench**: Reranker throughput against FastEmbed and SentenceTransformers
  ([`bb035eb`](https://github.com/dorel14/libembedding-ng/commit/bb035eb4839cdb4617a88251e284223b879f68fa))

- **bench**: Version the T32 quiet-machine campaign, close the C1 point
  ([`b72449e`](https://github.com/dorel14/libembedding-ng/commit/b72449ee1d193b6ccbfac8d7388a0d28138bee02))

- **claude**: Roadmap state after #162 to #170, two new pitfalls
  ([`fec9aa0`](https://github.com/dorel14/libembedding-ng/commit/fec9aa0eae6e2508d7f941653e7def0d9f92aab7))

- **claude**: Update roadmap state after #157, #160 and GGUF packing
  ([`c76b391`](https://github.com/dorel14/libembedding-ng/commit/c76b391525c1b596bdd7beb1afeaeaf6b567be8a))

- **models**: Flag the image preprocessing change as breaking
  ([`ef64d82`](https://github.com/dorel14/libembedding-ng/commit/ef64d823d0b59f12d06f61dbefece25bb642f3d3))

### Performance Improvements

- **gguf**: Pack up to 16 sequences per llama_encode
  ([`24c3a99`](https://github.com/dorel14/libembedding-ng/commit/24c3a99cc23e3353b8c1a62fc9bb149ab5bda596))

- **similarity**: AVX-512F kernel for lembed_maxsim, selected at run time
  ([`91b23d7`](https://github.com/dorel14/libembedding-ng/commit/91b23d744acd9928afb00f27c41fc8006b519cb6))

- **tokenizer**: Load BPE merges in linear time
  ([`9a6e7cb`](https://github.com/dorel14/libembedding-ng/commit/9a6e7cbc929acbb06090d181ff57d575042fa6a1))

### Refactoring

- **tokenizer**: Walk added_tokens once
  ([`0664a8c`](https://github.com/dorel14/libembedding-ng/commit/0664a8cb2c705ea173b5013f06a0265b897c2bba))

### Testing

- **models**: Raise jina-reranker-v1 baselines, add bge-small-zh
  ([`8f81133`](https://github.com/dorel14/libembedding-ng/commit/8f8113305d17c50329f84aed74ee23403b9a0a94))

- **similarity**: Log AVX-512 support in test_maxsim, tidy MaxSim comments
  ([`e37f87c`](https://github.com/dorel14/libembedding-ng/commit/e37f87c5a150a86ffafda80b82bd6e36de572873))

- **similarity**: Run the MaxSim bit-exact test once per kernel level
  ([`ed467b7`](https://github.com/dorel14/libembedding-ng/commit/ed467b7eb1bb95e8c4d2b59d22734e40e802f366))


## v1.18.0 (2026-12-01)

### Bug Fixes

- **bench**: Parse --duration and --warmup of run_ab.py as numbers
  ([`35e9011`](https://github.com/dorel14/libembedding-ng/commit/35e901147b8f84766abba00f2df193eca119664b))

- **bench**: Rename the token_source key of the concurrency harness
  ([`0d95633`](https://github.com/dorel14/libembedding-ng/commit/0d9563341e0d25dac4e6225feaf0b95b3f2a50dc))

### Chores

- **release**: Sync version stamps to 1.18.0 [skip ci]
  ([`c3d0b90`](https://github.com/dorel14/libembedding-ng/commit/c3d0b900b0b1d2c6098b0e4c72ea1e22162a13a1))

### Continuous Integration

- Bump github/codeql-action from 3 to 4 in the github-actions group
  ([`420224b`](https://github.com/dorel14/libembedding-ng/commit/420224b30b5570099bf449912af74fd73580006e))

- **licenses**: Take ONNX Runtime's licence texts from local copies first
  ([`74505b6`](https://github.com/dorel14/libembedding-ng/commit/74505b618efa13acb0a6e318749c03cd91a9e089))

- **ort**: Fetch ONNX Runtime from NuGet first
  ([`371a8bd`](https://github.com/dorel14/libembedding-ng/commit/371a8bdf147933c97bee115e9a60efaefcc6a234))

- **security**: Exclude benchmark result files from GitGuardian scans
  ([`ce9d15e`](https://github.com/dorel14/libembedding-ng/commit/ce9d15e764f5706e40fc6fb93ea8573400a50de9))

- **tests**: Build and run the C++ unit tests with an FMA baseline
  ([`0913493`](https://github.com/dorel14/libembedding-ng/commit/0913493c22ecb0cb1abe63242af34bd51981c7e4))

- **tests**: Run the Python suite on the FMA-baseline build
  ([`ce27fa2`](https://github.com/dorel14/libembedding-ng/commit/ce27fa2bc2790536ac6d0d8e428c7618e9948f49))

### Documentation

- Add ARCHITECTURE.md and a public ROADMAP.md
  ([`d028963`](https://github.com/dorel14/libembedding-ng/commit/d028963f1629fcb4bc1f4e0247a879340b85a887))

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`5cf1960`](https://github.com/dorel14/libembedding-ng/commit/5cf196049705ef530d7eadfdc6c78749554d0085))

- **adr**: ADR-002 default no longer excludes Apple
  ([`ac2698b`](https://github.com/dorel14/libembedding-ng/commit/ac2698bed649ba055966f892f2533d939adab0e8))

- **api**: Align Python signatures, C names and llama.cpp version with the code
  ([`e0e786d`](https://github.com/dorel14/libembedding-ng/commit/e0e786df965e44f235e5ef7b7b2613fb7b7bd4c7))

- **bench**: Restate the router criteria C1 and C4 after measuring the hand-off
  ([`2663868`](https://github.com/dorel14/libembedding-ng/commit/2663868cc82a6e8a154f6267c7e3c0f8e2d734dd))

- **bench**: Say the 2026-11-30 raw data is not versioned
  ([`ea6b1e4`](https://github.com/dorel14/libembedding-ng/commit/ea6b1e4941d4ddf14212215aa955574711b02677))

- **claude**: Roadmap state after #149, #150 and #151
  ([`701a53b`](https://github.com/dorel14/libembedding-ng/commit/701a53b0dc420d570ac525a678af87cadf9e7005))

- **links**: Fix relative links in c_api and python subpages
  ([`909ea7e`](https://github.com/dorel14/libembedding-ng/commit/909ea7e0a29aeae17626979d4257122987daa96c))

- **models**: The registry has 45 text models, add the missing INT8 BGE row
  ([`193c37d`](https://github.com/dorel14/libembedding-ng/commit/193c37df616199143b0c3a1fc8f7d94a8b72de00))

- **readme**: Fix the sparse C example, model count, CMake options, llama.cpp version
  ([`1930102`](https://github.com/dorel14/libembedding-ng/commit/193010251b947a5e9938a85d00105baf3c6b9e54))

- **router**: The indexing preset does not help document batches
  ([`9419734`](https://github.com/dorel14/libembedding-ng/commit/9419734b494b0a13d1a9386307b520b3a41cdd5d))

### Features

- **macos**: Select the ggml CPU variant at run time (P2.6 phase 5)
  ([`6e1c53e`](https://github.com/dorel14/libembedding-ng/commit/6e1c53e7d9e4fb80b4836197acc6df4ba44b3d5e))

### Testing

- **bench**: ColBERT queries without query expansion (LE-11 E10)
  ([`856a9ba`](https://github.com/dorel14/libembedding-ng/commit/856a9ba4028858c9f781af7bd5ffc97d4eea327c))

- **bench**: Concurrency harness for the session router (T32)
  ([`4df8835`](https://github.com/dorel14/libembedding-ng/commit/4df883564ceebf9999e29ecb09fea7cd4d0725d4))

- **bench**: T32 A/B campaign, queue vs router vs asyncio
  ([`c103f98`](https://github.com/dorel14/libembedding-ng/commit/c103f9884d195fcbe47c0fcbc564cc2d783259af))


## v1.17.4 (2026-11-29)

### Bug Fixes

- **similarity**: Build the AVX2 MaxSim kernel when FMA is in the baseline
  ([`cc9ae87`](https://github.com/dorel14/libembedding-ng/commit/cc9ae87bd5519d4269453b1ec160bd1a9959c2bf))

### Build System

- **deps**: Bump vendored llama.cpp to v1.0.0
  ([`18ee335`](https://github.com/dorel14/libembedding-ng/commit/18ee335271547f3dcf71535ff2f4c2601a2efb19))

### Chores

- **release**: Sync version stamps to 1.17.4 [skip ci]
  ([`4ceab77`](https://github.com/dorel14/libembedding-ng/commit/4ceab7712c98afdb4c43b897b32072a3a6e09893))

### Continuous Integration

- **tsan**: Run the concurrency checks when vendored llama.cpp changes
  ([`825a1a6`](https://github.com/dorel14/libembedding-ng/commit/825a1a612c0f05b9d4c2f9b540cc7fb010663aaf))

### Documentation

- Refresh llama.cpp version comments and roadmap after T44
  ([`544b4cb`](https://github.com/dorel14/libembedding-ng/commit/544b4cb12ff1fff1e8c5ac9356e2d4cf1497e2f5))

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`48f2f5a`](https://github.com/dorel14/libembedding-ng/commit/48f2f5aa5761ab1971a1869d451bffa637a2ca8f))

- **bench**: Remeasure disturbed LE-11 cells, FP16 and GGUF rows (E10)
  ([`87b9252`](https://github.com/dorel14/libembedding-ng/commit/87b925253602ff6cfdbca184184b0785f7783eb6))

### Testing

- **bench**: Add a one-process GGUF throughput probe for A/B runs
  ([`ed19650`](https://github.com/dorel14/libembedding-ng/commit/ed196500560ff78ac56e4322eed43136deae407c))


## v1.17.3 (2026-11-28)

### Bug Fixes

- **registry**: Tag the jina INT8 reranker as dynamic quantization
  ([`806119e`](https://github.com/dorel14/libembedding-ng/commit/806119e530857dd42e7a0f3ce98e79470398bad0))

### Chores

- **release**: Sync version stamps to 1.17.3 [skip ci]
  ([`f63b3b2`](https://github.com/dorel14/libembedding-ng/commit/f63b3b2828f2235a379dda18c2fc79ec6f4a04ad))


## v1.17.2 (2026-11-28)

### Bug Fixes

- **python**: Let FP16 registry models batch again
  ([`87f6148`](https://github.com/dorel14/libembedding-ng/commit/87f614895e011f074d4f4efb7a05c7316035b42c))

- **similarity**: Race-free AVX2 detection cache, exact env match
  ([`9beef7d`](https://github.com/dorel14/libembedding-ng/commit/9beef7d83a0efad72cfa6aff56f32bcbd90e5e1a))

### Chores

- **release**: Sync version stamps to 1.17.2 [skip ci]
  ([`c3f56c4`](https://github.com/dorel14/libembedding-ng/commit/c3f56c4e043fc524867e82faedaee99b7008c996))

### Continuous Integration

- **release**: Regenerate CHANGELOG.md from the git tags on every release
  ([`7fe4a5a`](https://github.com/dorel14/libembedding-ng/commit/7fe4a5a66fc5d2513a3251f1f3ab3fe6967ea9ae))

### Performance Improvements

- **similarity**: AVX2 path for lembed_maxsim with runtime dispatch
  ([`1789c1a`](https://github.com/dorel14/libembedding-ng/commit/1789c1a6a325453b66722af2e20a0fd293c77110))

### Testing

- **python**: Compare FP16 batched vectors by cosine, like FP32
  ([`57d66e4`](https://github.com/dorel14/libembedding-ng/commit/57d66e47b545516c29ca47f5e8389035f17c0929))


## v1.17.1 (2026-11-28)

### Bug Fixes

- **reranker**: Score one pair per run for dynamic int8 models
  ([`059b0f6`](https://github.com/dorel14/libembedding-ng/commit/059b0f66d015350ef21b9b614eaa2563a1582f51))

### Chores

- **release**: Sync version stamps to 1.17.1 [skip ci]
  ([`6575185`](https://github.com/dorel14/libembedding-ng/commit/6575185e36b9ec250d953e2476758cb71608333e))

### Documentation

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`63dda8e`](https://github.com/dorel14/libembedding-ng/commit/63dda8e7f8845af5202afea687392c63c4d67c10))

- **bench**: Remeasure LE-11 ONNX dense with 1.17
  ([`7c3f66e`](https://github.com/dorel14/libembedding-ng/commit/7c3f66eb1707001649e1083a0cb772692b1d45fb))


## v1.17.0 (2026-11-28)

### Bug Fixes

- **text**: Run dynamic int8 ONNX models one text per call
  ([`ca98a9e`](https://github.com/dorel14/libembedding-ng/commit/ca98a9ed5ec9cff8f2e0d90125288af6a5baa534))

### Chores

- **release**: Sync version stamps to 1.17.0 [skip ci]
  ([`0d4dbb3`](https://github.com/dorel14/libembedding-ng/commit/0d4dbb31113753274b06e71a01f3e8118ac2077e))

### Documentation

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`c9074ec`](https://github.com/dorel14/libembedding-ng/commit/c9074ec08d11c5be7145ef98b6d2569d115d180b))


## v1.16.7 (2026-11-27)

### Bug Fixes

- **python**: Batch ONNX dense text instead of one ORT run per text
  ([`6678168`](https://github.com/dorel14/libembedding-ng/commit/667816886bfaf2a8a3f2b00be65b65423b9bb55e))

### Chores

- **release**: Sync version stamps to 1.16.7 [skip ci]
  ([`27a7561`](https://github.com/dorel14/libembedding-ng/commit/27a75616c9c0c5bd05e381372d2ba08bb0d9b19a))

### Continuous Integration

- Bump the github-actions group across 1 directory with 6 updates
  ([`d18606b`](https://github.com/dorel14/libembedding-ng/commit/d18606b9ea6ab33e27748b292a503d434a4c3c50))

### Documentation

- Align ADR-001/004 with the backend option, refresh CLAUDE.md roadmap
  ([`427e1d7`](https://github.com/dorel14/libembedding-ng/commit/427e1d735b52b388f6239aa2a8cc3b06dd9318db))


## v1.16.6 (2026-11-26)

### Bug Fixes

- **api**: Read the embedding mode by reference before validating it
  ([`0210fa1`](https://github.com/dorel14/libembedding-ng/commit/0210fa14655983e297a181986c92400128421d9e))

- **gguf**: Batch sequences in dense llama.cpp embedding
  ([`d61ffb4`](https://github.com/dorel14/libembedding-ng/commit/d61ffb4bf7586d96c36a94c7351172d70de0f485))

### Chores

- **release**: Sync version stamps to 1.16.6 [skip ci]
  ([`19a6cff`](https://github.com/dorel14/libembedding-ng/commit/19a6cff1bf673d9dcb6b6f076f6b0b4af4756f02))

### Continuous Integration

- Prefetch test models with retries, bump model cache key to v3
  ([`3ceff95`](https://github.com/dorel14/libembedding-ng/commit/3ceff957175aa6abf101371924a522391336a1b0))

- Retry flaky downloads (curl, dnf, pip) and cache the Android AAR
  ([`3d457cb`](https://github.com/dorel14/libembedding-ng/commit/3d457cb0c15d7d21370ab7b641b47d3a490f393f))

- **asan**: Prefetch the models the C++ tests load from the cache
  ([`f035a3f`](https://github.com/dorel14/libembedding-ng/commit/f035a3f6cfffddc3547a9d1722f4240453067243))

- **perf-smoke**: Restore the v3 model cache
  ([`c2e3236`](https://github.com/dorel14/libembedding-ng/commit/c2e32361a10c1640946d845f37ff1244ce7453e8))

- **tests**: Run test_llama_embedding on the MiniLM Q8_0 GGUF, cache it
  ([`4cd5fe9`](https://github.com/dorel14/libembedding-ng/commit/4cd5fe98bb75142afa9195e4dff8a1d935c73c9e))

### Documentation

- Count physical cores when sizing threads
  ([`6e41e35`](https://github.com/dorel14/libembedding-ng/commit/6e41e3515d160683f47fa02ce00e602942656ec7))

### Testing

- **gguf**: Define the implementation in test_llama_embedding off Windows
  ([`0f6ef6f`](https://github.com/dorel14/libembedding-ng/commit/0f6ef6f9483df66026d768f23e9ea70aa2164b43))


## v1.16.5 (2026-11-25)

### Bug Fixes

- **gguf**: Decompose Hangul before llama.cpp WordPiece tokenization
  ([`eed8b9a`](https://github.com/dorel14/libembedding-ng/commit/eed8b9a571db59968a407eb7d783cf029ef8ad3a))

- **multivector**: Validate the model enum
  ([`a6e6a86`](https://github.com/dorel14/libembedding-ng/commit/a6e6a86d9ff4bab3ec1ee73ab7a831d8211994f0))

### Chores

- **release**: Sync version stamps to 1.16.5 [skip ci]
  ([`5913463`](https://github.com/dorel14/libembedding-ng/commit/5913463a8ee94bc4e0abbcf1d3075c69eefa3b0f))

### Continuous Integration

- **asan**: Stop masking enum UB
  ([`563ca68`](https://github.com/dorel14/libembedding-ng/commit/563ca68d347209125d8d3946b04067897baca1f7))

- **tests**: Build unit tests through one CMake target
  ([`9c09cd6`](https://github.com/dorel14/libembedding-ng/commit/9c09cd6de09bc6c2206f9aa766ca68ae62bbd85b))


## v1.16.4 (2026-11-25)

### Bug Fixes

- **api**: Validate enum arguments at the C API boundary
  ([`ac642b8`](https://github.com/dorel14/libembedding-ng/commit/ac642b84f894af07b5e90082d79d14ccae9d6c98))

- **python**: Warn about thread oversubscription with RuntimeWarning
  ([`3182221`](https://github.com/dorel14/libembedding-ng/commit/3182221211f4b83730d79fb85b83c3c309751035))

### Chores

- **release**: Sync version stamps to 1.16.4 [skip ci]
  ([`8df979e`](https://github.com/dorel14/libembedding-ng/commit/8df979e556903740531f3b8cf7efe90f6ec1cd62))

### Documentation

- Session router
  ([`b6c4666`](https://github.com/dorel14/libembedding-ng/commit/b6c4666e07877b89d95aa4490d4821d4a35a329a))

- **matryoshka**: Publish the nDCG@10 table per dimension on BEIR SciFact
  ([`db33628`](https://github.com/dorel14/libembedding-ng/commit/db33628cc64ee3a23b7ab183066113ed8bf1c293))

### Features

- **python**: Asyncio support for TextEmbeddingRouter
  ([`6d37395`](https://github.com/dorel14/libembedding-ng/commit/6d373954f64ec24465ca562085f21395429f1548))

- **python**: FIFO session router core
  ([`dce2204`](https://github.com/dorel14/libembedding-ng/commit/dce2204c86e3064d8211574bfc1b9ce954e78cf9))

- **python**: TextEmbeddingRouter
  ([`20922f5`](https://github.com/dorel14/libembedding-ng/commit/20922f5f265bdec60643547a922d3adc41e391c4))

### Testing

- **api**: Link the autotune entry points into test_enum_validation off Windows
  ([`4db7c71`](https://github.com/dorel14/libembedding-ng/commit/4db7c71221482825d15423c9c371c865a8971e31))

- **llama**: Fix user-corpus greeting threshold for MiniLM
  ([`ebfb538`](https://github.com/dorel14/libembedding-ng/commit/ebfb538512235fa73f5c29b6c93dda4c3171b391))


## v1.16.3 (2026-11-24)

### Bug Fixes

- **llama**: Honour auto_workers for dense GGUF models
  ([`6914e39`](https://github.com/dorel14/libembedding-ng/commit/6914e399fb1d8518d0731de55bbb9dbb76e2dda7))

### Chores

- **release**: Sync version stamps to 1.16.3 [skip ci]
  ([`2d7d4cf`](https://github.com/dorel14/libembedding-ng/commit/2d7d4cf8a840f74a7bcaafd425598d45cd3d3598))


## v1.16.2 (2026-11-24)

### Bug Fixes

- **build**: Stop injecting -O3 -ffast-math into header-only consumers
  ([`4efc8a1`](https://github.com/dorel14/libembedding-ng/commit/4efc8a1b99562c2c31f2ae45728e609cdf2d8260))

- **text**: Truncate ONNX dense models at their sentence-transformers max_seq_length
  ([`c6ad326`](https://github.com/dorel14/libembedding-ng/commit/c6ad3267141da041df2fd920fbb04d296cc9cdae))

### Chores

- **release**: Sync version stamps to 1.16.2 [skip ci]
  ([`07228ca`](https://github.com/dorel14/libembedding-ng/commit/07228ca3f461fe8b50b8728c73bddd3dffa0a419))

### Continuous Integration

- **release**: Build test_text_max_length in the release test targets
  ([`73a7f81`](https://github.com/dorel14/libembedding-ng/commit/73a7f8194d7af6ac0a6a41623b56259914ceb683))

- **tests**: Build test_text_max_length in the CI target lists
  ([`9f0d34d`](https://github.com/dorel14/libembedding-ng/commit/9f0d34dd6e07ddf5775f97433627bc3c862f03c0))

### Documentation

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`a517b01`](https://github.com/dorel14/libembedding-ng/commit/a517b01ba9b1b91c9213ecc78e10bcef38acfc2a))

### Testing

- **concurrency**: Check the shared-context reference embeddings are sane
  ([`b21d958`](https://github.com/dorel14/libembedding-ng/commit/b21d958f4a605475cc34024134d4ac330ff822af))


## v1.16.1 (2026-11-23)

### Bug Fixes

- API/doc consistency (case-insensitive .gguf, status exceptions, docstrings)
  ([`13067a9`](https://github.com/dorel14/libembedding-ng/commit/13067a9d0cae3a7ed2bdda9a83feff0768370d5f))

- **llama**: Force RANK pooling only for cross-encoders, not every GGUF
  ([`3979de3`](https://github.com/dorel14/libembedding-ng/commit/3979de378b5e8ab147281d4454cdd72b9a075f98))

- **llama**: Keep causal GGUF rerankers working
  ([`8438b92`](https://github.com/dorel14/libembedding-ng/commit/8438b92e3469d1bb13d7942d345605369ac69bd0))

- **llama**: Refuse causal GGUF rerankers instead of crashing
  ([`e0a77de`](https://github.com/dorel14/libembedding-ng/commit/e0a77de0be486850028fc9be3afc698b58e258b1))

- **llama**: Truncate dense GGUF inputs to the context instead of aborting
  ([`ae4dfb5`](https://github.com/dorel14/libembedding-ng/commit/ae4dfb5ea353df722b2beb44947b97088c02d478))

- **multivector**: Harden config parsing and output handling
  ([`fd80055`](https://github.com/dorel14/libembedding-ng/commit/fd800553126d2e2ae24f2cc3f1383e47159c9318))

- **reranker**: Align gguf_lookup.hpp version stamp with 1.16.0
  ([`acb09a4`](https://github.com/dorel14/libembedding-ng/commit/acb09a4c3dbf73c4842c854a9c0ae11b1e1fd1b5))

- **reranker**: Resolve the GGUF equivalent by model code
  ([`4ffd252`](https://github.com/dorel14/libembedding-ng/commit/4ffd2529e4f65ebf8548e0d025465f6f376d4230))

- **reranker**: Resolve the GGUF equivalent by model code
  ([`f5a083f`](https://github.com/dorel14/libembedding-ng/commit/f5a083f61948a52665bfc7123c50afc4f7318258))

- **text**: Truncate ONNX dense models at their sentence-transformers max_seq_length
  ([`873c1c7`](https://github.com/dorel14/libembedding-ng/commit/873c1c7597dae97dec504149dcc0fbbb723b187a))

- **tokenizer**: HF Whitespace pre-tokenizer for non byte-level BPE
  ([`ba59064`](https://github.com/dorel14/libembedding-ng/commit/ba590648e39480036ff622376cb952962143147b))

### Chores

- Align the gguf_lookup.hpp version stamp with 1.16.0
  ([`dd662b3`](https://github.com/dorel14/libembedding-ng/commit/dd662b31ac99060fd5121e3eede5867c890b9a2c))

- **release**: Sync version stamps to 1.16.1 [skip ci]
  ([`90cd28d`](https://github.com/dorel14/libembedding-ng/commit/90cd28dc3d79197d9427bac63ef0d20d248fbb33))

### Continuous Integration

- One fixed model cache key per OS, saved only on a miss
  ([`b3e811f`](https://github.com/dorel14/libembedding-ng/commit/b3e811f8bfb88ac3079d22094ed3673659ce9771))

- **armv7l**: Fall back to the ORT bundled in our published wheel
  ([`6cd2988`](https://github.com/dorel14/libembedding-ng/commit/6cd29883ef5a1f13dd9654579748907b3f3a4d34))

- **armv7l**: Fall back to the ORT bundled in our published wheel
  ([`bfdec32`](https://github.com/dorel14/libembedding-ng/commit/bfdec3276c8a944fd39f01046a2399ea05386c27))

- **asan**: Disable UBSan enum/function checks
  ([`129142c`](https://github.com/dorel14/libembedding-ng/commit/129142c47315729cf2a35334533ba1082d7eb157))

- **asan**: Run unit tests under AddressSanitizer and LeakSanitizer
  ([`d5a8f4f`](https://github.com/dorel14/libembedding-ng/commit/d5a8f4f6fb0f951f7ad991e9707f3c7cc542d623))

- **perf**: Move the cache dir to step-level env
  ([`475d904`](https://github.com/dorel14/libembedding-ng/commit/475d904c7248b4959302e86c17b6cb1f2bd5acd2))

- **perf**: Non-blocking perf smoke test on machine-neutral ratios
  ([`9737566`](https://github.com/dorel14/libembedding-ng/commit/9737566e4824c571d726f3f65c2f00de4f6f8c08))

- **perf**: Record the linux-x86_64 baseline from the first CI run
  ([`9c0e74c`](https://github.com/dorel14/libembedding-ng/commit/9c0e74c20422a7039abbf1c1cad1a8e6f5114724))

- **perf**: Run the smoke test unless the run is cancelled
  ([`ae579b8`](https://github.com/dorel14/libembedding-ng/commit/ae579b803ad72a1f8a31d4f6d8361975c2203736))

- **tests**: Build test_text_max_length in the CI target lists
  ([`8372aa4`](https://github.com/dorel14/libembedding-ng/commit/8372aa4468b25e4456ee9bde063faeb1b5323784))

- **tests**: Build test_tokenizer_wsbpe in the C++ unit test job
  ([`9b06f99`](https://github.com/dorel14/libembedding-ng/commit/9b06f99bc4422fbf0df581fff9ab47b47b65ae69))

- **wheel**: Assert ggml CPU variants, RUNPATH and loaded variant in Linux wheels
  ([`ae0306f`](https://github.com/dorel14/libembedding-ng/commit/ae0306f27c41cc290ac06b1666105915c752b5cf))

- **wheel**: Catch any unhashed libggml-base NEEDED, not only .so.N
  ([`70b10c8`](https://github.com/dorel14/libembedding-ng/commit/70b10c857acc1e729b1bf84f1f880ebd987075e1))

- **wheel**: Install manylinux build tools from BaseOS only, with retries
  ([`a836fcb`](https://github.com/dorel14/libembedding-ng/commit/a836fcb820e0ed931c8dc35bef412dd671bde969))

### Documentation

- Align backend option wording and llama.cpp GPU layers note
  ([`816db98`](https://github.com/dorel14/libembedding-ng/commit/816db980c2e948e3f8b3aef15834b8b7f7691e46))

- GGUF dense truncation and decoder-only limitation (FR+EN)
  ([`fe465d2`](https://github.com/dorel14/libembedding-ng/commit/fe465d2c9ce9af39f90f7f11e8ae0fe70a17941c))

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`8cc5aa4`](https://github.com/dorel14/libembedding-ng/commit/8cc5aa41f9fd28526535072ddd65c786d9f2620e))

- **bench**: Competitive dense benchmark and llama.cpp v0.6.0 re-measurement
  ([`1ce3ccf`](https://github.com/dorel14/libembedding-ng/commit/1ce3ccfc1498e131abba941f062b76f6bf4bf0c3))

- **claude**: P2.6 is validated through CI, not dedicated hardware
  ([`e63959d`](https://github.com/dorel14/libembedding-ng/commit/e63959d4c889cfd8a8a970aee856fe613b7c30ce))

- **claude**: P2.6 phase 1 closed, refresh the roadmap state
  ([`53b45d6`](https://github.com/dorel14/libembedding-ng/commit/53b45d621003669ffb145377b16e7ceea67004b5))

- **claude**: Record the P2.6 CPU dispatch decisions
  ([`c4afa05`](https://github.com/dorel14/libembedding-ng/commit/c4afa053b8a09d301299c2703e72bec409d02f9b))

- **models**: Re-baseline the compatibility matrix on all tokenizer families
  ([`44143f2`](https://github.com/dorel14/libembedding-ng/commit/44143f2e0841433af8c432debb59032c87a2ff1b))

- **multivector**: Registry model and constructor options
  ([`b9c72a9`](https://github.com/dorel14/libembedding-ng/commit/b9c72a9bc993586ba87f14e337a9e366077b86c8))

### Features

- **benchmarks**: Retrieval quality by quantization variant
  ([`d1cb7bb`](https://github.com/dorel14/libembedding-ng/commit/d1cb7bb6ce910258bc228f36d204290c1967f1aa))

- **multivector**: ONNX ColBERT multivector handle (lembed_multivector_*)
  ([`f4c5d55`](https://github.com/dorel14/libembedding-ng/commit/f4c5d55e202e65ca3ce863947b5dc7f546297932))

- **multivector**: Registry entry for answerai-colbert-small-v1
  ([`e05e8b0`](https://github.com/dorel14/libembedding-ng/commit/e05e8b0a6b33f8edfd39aafc63f90df660d1d8e5))

- **python**: MultiVectorEmbedding late-interaction binding
  ([`cb898d8`](https://github.com/dorel14/libembedding-ng/commit/cb898d8fddd996ef5c981e6cae39d755dac13b86))

- **similarity**: Lembed_maxsim and lembed_maxsim_batch scoring primitives
  ([`173a4f9`](https://github.com/dorel14/libembedding-ng/commit/173a4f9a3f658f968240071222ae1e957801b817))

### Performance Improvements

- **python**: Zero-copy ragged path for maxsim_batch
  ([`7d04c43`](https://github.com/dorel14/libembedding-ng/commit/7d04c4357261882e11e71531007f44a28eda6ba0))

- **similarity**: Lane-parallel MaxSim kernel without fast-math
  ([`e881855`](https://github.com/dorel14/libembedding-ng/commit/e881855144df63da793404d216aeb98f394315e0))

### Testing

- **llama**: Long GGUF input truncation and decoder-only refusal
  ([`89c8745`](https://github.com/dorel14/libembedding-ng/commit/89c874548f749362a329e7c5686fde1640c171ed))

- **multivector**: Layout, error paths and pylate fidelity
  ([`dd522a5`](https://github.com/dorel14/libembedding-ng/commit/dd522a5cb8b3963f73094761eaec8a8d930744cc))

- **multivector**: Registry entry, offline resolution and struct sizes
  ([`5b395b2`](https://github.com/dorel14/libembedding-ng/commit/5b395b2205072b7588e1517472dc4944edd930cf))


## v1.16.0 (2026-11-21)

### Bug Fixes

- **llama**: Force RANK pooling only for cross-encoders, not every GGUF
  ([`5a8195c`](https://github.com/dorel14/libembedding-ng/commit/5a8195c79cf454de787a95a75b327913ae4c9b00))

- **reranker**: Encode GGUF query/document as a real pair and read the rank score
  ([`926a3ac`](https://github.com/dorel14/libembedding-ng/commit/926a3acce6d0ad504aeef5ec7b143a5ce4211383))

### Chores

- Drop regenerated llm_full.txt from the PR
  ([`8ad6e1c`](https://github.com/dorel14/libembedding-ng/commit/8ad6e1ccdf9635498881cf381367a63042fd0fae))

- **release**: Sync version stamps to 1.16.0 [skip ci]
  ([`d975989`](https://github.com/dorel14/libembedding-ng/commit/d9759898498cefc867915c840e4184220499e289))

### Continuous Integration

- 600 s pytest timeout for the wheel test jobs
  ([`eda0476`](https://github.com/dorel14/libembedding-ng/commit/eda0476c60ca076ef1dd2ff9ed17b241edecf5f1))

- Cache downloaded models in the Python test jobs
  ([`fd3b791`](https://github.com/dorel14/libembedding-ng/commit/fd3b79188575f9acd44f4df5a9511dd76c861af6))

- Retry ONNX Runtime downloads and fail fast on an empty root
  ([`c6c153b`](https://github.com/dorel14/libembedding-ng/commit/c6c153b53bf81d8898fb8b7eb6fa08e210118f09))

- Save the model cache even when the tests fail
  ([`8051c88`](https://github.com/dorel14/libembedding-ng/commit/8051c88f582e4a71a3b8d3919f182c62ae54a955))

### Documentation

- Add API conventions guide, align backend option wording
  ([`ffa7006`](https://github.com/dorel14/libembedding-ng/commit/ffa7006083ef41dfa21e4071caa6b19772bb711a))

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`7ae5b4d`](https://github.com/dorel14/libembedding-ng/commit/7ae5b4d2c3cf8c764b8787fe4f0194d9c5984484))

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`b98d15e`](https://github.com/dorel14/libembedding-ng/commit/b98d15e024e1dd1f17237dfde632e6df1a0ad68a))

- **claude**: Record the backend option decision (reranker only)
  ([`23c6916`](https://github.com/dorel14/libembedding-ng/commit/23c6916c5ae3e6f9ec4613dbea83dac9a04bfac5))

### Features

- **text**: Honour the backend option for dense text embeddings
  ([`b49ecd8`](https://github.com/dorel14/libembedding-ng/commit/b49ecd8630b734c6314617d9dc4a33ad1bdf2e25))

- **tokenizer**: HF-exact byte-level BPE path for CLIP
  ([`61d02fe`](https://github.com/dorel14/libembedding-ng/commit/61d02feb2685c9eb84ced2465e807edce1cce3b5))

### Testing

- Freeze 32-bit field offsets in struct ABI tests
  ([`cd0ea05`](https://github.com/dorel14/libembedding-ng/commit/cd0ea055d5d6aa0664a1208c565c90601c97f7fb))

- **python**: Give model-downloading introspection tests a 600 s timeout
  ([`63af2f5`](https://github.com/dorel14/libembedding-ng/commit/63af2f52063ee23181657005c32b4851fbb30f31))


## v1.15.0 (2026-11-21)

### Bug Fixes

- Pass unsigned char to tolower
  ([`b9b0a5f`](https://github.com/dorel14/libembedding-ng/commit/b9b0a5feb116b1f33675b1af7b49c4ccfe4e4e73))

- **api**: Answer an unavailable provider with a status, not an exception
  ([`39ac97d`](https://github.com/dorel14/libembedding-ng/commit/39ac97d9f5579e9fc74ffdd9e852f8bd1f6a21b8))

- **autotune**: Keep lembed_sparse_tuning_result_t layout, add v2
  ([`b39e422`](https://github.com/dorel14/libembedding-ng/commit/b39e42235b6f8a2297600157b54f615c625b0b8c))

- **autotune**: Keep the atomic-write temp name short
  ([`0923b7e`](https://github.com/dorel14/libembedding-ng/commit/0923b7e392a013db9d8ce51790c2a1df938da0d4))

- **autotune**: Replace the unregistered MiniLM-L12 candidate
  ([`aebc888`](https://github.com/dorel14/libembedding-ng/commit/aebc8889dd3f4a0a69294cf9d7e40ed2b5045501))

- **autotune**: Unique temp file and process lock for concurrent cache writes
  ([`ff03ab5`](https://github.com/dorel14/libembedding-ng/commit/ff03ab5f18fc75a2f52b0e85e39074b742a4178a))

- **build**: Attach CoreML through the generic provider entry point
  ([`4d9840f`](https://github.com/dorel14/libembedding-ng/commit/4d9840f987aa3143dfd2ffb91c604aed45ddcfb9))

- **build**: Give lembed_reranker_autotune_clear_cache a C-linkage definition
  ([`17be63f`](https://github.com/dorel14/libembedding-ng/commit/17be63f628c864330018735e2fc07ad0735c93fd))

- **cmake**: Copy the ONNX Runtime DLLs from the linked ORT, not only third_party
  ([`c703cfd`](https://github.com/dorel14/libembedding-ng/commit/c703cfd7c11072da75eade515e09e2a1e27bb611))

- **downloader**: Create no model folder in offline mode
  ([`fbae234`](https://github.com/dorel14/libembedding-ng/commit/fbae2348ed9b9761fccae4998d018a8c540264cb))

- **gguf**: Free the ggml context on every loader path
  ([`f9cc99e`](https://github.com/dorel14/libembedding-ng/commit/f9cc99e1fbc7e3acac96925080c58eaeffa7fe93))

- **gguf**: Refuse a tensor table larger than the file before allocating
  ([`8db1c5e`](https://github.com/dorel14/libembedding-ng/commit/8db1c5e731ccd8f3b677121873a0e1f88073a09b))

- **gguf**: Refuse sparse GGUF files whose vectors are not F32
  ([`de6819c`](https://github.com/dorel14/libembedding-ng/commit/de6819c8584289e03145b066b8a5fb8ee11df88d))

- **onnx**: Fail cleanly when the loaded ORT is older than the headers
  ([`eb50d15`](https://github.com/dorel14/libembedding-ng/commit/eb50d15b6370fce2df9a97357c19304035c05089))

- **python**: Make from_mode(fast) use all-MiniLM-L6-v2
  ([`e4202de`](https://github.com/dorel14/libembedding-ng/commit/e4202de845b0bb0a334072687a99424e767e9242))

- **reranker**: Encode query and document as a real pair
  ([`cb6cf88`](https://github.com/dorel14/libembedding-ng/commit/cb6cf886912444dbdf5b94dfafeb44c39391e410))

- **threads**: Serialise calls on a shared reranker, lock image stats
  ([`a82113b`](https://github.com/dorel14/libembedding-ng/commit/a82113b2bcb44eafdf65e70a9bba0f333215bb9a))

- **threads**: Serialise calls on a shared text and sparse context
  ([`8e2b39e`](https://github.com/dorel14/libembedding-ng/commit/8e2b39e56bf584656b587d6e3c9a02d25c641703))

- **tokenizer**: Honour BertNormalizer switches, strict UTF-8, keep BPE legacy
  ([`35c44b6`](https://github.com/dorel14/libembedding-ng/commit/35c44b644bb73b70b866b42540e3491526af97bc))

- **tokenizer**: Match HF BertNormalizer/WordPiece beyond Latin-1
  ([`e5d6d82`](https://github.com/dorel14/libembedding-ng/commit/e5d6d82059fe09aaf65f326d4e330d3bb32b8dee))

### Chores

- **release**: Sync version stamps to 1.15.0 [skip ci]
  ([`08cf0f5`](https://github.com/dorel14/libembedding-ng/commit/08cf0f57b50ea1bebd110e6b7a88a82c55c65339))

### Continuous Integration

- Fall back to NuGet when the ONNX Runtime GitHub release is unavailable
  ([`4cb7150`](https://github.com/dorel14/libembedding-ng/commit/4cb71503dbfb9a207fc798b2c4a70fdfbd66c3ae))

- Static analysis, python matrix, twine check and dependabot
  ([`12e343b`](https://github.com/dorel14/libembedding-ng/commit/12e343b6714649fc3cc0c89532559d67b9ebcb46))

- **fuzz**: Run GGUF fuzzer for 60 s
  ([`c4fc32b`](https://github.com/dorel14/libembedding-ng/commit/c4fc32bac237f941d7db98ada6b403cee129fc6c))

- **fuzz**: Scope UBSan to our code with an ignorelist
  ([`941b4a4`](https://github.com/dorel14/libembedding-ng/commit/941b4a41eae0e31222464f4d52e1f56be8b0c25d))

- **fuzz**: Skip UBSan function check on ggml's vec_dot calls
  ([`aa7338f`](https://github.com/dorel14/libembedding-ng/commit/aa7338fa6dda1a96e5e223595c841f8195ea00ff))

- **fuzz**: Widen trigger paths, detect leaks in unit tests
  ([`a0b6504`](https://github.com/dorel14/libembedding-ng/commit/a0b650477fc35e0ef86d60af7e9dbf23626d3d46))

- **ios**: Fall back to the NuGet package when the ORT pod archive is unavailable
  ([`790a96d`](https://github.com/dorel14/libembedding-ng/commit/790a96d406c1b9599cb1e532a748c3081cc28880))

- **tsan**: Fetch ONNX Runtime with the GitHub/NuGet fallback script
  ([`876ccda`](https://github.com/dorel14/libembedding-ng/commit/876ccdaaa5b7ac40fed8f63205586b30943fe079))

- **tsan**: Suppress the glibc 2.39 exit-lock false positive
  ([`4f8f0b5`](https://github.com/dorel14/libembedding-ng/commit/4f8f0b53de3b39f6e82070569cfb95d7ba3864d3))

- **wheel**: Build linux x86_64 in manylinux_2_28
  ([`eda5867`](https://github.com/dorel14/libembedding-ng/commit/eda5867c1da66d44a7ca66ee7f6205179b975922))

### Documentation

- Add quantization, troubleshooting and model routing guides
  ([`4cbfce6`](https://github.com/dorel14/libembedding-ng/commit/4cbfce6514ac69b549db37084541870a36dbafb1))

- Add security policy, contributing guide, code of conduct and ADRs
  ([`2fd046e`](https://github.com/dorel14/libembedding-ng/commit/2fd046e6a2d6039419e40bcaf82435cce05757bc))

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`13ef2fb`](https://github.com/dorel14/libembedding-ng/commit/13ef2fb5667e7700d0d2903bf8329589e13dbb65))

- Thread-safety contract
  ([`749f11b`](https://github.com/dorel14/libembedding-ng/commit/749f11b117ae7fbb176e58562236da926f383640))

- **autotune**: Auto-selection only measures cached models
  ([`368c801`](https://github.com/dorel14/libembedding-ng/commit/368c801b61a7c41471d0c2f676da58ad43600272))

- **bench**: Benchmark methodology
  ([`d0f13d5`](https://github.com/dorel14/libembedding-ng/commit/d0f13d5bf735c7df1737db31c726c0192bcbda79))

- **models**: Compatibility matrix
  ([`b6c050c`](https://github.com/dorel14/libembedding-ng/commit/b6c050c6c8c5d25a115b8287fcb8125cbb31db7b))

- **platforms**: X86_64 wheel resolves to manylinux_2_31
  ([`8b3609c`](https://github.com/dorel14/libembedding-ng/commit/8b3609c37a9ceebdb1a46617f6536cf5e310c2b3))

### Features

- **api**: Expose effective backend and provider
  ([`52b894a`](https://github.com/dorel14/libembedding-ng/commit/52b894ad0d7fbb1024af496eae2f036a8f0e66cb))

- **autotune**: Tune sparse GGUF runtime
  ([`62fcf87`](https://github.com/dorel14/libembedding-ng/commit/62fcf87710512674211f01a960c3744ac724a3dc))

- **bench**: Shared run metadata
  ([`d44e533`](https://github.com/dorel14/libembedding-ng/commit/d44e533850f8d162f20f570a9a2eb9d52f7fc4b4))

- **benchmarks**: Matryoshka nDCG report uses shared metadata
  ([`8ce5b47`](https://github.com/dorel14/libembedding-ng/commit/8ce5b47105f1ba5a4a99339d0154750ea0ffedf5))

- **embedding**: Matryoshka truncation
  ([`7a51984`](https://github.com/dorel14/libembedding-ng/commit/7a519845f69a6dbd2b6abb328c830b051a0cdcce))

- **tokenizer**: Unigram (SentencePiece) tokenizer matching HF
  ([`af78d5e`](https://github.com/dorel14/libembedding-ng/commit/af78d5e1fbb2f54bf0c3fe883c543573f4c87d07))

### Testing

- Concurrency and repeated-call stability
  ([`7f3c98b`](https://github.com/dorel14/libembedding-ng/commit/7f3c98b9de137adb30315c29cd18c9522455df76))

- **abi**: Pin struct sizes on 32-bit targets
  ([`7318c55`](https://github.com/dorel14/libembedding-ng/commit/7318c55e7fb9b895fe365c56fb00849cba188a6f))

- **api**: Unbuffered stage output in test_backend_introspection
  ([`a663a27`](https://github.com/dorel14/libembedding-ng/commit/a663a271438614e9f9be8805646890fa663a8b0e))

- **bench**: Skip benchmeta tests when benchmarks/ is absent
  ([`0fa142f`](https://github.com/dorel14/libembedding-ng/commit/0fa142f4204159253fa47f18e339346168168acf))

- **cache**: Call auto_select_model only where the shared library provides it
  ([`ead9ddf`](https://github.com/dorel14/libembedding-ng/commit/ead9ddf349471223e7a7705f98908d1c03b666b4))

- **gguf**: Add libFuzzer harness for the loader
  ([`a9685f7`](https://github.com/dorel14/libembedding-ng/commit/a9685f7e11f87794ec4fd17b364d6103fd756212))

- **gguf**: Buffer and file loads agree on every fixture
  ([`67e4405`](https://github.com/dorel14/libembedding-ng/commit/67e44056339f71b7439cb3189da7a9cd67247309))

- **lifecycle**: Error-path cleanup and large-batch memory test
  ([`52acd81`](https://github.com/dorel14/libembedding-ng/commit/52acd812df69e3c63e35806ee1fbf5f7367f14aa))

- **models**: Per-model reference validation
  ([`39a0e1e`](https://github.com/dorel14/libembedding-ng/commit/39a0e1efefde813c39d16111bc6d97d665e68406))

- **models**: Re-baseline on the WordPiece normalisation fix
  ([`67b067c`](https://github.com/dorel14/libembedding-ng/commit/67b067cd0e5efa152c2997251fa2a4400bd1e0bb))

- **reranker**: Negative control against the literal [SEP] input
  ([`2dfee79`](https://github.com/dorel14/libembedding-ng/commit/2dfee793f7eb4c44f49e215a36f31e34412a769a))

- **sparse**: Run the GGUF autotune test only where the shared library provides it
  ([`12d530e`](https://github.com/dorel14/libembedding-ng/commit/12d530eda6b3419fb0d6a9743359991fc1d5fa2c))

- **tokenizer**: Fidelity against HF tokenizers on multilingual text
  ([`98c5e0c`](https://github.com/dorel14/libembedding-ng/commit/98c5e0c3b9133ced37834e84c5406c55c3d9f88e))


## v1.14.0 (2026-11-14)

### Bug Fixes

- **build**: Install curl and mbedTLS into lib/ on RHEL-like hosts
  ([`a9b0415`](https://github.com/dorel14/libembedding-ng/commit/a9b04156f48dc064fc6a30b6ee55295261c2586a))

- **cache**: Keep models named by their usual name; None keeps everything
  ([`99c0233`](https://github.com/dorel14/libembedding-ng/commit/99c0233d3b9a4bf8950a2b99ccfd201a176d452d))

- **download**: Abort stalled transfers and retry transient failures
  ([`60946dd`](https://github.com/dorel14/libembedding-ng/commit/60946ddf57edb177e26a1a1f04433e1318c7505d))

- **hw**: Declare sysctlbyname instead of including sys/sysctl.h
  ([`a4df391`](https://github.com/dorel14/libembedding-ng/commit/a4df391bff65b4aad92e9c0b8c8a3953ca0e500a))

- **hw**: Detect CPU, cores and RAM on Linux and macOS
  ([`30d12d3`](https://github.com/dorel14/libembedding-ng/commit/30d12d3fe9f8de5c58c7b1ed0c32ce5a39489ac9))

- **log**: No unsolicited stderr output
  ([`93f94d6`](https://github.com/dorel14/libembedding-ng/commit/93f94d65ed26d79709f8725e9d005d884357c6bf))

- **onnx**: Turn ONNX Runtime telemetry off by default
  ([`c5246ed`](https://github.com/dorel14/libembedding-ng/commit/c5246ed73a6fd4ccf5e8d2fcc7a9a2d114c80581))

- **wheel**: Ship one ONNX Runtime in the Linux wheels
  ([`7319036`](https://github.com/dorel14/libembedding-ng/commit/73190369ce6dd9ac841e4c7cefed4789419cde3f))

- **wheel**: Ship third-party licences, link curl statically on Linux, drop Metal on macOS
  ([`2b77e81`](https://github.com/dorel14/libembedding-ng/commit/2b77e81d94e75ad30e07d1509403c60397953387))

### Build System

- **cmake**: Support 32-bit ARM Linux builds
  ([`d76544e`](https://github.com/dorel14/libembedding-ng/commit/d76544e8dde2322a7dfded5e95ba4494bc1e4ed7))

### Chores

- **release**: Sync version stamps to 1.14.0 [skip ci]
  ([`83caeed`](https://github.com/dorel14/libembedding-ng/commit/83caeed8aafe6a3d98b320e05cf52df9c6255f25))

- **repo**: Fix stale comments and refresh AGENTS.md
  ([`1c9f165`](https://github.com/dorel14/libembedding-ng/commit/1c9f16531011dc48f2d29a85e1aa983fabcc41d6))

### Continuous Integration

- **armv7l**: Build ONNX Runtime without its telemetry
  ([`28a8710`](https://github.com/dorel14/libembedding-ng/commit/28a871047609efe5aae7a266b2020c8941c72660))

- **armv7l**: Cache the ORT build and smoke-test it in Debian 12 armhf
  ([`7be5d75`](https://github.com/dorel14/libembedding-ng/commit/7be5d75d182f0ede6a1fc20d72ca2745cb276bfb))

- **armv7l**: Measure the cost of cross-compiling ONNX Runtime
  ([`59872fd`](https://github.com/dorel14/libembedding-ng/commit/59872fd5795ca0a2681c9ee0e36eab50d03ee769))

- **tests**: Build test_cache_cleanup in the C++ test jobs
  ([`1a667ab`](https://github.com/dorel14/libembedding-ng/commit/1a667abfdcd48357645801976af7c7f5dd14eb2a))

- **wheel**: Build and test linux armv7l wheels
  ([`1c4208a`](https://github.com/dorel14/libembedding-ng/commit/1c4208a7c16af07dcf4a6f2c7b286d0a9ce5673b))

- **wheel**: Count ONNX Runtime in repaired wheels only
  ([`94b1f91`](https://github.com/dorel14/libembedding-ng/commit/94b1f913433748ac90b2ef232d54080098d27319))

- **wheel**: Do not ship a second ONNX Runtime in the armv7l wheel
  ([`e182f72`](https://github.com/dorel14/libembedding-ng/commit/e182f729f7185824fe07b90a8a6e8b5201142790))

- **wheel**: Install libopenblas0 for piwheels' numpy in the armv7l check
  ([`b3f1eaf`](https://github.com/dorel14/libembedding-ng/commit/b3f1eafa038116e5d3973a7965e9e75a507616d8))

- **wheel**: Print skip reasons in the armv7l test run
  ([`681b642`](https://github.com/dorel14/libembedding-ng/commit/681b642481c7dcf66982c12449cf571be0aefaf1))

- **wheel**: Tag the armv7l wheel py3-none before installing it
  ([`f3953a7`](https://github.com/dorel14/libembedding-ng/commit/f3953a754d81323d2ff9a2e37de7097c44c01a3d))

- **wheel**: Take patchelf from PyPI in the armv7l check
  ([`407c918`](https://github.com/dorel14/libembedding-ng/commit/407c918694ab5de0d305bc9b3bf7f38440efa87e))

### Documentation

- Add a platforms page and document the mobile model limit
  ([`a6f75fb`](https://github.com/dorel14/libembedding-ng/commit/a6f75fb2e30a6c9aeaeaecab29818a5ab72a791a))

- Document the iOS build and the embedded CA bundle
  ([`7fbdb46`](https://github.com/dorel14/libembedding-ng/commit/7fbdb46354c6a03b31e219b37cbb4de629aa95ed))

- Linux armv7l wheel for 32-bit Raspberry Pi OS
  ([`b6d0ab3`](https://github.com/dorel14/libembedding-ng/commit/b6d0ab3dab8d821c9e377db661a2be63753eb3bf))

- State that GPU providers are out of scope before 1.x
  ([`2203d81`](https://github.com/dorel14/libembedding-ng/commit/2203d810b724a31cab1fb0d17c8ab7ee0a4aadbb))

- **models**: Add a licence column to every model table
  ([`f328fda`](https://github.com/dorel14/libembedding-ng/commit/f328fdab27cea5c497e4b0a30bd6d3813b19e293))

- **models**: List the GGUF registry as it is in the code
  ([`db4dd2f`](https://github.com/dorel14/libembedding-ng/commit/db4dd2f184668e64cc792d28cc7591243abc568c))

### Features

- **ios**: Download models through static curl/mbedTLS with an embedded CA bundle
  ([`0b57ee1`](https://github.com/dorel14/libembedding-ng/commit/0b57ee1be9e3add1e2a8f1d63485d6280c78b558))

- **ios**: Ship libembedding as a framework and test it from a Swift package
  ([`e15a9a2`](https://github.com/dorel14/libembedding-ng/commit/e15a9a2518f1afe27985442025ba44c04d5af763))

- **mobile**: Limit registry models to 150 MB on Android and iOS
  ([`265519b`](https://github.com/dorel14/libembedding-ng/commit/265519bc8b08e09f8577898bfe700b7139dcc486))

- **registry**: Refuse models whose licence is not MIT-compatible
  ([`0f40cce`](https://github.com/dorel14/libembedding-ng/commit/0f40cce566403cd2b6e7b2f6104a7ccb75ba1bb3))

- **sparse**: Register SPLADE-PP-En-v1 GGUF
  ([`b3ec413`](https://github.com/dorel14/libembedding-ng/commit/b3ec413f0ce4e4fa17cdb36310803f7953fb02cb))

### Testing

- Check embedding parity against an x86_64 reference on every platform
  ([`96a57ae`](https://github.com/dorel14/libembedding-ng/commit/96a57aee0a2ac1b8609e9655369b03bf56775162))

- Edge-case inputs across dense, sparse and reranking
  ([`1570e50`](https://github.com/dorel14/libembedding-ng/commit/1570e503e48b89b4a1d4900cfcf5ef24f2b5cab6))

- **download**: Run the retry tests in-process outside Windows
  ([`570c6a1`](https://github.com/dorel14/libembedding-ng/commit/570c6a10879470ec91ef9553c72cd0bfcaedfb58))

- **onnx**: Keep the user site-packages in the telemetry child process
  ([`e633211`](https://github.com/dorel14/libembedding-ng/commit/e633211df0573bdcffaf872b03431302f37d7e73))

- **onnx**: Let the telemetry control run reach Hugging Face
  ([`613370d`](https://github.com/dorel14/libembedding-ng/commit/613370d41b08b059ac2ee6a881c1c2288fa26b6f))

- **python**: Check registry listings without the mobile filter
  ([`df7e26d`](https://github.com/dorel14/libembedding-ng/commit/df7e26d4918ffc19da2640844a112faf6a67e391))


## v1.13.0 (2026-11-11)

### Bug Fixes

- **android**: Drive the wheel API level from the workflow's ANDROID_API
  ([`14f98ac`](https://github.com/dorel14/libembedding-ng/commit/14f98ac7da5553cc7fe79c5c7bfb794c0335851c))

- **android**: RUNPATH=$ORIGIN for Android binaries and no-HOME cache dirs
  ([`ef7ba68`](https://github.com/dorel14/libembedding-ng/commit/ef7ba68ec6eb919d0bdada2e771e9e7d1e59f160))

- **build**: Disable OpenMP in ggml on Android
  ([`7a1e680`](https://github.com/dorel14/libembedding-ng/commit/7a1e68037167d5db567bf04b5ebd6582994f238c))

- **ci**: Run the aarch64 C++ tests on ubuntu-24.04-arm, without the GCC PPA
  ([`a2a21dc`](https://github.com/dorel14/libembedding-ng/commit/a2a21dcae7141261ee4f233c1c618f1340315924))

- **ios**: Link UIKit and Network, needed by the static ONNX Runtime
  ([`0d2da07`](https://github.com/dorel14/libembedding-ng/commit/0d2da07882ea27e2b6fc2b812de825d33e07b5be))

- **python**: Include versioned Chaquopy libraries in the Android preload
  ([`838130d`](https://github.com/dorel14/libembedding-ng/commit/838130dbc8634effa8cb04306868e789eca7149f))

- **python**: Preload Chaquopy's libffi before importing cffi on Android
  ([`16c4a1e`](https://github.com/dorel14/libembedding-ng/commit/16c4a1e4770d161031a63f9bc4195ae04147fe1d))

- **python**: Preload every Chaquopy shared library on Android
  ([`1de5838`](https://github.com/dorel14/libembedding-ng/commit/1de5838b56e2fe9ec0e62efb05f22a0b573ce9c9))

### Chores

- **release**: Sync version stamps to 1.13.0 [skip ci]
  ([`1a2f2fd`](https://github.com/dorel14/libembedding-ng/commit/1a2f2fd4148662d18d915160879ea28c55a9fd9c))

### Continuous Integration

- **android**: Build and test Python wheels for Android
  ([`961a656`](https://github.com/dorel14/libembedding-ng/commit/961a656a264c20a789ab6a4c1f3f2ccfeb8f53ac))

- **android**: Build libembedding for Android and run unit tests on an emulator
  ([`e00210a`](https://github.com/dorel14/libembedding-ng/commit/e00210a8c40cd0ca585579693d074e4732b55ac0))

- **android**: Do not auditwheel-repair the Android wheels
  ([`31fd626`](https://github.com/dorel14/libembedding-ng/commit/31fd62688ed6fb8b9aeaed283bd2fcd99b280e97))

- **ios**: Run the unit tests from their app bundle when CMake builds one
  ([`9f900ff`](https://github.com/dorel14/libembedding-ng/commit/9f900ff0c3970a3c72c8963268b965942bc87f57))

### Features

- **android**: Download models through a static libcurl over mbedTLS
  ([`a35606a`](https://github.com/dorel14/libembedding-ng/commit/a35606a9e9740c37c89b778bdda25303dabce319))

- **ios**: Build libembedding.xcframework and run the unit tests on a simulator
  ([`9066859`](https://github.com/dorel14/libembedding-ng/commit/906685940fcd1c95513f2d574bc72e8b37ef70f9))

- **release**: Publish the Android wheels to PyPI
  ([`8d2ce7d`](https://github.com/dorel14/libembedding-ng/commit/8d2ce7d956d8ee28375d5f3a4571cfe339e522d0))

### Testing

- **python**: Mark model-downloading tests as network
  ([`5a07588`](https://github.com/dorel14/libembedding-ng/commit/5a07588e9955d4402154320eec226ca9702536ae))


## v1.12.2 (2026-11-08)

### Bug Fixes

- **ci**: Avoid SIGPIPE in the manylinux build script
  ([`8add83b`](https://github.com/dorel14/libembedding-ng/commit/8add83b3ca5a65ebf8ec92e0826c66dbf825ae15))

- **download**: Use the system CA bundle on Linux and report curl errors
  ([`e1356cf`](https://github.com/dorel14/libembedding-ng/commit/e1356cf4b3663f984e7fed69f63744111031ab6d))

### Chores

- **release**: Sync version stamps to 1.12.2 [skip ci]
  ([`494602a`](https://github.com/dorel14/libembedding-ng/commit/494602a21876d5b762a2e748f93bd9d9f1d363e5))

### Continuous Integration

- **wheel**: Build and test linux aarch64 wheels
  ([`b184fdb`](https://github.com/dorel14/libembedding-ng/commit/b184fdbf9fa34ca6717fadf228ab7f0bf2767edf))

- **wheel**: Build linux aarch64 with GCC 14
  ([`f403a14`](https://github.com/dorel14/libembedding-ng/commit/f403a14b6325315c862cf9d393f8f685a8fd56f1))

- **wheel**: Build the linux aarch64 wheel in manylinux_2_28
  ([`dba09a7`](https://github.com/dorel14/libembedding-ng/commit/dba09a7e7f52b5bc204e6bf66a722372dac0d155))

- **wheel**: Repair the aarch64 wheel to the tag auditwheel computes
  ([`63768a5`](https://github.com/dorel14/libembedding-ng/commit/63768a5de0d8805e664c24834456aefe21accae8))

- **wheel**: Report per-library symbol versions and let auditwheel pick the tag
  ([`a8aa87a`](https://github.com/dorel14/libembedding-ng/commit/a8aa87aac8a274e42c36da851bf6ccb3a5249986))

### Documentation

- **install**: Document the linux aarch64 wheel
  ([`4f190af`](https://github.com/dorel14/libembedding-ng/commit/4f190af70cc6b8137808cf26ccc2a76e277dacc9))


## v1.12.1 (2026-11-08)

### Bug Fixes

- **build**: Do not require AVX2 in shipped binaries
  ([`3a305f3`](https://github.com/dorel14/libembedding-ng/commit/3a305f3acfc4a897ed2e88d83ff7c95c5685103f))

- **gguf**: Validate header bounds and tensor shapes before loading
  ([`85f616b`](https://github.com/dorel14/libembedding-ng/commit/85f616b34cdbb7a37c07ba0017afe9c4a4c1d1b2))

- **wheel**: Ship a self-contained macOS wheel and test the installed one
  ([`08228c9`](https://github.com/dorel14/libembedding-ng/commit/08228c9ce599cc168eab959e318746d72d593317))

### Chores

- **release**: Sync version stamps to 1.12.1 [skip ci]
  ([`e6623af`](https://github.com/dorel14/libembedding-ng/commit/e6623afca6e84b4103855e2848af3c3058932e4e))

### Continuous Integration

- **tests**: Bound and timestamp each Intel SDE phase on Windows
  ([`eb64751`](https://github.com/dorel14/libembedding-ng/commit/eb64751b137b1a727bebe863aeda354cc2f9e4f7))

- **tests**: Decompress Intel SDE with 7-Zip on Windows
  ([`402d67c`](https://github.com/dorel14/libembedding-ng/commit/402d67ca2ff4d4de5ed7185a445bac3564bbe186))

- **tests**: Run unit tests on emulated CPUs under Intel SDE
  ([`2aa1171`](https://github.com/dorel14/libembedding-ng/commit/2aa11716342bf7b432457c1c766afc4d981202b8))

- **tests**: Time out each Intel SDE run on Windows
  ([`7a782bf`](https://github.com/dorel14/libembedding-ng/commit/7a782bf70d27fcca0dbb0ea5231aaeb7a337f8bb))

### Documentation

- **cpu**: Document CPU requirements and dispatch
  ([`9a35d92`](https://github.com/dorel14/libembedding-ng/commit/9a35d92d1b2cc54fac2cd9b4ec85f21e551175c4))

### Testing

- **sparse**: Tighten GGUF/ONNX fidelity bar and refresh stale notes
  ([`4e11976`](https://github.com/dorel14/libembedding-ng/commit/4e11976cd17d27c975cf64347e354fc03c5cb8e0))


## v1.12.0 (2026-11-07)

### Bug Fixes

- Harden ownership, downloads and input validation
  ([`e6211e8`](https://github.com/dorel14/libembedding-ng/commit/e6211e8af7c17e757d926a0f3a5e58442f468bf5))

- **autotune**: Keep the embedding-wide purge from wiping other tasks
  ([`c298292`](https://github.com/dorel14/libembedding-ng/commit/c2982926890e2852f2da8bec41b4cfc0ea9d75fc))

- **autotune**: Select without infinite sentinels under fast-math
  ([`d86e494`](https://github.com/dorel14/libembedding-ng/commit/d86e4940fac24b128bc8a3f5707cbba349dc2a65))

- **build**: Link implementation deps for Windows examples and benchmarks
  ([`1c62375`](https://github.com/dorel14/libembedding-ng/commit/1c6237515e66d3aac1610a8ea79fb0b30ef46956))

- **build**: Link the Python shared library on Windows, export macOS ggml backends
  ([`f60814d`](https://github.com/dorel14/libembedding-ng/commit/f60814dff56eed9b1171f138e1a450c8f96f1b0d))

- **python**: Honour LIBEMBEDDING_LIBRARY when loading the native library
  ([`88420d4`](https://github.com/dorel14/libembedding-ng/commit/88420d485d77ed030ac4d349133f350330d093c0))

- **python**: Load one copy of each native dependency, warn on a stale library
  ([`cbeb176`](https://github.com/dorel14/libembedding-ng/commit/cbeb176fcb7221b4fd2458e378d1d823020177af))

- **sparse**: Bound batches by a token budget and sort by length
  ([`d7bd2c2`](https://github.com/dorel14/libembedding-ng/commit/d7bd2c2763a8515b602298df68d56aacb7087590))

- **sparse-gguf**: Count the batches actually run in stats
  ([`6fda145`](https://github.com/dorel14/libembedding-ng/commit/6fda1456ea73f6f9b29538034bfda8ca6e17ef6f))

### Build System

- Upgrade llama.cpp to v0.6.0 (ggml 0.26.0)
  ([`6247000`](https://github.com/dorel14/libembedding-ng/commit/62470009901ceef62c52fa51a509240ae3765335))

- **cmake**: Install an importable libembedding CMake package
  ([`6287feb`](https://github.com/dorel14/libembedding-ng/commit/6287feba887013ceab38f0b61eb573a7d888826f))

- **onnxruntime**: Upgrade to 1.31.0
  ([`70a994f`](https://github.com/dorel14/libembedding-ng/commit/70a994fea5b7c405654e9eef119b2d1699ad09e1))

### Chores

- Add CLAUDE.md agent guide and GitHub funding link
  ([`5c91c40`](https://github.com/dorel14/libembedding-ng/commit/5c91c408804c55659911c77b1d7fd8a8881271bf))

- Repeat quantization benchmark runs, note build hygiene rules
  ([`740f371`](https://github.com/dorel14/libembedding-ng/commit/740f371095ed771f42b9c93aa4e94772c04d2fa1))

- **release**: Sync version stamps to 1.12.0 [skip ci]
  ([`06f113c`](https://github.com/dorel14/libembedding-ng/commit/06f113cc26681924f923494a4d037bd00a326141))

### Continuous Integration

- Build and test macOS arm64 on macos-15
  ([`97fe645`](https://github.com/dorel14/libembedding-ng/commit/97fe645c1c964201c657d7acf4c4505d4ffa0975))

- Run the PR checks on pull requests to dev
  ([`d26758e`](https://github.com/dorel14/libembedding-ng/commit/d26758e585ce8cdfe03a3cbf76a47accbe7fa9a3))

- **release**: Build test_autotune_core before running ctest
  ([`dd845a8`](https://github.com/dorel14/libembedding-ng/commit/dd845a8829cb9084421ce80fbb2de8a7a714fd57))

### Documentation

- Archive LE-9.4, LE-9.6 and LE-P5 sparse reports
  ([`e1cc664`](https://github.com/dorel14/libembedding-ng/commit/e1cc6642078ee1d09e6fd118fed859ef3688d8bc))

- Archive LE-P5 llama.cpp v0.6.0 audit report
  ([`1d2ef88`](https://github.com/dorel14/libembedding-ng/commit/1d2ef88c59fe839d18e8ad995cc0defb125729b3))

- **autotune**: Document lembed_autotune_ex and the unified tuning engine
  ([`c2c4bdb`](https://github.com/dorel14/libembedding-ng/commit/c2c4bdbf56a1d07a86cbe91b317bb5f69108a666))

- **sparse-gguf**: Document token budget, workers and profiling tools
  ([`4473464`](https://github.com/dorel14/libembedding-ng/commit/447346475bd7f1f3147eb882649f4f061c55aa30))

### Features

- **autotune**: Run every tuner on one engine and add lembed_autotune_ex
  ([`e263a90`](https://github.com/dorel14/libembedding-ng/commit/e263a9042bdc4dfea4a493bb8ddc2b98d6f74d87))

- **cpu**: Add CPU dispatch for ggml backends
  ([`f4a206a`](https://github.com/dorel14/libembedding-ng/commit/f4a206a4d04ade8d0e72f978b40f074be22901c9))

- **python**: Expose objective, workload and constraints in autotune_unified
  ([`15efc6b`](https://github.com/dorel14/libembedding-ng/commit/15efc6bdb34e8d22f8757fe44bb92f58ee901b31))

- **sparse-gguf**: Run batches on parallel workers sharing the weights
  ([`748620b`](https://github.com/dorel14/libembedding-ng/commit/748620b501bb8588a3530621c7b97b75086adf37))

### Performance Improvements

- **dense**: Cap padded tokens per ONNX batch at 512
  ([`c90a975`](https://github.com/dorel14/libembedding-ng/commit/c90a975afa6608d58965504d01c6851cd9f3d8fe))

- **reranker**: Length-sorted, token-budgeted batches; never pad jina v1 turbo
  ([`e03cc6f`](https://github.com/dorel14/libembedding-ng/commit/e03cc6f8b5b6f32cfe87cd0e9cd255ed5a41cfd6))

### Testing

- **benchmarks**: Add a before/after harness for the auto-tuners
  ([`12f9523`](https://github.com/dorel14/libembedding-ng/commit/12f95237ffacffca09bfbe0045b6dab51106fae0))

- **benchmarks**: Add the short and long text corpora used by sparse runs
  ([`7620dd5`](https://github.com/dorel14/libembedding-ng/commit/7620dd546f79939dc494744a3facc0a3811c3d2b))

- **benchmarks**: Compare Q8_0, F16 and F32 weights in the GEMM microbench
  ([`bd067d6`](https://github.com/dorel14/libembedding-ng/commit/bd067d64bae8b386d6a87a61888a7fb1b446e5dc))

- **sparse**: ONNX vs GGUF fidelity tests and SciFact benchmark
  ([`76fd214`](https://github.com/dorel14/libembedding-ng/commit/76fd214eca8ef3b2662a21d8917028d6da7b1c50))

- **sparse**: Report effective parallelism and where weight deltas sit
  ([`4640be7`](https://github.com/dorel14/libembedding-ng/commit/4640be7ba327ab2814f71859f498868978f874dd))

- **sparse-gguf**: Per-text latency mode in the profiler
  ([`107ec2b`](https://github.com/dorel14/libembedding-ng/commit/107ec2bd86d945e406e629cbd4420f48ed270ae9))


## v1.11.0 (2026-10-08)

### Bug Fixes

- Correct return type annotation for _auto_select_quantization
  ([`5c04013`](https://github.com/dorel14/libembedding-ng/commit/5c04013cd7b3a1b1ce9a0e42394c91e028d5b0cb))

- Correct return type annotation for _auto_select_quantization
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **ci**: Declencher Sync dev sur la fin du workflow Release, pas sur `release`
  ([`e01cc9d`](https://github.com/dorel14/libembedding-ng/commit/e01cc9de2296f9781fa483ea3d1cad728325d984))

- **ci**: Declencher Sync dev sur la fin du workflow Release, pas sur `release`
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **ci**: Retirer le gate CRLF du workflow Sync dev
  ([`de03445`](https://github.com/dorel14/libembedding-ng/commit/de03445db5a0857e5d93789dd8f50ef483bb1b83))

- **ci**: Retirer le gate CRLF du workflow Sync dev
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **embedding**: Correction des retours à la ligne et mise à jour des commentaires
  ([`9f9bd7e`](https://github.com/dorel14/libembedding-ng/commit/9f9bd7e4ee35c8ecc881f51475d2fea9aa98d973))

- **embedding**: Correction des retours à la ligne et mise à jour des commentaires
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Ajout de la gestion de la mémoire dans SparseSession
  ([`1302029`](https://github.com/dorel14/libembedding-ng/commit/130202997fcee0b1730f3b7c39a44e8e02f2d24b))

- **gguf**: Ajout de la gestion de la mémoire dans SparseSession
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Batched attention with batch axis [P1.5c]
  ([`b58d770`](https://github.com/dorel14/libembedding-ng/commit/b58d770f750345a3407f9f6dd9f43b3538e4807c))

- **gguf**: Batched attention with batch axis [P1.5c]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Null stale graph pointers when rebuilding cached sparse graph
  ([`29ad1e0`](https://github.com/dorel14/libembedding-ng/commit/29ad1e055fdafc0ac38ee5d08963a112e17ca3f5))

- **gguf**: Null stale graph pointers when rebuilding cached sparse graph
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Reconnaitre les synonymes de geometrie de l'architecture [P1.5b]
  ([`223e4d6`](https://github.com/dorel14/libembedding-ng/commit/223e4d6a971a6858efb375229dd9bb2899fe6773))

- **gguf**: Reconnaitre les synonymes de geometrie de l'architecture [P1.5b]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Tensor_numel comptait des octets, pas des éléments [P1.5b]
  ([`9aff7e4`](https://github.com/dorel14/libembedding-ng/commit/9aff7e40bc35b5695971894052d42c2819b0a923))

- **gguf**: Tensor_numel comptait des octets, pas des éléments [P1.5b]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **python**: Align batch_size default handling with constructor default
  ([`776c586`](https://github.com/dorel14/libembedding-ng/commit/776c586b83f2cfc5cebc6a3c5abfc1f85b2b16d2))

- **python**: Align batch_size default handling with constructor default
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **quantization**: Correctifs de revue P1.3
  ([`d5a6d1a`](https://github.com/dorel14/libembedding-ng/commit/d5a6d1a160135259d2cf64520b9a1e5f1315f503))

- **quantization**: Correctifs de revue P1.3
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **tokenizer**: Parite HuggingFace pour la normalisation BERT
  ([`72c6cd6`](https://github.com/dorel14/libembedding-ng/commit/72c6cd6f58329c38e79b8116c8fff0906d5344df))

- **tokenizer**: Parite HuggingFace pour la normalisation BERT
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

### Continuous Integration

- Build all unit tests in C++ test workflow
  ([`6b70d9c`](https://github.com/dorel14/libembedding-ng/commit/6b70d9c6c518d1295406e16bc5afcb974f1c46a1))

- Build all unit tests in C++ test workflow
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **release**: Build all unit tests in release workflow
  ([`13bcd61`](https://github.com/dorel14/libembedding-ng/commit/13bcd61714fc0ea80868ae1ffd14f0e0d8034aa1))

### Documentation

- **benchmark**: Diagnostiquer le debit sparse GGUF [P1.5c]
  ([`b052dcd`](https://github.com/dorel14/libembedding-ng/commit/b052dcd86a73b3e2e933b70ad88a9316b5dc1764))

- **benchmark**: Diagnostiquer le debit sparse GGUF [P1.5c]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Clarify cached sparse graph dependencies in comment
  ([`026ea6e`](https://github.com/dorel14/libembedding-ng/commit/026ea6e515923f35d21b8128fc35407f3c8fab02))

- **gguf**: Clarify cached sparse graph dependencies in comment
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **quantization**: Documenter l'auto-selection et la mesure en deux phases [P1.3]
  ([`29b668d`](https://github.com/dorel14/libembedding-ng/commit/29b668d4c737107fb6ab58b474447206b1c392da))

- **quantization**: Documenter l'auto-selection et la mesure en deux phases [P1.3]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

### Features

- **benchmarks**: Add LE-9.6 four-backend comparison for Dense/Sparse × ONNX/GGUF
  ([`5644456`](https://github.com/dorel14/libembedding-ng/commit/56444568744ab0156420e8d43d165968d453731e))

- **benchmarks**: Add LE-9.6 four-backend comparison for Dense/Sparse × ONNX/GGUF
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Convention de capacite sparse GGUF [P1.5b]
  ([`29a6096`](https://github.com/dorel14/libembedding-ng/commit/29a6096c0eb31a0f4e3ef8d7a60dd385a9b030f0))

- **gguf**: Convention de capacite sparse GGUF [P1.5b]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **gguf**: Runtime sparse GGUF pour SPLADE [P1.5c]
  ([`3094dda`](https://github.com/dorel14/libembedding-ng/commit/3094dda4fd6f8fe7aba1487231e3ee3c29c11e8f))

- **gguf**: Runtime sparse GGUF pour SPLADE [P1.5c]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **python**: Deleguer l'auto-selection de quantification au coeur C [P1.3]
  ([`1574784`](https://github.com/dorel14/libembedding-ng/commit/15747845ab211d2ccbf1cc3b8cd40981824d2834))

- **python**: Deleguer l'auto-selection de quantification au coeur C [P1.3]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- **quantization**: Auto-selection mesuree des variantes de poids [P1.3]
  ([`25d5ccb`](https://github.com/dorel14/libembedding-ng/commit/25d5ccbace2c89a286b4bc5e7a482a454a773a43))

- **quantization**: Auto-selection mesuree des variantes de poids [P1.3]
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

### Refactoring

- **gguf**: Add CachedGraph::reset() and reuse it in SparseSession
  ([`d34e27a`](https://github.com/dorel14/libembedding-ng/commit/d34e27aee6754b7ee943560699e59f4fa4b6d305))

- **gguf**: Add CachedGraph::reset() and reuse it in SparseSession
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

### Testing

- Add LIBEMBEDDING_IMPLEMENTATION to GGUF and sparse tests
  ([`978499c`](https://github.com/dorel14/libembedding-ng/commit/978499ce52ae3a55d69ab520f93e6c06e08ee526))

- Add LIBEMBEDDING_IMPLEMENTATION to GGUF and sparse tests
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))

- Add LIBEMBEDDING_IMPLEMENTATION to test_cpp_wrappers
  ([`5a7ded0`](https://github.com/dorel14/libembedding-ng/commit/5a7ded0b4d0483a120c8f81d76b01a4daeeeb484))

- Add LIBEMBEDDING_IMPLEMENTATION to test_cpp_wrappers
  ([#11](https://github.com/dorel14/libembedding-ng/pull/11),
  [`a664cb8`](https://github.com/dorel14/libembedding-ng/commit/a664cb8387e806496983f6ad978c721f9d0e1836))


## v1.10.1 (2026-10-03)

### Bug Fixes

- **ci**: Declencher Sync dev sur la fin du workflow Release, pas sur `release`
  ([#10](https://github.com/dorel14/libembedding-ng/pull/10),
  [`554f5cc`](https://github.com/dorel14/libembedding-ng/commit/554f5cc413f22aa1a4a7e9a1eeb331361625fa0d))

- **ci**: Declencheur Sync dev et gate CRLF
  ([#10](https://github.com/dorel14/libembedding-ng/pull/10),
  [`554f5cc`](https://github.com/dorel14/libembedding-ng/commit/554f5cc413f22aa1a4a7e9a1eeb331361625fa0d))

- **ci**: Retirer le gate CRLF du workflow Sync dev
  ([#10](https://github.com/dorel14/libembedding-ng/pull/10),
  [`554f5cc`](https://github.com/dorel14/libembedding-ng/commit/554f5cc413f22aa1a4a7e9a1eeb331361625fa0d))

### Chores

- **release**: Sync version stamps to 1.10.1 [skip ci]
  ([`d7d23d0`](https://github.com/dorel14/libembedding-ng/commit/d7d23d0722c853fbb90a2a86489e03c61da925b4))


## v1.10.0 (2026-10-03)

### Bug Fixes

- **tests**: Rendre les 6 echecs python de la CI impossibles plutot que toleres
  ([`f4be369`](https://github.com/dorel14/libembedding-ng/commit/f4be36914f5751191a353101527545bfafb1bc4c))

### Chores

- **release**: Sync version stamps to 1.10.0 [skip ci]
  ([`59bfd13`](https://github.com/dorel14/libembedding-ng/commit/59bfd13de5487ef4f14dd25d907097fa981c4b64))

### Continuous Integration

- **sync**: Tenir `dev` a jour apres chaque publication semantic-release
  ([`6c69c32`](https://github.com/dorel14/libembedding-ng/commit/6c69c3247de856b106cb24724299ca6c652699dd))


## v1.9.0 (2026-09-27)

### Chores

- **release**: Sync version stamps to 1.9.0 [skip ci]
  ([`f047018`](https://github.com/dorel14/libembedding-ng/commit/f04701886def1b6e205fd47f5479446ea8acaa56))

### Documentation

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`d867410`](https://github.com/dorel14/libembedding-ng/commit/d867410194d219cec839f9e73c638bf16e8b17cb))


## v1.8.0 (2026-09-23)

### Bug Fixes

- Add C-linkage autotune wrappers for shared lib export
  ([`8a702eb`](https://github.com/dorel14/libembedding-ng/commit/8a702eb2e3ee27945551b8ccce41cd1e56e38dd4))

- Add desc_v2 field to text embedding and implement v2 desc
  ([`9eb5458`](https://github.com/dorel14/libembedding-ng/commit/9eb5458f0035b8c8d0afb7c42303df384a0646ee))

- Add pytest-timeout for release workflow Python tests
  ([`3f33662`](https://github.com/dorel14/libembedding-ng/commit/3f33662eef0c1017e6477edaa5ec1ce4f4af7968))

- Cast int to lembed_quantization_t in v2 create
  ([`55d4d87`](https://github.com/dorel14/libembedding-ng/commit/55d4d87b30286c6c4f621f487978e1b83b80b44a))

- Convert autotuner_impl.hpp from UTF-16 LE to UTF-8 with LF line endings
  ([`455fa8b`](https://github.com/dorel14/libembedding-ng/commit/455fa8b14171ee177cbed6ade022e37f87af4e07))

- Correct test assertions and add validation for auto_select_model
  ([`bc3749e`](https://github.com/dorel14/libembedding-ng/commit/bc3749ec83e1be4dbb6aeb5c1bdb32943abc863c))

- Corriger les directives noqa dans les imports
  ([`57f47c4`](https://github.com/dorel14/libembedding-ng/commit/57f47c497699aef41a85a290acf222e5e3373fe3))

- Corriger les directives noqa dans les imports
  ([`283ab6f`](https://github.com/dorel14/libembedding-ng/commit/283ab6f55a1624312ae5e4bb96361ac313c1e443))

- E402 ruff et ligne dupliquee dans ImageEmbedding.close
  ([`173157d`](https://github.com/dorel14/libembedding-ng/commit/173157dfb3b5c2767bf9fb936fea657fac3c4617))

- Enable shared library build for Python tests in release workflow
  ([`cd44eff`](https://github.com/dorel14/libembedding-ng/commit/cd44eff0d9021545ae925f6abb5c313a67974d62))

- Implement missing v2 API functions and fix autotune linkage
  ([`dad4176`](https://github.com/dorel14/libembedding-ng/commit/dad4176bbc3ed42f1b69da823ad7e0eca3729281))

- Install pytest and pytest-cov in CI test step
  ([`151492b`](https://github.com/dorel14/libembedding-ng/commit/151492b3e0131b24f957d718ed0825da77d1b635))

- Mark network-dependent autotune tests to avoid SIGABRT crashes
  ([`516efff`](https://github.com/dorel14/libembedding-ng/commit/516efffb7ac111fe367d3c4baf7bb74c063d2f89))

- Mark network-dependent autotune tests to avoid SIGABRT crashes
  ([`89b4162`](https://github.com/dorel14/libembedding-ng/commit/89b4162a701de4843ae1134314415f98186df2cf))

- Remove extern C from autotuner_impl.hpp to avoid symbol conflict with shim wrappers
  ([`fb249f3`](https://github.com/dorel14/libembedding-ng/commit/fb249f3a11ae595b2845a84e4eb4ff6c273e7a23))

- Reranker clear_cache symbol and detect_hardware assertion
  ([`c353f23`](https://github.com/dorel14/libembedding-ng/commit/c353f236b1471ec3f1d473708e2512a696f90930))

- Retablit les directives noqa: E402
  ([`8f0987c`](https://github.com/dorel14/libembedding-ng/commit/8f0987c1df9bc0a68fc121c9b19bad0843783aed))

- Test_image_stats to check embed result instead of internal counter
  ([`3f0c5a6`](https://github.com/dorel14/libembedding-ng/commit/3f0c5a6da11a324d9d10b3fbab4cdb60f13cbfc7))

- **benchmark**: Fix quantization benchmark memory measurement [P1.4]
  ([`f2fb400`](https://github.com/dorel14/libembedding-ng/commit/f2fb4008248ff4deb0aa663cc2248079a6b3d29c))

- **benchmarks**: Plateforme réelle, et ne plus chronométrer du travail inutile
  ([`8a1fede`](https://github.com/dorel14/libembedding-ng/commit/8a1fede26067eb30fddf1953173677c674eb7407))

- **cache**: Hacher l'empreinte d'autotune au lieu de la tronquer
  ([`43bc18f`](https://github.com/dorel14/libembedding-ng/commit/43bc18feab2b8a21972a927447ec7e17541c78b9))

- **ci**: Committer les stamps de version avant semantic-release
  ([`9f90e2c`](https://github.com/dorel14/libembedding-ng/commit/9f90e2c2db1e428130c5469e1b1d41a5f6cde054))

- **ci**: Reinstall pytest after wheel install in build-wheel.yml
  ([`d13cfc4`](https://github.com/dorel14/libembedding-ng/commit/d13cfc4bd7242367fcaeaca45f4e01835e21b1a9))

- **lint**: Ajouter la directive noqa E402 manquante
  ([`42bcd1f`](https://github.com/dorel14/libembedding-ng/commit/42bcd1fb37414c4aaf321410bd5a7cf1c3036cca))

- **python**: Résoudre l'entrée de registre pour TextEmbedding
  ([`242e9e8`](https://github.com/dorel14/libembedding-ng/commit/242e9e80c10f85bd7b9b8e169cd3ac5ec5c60aa0))

- **registry**: Résolution tolérante, mode FP16 distinct, vrai INT8 pour BGE
  ([`2deabf7`](https://github.com/dorel14/libembedding-ng/commit/2deabf71a7b1e9375e72dc30d6bf0334392c97b8))

- **tests**: Corriger les importations et ajuster les assertions dans les tests
  ([`aff5f1a`](https://github.com/dorel14/libembedding-ng/commit/aff5f1a607cff53a48765db2ab421e5cff3be223))

- **tests**: Definir LIBEMBEDDING_IMPLEMENTATION dans test_cache
  ([`49e2fb3`](https://github.com/dorel14/libembedding-ng/commit/49e2fb3fbf3a01b50043d1984876c73c0eb56e42))

- **tests**: Faire compiler et lier test_llama_embedding
  ([`c8747bd`](https://github.com/dorel14/libembedding-ng/commit/c8747bd040213d01002e83832430bf827e9456b2))

- **windows**: Export all public C API symbols from libembedding.dll
  ([`5844dad`](https://github.com/dorel14/libembedding-ng/commit/5844dad8296d934cc640f0b9041ece88a4a457a0))

- **windows**: Remove lembed_reranker_autotune_custom from exports (not implemented)
  ([`2d7802d`](https://github.com/dorel14/libembedding-ng/commit/2d7802d60ffc17e19cef3406c240852335b0fd1a))

### Build System

- **third_party**: Élaguer le snapshot llama.cpp au strict nécessaire
  ([`4837f6d`](https://github.com/dorel14/libembedding-ng/commit/4837f6d05a8da0f2129bbdc590a40fcb6fc65134))

### Chores

- **benchmarks**: Remove stale reranking bytecode cache files
  ([`7f2013f`](https://github.com/dorel14/libembedding-ng/commit/7f2013fff6e68b9a162505b1e6c2dd6d5f3aefee))

- **release**: Ajouter une étape pour assurer la mise à jour avec origin/main
  ([`85b046a`](https://github.com/dorel14/libembedding-ng/commit/85b046a7784f7277973947adc71f79fd4544c99d))

- **release**: Aligner les stamps de version sur la 1.8.0 publiee
  ([`fea2d18`](https://github.com/dorel14/libembedding-ng/commit/fea2d18fa8236406a5d71b086a7f5cf79ef65dc9))

### Documentation

- Llamacpp vendorise et API cache copie
  ([`04448f7`](https://github.com/dorel14/libembedding-ng/commit/04448f7f49b2acb6cc28233645f50c550c26673a))

- Mettre la documentation C et Python en coherence avec le code
  ([`c2dbe95`](https://github.com/dorel14/libembedding-ng/commit/c2dbe95270fb017b7131ff5b8d1bccf57c26de09))

- Regenerate llm.txt / llm_full.txt [skip ci]
  ([`9cacd14`](https://github.com/dorel14/libembedding-ng/commit/9cacd14e8209eb297d7d5debeffdfe589ef4a227))

- Résultats de quantification vérifiés, et rétractation de la comparaison macOS
  ([`e93a14d`](https://github.com/dorel14/libembedding-ng/commit/e93a14dbc7a5c181c7acba93147e716873301b4e))

- Update llm.txt / llm_full.txt [skip ci]
  ([`0b98d7a`](https://github.com/dorel14/libembedding-ng/commit/0b98d7a683f3eef730c82481bf21e000b3e0a6f4))

### Features

- **api**: Étendre l'autotuning et la sélection de quantification
  ([`75e9a23`](https://github.com/dorel14/libembedding-ng/commit/75e9a23ff71db7eb9550e27567d65adec0772136))

- **benchmark**: Ajouter des résultats de benchmark pour le modèle BAAI/bge-small-en-v1.5
  ([`6ef3b99`](https://github.com/dorel14/libembedding-ng/commit/6ef3b99017f3d0d7930731a53b6fc2203d7d2456))

- **benchmark**: Identité du runtime et types de poids dans le rapport
  ([`5e1e9c7`](https://github.com/dorel14/libembedding-ng/commit/5e1e9c7cbdf833c0c8bc7b231935f70424d55f77))

- **cache**: Ajouter des fonctions de nettoyage du cache de modèle
  ([`72cd068`](https://github.com/dorel14/libembedding-ng/commit/72cd0684885cb401121ee0403a57fcad0fa1b43a))

- **cache**: Copier sous verrou via lembed_cache_get_copy
  ([`9418d3d`](https://github.com/dorel14/libembedding-ng/commit/9418d3d7478cf1427634831b289eccddc7df2b8e))

- **libembedding**: Add initial export definitions for embedding library
  ([`65f62ac`](https://github.com/dorel14/libembedding-ng/commit/65f62ac69aa50022f10d21c8479da182f58cb546))

- **tests**: Add comprehensive tests for embedding cache and ABI consistency
  ([`d1439f5`](https://github.com/dorel14/libembedding-ng/commit/d1439f51ee8db88eb52db26b55bbfe7c708d8bfc))

### Testing

- Rendre les tests python incapables de faux vert
  ([`e829ac7`](https://github.com/dorel14/libembedding-ng/commit/e829ac7865e54d766c6140c8c3ce380527693fcb))


## v1.7.0 (2026-09-19)


## v1.6.0 (2026-09-15)

### Bug Fixes

- Include llama.cpp runtime DLLs in Windows wheel
  ([`620a85a`](https://github.com/dorel14/libembedding-ng/commit/620a85a153e3857d575fdf0b809c8cc51daee6da))

- **ci**: Version sync via semantic-release, tests before version bump
  ([`b053037`](https://github.com/dorel14/libembedding-ng/commit/b053037ad104f1460c7f22aa1ad77cd93bc36729))

- **docs**: Fix GitHub Pages baseurl and nav URLs for libembedding-ng repo
  ([`d1f3486`](https://github.com/dorel14/libembedding-ng/commit/d1f3486333703a75412abc0ebe3f2cfeca957529))

### Chores

- Bump version to 1.6.0 for PyPI release
  ([`ab8be9a`](https://github.com/dorel14/libembedding-ng/commit/ab8be9a12616bbeb58cf53ecd251d5246f52303f))

- **tests**: Refactor CMakeLists.txt for test organization
  ([`a7ede63`](https://github.com/dorel14/libembedding-ng/commit/a7ede63fc053b71cd37f49be853ee7012f4ac485))

### Features

- Ajout de structures de données versionnées pour les modèles et options d'embedding
  ([`b502b24`](https://github.com/dorel14/libembedding-ng/commit/b502b24b966303beeffd389eb05614d4bac3dfdd))

- **api**: Ajout de structures et fonctions v2, améliorations Python
  ([`546695f`](https://github.com/dorel14/libembedding-ng/commit/546695fb26864cdf2a2dd916e578fe3e4f3829a4))

- **benchmarks**: 🚀 add comprehensive autotune tests and benchmarks
  ([`052a69b`](https://github.com/dorel14/libembedding-ng/commit/052a69b84eb7aeba463f7b46828010e3303ed356))

- **docs**: Add documentation for similarity functions and backend detection
  ([`b3a8c4d`](https://github.com/dorel14/libembedding-ng/commit/b3a8c4d5d41f57b6264d9778f885f4c35b22e8a5))

### Testing

- 🧪 add comprehensive unit and integration tests for libembedding
  ([`b4d6683`](https://github.com/dorel14/libembedding-ng/commit/b4d66838c6420d7d0570f0431fc796f537595349))


## v1.5.8 (2026-09-05)

### Bug Fixes

- Set TextEmbedding default batch_size to 256 to match C API
  ([`8bf437a`](https://github.com/dorel14/libembedding-ng/commit/8bf437adf6b5ce2326757a9de46449406fdf1917))


## v1.5.7 (2026-09-05)

### Bug Fixes

- Add missing TextEmbedding properties and correct embed/stats methods
  ([`ae22c3c`](https://github.com/dorel14/libembedding-ng/commit/ae22c3caa5650d7737042ec0ce5bcc3ff5f2145d))


## v1.5.6 (2026-09-05)

### Bug Fixes

- Correct lembed_free_string usage and add num_threads deprecation in TextEmbedding
  ([`40947d3`](https://github.com/dorel14/libembedding-ng/commit/40947d340fff1fa47dbb76944b01099f2a228f3a))


## v1.5.5 (2026-09-05)


## v1.5.4 (2026-09-05)

### Bug Fixes

- Correct lembed_model_selection_t fields to double and remove duplicate
  ([`9cacf39`](https://github.com/dorel14/libembedding-ng/commit/9cacf392b9f517b34860bb10e731139d8fa1f9a4))


## v1.5.3 (2026-09-05)

### Bug Fixes

- Remove duplicate lembed_model_selection_t definition in _cdefs.h
  ([`ec76bcf`](https://github.com/dorel14/libembedding-ng/commit/ec76bcfb876d252b11fdcee770f4e5b890af0fd8))


## v1.5.2 (2026-09-05)

### Bug Fixes

- Add missing lembed_sparse_options_t definition to _cdefs.h
  ([`21f7b3a`](https://github.com/dorel14/libembedding-ng/commit/21f7b3a3440fa3956a79984e8ac053fafe608f7d))

- Correct include path for model_registry.h in embedding_mode_impl.hpp
  ([`b4c7306`](https://github.com/dorel14/libembedding-ng/commit/b4c73061e1ebce7f52cfa88d315a99481120d57b))

- Use correct target name libembedding_stb for macOS/Linux image linking
  ([`301157b`](https://github.com/dorel14/libembedding-ng/commit/301157b609fa0f8a5d0ff218b329b6125cffe349))


## v1.5.1 (2026-09-05)

### Bug Fixes

- Limit cmake parallel build on Linux/macOS and fix Windows encoding
  ([`dbfad2b`](https://github.com/dorel14/libembedding-ng/commit/dbfad2b2fa794ca753a9419713d4a584ea4eafec))


## v1.5.0 (2026-09-05)


## v1.4.0 (2026-09-05)

### Bug Fixes

- Remove tracked CMake build artifacts and update .gitignore
  ([`054df71`](https://github.com/dorel14/libembedding-ng/commit/054df71cc706c7f7bca9b40db97358d0a66f8e4b))

### Chores

- Finalize llama.cpp bundling and remaining integration cleanup
  ([`b18cc91`](https://github.com/dorel14/libembedding-ng/commit/b18cc91e5c885266c541c07a5d9dd1c55a9de0c0))

### Documentation

- Update README and GitHub Pages for v1.4.0
  ([`d1cffad`](https://github.com/dorel14/libembedding-ng/commit/d1cffad4ba8a73bec29cbf796bd99f52fe590f41))

### Features

- Add LlamaRerankerProvider with GGUF auto-routing
  ([`650cda8`](https://github.com/dorel14/libembedding-ng/commit/650cda851579e214165c6fb49c1a787539ee2b24))

- Integrate llama.cpp v0.3.0 as always-on backend
  ([`daf69ea`](https://github.com/dorel14/libembedding-ng/commit/daf69eaf5af3d5d902457a49655b11b11b24afba))

### Testing

- Add llama.cpp integration tests
  ([`d932cde`](https://github.com/dorel14/libembedding-ng/commit/d932cde55991d51ea8b46c80bfd42a05ffcaeb49))


## v1.3.0 (2026-08-29)

### Bug Fixes

- Code review cleanup and improvements
  ([`1248445`](https://github.com/dorel14/libembedding-ng/commit/12484457efc284aa4a10b94b52894649a39cce8d))

- Expose autotune enums in Python bindings
  ([`3e5c6b7`](https://github.com/dorel14/libembedding-ng/commit/3e5c6b77b6ce690a5ba073067f615ce603271ec2))

- Expose sparse and image autotuners in Python
  ([`dc4f943`](https://github.com/dorel14/libembedding-ng/commit/dc4f94342cee27393676a1ecc032930e37b75f5f))

- Remove duplicate declarations in _cdefs.h
  ([`bdd42bc`](https://github.com/dorel14/libembedding-ng/commit/bdd42bcd605298dff6b871636f867fa7da83dec1))

- Resolve remaining structural issues (S2, S4, S6)
  ([`a9771da`](https://github.com/dorel14/libembedding-ng/commit/a9771dadf47d2828d501a1099ef037ed87dcde46))

### Documentation

- Detect language from URL prefix /en/ (fix switch-link misclassification)
  ([`37c90b6`](https://github.com/dorel14/libembedding-ng/commit/37c90b6b8932ac02a7fa6ca642df8ea059cee000))

- Document pacifio/libembedding fork, Windows DLL, and GitHub Pages setup
  ([`60c31dd`](https://github.com/dorel14/libembedding-ng/commit/60c31dd783e4a77387395783d2d0a68b1212bf28))

- Fix sidebar language detection
  ([`e0c0217`](https://github.com/dorel14/libembedding-ng/commit/e0c0217ad4d7979c83b5d327298ec987a18ac115))

- Image quantization methodology and storage analysis
  ([`7dff953`](https://github.com/dorel14/libembedding-ng/commit/7dff953c607eda110c56a5d61fbd0a14d183e1b8))

- Image storage cost analysis
  ([`10f4750`](https://github.com/dorel14/libembedding-ng/commit/10f47500dc260d7aac95d2dc1529520b9bc752d4))

- Make sidebar language-aware (FR/EN switch)
  ([`53cca0f`](https://github.com/dorel14/libembedding-ng/commit/53cca0f0a402e95218714174fc2f5947d3b88306))

- Order sidebar nav and separate FR/EN via front matter
  ([`61de320`](https://github.com/dorel14/libembedding-ng/commit/61de32009cfcdacd981eab1265fee3ba2f42609e))

- Override whole sidebar.html instead of cached site_nav
  ([`a472344`](https://github.com/dorel14/libembedding-ng/commit/a4723444e8e4d48d040564500ff755fb7ea4cf25))

- Switch GitHub Pages theme to just-the-docs
  ([`cc9aaf8`](https://github.com/dorel14/libembedding-ng/commit/cc9aaf8468fd32b0e26f2e2f02c77bf998c7bed0))

### Features

- Autotuner with objectives and constraints
  ([`3362431`](https://github.com/dorel14/libembedding-ng/commit/33624316b9db1202f0030f04d56420499c6ea359))

- CLIP INT8 quantized model integration
  ([`6ca4201`](https://github.com/dorel14/libembedding-ng/commit/6ca4201169143a3fb58d4d23fd2cebaf458fcb00))

- Image embedding profiling and pipeline optimization
  ([`b8f8ce1`](https://github.com/dorel14/libembedding-ng/commit/b8f8ce17f9f9581464ed74ad0f2a8a65bc370519))

- Image quantization and storage analysis
  ([`0561478`](https://github.com/dorel14/libembedding-ng/commit/05614786c49490b2715e1e67bb50dbbbaa46f6e4))

- Intégrer ONNX Runtime et libcurl dans la distribution globale
  ([`3a46d50`](https://github.com/dorel14/libembedding-ng/commit/3a46d50b6ef283806704b6334bf421bf31805f5d))

- Reranker optimization with auto-tuner and INT8 quantization
  ([`60e28c1`](https://github.com/dorel14/libembedding-ng/commit/60e28c101bc10bbfb88b91581c40a700550d6b39))

- Sparse embedding with auto-tuner
  ([`5dcb01c`](https://github.com/dorel14/libembedding-ng/commit/5dcb01cbc9e566a4665f4b0416797c6727cbf51a))

### Refactoring

- Condense downloader_impl.hpp
  ([`a69bc01`](https://github.com/dorel14/libembedding-ng/commit/a69bc01c17376c44106c56372a5332d85248a4a7))

- Factorize image_preprocess.hpp
  ([`4f20cf8`](https://github.com/dorel14/libembedding-ng/commit/4f20cf82eeb8cf3f29b6c513f8e414e3ce452e7b))

- Split autotuner_impl.hpp into focused modules
  ([`5bc9524`](https://github.com/dorel14/libembedding-ng/commit/5bc952414a9944b60c760231bce8a86ef65a770e))


## v1.2.1 (2026-08-28)

### Bug Fixes

- **autotune**: Redefinition de variable 'f' dans autotuner_impl.hpp
  ([`6067233`](https://github.com/dorel14/libembedding-ng/commit/6067233bd752c1f8036a60a987b21b6a926f5a33))


## v1.2.0 (2026-08-28)

### Bug Fixes

- **ci**: Make version job output explicit dependency for publish job
  ([`121f796`](https://github.com/dorel14/libembedding-ng/commit/121f79682815f49277207b04e26da628bde48d46))

### Features

- **autotune**: Implémenter l'auto-tuning et la sélection automatique de modèle
  ([`d178ff2`](https://github.com/dorel14/libembedding-ng/commit/d178ff2d68368ad9070c6f52d94e073eff6ea60d))


## v1.1.1 (2026-08-28)

### Bug Fixes

- **ci**: Skip model download tests when network is unavailable
  ([`1eb6443`](https://github.com/dorel14/libembedding-ng/commit/1eb6443a7570848a152729fa53a8f68ab4a3d0a6))


## v1.1.0 (2026-08-28)

### Chores

- **release**: Bump version 1.0.3 pour nouvelle release PyPI
  ([`73d9607`](https://github.com/dorel14/libembedding-ng/commit/73d960717e49b844da6332ac5eb6048f6f6c66a6))

- **release**: Test semantic-release config with gitpython pin
  ([`45b4759`](https://github.com/dorel14/libembedding-ng/commit/45b4759a98c8fbf70edd20f846cd5b0a5a6e96b7))

### Features

- **python**: Ajouter le pool d'embeddings multi-workers
  ([`28dc639`](https://github.com/dorel14/libembedding-ng/commit/28dc639f45a10341062d758ae071bfca18c53eb4))


## v1.0.2 (2026-08-26)

### Continuous Integration

- Bump version 1.0.2 pour nouvelle release PyPI
  ([`117bab5`](https://github.com/dorel14/libembedding-ng/commit/117bab5b2748b97155adea17a7e12adc6b35c7bb))


## v1.0.1 (2026-08-26)

### Bug Fixes

- Auditwheel step ne doit pas corrompre le nom de la wheel
  ([`dcfb8f9`](https://github.com/dorel14/libembedding-ng/commit/dcfb8f907aa97ccfd18fe1dfc3be092efea34229))

- Enlever le pin pydantic v1, laisser semantic-release gerer ses deps
  ([`377402c`](https://github.com/dorel14/libembedding-ng/commit/377402c540099858e06327c4b85effe7015764dc))

- Installer la wheel reparee aussi sur Windows (win_amd64)
  ([`8d63935`](https://github.com/dorel14/libembedding-ng/commit/8d6393582b3edc35484117d7eade5b1563b5ff57))

- Installer la wheel reparee sur Linux (manylinux) et macOS (macosx)
  ([`76e1d33`](https://github.com/dorel14/libembedding-ng/commit/76e1d339d3556f9124f6f90e842871bd49033d35))

- Installer seulement la wheel reparee (manylinux) sur Linux
  ([`017e820`](https://github.com/dorel14/libembedding-ng/commit/017e820caf0bb15693b63265efb8730ea1a33b6a))

- List wheel contents avec plusieurs wheels apres auditwheel
  ([`8ad88da`](https://github.com/dorel14/libembedding-ng/commit/8ad88da53d6f42e05a9ada1dcb5b14372b4daf8f))

- Trouver la wheel reparee avec ls au lieu du glob
  ([`a1cfd75`](https://github.com/dorel14/libembedding-ng/commit/a1cfd75b16538d4b51d2475048ecc53987a8f46b))

- Uploader seulement les wheels reparees (manylinux/macosx/win)
  ([`59b1356`](https://github.com/dorel14/libembedding-ng/commit/59b1356ca46e2518b4e78c0be1f6610ca7b9e3dd))

### Continuous Integration

- Epingler pydantic v1 pour compatibilite semantic-release 9.4.0
  ([`407362f`](https://github.com/dorel14/libembedding-ng/commit/407362f495bea063a0f89c26e5c57262e08527a9))

- Epingler semantic-release a 9.4.0 (stable)
  ([`821a08b`](https://github.com/dorel14/libembedding-ng/commit/821a08bf98a2d843a061f22790661f4512a7b483))

- Installer patchelf 0.18 depuis les sources pour auditwheel
  ([`b64ea2e`](https://github.com/dorel14/libembedding-ng/commit/b64ea2e216a98e86cc37fcb56787cdcfbe57b1b8))

- Passer a semantic-release 10.1.0 (pydantic v2 compatible)
  ([`b9c80ab`](https://github.com/dorel14/libembedding-ng/commit/b9c80ab461949e1600c2277b7200864fe679c0f0))

- Revenir a un job release simple sans semantic-release (version depuis pyproject.toml + PYPI_TOKEN)
  ([`8f287ea`](https://github.com/dorel14/libembedding-ng/commit/8f287eaf0c4c94986215f508126a649c430d1967))

- Revenir au workflow release simple qui marche + bump version 1.0.1
  ([`752adda`](https://github.com/dorel14/libembedding-ng/commit/752addaa3ebb5131334d8ddde112d1cd403d6609))

- Semantic-release 9.4.0 avec pydantic v1 + PYPI_TOKEN pour publication
  ([`ce93a23`](https://github.com/dorel14/libembedding-ng/commit/ce93a23105932eb6f2e3ee46355f0b3f0f6e6aed))

- Utiliser latest semantic-release pour compat pydantic v2
  ([`7ab04bd`](https://github.com/dorel14/libembedding-ng/commit/7ab04bd2eda2560f3d61150916d26aae746d0a4c))


## v1.0.0 (2026-08-25)

### Continuous Integration

- Build_command doit etre une chaine, utiliser un no-op
  ([`efaa9e7`](https://github.com/dorel14/libembedding-ng/commit/efaa9e7032f10f9029c6629dd87a0664c49ddf17))

- Desactiver le build dans semantic-release (wheels rebuilt separement)
  ([`bd7c364`](https://github.com/dorel14/libembedding-ng/commit/bd7c364d580be0a91ada71ca51733c497ffb57b7))

- Revenir a semantic-release avec PYPI_TOKEN et rebuild des wheels apres le bump de version
  ([`eb0ac57`](https://github.com/dorel14/libembedding-ng/commit/eb0ac57b42a18f93ecf813b9ab7dd9d2027012fc))


## v0.1.0 (2026-08-25)

- Initial Release
