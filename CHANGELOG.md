
# CHANGELOG
All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). See the [CONTRIBUTING guide](./CONTRIBUTING.md#Changelog) for instructions on how to add changelog entries.

## [Unreleased 3.10](https://github.com/opensearch-project/k-NN/compare/main...HEAD)
### Features
* Support knn queries on native engine fields inside percolator queries by scoring the percolated document with exact search [#3556](https://github.com/opensearch-project/k-NN/pull/3556)
* Add SQ 2-bit and 4-bit for half_float [#3603](https://github.com/opensearch-project/k-NN/pull/3603)
* Validate the remote index build artifact extension against the destination engine's extension instead of hardcoding Faiss, so non-Faiss engines (e.g. cuVS) are not rejected [#3662](https://github.com/opensearch-project/k-NN/pull/3662)
* Add bulk SIMD scoring for SQ 2-bit and 4-bit HNSW search with runtime-dispatched kernels [#3669](https://github.com/opensearch-project/k-NN/pull/3669)
* Add support for reading the full-precision vector data with Direct I/O [#3701](https://github.com/opensearch-project/k-NN/pull/3701)
* Support multi-layer CAGRA HNSW graphs (`base_level_only=false`) in memory-optimized search, and fix an off-by-one in `numLevels` that skipped the top level of Faiss HNSW graphs [#3675](https://github.com/opensearch-project/k-NN/issues/3675)
* Read prefetched ranges of Direct I/O vector data on a new read pool [#3730](https://github.com/opensearch-project/k-NN/pull/3730)

### Maintenance
* Establish a separate Mend dependency baseline for the 2.19 maintenance branch [#3665](https://github.com/opensearch-project/k-NN/pull/3665).
* Fixed build issues happening due to Lucene 10.5.2 upgrade [#3631](https://github.com/opensearch-project/k-NN/pull/3631)
* Use clustered test vectors and the api-snapshot builder image so remote index build ITs pass on cuVS 26.08 [#3627](https://github.com/opensearch-project/k-NN/pull/3627)
* Use lucene's new interface for RANDOM readadvice on HNSW search [#3676](https://github.com/opensearch-project/k-NN/pull/3676)
* Add integ test that restores the model index onto a new cluster [#3646](https://github.com/opensearch-project/k-NN/pull/3646)

### Infrastructure
* Upgrade JaCoCo to 0.8.16 across projects to use ASM 9.11.1 [#3666](https://github.com/opensearch-project/k-NN/pull/3666)
* Fix Windows JNI build with CMake 4.5.0 by replacing `--parallel` flag with `-- -j` in `buildJniLib` task [#3713](https://github.com/opensearch-project/k-NN/pull/3713)

### Bug Fixes
* Back off on throttled remote build status polls instead of failing the build [#3737](https://github.com/opensearch-project/k-NN/pull/3737)
* Re-apply the AVX512 SPR FP16 bulk similarity chunked prefetch from #3341, lost in #3190 [#3732](https://github.com/opensearch-project/k-NN/pull/3732)
* Fix native scoring reading vectors from the wrong address when a field's vector data spans more than one mmap chunk [#3728](https://github.com/opensearch-project/k-NN/pull/3728)
* Fix memory-optimized search losing the exhausted search budget signal when ANN returns no hits [#3709](https://github.com/opensearch-project/k-NN/pull/3709)
* Stop printing "JNIEnv not found" to stderr from Faiss OpenMP worker threads during native index builds [#3708](https://github.com/opensearch-project/k-NN/pull/3708)
* Fix NullPointerException in nested exact search when a segment has no vector scorer [#3703](https://github.com/opensearch-project/k-NN/pull/3703)
* Raise `ef_search` to at least `k` for Faiss HNSW queries when memory-optimized search is off, so queries with `k` larger than `ef_search` no longer explore only `ef_search` candidates [#3705](https://github.com/opensearch-project/k-NN/issues/3705)
* Fix model ids that can't be deleted or trained again after restoring a model index snapshot taken while models were being trained or deleted [#3664](https://github.com/opensearch-project/k-NN/pull/3664)
* Fix SIGSEGV in Faiss SQ HNSW build caused by 32-bit offset overflow for segments over 2 GiB of quantized vectors [#3653](https://github.com/opensearch-project/k-NN/pull/3653)
* Align field visibility across k-NN search paths.
* Rethrow merge abort during native index write so aborted merges no longer fail the shard engine [#3651](https://github.com/opensearch-project/k-NN/pull/3651)
* Fix `explain` failing with a NullPointerException for Lucene engine queries that use `rescore` or `expand_nested_docs`, and explain those scores as an Exact search [#3641](https://github.com/opensearch-project/k-NN/pull/3641)
* Fix double free of off-heap vectors when a native index build fails [#3621](https://github.com/opensearch-project/k-NN/pull/3621)
* Honor query cancellation and timeout in memory-optimized search [#3620](https://github.com/opensearch-project/k-NN/pull/3620)
* Fix derived source returning another document's nested vectors when a parent has more nested docs than the first child lookup window [#3624](https://github.com/opensearch-project/k-NN/pull/3624)
* Return model not found instead of the internal model index when getting a model before any model is trained [#3598](https://github.com/opensearch-project/k-NN/pull/3598)
* Support rescoring with `expand_nested_docs` on the Lucene engine, so the final reduction to k counts parent documents instead of child documents [#3579](https://github.com/opensearch-project/k-NN/pull/3579)
* Reject the deprecated nmslib engine for new indices when it is set with the top-level `engine` mapping parameter and no `method` block [#3734](https://github.com/opensearch-project/k-NN/issues/3734)

### Refactoring
* Make the bulk SIMD kernels format aware: the FP16, BF16 and SQ kernels take the storage format (where a vector's values and correction factors live) as a compile-time parameter instead of hard-coding the Lucene layout, and the Java/JNI similarity function type carries an explicit wire value [#3645](https://github.com/opensearch-project/k-NN/pull/3645)

### Enhancements
* Send `project_link_to_base_layer` to the remote vector index build service, so graphs of well-separated clusters are connected. Set `knn.remote_index_build.project_link_to_base_layer.enabled` to `false` to turn it off [#3741](https://github.com/opensearch-project/k-NN/pull/3741)
* Cache the `knn.feature.prefetch.enabled` feature flag and update it on cluster setting changes, instead of looking up cluster settings on every bulk score call [#3720](https://github.com/opensearch-project/k-NN/pull/3720)
* Inline and prefetch SQ 2-bit and 4-bit native bulk scoring [#3727](https://github.com/opensearch-project/k-NN/pull/3727)
* Score the vectors stored in the FAISS file (for example FP16 codes with native SIMD) in exact search with memory-optimized search, instead of reading the full precision flat vectors [#3723](https://github.com/opensearch-project/k-NN/pull/3723)
* Add AVX-512 kernels for SQ 2-bit and 4-bit distance computation during indexing [#3667](https://github.com/opensearch-project/k-NN/pull/3667)
* Add SIMD kernels for SQ 2-bit and 4-bit distance computation during indexing [#3655](https://github.com/opensearch-project/k-NN/pull/3655)
* Score ADC queries from a precomputed per-query table instead of a per-dimension loop [#3633](https://github.com/opensearch-project/k-NN/pull/3633)
* Use a dedicated 1-bit SQ distance computer to restore 1-bit indexing performance [#3652](https://github.com/opensearch-project/k-NN/pull/3652)
* Set the CMAKE_BUILD_TYPE to Release to ensure that all targets get build with optimized code [#3622](https://github.com/opensearch-project/k-NN/pull/3622)
* Avoid FP16 -> FP32 -> FP16 round trip when merging `half_float` segments [#3610](https://github.com/opensearch-project/k-NN/pull/3610)
* Report `exact_search` timings in the Profile API for nested k-NN queries with `expand_nested_docs` on the Lucene engine [#3579](https://github.com/opensearch-project/k-NN/pull/3579)
* Remove synchronized keyword from KNNSettings class during Instance creation and made instance creation final [#3630](https://github.com/opensearch-project/k-NN/pull/3630)
* Send `half_float` vectors to the remote vector index build service as fp16 instead of fp32 [#3608](https://github.com/opensearch-project/k-NN/pull/3608)
* Report warmup skip status and per-index skipped fields in the warmup API response [#3592](https://github.com/opensearch-project/k-NN/pull/3592)
