
# CHANGELOG
All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). See the [CONTRIBUTING guide](./CONTRIBUTING.md#Changelog) for instructions on how to add changelog entries.

## [Unreleased 3.11](https://github.com/opensearch-project/k-NN/compare/main...HEAD)
### Features
* Validate the remote index build artifact extension against the destination engine's extension instead of hardcoding Faiss, so non-Faiss engines (e.g. cuVS) are not rejected [#3662](https://github.com/opensearch-project/k-NN/pull/3662)
* Add bulk SIMD scoring for SQ 2-bit and 4-bit HNSW search with runtime-dispatched kernels [#3669](https://github.com/opensearch-project/k-NN/pull/3669)
* Add support for reading the full-precision vector data with Direct I/O [#3701](https://github.com/opensearch-project/k-NN/pull/3701)
* Support multi-layer CAGRA HNSW graphs (`base_level_only=false`) in memory-optimized search, and fix an off-by-one in `numLevels` that skipped the top level of Faiss HNSW graphs [#3675](https://github.com/opensearch-project/k-NN/issues/3675)
* Add `knn.search.exclude_vectors_from_source.enabled` cluster setting as a kill switch for the default `knn_vector` `_source` excludes [#3729](https://github.com/opensearch-project/k-NN/pull/3729)
* Read prefetched ranges of Direct I/O vector data on a new read pool [#3730](https://github.com/opensearch-project/k-NN/pull/3730)
* Add a node setting to read fewer bytes of Direct I/O vector data [#3749](https://github.com/opensearch-project/k-NN/issues/3749)
* Use memory-optimized search for eligible Faiss fields on warm indices (`index.warm: true`), so warm shards read only the graph blocks a search touches instead of loading the whole graph into native memory [#3750](https://github.com/opensearch-project/k-NN/pull/3750)

### Maintenance
* Establish a separate Mend dependency baseline for the 2.19 maintenance branch [#3665](https://github.com/opensearch-project/k-NN/pull/3665).
* Use lucene's new interface for RANDOM readadvice on HNSW search [#3676](https://github.com/opensearch-project/k-NN/pull/3676)
* Add integ test that restores the model index onto a new cluster [#3646](https://github.com/opensearch-project/k-NN/pull/3646)

### Infrastructure
* Upgrade JaCoCo to 0.8.16 across projects to use ASM 9.11.1 [#3666](https://github.com/opensearch-project/k-NN/pull/3666)
* Fix Windows JNI build with CMake 4.5.0 by replacing `--parallel` flag with `-- -j` in `buildJniLib` task [#3713](https://github.com/opensearch-project/k-NN/pull/3713)

### Bug Fixes
* Poll the merge abort callback inside the Faiss binary HNSW graph build so aborting a merge on a BQ or 1/2/4-bit SQ index no longer runs the build to completion [#3767](https://github.com/opensearch-project/k-NN/issues/3767)
* Reject `rescore` on byte vector fields with a validation error instead of failing with a `NullPointerException` on the Lucene engine [#3672](https://github.com/opensearch-project/k-NN/pull/3672)
* Fix the default confidence interval of the 7-bit Lucene scalar quantizer: k-NN's copy of the writer computed `1 - log2(d)/100` (0.904 for 768 dimensions) instead of Lucene's `1 - 1/(d + 1)` (0.9987), which clipped vector components and cost recall [#3766](https://github.com/opensearch-project/k-NN/pull/3766)
* Back off on throttled remote build status polls instead of failing the build [#3737](https://github.com/opensearch-project/k-NN/pull/3737)
* Re-apply the AVX512 SPR FP16 bulk similarity chunked prefetch from #3341, lost in #3190 [#3732](https://github.com/opensearch-project/k-NN/pull/3732)
* Fix native scoring reading vectors from the wrong address when a field's vector data spans more than one mmap chunk [#3728](https://github.com/opensearch-project/k-NN/pull/3728)
* Fix memory-optimized search losing the exhausted search budget signal when ANN returns no hits [#3709](https://github.com/opensearch-project/k-NN/pull/3709)
* Honor the mapping's `method.parameters.ef_search` in memory-optimized search when the query sets none, ahead of `index.knn.algo_param.ef_search` [#3770](https://github.com/opensearch-project/k-NN/pull/3770)
* Stop printing "JNIEnv not found" to stderr from Faiss OpenMP worker threads during native index builds [#3708](https://github.com/opensearch-project/k-NN/pull/3708)
* Fix NullPointerException in nested exact search when a segment has no vector scorer [#3703](https://github.com/opensearch-project/k-NN/pull/3703)
* Raise `ef_search` to at least `k` for Faiss HNSW queries when memory-optimized search is off, so queries with `k` larger than `ef_search` no longer explore only `ef_search` candidates [#3705](https://github.com/opensearch-project/k-NN/issues/3705)
* Fix model ids that can't be deleted or trained again after restoring a model index snapshot taken while models were being trained or deleted [#3664](https://github.com/opensearch-project/k-NN/pull/3664)
* Reject the deprecated nmslib engine for new indices when it is set with the top-level `engine` mapping parameter and no `method` block [#3734](https://github.com/opensearch-project/k-NN/issues/3734)
* Load pre-2.17 non-k-NN indices with a non-float `knn_vector` field and no method by routing them to the flat (doc-values only) mapper instead of the legacy NMSLIB hnsw path [#3643](https://github.com/opensearch-project/k-NN/issues/3643)
* Return a non-matching explanation from `KNNWeight.explain()` for documents that are not nearest neighbors [#3480](https://github.com/opensearch-project/k-NN/pull/3480)
* Fix derived source returning a placeholder instead of the vector when `_source` includes or excludes a parent object of a `knn_vector` field [#3640](https://github.com/opensearch-project/k-NN/pull/3640)

### Refactoring

### Enhancements
* Cache the `knn.feature.prefetch.enabled` feature flag and update it on cluster setting changes, instead of looking up cluster settings on every bulk score call [#3720](https://github.com/opensearch-project/k-NN/pull/3720)
* Inline and prefetch SQ 2-bit and 4-bit native bulk scoring [#3727](https://github.com/opensearch-project/k-NN/pull/3727)
* Score the vectors stored in the FAISS file (for example FP16 codes with native SIMD) in exact search with memory-optimized search, instead of reading the full precision flat vectors [#3723](https://github.com/opensearch-project/k-NN/pull/3723)
* Add AVX-512 kernels for SQ 2-bit and 4-bit distance computation during indexing [#3667](https://github.com/opensearch-project/k-NN/pull/3667)
* Report warmup skip status and per-index skipped fields in the warmup API response [#3592](https://github.com/opensearch-project/k-NN/pull/3592)
