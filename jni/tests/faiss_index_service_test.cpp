/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The OpenSearch Contributors require contributions made to
 * this file be licensed under the Apache-2.0 license or a
 * compatible open source license.
 *
 * Modifications Copyright OpenSearch Contributors. See
 * GitHub history for details.
 */


#include "faiss_index_service.h"
#include "faiss/IndexBinaryHNSW.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/impl/FaissException.h"
#include "mocks/faiss_methods_mock.h"
#include "mocks/faiss_index_mock.h"
#include "test_util.h"
#include <vector>
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "commons.h"

using ::testing::NiceMock;
using ::testing::Return;
using ::testing::_;

TEST(CreateIndexTest, BasicAssertions) {
    // Define the data
    faiss::idx_t numIds = 200;
    std::vector<int64_t> ids;
    std::vector<float> vectors;
    int dim = 2;
    vectors.reserve(dim * numIds);
    for (int64_t i = 0; i < numIds; ++i) {
        ids.push_back(i);
        for (int j = 0; j < dim; ++j) {
            vectors.push_back(test_util::RandomFloat(-500.0, 500.0));
        }
    }

    std::string indexPath = test_util::RandomString(10, "tmp/", ".faiss");
    faiss::FileIOWriter fileIOWriter {indexPath.c_str()};
    faiss::MetricType metricType = faiss::METRIC_L2;
    std::string indexDescription = "HNSW32,Flat";
    int threadCount = 1;
    std::unordered_map<std::string, jobject> parametersMap;

    // Set up jni
    JNIEnv *jniEnv = nullptr;
    NiceMock<test_util::MockJNIUtil> mockJNIUtil;

    // Setup faiss method mock
    // This object is handled by unique_ptr inside indexService.createIndex()
    MockIndex* index = new MockIndex();
    EXPECT_CALL(*index, add(numIds, vectors.data()))
        .Times(1);
    // This object is handled by unique_ptr inside indexService.createIndex()
    faiss::IndexIDMap* indexIdMap = new faiss::IndexIDMap(index);
    std::unique_ptr<MockFaissMethods> mockFaissMethods(new MockFaissMethods());
    EXPECT_CALL(*mockFaissMethods, indexFactory(dim, ::testing::StrEq(indexDescription.c_str()), metricType))
        .WillOnce(Return(index));
    EXPECT_CALL(*mockFaissMethods, indexIdMap(index))
        .WillOnce(Return(indexIdMap));
    EXPECT_CALL(*mockFaissMethods, writeIndex(indexIdMap, ::testing::Eq(&fileIOWriter)))
        .Times(1);

    // Create the index
    knn_jni::faiss_wrapper::IndexService indexService(std::move(mockFaissMethods));
    long indexAddress = indexService.initIndex(&mockJNIUtil, jniEnv, metricType, indexDescription, dim, numIds, threadCount, parametersMap);
    indexService.insertToIndex(dim, numIds, threadCount, (int64_t) &vectors, ids, indexAddress);
    indexService.writeIndex(&fileIOWriter, indexAddress, false);
}

TEST(CreateBinaryIndexTest, BasicAssertions) {
    // Define the data
    faiss::idx_t numIds = 200;
    std::vector<faiss::idx_t> ids;
    std::vector<uint8_t> vectors;
    int dim = 128;
    vectors.reserve(numIds);
    for (int64_t i = 0; i < numIds; ++i) {
        ids.push_back(i);
        for (int j = 0; j < dim / 8; ++j) {
            vectors.push_back(test_util::RandomInt(0, 255));
        }
    }

    std::string indexPath = test_util::RandomString(10, "tmp/", ".faiss");
    faiss::FileIOWriter fileIOWriter {indexPath.c_str()};
    faiss::MetricType metricType = faiss::METRIC_L2;
    std::string indexDescription = "BHNSW32";
    int threadCount = 1;
    std::unordered_map<std::string, jobject> parametersMap;

    // Set up jni
    JNIEnv *jniEnv = nullptr;
    NiceMock<test_util::MockJNIUtil> mockJNIUtil;

    // Setup faiss method mock
    // This object is handled by unique_ptr inside indexService.createIndex()
    MockIndexBinary* index = new MockIndexBinary();
    EXPECT_CALL(*index, add(numIds, vectors.data()))
        .Times(1);
    // This object is handled by unique_ptr inside indexService.createIndex()
    faiss::IndexBinaryIDMap* indexIdMap = new faiss::IndexBinaryIDMap(index);
    std::unique_ptr<MockFaissMethods> mockFaissMethods(new MockFaissMethods());
    EXPECT_CALL(*mockFaissMethods, indexBinaryFactory(dim, ::testing::StrEq(indexDescription.c_str())))
        .WillOnce(Return(index));
    EXPECT_CALL(*mockFaissMethods, indexBinaryIdMap(index))
        .WillOnce(Return(indexIdMap));
    EXPECT_CALL(*mockFaissMethods, writeIndexBinary(indexIdMap, ::testing::Eq(&fileIOWriter), false))
        .Times(1);

    // Create the index
    knn_jni::faiss_wrapper::BinaryIndexService indexService(std::move(mockFaissMethods));
    long indexAddress = indexService.initIndex(&mockJNIUtil, jniEnv, metricType, indexDescription, dim, numIds, threadCount, parametersMap);
    indexService.insertToIndex(dim, numIds, threadCount, (int64_t) &vectors, ids, indexAddress);
    indexService.writeIndex(&fileIOWriter, indexAddress, false);
}

namespace {
// Stands in for OpenSearchMergeInterruptCallback once Lucene has aborted the merge.
struct AlwaysInterrupt : faiss::InterruptCallback {
    bool want_interrupt() override { return true; }
};

std::vector<uint8_t> randomBinaryVectors(faiss::idx_t numVectors, int dim) {
    std::vector<uint8_t> vectors;
    vectors.reserve(numVectors * dim / 8);
    for (int64_t i = 0; i < numVectors * dim / 8; ++i) {
        vectors.push_back(test_util::RandomInt(0, 255));
    }
    return vectors;
}
}

// Regression test for https://github.com/opensearch-project/k-NN/issues/3767 (faiss patch 0011).
// IndexBinaryHNSW::add has to poll faiss::InterruptCallback like IndexHNSW::add does, so that an
// aborted merge stops a binary (BQ / 1-, 2-, 4-bit SQ) graph build instead of running it to completion.
TEST(FaissBinaryHnswInterruptTest, BuildStopsWhenInterruptCallbackFires) {
    faiss::idx_t numVectors = 10000;
    int dim = 1024;
    std::vector<uint8_t> vectors = randomBinaryVectors(numVectors, dim);

    faiss::IndexBinaryHNSW index(dim, 16);
    // Same order of magnitude as a production on_disk build; also drives the interrupt poll period.
    index.hnsw.efConstruction = 512;

    faiss::InterruptCallback::instance.reset(new AlwaysInterrupt());
    try {
        index.add(numVectors, vectors.data());
        faiss::InterruptCallback::clear_instance();
        FAIL() << "binary HNSW build ignored the interrupt callback and ran to completion";
    } catch (const faiss::FaissException& e) {
        faiss::InterruptCallback::clear_instance();
        EXPECT_THAT(std::string(e.what()), ::testing::HasSubstr("computation interrupted"));
    }
}

// Without an interrupt the same build must still complete.
TEST(FaissBinaryHnswInterruptTest, BuildCompletesWithoutInterrupt) {
    faiss::idx_t numVectors = 2000;
    int dim = 1024;
    std::vector<uint8_t> vectors = randomBinaryVectors(numVectors, dim);

    faiss::IndexBinaryHNSW index(dim, 16);
    index.hnsw.efConstruction = 512;
    faiss::InterruptCallback::clear_instance();
    index.add(numVectors, vectors.data());
    EXPECT_EQ(index.ntotal, numVectors);
    EXPECT_EQ(index.hnsw.levels.size(), numVectors);
}

TEST(CreateByteIndexTest, BasicAssertions) {
    // Define the data
    faiss::idx_t numIds = 200;
    std::vector<faiss::idx_t> ids;
    std::vector<int8_t> vectors;
    int dim = 8;
    vectors.reserve(numIds * dim);
    for (int64_t i = 0; i < numIds; ++i) {
        ids.push_back(i);
        for (int j = 0; j < dim; ++j) {
            vectors.push_back(test_util::RandomInt(-128, 127));
        }
    }

    std::string indexPath = test_util::RandomString(10, "tmp/", ".faiss");
    faiss::FileIOWriter fileIOWriter {indexPath.c_str()};
    faiss::MetricType metricType = faiss::METRIC_L2;
    std::string indexDescription = "HNSW16,SQ8_direct_signed";
    int threadCount = 1;
    std::unordered_map<std::string, jobject> parametersMap;

    // Set up jni
    JNIEnv *jniEnv = nullptr;
    NiceMock<test_util::MockJNIUtil> mockJNIUtil;

    // Setup faiss method mock
    // This object is handled by unique_ptr inside indexService.createIndex()
    MockIndex* index = new MockIndex();
    // This object is handled by unique_ptr inside indexService.createIndex()
    faiss::IndexIDMap* indexIdMap = new faiss::IndexIDMap(index);
    std::unique_ptr<MockFaissMethods> mockFaissMethods(new MockFaissMethods());
    EXPECT_CALL(*mockFaissMethods, indexFactory(dim, ::testing::StrEq(indexDescription.c_str()), metricType))
        .WillOnce(Return(index));
    EXPECT_CALL(*mockFaissMethods, indexIdMap(index))
        .WillOnce(Return(indexIdMap));
    EXPECT_CALL(*mockFaissMethods, writeIndex(indexIdMap, ::testing::Eq(&fileIOWriter)))
        .Times(1);

    // Create the index
    knn_jni::faiss_wrapper::ByteIndexService indexService(std::move(mockFaissMethods));
    long indexAddress = indexService.initIndex(&mockJNIUtil, jniEnv, metricType, indexDescription, dim, numIds, threadCount, parametersMap);
    indexService.insertToIndex(dim, numIds, threadCount, (int64_t) &vectors, ids, indexAddress);
    indexService.writeIndex(&fileIOWriter, indexAddress, false);
}