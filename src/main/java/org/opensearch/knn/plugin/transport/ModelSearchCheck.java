/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.plugin.transport;

import org.opensearch.action.search.SearchRequest;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.common.xcontent.XContentHelper;
import org.opensearch.core.common.bytes.BytesReference;
import org.opensearch.core.xcontent.MediaTypeRegistry;
import org.opensearch.core.xcontent.ToXContent;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.index.query.BoolQueryBuilder;
import org.opensearch.index.query.ConstantScoreQueryBuilder;
import org.opensearch.index.query.DisMaxQueryBuilder;
import org.opensearch.index.query.ExistsQueryBuilder;
import org.opensearch.index.query.IdsQueryBuilder;
import org.opensearch.index.query.MatchAllQueryBuilder;
import org.opensearch.index.query.MatchNoneQueryBuilder;
import org.opensearch.index.query.MatchPhrasePrefixQueryBuilder;
import org.opensearch.index.query.MatchPhraseQueryBuilder;
import org.opensearch.index.query.MatchQueryBuilder;
import org.opensearch.index.query.MultiMatchQueryBuilder;
import org.opensearch.index.query.PrefixQueryBuilder;
import org.opensearch.index.query.QueryBuilder;
import org.opensearch.index.query.QueryStringQueryBuilder;
import org.opensearch.index.query.RangeQueryBuilder;
import org.opensearch.index.query.SimpleQueryStringBuilder;
import org.opensearch.index.query.TermQueryBuilder;
import org.opensearch.index.query.TermsQueryBuilder;
import org.opensearch.index.query.WildcardQueryBuilder;
import org.opensearch.search.builder.SearchSourceBuilder;
import org.opensearch.search.sort.FieldSortBuilder;
import org.opensearch.search.sort.ScoreSortBuilder;
import org.opensearch.search.sort.SortBuilder;

import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeSet;

/**
 * Accepts only the parts of a model search that a search over model metadata needs, and names the first part it
 * refuses. The model index is a system index that the plugin reads with its own permissions, so an allowlist keeps
 * queries that read other indices, new query types and search pipelines from running with those permissions.
 */
public final class ModelSearchCheck {

    /** Queries without children. Matched by exact class, so a plugin subclass is not accepted. */
    private static final Set<Class<? extends QueryBuilder>> LEAF_QUERIES = Set.of(
        MatchAllQueryBuilder.class,
        MatchNoneQueryBuilder.class,
        MatchQueryBuilder.class,
        MatchPhraseQueryBuilder.class,
        MatchPhrasePrefixQueryBuilder.class,
        MultiMatchQueryBuilder.class,
        TermQueryBuilder.class,
        RangeQueryBuilder.class,
        ExistsQueryBuilder.class,
        IdsQueryBuilder.class,
        PrefixQueryBuilder.class,
        WildcardQueryBuilder.class,
        QueryStringQueryBuilder.class,
        SimpleQueryStringBuilder.class
    );

    /** Top-level source fields the model search accepts, as the source writes them. */
    static final Set<String> ACCEPTED_FIELDS = Set.of("query", "from", "size", "sort", "_source", "track_total_hits", "timeout");

    /** The accepted fields as a sorted, comma-separated list, for messages. */
    public static final String ACCEPTED_FIELDS_TEXT = String.join(", ", new TreeSet<>(ACCEPTED_FIELDS));

    private ModelSearchCheck() {}

    /**
     * Checks a model search request against the allowlist.
     *
     * @param request the caller's search request
     * @return the name of the first refused part, or empty when the whole request is accepted
     */
    public static Optional<String> refusedPart(SearchRequest request) {
        if (request.pipeline() != null) {
            return Optional.of("search pipeline [" + request.pipeline() + "]");
        }
        // A scroll is continued later by a request that does not come through this check.
        if (request.scroll() != null) {
            return Optional.of("scroll");
        }
        return refusedPart(request.source());
    }

    /**
     * Checks a search source against the allowlist.
     *
     * @param source the caller's search source; null is accepted
     * @return the name of the first refused part, or empty when the whole source is accepted
     */
    public static Optional<String> refusedPart(SearchSourceBuilder source) {
        if (source == null) {
            return Optional.empty();
        }
        Optional<String> refusedField = refusedField(source);
        if (refusedField.isPresent()) {
            return refusedField;
        }
        if (source.sorts() != null) {
            for (SortBuilder<?> sort : source.sorts()) {
                if (isAcceptedSort(sort) == false) {
                    return Optional.of("sort [" + sort.getWriteableName() + "]");
                }
            }
        }
        return source.query() == null ? Optional.empty() : refusedQuery(source.query());
    }

    /**
     * Names the first top-level field outside the allowlist. The source is read back from its own XContent, which
     * writes every part that is set, so a field added to the source later is refused until it is reviewed here.
     */
    private static Optional<String> refusedField(SearchSourceBuilder source) {
        Map<String, Object> fields;
        try (XContentBuilder builder = XContentFactory.jsonBuilder()) {
            source.toXContent(builder, ToXContent.EMPTY_PARAMS);
            fields = XContentHelper.convertToMap(BytesReference.bytes(builder), false, MediaTypeRegistry.JSON).v2();
        } catch (IOException | RuntimeException e) {
            return Optional.of("a source that cannot be read back");
        }
        return new TreeSet<>(fields.keySet()).stream()
            .filter(field -> ACCEPTED_FIELDS.contains(field) == false)
            .findFirst()
            .map(field -> "source field [" + field + "]");
    }

    private static boolean isAcceptedSort(SortBuilder<?> sort) {
        if (sort.getClass() == ScoreSortBuilder.class) {
            return true;
        }
        if (sort.getClass() != FieldSortBuilder.class) {
            return false;
        }
        FieldSortBuilder fieldSort = (FieldSortBuilder) sort;
        // A nested sort carries its own filter query.
        @SuppressWarnings("deprecation")
        boolean hasNestedFilter = fieldSort.getNestedFilter() != null || fieldSort.getNestedPath() != null;
        return fieldSort.getNestedSort() == null && hasNestedFilter == false;
    }

    private static Optional<String> refusedQuery(QueryBuilder query) {
        Class<?> type = query.getClass();
        if (LEAF_QUERIES.contains(type)) {
            return Optional.empty();
        }
        if (type == TermsQueryBuilder.class) {
            return ((TermsQueryBuilder) query).termsLookup() == null ? Optional.empty() : Optional.of("terms query with a lookup");
        }
        if (type == BoolQueryBuilder.class) {
            BoolQueryBuilder bool = (BoolQueryBuilder) query;
            return firstRefused(List.of(bool.must(), bool.should(), bool.mustNot(), bool.filter()));
        }
        if (type == ConstantScoreQueryBuilder.class) {
            return refusedQuery(((ConstantScoreQueryBuilder) query).innerQuery());
        }
        if (type == DisMaxQueryBuilder.class) {
            return firstRefused(List.of(((DisMaxQueryBuilder) query).innerQueries()));
        }
        return Optional.of("query [" + query.getName() + "]");
    }

    private static Optional<String> firstRefused(List<List<QueryBuilder>> clauseLists) {
        for (List<QueryBuilder> clauses : clauseLists) {
            for (QueryBuilder clause : clauses) {
                Optional<String> refused = refusedQuery(clause);
                if (refused.isPresent()) {
                    return refused;
                }
            }
        }
        return Optional.empty();
    }
}
