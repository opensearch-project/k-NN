/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.plugin.transport;

import org.apache.lucene.search.join.ScoreMode;
import org.opensearch.action.search.SearchRequest;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.unit.TimeValue;
import org.opensearch.common.xcontent.json.JsonXContent;
import org.opensearch.core.ParseField;
import org.opensearch.core.xcontent.DeprecationHandler;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.index.query.BoolQueryBuilder;
import org.opensearch.index.query.ConstantScoreQueryBuilder;
import org.opensearch.index.query.DisMaxQueryBuilder;
import org.opensearch.index.query.GeoShapeQueryBuilder;
import org.opensearch.index.query.MoreLikeThisQueryBuilder;
import org.opensearch.index.query.QueryBuilder;
import org.opensearch.index.query.QueryBuilders;
import org.opensearch.index.query.TemplateQueryBuilder;
import org.opensearch.index.query.TermQueryBuilder;
import org.opensearch.index.query.TermsQueryBuilder;
import org.opensearch.index.query.WrapperQueryBuilder;
import org.opensearch.indices.TermsLookup;
import org.opensearch.script.Script;
import org.opensearch.search.SearchModule;
import org.opensearch.search.aggregations.AggregationBuilders;
import org.opensearch.search.builder.PointInTimeBuilder;
import org.opensearch.search.builder.SearchSourceBuilder;
import org.opensearch.search.fetch.subphase.highlight.HighlightBuilder;
import org.opensearch.search.sort.NestedSortBuilder;
import org.opensearch.search.sort.ScriptSortBuilder;
import org.opensearch.search.sort.SortBuilders;
import org.opensearch.search.sort.SortOrder;
import org.opensearch.test.OpenSearchTestCase;

import java.io.IOException;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import static org.opensearch.knn.plugin.transport.ModelSearchCheck.refusedPart;

/** Tests the allowlist that the model search applies to a caller's search request. */
public class ModelSearchCheckTests extends OpenSearchTestCase {

    private static TermsQueryBuilder lookup() {
        return new TermsQueryBuilder("state", new TermsLookup("other", "1", "vals"));
    }

    private static SearchSourceBuilder query(QueryBuilder query) {
        return new SearchSourceBuilder().query(query);
    }

    private static SearchSourceBuilder parse(String json) throws IOException {
        NamedXContentRegistry registry = new NamedXContentRegistry(new SearchModule(Settings.EMPTY, List.of()).getNamedXContents());
        try (
            XContentParser parser = JsonXContent.jsonXContent.createParser(registry, DeprecationHandler.THROW_UNSUPPORTED_OPERATION, json)
        ) {
            return SearchSourceBuilder.fromXContent(parser);
        }
    }

    /** No source and an empty source are accepted. */
    public void testAnEmptySourceIsAccepted() {
        assertTrue(refusedPart(new SearchRequest()).isEmpty());
        assertTrue(refusedPart(new SearchRequest().source(new SearchSourceBuilder())).isEmpty());
    }

    /** The bodies that the model search docs and tests send are accepted. */
    public void testTheDocumentedBodiesAreAccepted() throws IOException {
        for (String json : new String[] {
            "{\"query\":{\"match_all\":{}}}",
            "{\"_source\":false,\"query\":{\"match_all\":{}}}",
            "{\"_source\":{\"excludes\":[\"model_blob\"]},\"query\":{\"match_all\":{}}}",
            "{\"size\":10,\"from\":0,\"query\":{\"term\":{\"state\":\"created\"}},\"sort\":[{\"timestamp\":{\"order\":\"desc\"}}]}" }) {
            assertTrue(json, refusedPart(new SearchRequest().source(parse(json))).isEmpty());
        }
    }

    /** Every accepted source field set at once is accepted. */
    public void testEveryAcceptedFieldIsAccepted() {
        SearchSourceBuilder source = new SearchSourceBuilder().query(
            QueryBuilders.boolQuery().must(QueryBuilders.termQuery("state", "created")).filter(QueryBuilders.existsQuery("engine"))
        )
            .from(10)
            .size(10)
            .sort(SortBuilders.fieldSort("timestamp").order(SortOrder.DESC))
            .sort(SortBuilders.scoreSort())
            .fetchSource(null, new String[] { "model_blob" })
            .trackTotalHitsUpTo(1000)
            .timeout(TimeValue.timeValueSeconds(5));
        assertTrue(refusedPart(source).isEmpty());
    }

    /** Each accepted query type is accepted, alone and inside bool, constant_score and dis_max. */
    public void testEachAcceptedQueryTypeIsAccepted() {
        QueryBuilder[] accepted = {
            QueryBuilders.matchAllQuery(),
            QueryBuilders.matchQuery("f", "v"),
            QueryBuilders.matchPhraseQuery("f", "v"),
            QueryBuilders.matchPhrasePrefixQuery("f", "v"),
            QueryBuilders.multiMatchQuery("v", "f", "g"),
            QueryBuilders.termQuery("f", "v"),
            QueryBuilders.termsQuery("f", "a", "b"),
            QueryBuilders.rangeQuery("f").gte(1),
            QueryBuilders.existsQuery("f"),
            QueryBuilders.idsQuery().addIds("1"),
            QueryBuilders.prefixQuery("f", "v"),
            QueryBuilders.wildcardQuery("f", "v*"),
            QueryBuilders.queryStringQuery("f:v"),
            QueryBuilders.simpleQueryStringQuery("v") };
        for (QueryBuilder query : accepted) {
            assertTrue(query.getName(), refusedPart(query(query)).isEmpty());
            assertTrue(query.getName(), refusedPart(query(QueryBuilders.boolQuery().filter(query))).isEmpty());
            assertTrue(query.getName(), refusedPart(query(new ConstantScoreQueryBuilder(query))).isEmpty());
            assertTrue(query.getName(), refusedPart(query(new DisMaxQueryBuilder().add(query))).isEmpty());
        }
    }

    /** A terms lookup is refused, also nested in every clause of bool and in constant_score and dis_max. */
    public void testATermsLookupIsRefusedWherever() {
        assertEquals("terms query with a lookup", refusedPart(query(lookup())).orElseThrow());
        BoolQueryBuilder[] bools = {
            QueryBuilders.boolQuery().must(lookup()),
            QueryBuilders.boolQuery().should(lookup()),
            QueryBuilders.boolQuery().mustNot(lookup()),
            QueryBuilders.boolQuery().filter(lookup()),
            QueryBuilders.boolQuery().filter(QueryBuilders.boolQuery().must(QueryBuilders.matchAllQuery()).should(lookup())) };
        for (BoolQueryBuilder bool : bools) {
            assertTrue(bool.toString(), refusedPart(query(bool)).isPresent());
        }
        assertTrue(refusedPart(query(new ConstantScoreQueryBuilder(lookup()))).isPresent());
        assertTrue(refusedPart(query(new DisMaxQueryBuilder().add(QueryBuilders.matchAllQuery()).add(lookup()))).isPresent());
    }

    /** Query types outside the list are refused by name, including ones that read another index or are rewritten. */
    public void testOtherQueryTypesAreRefused() {
        QueryBuilder[] refused = {
            new MoreLikeThisQueryBuilder(new String[] { "f" }, new String[] { "text" }, null),
            new GeoShapeQueryBuilder("loc", "shape-id").indexedShapeIndex("other"),
            new WrapperQueryBuilder("{\"match_all\":{}}"),
            new TemplateQueryBuilder(Map.of("match_all", Map.of())),
            QueryBuilders.nestedQuery("p", QueryBuilders.matchAllQuery(), ScoreMode.None),
            QueryBuilders.functionScoreQuery(QueryBuilders.matchAllQuery()),
            QueryBuilders.scriptQuery(new Script("true")),
            QueryBuilders.fuzzyQuery("f", "v"),
            QueryBuilders.regexpQuery("f", "v.*") };
        for (QueryBuilder query : refused) {
            assertEquals("query [" + query.getName() + "]", refusedPart(query(query)).orElseThrow());
            assertTrue(query.getName(), refusedPart(query(QueryBuilders.boolQuery().must(query))).isPresent());
        }
    }

    /** A subclass of an accepted query type, as a plugin could register, is refused. */
    public void testASubclassOfAnAcceptedQueryIsRefused() {
        TermQueryBuilder subclass = new TermQueryBuilder("f", "v") {
        };
        assertTrue(refusedPart(query(subclass)).isPresent());
    }

    /** Each source field outside the allowlist is refused by name. */
    public void testOtherSourceFieldsAreRefused() {
        Map<String, SearchSourceBuilder> refused = new LinkedHashMap<>();
        refused.put("aggregations", new SearchSourceBuilder().aggregation(AggregationBuilders.terms("t").field("f")));
        refused.put("post_filter", new SearchSourceBuilder().postFilter(lookup()));
        refused.put("highlight", new SearchSourceBuilder().highlighter(new HighlightBuilder().field("f")));
        refused.put("script_fields", new SearchSourceBuilder().scriptField("s", new Script("1")));
        refused.put("pit", new SearchSourceBuilder().pointInTimeBuilder(new PointInTimeBuilder("id")));
        refused.put("search_pipeline", new SearchSourceBuilder().searchPipelineSource(Map.of("request_processors", List.of())));
        refused.put("docvalue_fields", new SearchSourceBuilder().docValueField("f"));
        refused.put("stored_fields", new SearchSourceBuilder().storedField("f"));
        refused.put("explain", new SearchSourceBuilder().explain(true));
        refused.put("profile", new SearchSourceBuilder().profile(true));
        refused.forEach((field, source) -> assertEquals(field, "source field [" + field + "]", refusedPart(source).orElse("accepted")));
    }

    /** A script sort and a nested sort, which carries a filter query, are refused. */
    public void testScriptAndNestedSortsAreRefused() {
        SearchSourceBuilder script = new SearchSourceBuilder().sort(
            SortBuilders.scriptSort(new Script("1"), ScriptSortBuilder.ScriptSortType.NUMBER)
        );
        assertEquals("sort [_script]", refusedPart(script).orElseThrow());
        SearchSourceBuilder nested = new SearchSourceBuilder().sort(
            SortBuilders.fieldSort("p.f").setNestedSort(new NestedSortBuilder("p").setFilter(lookup()))
        );
        assertEquals("sort [field_sort]", refusedPart(nested).orElseThrow());
    }

    /** A named search pipeline and a scroll on the request are refused. */
    public void testAPipelineAndAScrollOnTheRequestAreRefused() {
        assertEquals("search pipeline [p]", refusedPart(new SearchRequest().pipeline("p")).orElseThrow());
        assertEquals("scroll", refusedPart(new SearchRequest().scroll(TimeValue.timeValueMinutes(1))).orElseThrow());
    }

    /**
     * Pins the keys that the search source declares. The check reads the serialized source, so an option added by a
     * core upgrade fails here and is reviewed for whether {@code toXContent} writes it.
     */
    public void testTheSourceKeysAreTheReviewedOnes() throws IllegalAccessException {
        Set<String> keys = new TreeSet<>();
        for (Field field : SearchSourceBuilder.class.getFields()) {
            if (Modifier.isStatic(field.getModifiers()) && field.getType() == ParseField.class) {
                keys.add(((ParseField) field.get(null)).getPreferredName());
            }
        }
        assertEquals(
            new TreeSet<>(
                List.of(
                    "_source",
                    "aggregations",
                    "aggs",
                    "collapse",
                    "derived",
                    "docvalue_fields",
                    "explain",
                    "ext",
                    "fields",
                    "from",
                    "highlight",
                    "ignore_failure",
                    "include_named_queries_score",
                    "indices_boost",
                    "min_score",
                    "pit",
                    "post_filter",
                    "profile",
                    "query",
                    "rescore",
                    "script",
                    "script_fields",
                    "search_after",
                    "search_pipeline",
                    "seq_no_primary_term",
                    "size",
                    "slice",
                    "sort",
                    "stats",
                    "stored_fields",
                    "suggest",
                    "terminate_after",
                    "timeout",
                    "track_scores",
                    "track_total_hits",
                    "verbose_pipeline",
                    "version"
                )
            ),
            keys
        );
    }
}
