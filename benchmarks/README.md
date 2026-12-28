# k-NN Microbenchmark Suite

This directory contains the microbenchmark suite of k-NN. It relies on [JMH](https://github.com/openjdk/jmh), and is built
and run the way [OpenSearch's](https://github.com/opensearch-project/OpenSearch/tree/main/benchmarks) is.

## Purpose

Microbenchmarks are intended to spot performance regressions in performance-critical components. To benchmark a
cluster, use the vector search workloads of
[OpenSearch Benchmark](https://github.com/opensearch-project/opensearch-benchmark-workloads/tree/main/vectorsearch). The
tools this directory used to hold are on the
[old-benchmarks branch](https://github.com/opensearch-project/k-NN/tree/old-benchmarks/benchmarks).

## Getting Started

Run `./gradlew -p benchmarks run` from the project root directory. It builds all microbenchmarks, runs them and prints
the results. They run on the runtime JDK, `RUNTIME_JAVA_HOME`, as OpenSearch's do.

## Running Microbenchmarks

Running via an IDE is not supported as the results are meaningless because we have no control over the JVM running the
benchmarks.

To run one benchmark class, such as `DirectIOReadBenchmark`, use `--args`:

```
./gradlew -p benchmarks run --args ' DirectIOReadBenchmark'
```

Everything in the `'` gets sent on the command line to JMH. The leading ` ` inside the `'`s is important. Without it
parameters are sometimes sent to gradle. `--args ' -h'` lists JMH's options, such as `-p` to set a parameter and `-prof`
to add a profiler.

## Adding Microbenchmarks

Follow [OpenSearch's guide](https://github.com/opensearch-project/OpenSearch/tree/main/benchmarks#adding-microbenchmarks):
end the class name with `Benchmark` and annotate the methods JMH runs with `@Benchmark`. Keep each benchmark in one
class, with its state in nested `@State` classes. Put the class in the package of the code it measures, so it can use
package-private code.

A test under `src/test` can check that a benchmark returns correct results. `./gradlew -p benchmarks test` runs the
tests, and `./gradlew build` runs them too.

## Tips and Best Practices

See [OpenSearch's tips](https://github.com/opensearch-project/OpenSearch/tree/main/benchmarks#tips-and-best-practices).
