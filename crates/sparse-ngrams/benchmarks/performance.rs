use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use sparse_ngrams::{
    GramSpelling, NGram, QueryCase, QueryGrams, collect_sparse_grams_deque,
    collect_sparse_grams_folded, collect_sparse_grams_folded_premix, collect_sparse_grams_scan,
    index_fold_bytes, max_sparse_grams,
};

fn bench_collect(c: &mut Criterion) {
    let inputs: Vec<(&str, Vec<u8>)> = vec![
        ("small_11B", b"hello world".to_vec()),
        (
            "medium_900B",
            "the quick brown fox jumps over the lazy dog. "
                .repeat(20)
                .into_bytes(),
        ),
        (
            "large_15KB",
            include_bytes!("fixtures/sample_code.txt").to_vec(),
        ),
        (
            "multilingual_16KB",
            include_str!("fixtures/sample_multilingual.txt")
                .repeat(12)
                .into_bytes(),
        ),
    ];

    let mut group = c.benchmark_group("collect");
    for (name, input) in &inputs {
        let mut buf = vec![NGram::from_bytes(b"xx"); max_sparse_grams(input.len())];
        let mut keys = vec![0u32; max_sparse_grams(input.len())];
        let mut cases = vec![GramSpelling::default(); max_sparse_grams(input.len())];
        group.throughput(Throughput::Bytes(input.len() as u64));

        group.bench_with_input(BenchmarkId::new("deque", name), input, |b, input| {
            b.iter(|| {
                let mut w = 0usize;
                collect_sparse_grams_deque(black_box(input), |gram, _idx| {
                    buf[w] = gram;
                    w += 1;
                });
                w
            })
        });
        group.bench_with_input(BenchmarkId::new("scan", name), input, |b, input| {
            b.iter(|| {
                let mut w = 0usize;
                collect_sparse_grams_scan(black_box(input), |gram, _idx| {
                    buf[w] = gram;
                    w += 1;
                });
                w
            })
        });
        // Folding into a copy first, then the plain extraction (no case information).
        group.bench_with_input(
            BenchmarkId::new("fold_then_deque", name),
            input,
            |b, input| {
                b.iter(|| {
                    let mut w = 0usize;
                    let folded = index_fold_bytes(black_box(input));
                    collect_sparse_grams_deque(&folded, |gram, _idx| {
                        buf[w] = gram;
                        w += 1;
                    });
                    w
                })
            },
        );
        // The same extraction on the original (not folded) bytes, with the case of every gram.
        group.bench_with_input(BenchmarkId::new("folded", name), input, |b, input| {
            b.iter(|| {
                let mut w = 0usize;
                collect_sparse_grams_folded(black_box(input), |gram, _idx, _end_byte, case| {
                    buf[w] = gram;
                    cases[w] = case;
                    w += 1;
                });
                w
            })
        });
        group.bench_with_input(
            BenchmarkId::new("folded_premix", name),
            input,
            |b, input| {
                b.iter(|| {
                    let mut w = 0usize;
                    collect_sparse_grams_folded_premix(
                        black_box(input),
                        |key, _idx, _end_byte, case| {
                            keys[w] = key;
                            cases[w] = case;
                            w += 1;
                        },
                    );
                    w
                })
            },
        );
    }
    group.finish();
}

/// Feeds identifier-like queries (the whitespace separated words of the fixture) through
/// [`QueryGrams`] one byte at a time and flushes them.
fn bench_query(c: &mut Criterion) {
    let text = include_str!("fixtures/sample_code.txt");
    let queries: Vec<Vec<u8>> = text
        .split_whitespace()
        .filter(|word| word.len() >= 4)
        .map(|word| word.to_ascii_lowercase().into_bytes())
        .collect();
    let bytes: usize = queries.iter().map(Vec::len).sum();

    let mut group = c.benchmark_group("query");
    group.throughput(Throughput::Bytes(bytes as u64));
    group.bench_function("append_flush", |b| {
        b.iter(|| {
            let mut grams = 0usize;
            for query in black_box(&queries) {
                let mut state = QueryGrams::default();
                for &byte in query {
                    state.append_byte(byte, |_, _, _, _| grams += 1);
                }
                state.flush(|_, _, _, _| grams += 1);
            }
            grams
        })
    });
    // The same queries with a case requirement for every byte (alternating lower, upper, free).
    group.bench_function("append_flush_with_case", |b| {
        b.iter(|| {
            let mut grams = 0usize;
            for query in black_box(&queries) {
                let mut state = QueryGrams::default();
                for (at, &byte) in query.iter().enumerate() {
                    let case = [QueryCase::Lower, QueryCase::Upper, QueryCase::Free][at % 3];
                    state.append_byte_with_case(byte, case, |_, _, _, _, case| {
                        grams += usize::from(case.letters != 0)
                    });
                }
                state.flush_with_case(|_, _, _, _, case| grams += usize::from(case.letters != 0));
            }
            grams
        })
    });
    group.finish();
}

criterion_group!(benches, bench_collect, bench_query);
criterion_main!(benches);
