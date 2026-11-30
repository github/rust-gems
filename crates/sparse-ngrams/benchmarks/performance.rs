use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use sparse_ngrams::{
    GramSpelling, NGram, QueryCase, QueryGrams, collect_sparse_grams_deque,
    collect_sparse_grams_folded, collect_sparse_grams_folded_premix, collect_sparse_grams_scan,
    max_sparse_grams,
};

const SENTENCES: &[&str] = &[
    "Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich. STRASSE Straße GRÖẞE",
    "Voix ambiguë d'un cœur qui au zéphyr préfère les jattes de kiwis. ÉCOLE élève",
    "Съешь ещё этих мягких французских булок, да выпей же чаю. ПРИВЕТ МИР привет мир",
    "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία. ΚΑΛΗΜΕΡΑ ΚΟΣΜΕ ΣΊΣΥΦΟΣ σίσυφος",
    "Pójdźże, kiń tę chmurność w głąb flaszy. ŻÓŁĆ GĘŚLĄ JAŹŃ żółć gęślą",
    "Pijamalı hasta yağız şoföre çabucak güvendi. İSTANBUL ıspanak",
    "Příliš žluťoučký kůň úpěl ďábelské ódy. ŽLUŤOUČKÝ KŮŇ",
    "Kelvin \u{212A} and the long \u{17F}: kelvin, ǅ ǆ Ǆ, Ⱥ ⱥ.",
    "ა ბ გ დ ე ვ ზ Ა Ბ Გ 中文 日本語 😀",
];

/// Text in many scripts and both cases, in which half of the bytes are not ASCII.
fn multilingual_text(lines: usize) -> Vec<u8> {
    let mut text = String::new();
    for line in 0..lines {
        text.push_str(SENTENCES[line % SENTENCES.len()]);
        text.push_str(&format!(" {line}\n"));
    }
    text.into_bytes()
}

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
        ("multilingual_1KB", multilingual_text(12)),
        ("multilingual_16KB", multilingual_text(190)),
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
        // The same extraction on the original (not lowercased) bytes, with the case of every gram.
        group.bench_with_input(BenchmarkId::new("folded", name), input, |b, input| {
            b.iter(|| {
                let mut w = 0usize;
                collect_sparse_grams_folded(black_box(input), |gram, _idx, case| {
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
                    collect_sparse_grams_folded_premix(black_box(input), |key, _idx, case| {
                        keys[w] = key;
                        cases[w] = case;
                        w += 1;
                    });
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
    // The same words as characters (`append_char_with_case`), spelled exactly as in the text.
    let multilingual = String::from_utf8(multilingual_text(190)).expect("valid UTF-8");
    let words: Vec<&str> = multilingual.split_whitespace().collect();
    let chars: usize = words.iter().map(|word| word.chars().count()).sum();
    group.throughput(Throughput::Elements(chars as u64));
    group.bench_function("append_char_with_case_multilingual", |b| {
        b.iter(|| {
            let mut grams = 0usize;
            for word in black_box(&words) {
                let mut state = QueryGrams::default();
                for c in word.chars() {
                    state.append_char_with_case(c, QueryCase::of_char(c), |_, _, _, _, case| {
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
