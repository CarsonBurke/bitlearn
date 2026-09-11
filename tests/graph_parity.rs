//! Reference causality/variation contracts and an explicit, real-device CUDA
//! parity test. Run the ignored device test through mlq; it never skips a failed
//! CUDA initialization, compile, allocation or launch and never uses fallback.

use bitlearn::config::DEFAULT_EPS;
use bitlearn::data::BitSlice;
use bitlearn::emergence::graph::{
    evaluate_cpu, max_nodes_for_memory, trace_cpu, Graph, Node, Source,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn copy(id: u64, source: Source, initial: f32) -> Node {
    Node {
        id,
        sources: [source, Source::Half],
        q: [0.0, 0.0, 1.0, 1.0],
        lambda: 1.0,
        initial,
    }
}

fn delay() -> Graph {
    Graph {
        nodes: vec![
            copy(10, Source::PreviousInput, 0.25),
            copy(20, Source::Node(10), 0.75),
        ],
        output: 20,
        next_id: 21,
    }
}

#[test]
fn tick_is_synchronous_and_output_reads_committed_state() {
    let graph = Graph {
        nodes: vec![
            copy(10, Source::Node(20), 0.25),
            copy(20, Source::Node(10), 0.75),
        ],
        output: 20,
        next_id: 21,
    };
    let trace = trace_cpu(&graph, &BitSlice { bytes: &[0] }, false, 1).unwrap();
    assert_eq!(trace, vec![0.25, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 0.75]);
    // Physical node order must not become an implicit update schedule.
    let mut reordered = graph.clone();
    reordered.nodes.reverse();
    assert_eq!(
        trace,
        trace_cpu(&reordered, &BitSlice { bytes: &[0] }, false, 1).unwrap()
    );
}

#[test]
fn previous_input_and_recurrent_edge_each_add_one_bit_delay() {
    let window = BitSlice {
        bytes: &[0b1010_0110],
    };
    let mut graph = delay();
    graph.output = 10;
    let direct = trace_cpu(&graph, &window, false, 1).unwrap();
    assert_eq!(direct[0], 0.5);
    for bit in 1..8 {
        assert_eq!(
            direct[bit],
            (window.bit(bit - 1) as f64).clamp(DEFAULT_EPS, 1.0 - DEFAULT_EPS)
        );
    }
    graph.output = 20;
    let delayed = trace_cpu(&graph, &window, false, 1).unwrap();
    assert_eq!(&delayed[..2], &[0.25, 0.5]);
    assert_eq!(&delayed[2..], &direct[1..7]);
}

#[test]
fn current_target_and_future_suffix_cannot_change_predictions() {
    let mut rng = ChaCha8Rng::seed_from_u64(19);
    let mut graph = Graph::random(&mut rng, 17);
    // Guarantee a path from previous input, rather than passing vacuously on
    // a random graph whose output never observes the stream.
    graph.nodes[0] = copy(graph.nodes[0].id, Source::PreviousInput, 0.5);
    graph.output = graph.nodes[0].id;
    let a = BitSlice {
        bytes: &[0b1010_0011, 0x00],
    };
    let b = BitSlice {
        bytes: &[0b1010_1011, 0xff],
    };
    let ta = trace_cpu(&graph, &a, false, 1).unwrap();
    let tb = trace_cpu(&graph, &b, false, 1).unwrap();
    // First differing target is position 4: prediction 4 still must agree.
    assert_eq!(&ta[..5], &tb[..5]);
    assert_ne!(ta[5], tb[5]);
    assert_eq!(
        trace_cpu(&graph, &a, true, 1).unwrap(),
        trace_cpu(&graph, &b, true, 1).unwrap()
    );
}

#[test]
fn connected_duplication_preserves_output_and_allows_immediate_specialization() {
    let graph = delay();
    let window = BitSlice {
        bytes: &[0b1001_0011, 0b0010_0011],
    };
    let original = trace_cpu(&graph, &window, false, 1).unwrap();
    let mut child = graph.clone();
    assert!(child.duplicate_node(1, 3));
    assert_eq!(original, trace_cpu(&child, &window, false, 1).unwrap());
    child.nodes[2].q = [1.0; 4];
    assert_ne!(original, trace_cpu(&child, &window, false, 1).unwrap());
    assert!(child.delete_node(2));
    assert_eq!(trace_cpu(&child, &window, false, 1).unwrap(), vec![0.5; 16]);
    assert!(child.next_id > graph.next_id);
}

#[test]
fn duplication_preserves_recurrent_self_edges_and_internal_consumers() {
    let graph = Graph {
        nodes: vec![
            Node {
                id: 10,
                sources: [Source::Node(10), Source::Node(20)],
                q: [0.1, 0.2, 0.8, 0.9],
                lambda: 0.375,
                initial: 0.125,
            },
            copy(20, Source::Node(10), 0.75),
        ],
        output: 20,
        next_id: 21,
    };
    let window = BitSlice { bytes: &[0x5a; 8] };
    let original = trace_cpu(&graph, &window, false, 1).unwrap();
    let mut child = graph.clone();
    assert!(child.duplicate_node(0, 3));
    assert_eq!(original, trace_cpu(&child, &window, false, 1).unwrap());
    child.nodes[1].q = [1.0; 4];
    assert_ne!(original, trace_cpu(&child, &window, false, 1).unwrap());
}

#[test]
fn deletion_leaves_dangling_sources_and_output_neutral() {
    let mut graph = delay();
    assert!(graph.delete_node(0));
    graph.validate(8).unwrap();
    let window = BitSlice {
        bytes: &[0b1110_1001],
    };
    assert_eq!(trace_cpu(&graph, &window, false, 1).unwrap(), vec![0.5; 8]);
    assert_eq!(graph.nodes[0].sources[0], Source::Node(10));
    assert!(graph.duplicate_node(0, 8));
    assert_eq!(graph.nodes[1].sources[0], Source::Node(10));
    assert_eq!(trace_cpu(&graph, &window, false, 1).unwrap(), vec![0.5; 8]);
    assert!(graph.delete_node(1)); // The redirected output ID is now dangling.
    assert_eq!(trace_cpu(&graph, &window, false, 1).unwrap(), vec![0.5; 8]);
    assert!(!graph.delete_node(0)); // At least one node survives.
    graph.validate(8).unwrap();
}

#[test]
fn every_life_resets_without_mutating_the_germline() {
    let graph = delay();
    let saved = bincode::serialize(&graph).unwrap();
    let first = BitSlice {
        bytes: &[0xff, 0x7f],
    };
    let other = BitSlice { bytes: &[0, 0] };
    let expected = trace_cpu(&graph, &first, false, 1).unwrap();
    trace_cpu(&graph, &other, false, 1).unwrap();
    assert_eq!(expected, trace_cpu(&graph, &first, false, 1).unwrap());
    assert_eq!(saved, bincode::serialize(&graph).unwrap());
    let mut child = graph.clone();
    child.nodes[0].initial = 0.125;
    let changed = trace_cpu(&child, &first, false, 1).unwrap();
    assert_eq!(changed[0], 0.125);
    assert_eq!(&changed[1..], &expected[1..]);
    assert_eq!(expected, trace_cpu(&graph, &first, false, 1).unwrap());
}

#[test]
fn variation_preserves_valid_inheritance_and_hard_size_boundaries() {
    let mut rng = ChaCha8Rng::seed_from_u64(817);
    let mut graph = Graph::random(&mut rng, 1);
    let mut ids_seen = std::collections::HashSet::new();
    let mut high_water = graph.next_id;
    for _ in 0..256 {
        let old_ids: std::collections::HashSet<_> =
            graph.nodes.iter().map(|node| node.id).collect();
        ids_seen.extend(old_ids.iter().copied());
        graph.mutate(&mut rng, 9, 2.75, 1.0);
        graph.validate(9).unwrap();
        assert!(graph.next_id >= high_water);
        for node in &graph.nodes {
            if !old_ids.contains(&node.id) {
                assert!(!ids_seen.contains(&node.id), "deleted identity was reused");
            }
        }
        high_water = graph.next_id;
    }
    let mut invalid = graph.clone();
    invalid.nodes[0].q[0] = f32::NAN;
    assert!(invalid.validate(9).is_err());
    assert!(graph.validate(0).is_err());
    let mut duplicate_id = graph.clone();
    duplicate_id.nodes.push(duplicate_id.nodes[0].clone());
    assert!(duplicate_id.validate(10).is_err());
}

#[test]
fn resource_charges_include_disconnected_nodes_and_all_ticks() {
    let mut graph = delay();
    let window = BitSlice { bytes: &[0, 1, 2] };
    assert_eq!(graph.memory_bytes(), 24 + 58 * 2);
    assert_eq!(max_nodes_for_memory(graph.memory_bytes()), 2);
    assert_eq!(max_nodes_for_memory(graph.memory_bytes() - 1), 1);
    assert_eq!(max_nodes_for_memory(81), 0);
    let score = evaluate_cpu(&[graph.clone()], &window, false).unwrap()[0];
    assert_eq!(score.work, 48);
    graph.duplicate_node(1, 3);
    let duplicate = evaluate_cpu(&[graph], &window, false).unwrap()[0];
    assert_eq!(duplicate.bpb, score.bpb);
    assert_eq!(duplicate.work, 72);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run through mlq with --ignored"]
fn real_cuda_matches_reference_across_ragged_batches_masks_and_repeated_lives() {
    use bitlearn::emergence::graph::evaluate_cuda;
    let mut rng = ChaCha8Rng::seed_from_u64(0xc0ffee);
    let mut graphs: Vec<_> = [1, 2, 7, 32, 128, 129, 257]
        .into_iter()
        .map(|n| {
            let mut graph = Graph::random(&mut rng, n);
            graph.mutate(&mut rng, 300, (n * 12) as f64, 0.0);
            graph
        })
        .collect();
    graphs.push(delay());
    let mut dangling_source = delay();
    dangling_source.delete_node(0);
    graphs.push(dangling_source);
    let mut dangling_output = delay();
    dangling_output.delete_node(1);
    graphs.push(dangling_output);
    // Force both probability boundaries, rather than relying on random draws.
    for q in [0.0, 1.0] {
        let mut boundary = Graph::random(&mut rng, 1);
        boundary.nodes[0].q = [q; 4];
        boundary.nodes[0].lambda = 1.0;
        graphs.push(boundary);
    }
    let saved = bincode::serialize(&graphs).unwrap();
    let windows: &[&[u8]] = &[
        b"previous input only",
        b"CHANGED INPUT BYTES",
        &[0xff, 0, 0x80, 0x55],
        &[],
    ];
    // Grow and shrink each cached allocation; repeat content at a changed shape
    // and alternate masks so stale state, corpus or launch flags are observable.
    for round in 0..3 {
        for bytes in windows {
            for mask in [false, true, false] {
                let window = BitSlice { bytes };
                let batch = if round == 1 {
                    &graphs[..2]
                } else {
                    &graphs[..]
                };
                let cpu = evaluate_cpu(batch, &window, mask).unwrap();
                let gpu = evaluate_cuda(batch, &window, mask)
                    .expect("real graph CUDA evaluation must succeed");
                assert_eq!(cpu.len(), gpu.len());
                for (index, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
                    assert_eq!(cpu.work, gpu.work, "graph {index} work");
                    if window.is_empty() {
                        assert_eq!(gpu.bpb, f64::INFINITY);
                    } else {
                        assert!(
                            (cpu.bpb - gpu.bpb).abs() < 1e-7,
                            "round {round}, mask {mask}, graph {index}: CPU {} CUDA {}",
                            cpu.bpb,
                            gpu.bpb
                        );
                    }
                }
            }
        }
    }
    assert_eq!(saved, bincode::serialize(&graphs).unwrap());
}

#[test]
fn windowed_graph_evaluation_rejects_empty_lives_and_files() {
    use bitlearn::emergence::graph::evaluate_windowed_cuda;

    assert!(evaluate_windowed_cuda(&[delay()], b"data", 0, false).is_err());
    assert!(evaluate_windowed_cuda(&[delay()], b"", 8192, false).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run through mlq with --ignored"]
fn real_windowed_cuda_matches_serial_lives_and_cpu_with_long_memory() {
    use bitlearn::emergence::graph::{evaluate_cuda, evaluate_windowed_cuda};

    // The slowly changing output survives thousands of ticks. Neither carrying
    // h across windows nor interpreting stable IDs as offsets can pass parity.
    let memory = Graph {
        nodes: vec![
            copy(900, Source::PreviousInput, 0.75),
            Node {
                id: 17,
                sources: [Source::PreviousInput, Source::Half],
                q: [0.1, 0.2, 0.8, 0.9],
                lambda: 0.0003,
                initial: 0.05,
            },
        ],
        output: 17,
        next_id: 901,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(0x51fe);
    let mut graphs = vec![memory, delay()];
    for size in [1, 3, 33, 129] {
        let mut graph = Graph::random(&mut rng, size);
        graph.nodes.reverse();
        graphs.push(graph);
    }
    let saved = bincode::serialize(&graphs).unwrap();
    let corpus: Vec<u8> = (0..8192 * 2 + 19)
        .map(|i| match i / 8192 {
            0 => 0xff,
            1 => 0,
            _ => (i * 73 + 19) as u8,
        })
        .collect();

    // Include full-length lives, a weighted tail, single-byte lives, and a
    // window larger than the file. Change shapes/content/mask between calls
    // to exercise the grow-only cache without permitting stale metadata.
    for (case, (len, window_bytes)) in [(83, 17), (corpus.len(), 8192), (35, 1), (51, 80)]
        .into_iter()
        .enumerate()
    {
        let bytes = if case == 2 {
            &corpus[8192..8192 + len]
        } else {
            &corpus[..len]
        };
        let batch = if case == 2 { &graphs[..2] } else { &graphs[..] };
        for mask in [false, true] {
            let actual = evaluate_windowed_cuda(batch, bytes, window_bytes, mask)
                .expect("real windowed graph CUDA evaluation must succeed");
            let mut serial_gpu = vec![0.0; batch.len()];
            let mut serial_cpu = vec![0.0; batch.len()];
            for life in bytes.chunks(window_bytes) {
                let window = BitSlice { bytes: life };
                let gpu = evaluate_cuda(batch, &window, mask)
                    .expect("serial real graph CUDA evaluation must succeed");
                let cpu = evaluate_cpu(batch, &window, mask).unwrap();
                for graph in 0..batch.len() {
                    serial_gpu[graph] += gpu[graph].bpb * life.len() as f64;
                    serial_cpu[graph] += cpu[graph].bpb * life.len() as f64;
                }
            }
            assert_eq!(actual.len(), batch.len());
            for graph in 0..batch.len() {
                let gpu = serial_gpu[graph] / bytes.len() as f64;
                let cpu = serial_cpu[graph] / bytes.len() as f64;
                assert!(
                    (actual[graph] - gpu).abs() < 1e-12,
                    "case {case}, mask {mask}, graph {graph}: windowed {} serial GPU {gpu}",
                    actual[graph]
                );
                assert!(
                    (actual[graph] - cpu).abs() < 1e-7,
                    "case {case}, mask {mask}, graph {graph}: windowed {} CPU {cpu}",
                    actual[graph]
                );
            }
            if case == 1 {
                let continuous =
                    evaluate_cpu(&batch[..1], &BitSlice { bytes }, mask).unwrap()[0].bpb;
                assert!(
                    (actual[0] - continuous).abs() > 1e-3,
                    "long-memory fixture must distinguish fresh lives from continuous state"
                );
            }
        }
    }
    assert_eq!(saved, bincode::serialize(&graphs).unwrap());
}
