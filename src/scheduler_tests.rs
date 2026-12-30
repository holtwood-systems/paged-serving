use super::*;
use crate::test_utils::{create_test_config, create_test_request, create_test_request_with_params};
use crate::types::GenerationParams;

#[test]
fn test_add_request() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let request = create_test_request(42, 32);
    let result = scheduler.add_request(request);

    assert_eq!(result.unwrap(), 1);
    assert!(scheduler.has_pending_work());
}

#[test]
fn test_add_request_returns_real_seq_id() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let request = create_test_request(999, 16);
    let seq_id = scheduler.add_request(request).unwrap();

    assert_eq!(seq_id, 1);
}

#[test]
fn test_schedule_prefill_uses_returned_seq_id() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let request = create_test_request(999, 16);
    let seq_id = scheduler.add_request(request).unwrap();

    let output = scheduler.schedule();
    assert_eq!(output.prefill_sequences.len(), 1);
    assert_eq!(output.prefill_sequences[0].seq_id, seq_id);
}

#[test]
fn test_pending_queue_counts_toward_max_sequences() {
    let config = EngineConfig {
        max_num_seqs: 1,
        ..create_test_config()
    };
    let mut scheduler = Scheduler::new(config);

    let first = create_test_request(1, 16);
    let second = create_test_request(2, 16);

    assert!(scheduler.add_request(first).is_ok());
    assert!(matches!(
        scheduler.add_request(second),
        Err(EngineError::MaxConcurrentSequencesReached(1))
    ));
}

#[test]
fn test_add_request_sequence_ids_are_monotonic() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let seq_id1 = scheduler.add_request(create_test_request(100, 8)).unwrap();
    let seq_id2 = scheduler.add_request(create_test_request(200, 8)).unwrap();

    assert_eq!(seq_id1, 1);
    assert_eq!(seq_id2, 2);
}

#[test]
fn test_schedule_prefill() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let request = create_test_request(1, 32);
    scheduler.add_request(request).unwrap();

    let output = scheduler.schedule();

    assert_eq!(output.prefill_sequences.len(), 1);
    assert_eq!(output.decode_sequences.len(), 0);
}

#[test]
fn test_prefill_to_decode_transition() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let request = create_test_request(1, 32);
    scheduler.add_request(request).unwrap();

    let output = scheduler.schedule();
    assert_eq!(output.prefill_sequences.len(), 1);

    let seq_id = output.prefill_sequences[0].seq_id;

    let exec_output = ExecutionOutput {
        next_tokens: vec![100],
        seq_ids: vec![seq_id],
        logprobs: Vec::new(),
    };

    scheduler.update_sequences(&exec_output, 0);

    assert!(scheduler.has_decode_sequence(seq_id));
    assert!(!scheduler.has_prefill_sequence(seq_id));
}

#[test]
fn test_decode_priority() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let request1 = create_test_request(1, 16);
    scheduler.add_request(request1).unwrap();
    let output = scheduler.schedule();
    let seq_id = output.prefill_sequences[0].seq_id;

    let exec_output = ExecutionOutput {
        next_tokens: vec![100],
        seq_ids: vec![seq_id],
        logprobs: Vec::new(),
    };
    scheduler.update_sequences(&exec_output, 0);

    let request2 = create_test_request(2, 16);
    scheduler.add_request(request2).unwrap();

    let output = scheduler.schedule();

    assert!(!output.decode_sequences.is_empty());
}

#[test]
fn test_completion() {
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    let mut request = create_test_request(1, 16);
    request.params.max_tokens = 2;
    scheduler.add_request(request).unwrap();

    let output = scheduler.schedule();
    let seq_id = output.prefill_sequences[0].seq_id;

    let exec_output = ExecutionOutput {
        next_tokens: vec![100],
        seq_ids: vec![seq_id],
        logprobs: Vec::new(),
    };
    scheduler.update_sequences(&exec_output, 0);

    scheduler.schedule();
    let exec_output = ExecutionOutput {
        next_tokens: vec![101],
        seq_ids: vec![seq_id],
        logprobs: Vec::new(),
    };
    scheduler.update_sequences(&exec_output, 0);

    let completed = scheduler.get_completed();
    assert_eq!(completed.len(), 1);
}

#[test]
fn test_decode_priority_with_small_batch_keeps_pending_request_queued() {
    let config = EngineConfig {
        max_batch_size: 1,
        max_total_tokens: 64,
        ..create_test_config()
    };
    let mut scheduler = Scheduler::new(config);

    let decode_request = create_test_request(1, 16);
    let pending_request = create_test_request(2, 16);

    scheduler.add_request(decode_request).unwrap();
    let output = scheduler.schedule();
    let decode_seq_id = output.prefill_sequences[0].seq_id;

    scheduler.update_sequences(
        &ExecutionOutput {
            next_tokens: vec![100],
            seq_ids: vec![decode_seq_id],
            logprobs: Vec::new(),
        },
        0,
    );

    let pending_seq_id = scheduler.add_request(pending_request).unwrap();
    let scheduled = scheduler.schedule();

    assert_eq!(scheduled.decode_sequences.len(), 1);
    assert_eq!(scheduled.prefill_sequences.len(), 0);
    assert_eq!(scheduled.decode_sequences[0].seq_id, decode_seq_id);
    assert!(scheduler.has_pending_request(pending_seq_id));
}

#[test]
fn test_priority_higher_prefill_starts_first() {
    // PSERV-112：预算只够一个 prefill 时，高优先级请求先被调度启动，
    // 即使它后提交。
    let mut config = create_test_config();
    config.max_total_tokens = 40; // 只够一个 32-token prefill
    let mut scheduler = Scheduler::new(config);

    scheduler
        .add_request(Request::new(1, vec![1; 32], GenerationParams::default()))
        .unwrap();
    let high_params = GenerationParams {
        priority: 5,
        ..GenerationParams::default()
    };
    scheduler
        .add_request(Request::new(2, vec![1; 32], high_params))
        .unwrap();

    let output = scheduler.schedule();
    assert_eq!(output.prefill_sequences.len(), 1, "budget fits one prefill");
    assert_eq!(
        output.prefill_sequences[0].seq_id, 2,
        "high priority scheduled first"
    );
    assert!(scheduler.has_pending_work(), "low priority still pending");
}

#[test]
fn test_priority_same_level_keeps_fcfs() {
    // PSERV-112：同级优先级保持 FCFS（先提交先调度）。
    let mut config = create_test_config();
    config.max_total_tokens = 40;
    let mut scheduler = Scheduler::new(config);

    scheduler
        .add_request(Request::new(1, vec![1; 32], GenerationParams::default()))
        .unwrap();
    scheduler
        .add_request(Request::new(2, vec![1; 32], GenerationParams::default()))
        .unwrap();

    let output = scheduler.schedule();
    assert_eq!(output.prefill_sequences.len(), 1);
    assert_eq!(output.prefill_sequences[0].seq_id, 1, "FCFS preserved");
}

#[test]
fn test_priority_field_defaults_to_zero_and_validates() {
    let params = GenerationParams::default();
    assert_eq!(params.priority, 0);
    assert!(params.validate().is_ok());

    let mut p = params.clone();
    p.priority = 200; // 调度提示不设上限，validate 只做采样参数校验
    assert!(p.validate().is_ok());
}

#[test]
fn test_decode_seq_ids_orders_by_priority_desc() {
    // PSERV-112 回归：decode 序列按 priority 降序（同级 FCFS）。
    // 已有 test_decode_priority 只断言非空；此处直接锁定排序契约。
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    // 请求 1（低优先级）先进 decode
    let mut low = create_test_request(1, 16);
    low.params.priority = 1;
    scheduler.add_request(low).unwrap();
    let out = scheduler.schedule();
    let low_seq = out.prefill_sequences[0].seq_id;
    scheduler.update_sequences(
        &ExecutionOutput {
            next_tokens: vec![100],
            seq_ids: vec![low_seq],
            logprobs: Vec::new(),
        },
        0,
    );

    // 请求 2（高优先级）后进 decode
    let mut high = create_test_request(2, 16);
    high.params.priority = 9;
    scheduler.add_request(high).unwrap();
    let out = scheduler.schedule();
    let high_seq = out.prefill_sequences[0].seq_id;
    scheduler.update_sequences(
        &ExecutionOutput {
            next_tokens: vec![101],
            seq_ids: vec![high_seq],
            logprobs: Vec::new(),
        },
        0,
    );

    assert_eq!(
        scheduler.decode_seq_ids(),
        vec![high_seq, low_seq],
        "decode 应按 priority 降序"
    );
}

#[test]
fn test_oversized_prompt_fails_instead_of_wedging_pending() {
    // B12 回归：所需块数超过内存水位线的请求必须立即失败并排出，
    // 而不是放回 pending_queue 造成 has_pending_work() 恒真的空转死循环。
    // 1000 tokens → ceil(1000/16)=63 块 > floor(64*0.9)=57 水位线。
    let mut config = create_test_config();
    config.max_num_blocks = 64;
    config.max_total_tokens = 1024;
    let mut scheduler = Scheduler::new(config);

    scheduler.add_request(create_test_request(1, 1000)).unwrap();

    let output = scheduler.schedule();
    assert!(output.prefill_sequences.is_empty(), "不应启动该 prefill");

    // 关键断言：请求不留在 pending（否则引擎将永远空转），而是已失败排出
    assert!(
        !scheduler.has_pending_work(),
        "永久不可调度的请求不应滞留 pending"
    );
    let completed = scheduler.get_completed();
    assert_eq!(completed.len(), 1, "请求应被失败并排出");
    assert!(matches!(
        completed[0].state,
        RequestState::Failed(ref msg) if msg.contains("watermark")
    ));
}

#[test]
fn test_fail_pending_requests_drains_and_reports() {
    // stall 兜底 API：把等待队列全部标记失败并排出（run()/engine_loop 使用）。
    let config = create_test_config();
    let mut scheduler = Scheduler::new(config);

    scheduler.add_request(create_test_request(1, 16)).unwrap();
    scheduler.add_request(create_test_request(2, 16)).unwrap();
    assert!(scheduler.has_pending_work());

    let failed = scheduler.fail_pending_requests("test stall");
    assert_eq!(failed, 2);
    assert!(!scheduler.has_pending_work(), "pending 应被清空");

    let completed = scheduler.get_completed();
    assert_eq!(completed.len(), 2);
    assert!(
        completed
            .iter()
            .all(|r| matches!(r.state, RequestState::Failed(_))),
        "全部应标记失败"
    );
}

#[test]
fn test_add_request_counts_pending_toward_max_num_seqs() {
    let mut scheduler = Scheduler::new(EngineConfig {
        max_num_seqs: 1,
        block_size: 4,
        max_num_blocks: 32,
        max_batch_size: 8,
        max_model_len: 32,
        max_total_tokens: 32,
        memory_threshold: 0.9,
        ..Default::default()
    });

    let req = |id: u64| {
        Request::new(
            id,
            vec![10, 11, 12],
            crate::types::GenerationParams {
                max_tokens: 2,
                ..Default::default()
            },
        )
    };

    assert!(scheduler.add_request(req(1)).is_ok());
    let result = scheduler.add_request(req(2));

    assert!(matches!(
        result,
        Err(EngineError::MaxConcurrentSequencesReached(1))
    ));
}

#[test]
fn test_cancel_by_request_id_covers_all_stages_and_frees_kv() {
    let mut scheduler = Scheduler::new(create_test_config());

    // request 1 保持 prefill；request 2 推进到 decode。
    let pending_seq = scheduler
        .add_request(create_test_request_with_params(1, 8, 10))
        .unwrap();
    let active_seq = scheduler
        .add_request(create_test_request_with_params(2, 8, 10))
        .unwrap();

    let output = scheduler.schedule();
    assert!(output
        .prefill_sequences
        .iter()
        .any(|s| s.seq_id == active_seq));
    scheduler.update_sequences(
        &ExecutionOutput {
            next_tokens: vec![100],
            seq_ids: vec![active_seq],
            logprobs: Vec::new(),
        },
        0,
    );
    assert!(scheduler.has_decode_sequence(active_seq));
    assert!(scheduler.get_memory_utilization() > 0.0);

    assert!(scheduler.prefill_sequences.contains_key(&pending_seq));
    // request 3 在 schedule 之后提交，确实保持 pending。
    let queued_seq = scheduler
        .add_request(create_test_request_with_params(3, 8, 10))
        .unwrap();
    assert!(scheduler.has_pending_request(queued_seq));
    assert!(scheduler.cancel_by_request_id(3));
    assert!(!scheduler.has_pending_request(queued_seq));

    // 取消 prefill 请求
    assert!(scheduler.cancel_by_request_id(1));
    assert!(!scheduler.has_pending_request(pending_seq));

    // 取消 decode 请求：KV 必须释放
    assert!(scheduler.cancel_by_request_id(2));
    assert!(!scheduler.has_decode_sequence(active_seq));
    assert_eq!(scheduler.get_memory_utilization(), 0.0);

    // 三个阶段的取消都应经正常完成通道以类型化取消终态排出
    let completed = scheduler.get_completed();
    assert_eq!(completed.len(), 3);
    assert!(completed.iter().all(|r| matches!(
        &r.state,
        RequestState::Cancelled(CancellationReason::ClientDisconnected)
    )));

    // 未知 request_id 返回 false
    assert!(!scheduler.cancel_by_request_id(999));
}

#[test]
fn test_grow_decode_sequence_fails_for_missing_sequence() {
    let mut scheduler = Scheduler::new(create_test_config());

    let result = scheduler.grow_decode_sequence(999);

    assert!(result.is_err(), "missing decode sequence must return Err");
}

#[test]
fn test_update_sequences_fails_request_when_output_missing_token() {
    let mut scheduler = Scheduler::new(EngineConfig {
        block_size: 4,
        max_num_blocks: 32,
        max_batch_size: 8,
        max_num_seqs: 4,
        max_model_len: 32,
        max_total_tokens: 32,
        memory_threshold: 0.9,
        ..Default::default()
    });

    let request = Request::new(
        1,
        vec![10, 11, 12],
        crate::types::GenerationParams {
            max_tokens: 1,
            ..Default::default()
        },
    );
    let seq_id = scheduler.add_request(request).unwrap();
    let pending = scheduler.pending_queue.pop_front().unwrap();
    scheduler
        .try_start_prefill(pending.seq_id, pending.request)
        .unwrap();
    scheduler.transition_prefill_to_decode(seq_id);

    scheduler.update_sequences(
        &ExecutionOutput {
            next_tokens: Vec::new(),
            seq_ids: vec![seq_id],
            logprobs: Vec::new(),
        },
        2,
    );

    assert!(scheduler.get_sequence(seq_id).is_none());
    let completed = scheduler.get_completed();
    assert_eq!(completed.len(), 1);
    assert!(
        matches!(&completed[0].state, RequestState::Failed(message) if message.contains("missing next token")),
        "malformed output should fail request instead of fabricating token"
    );
    assert!(
        completed[0].output_tokens.is_empty(),
        "malformed output must not append synthetic tokens"
    );
}

#[test]
fn test_has_prefill_budget_false_when_only_one_block_left_and_candidate_needs_decode_reserve() {
    let config = EngineConfig {
        block_size: 16,
        max_num_blocks: 64,
        max_batch_size: 8,
        max_num_seqs: 32,
        max_model_len: 2048,
        max_total_tokens: 512,
        memory_threshold: 0.9,
        ..Default::default()
    };
    let mut scheduler = Scheduler::new(config);

    // 占满 63 块，只剩 1 块。
    scheduler.kv_cache.allocate_sequence(999, 1008).unwrap();
    assert_eq!(scheduler.kv_cache.get_memory_stats().free_blocks, 1);

    // 候选需要 1 块且其下一步需要 decode 增长：必须拒绝（水位线与预留都不过）。
    assert!(!scheduler.has_prefill_budget(1, &create_test_request(1, 16)));
}

#[test]
fn test_next_step_growth_reserve_counts_boundary_sequences() {
    let mut scheduler = Scheduler::new(create_test_config());

    // 16 tokens = 恰好 1 个 block：prefill 阶段就应在下一步需要增长。
    let seq1 = scheduler.add_request(create_test_request(1, 16)).unwrap();
    let p1 = scheduler.pending_queue.pop_front().unwrap();
    scheduler.try_start_prefill(p1.seq_id, p1.request).unwrap();
    assert_eq!(scheduler.next_step_growth_reserve(), 1);

    // 推进到 decode（context 17，仍 1 个 block）：仍需要增长。
    scheduler.update_sequences(
        &ExecutionOutput {
            next_tokens: vec![100],
            seq_ids: vec![seq1],
            logprobs: Vec::new(),
        },
        0,
    );
    assert!(scheduler.has_decode_sequence(seq1));
    assert_eq!(scheduler.next_step_growth_reserve(), 1);

    // 40 tokens = 3 个 block：+2 tokens 后仍 3 块，短期无需增长，不计入。
    let seq2 = scheduler.add_request(create_test_request(2, 40)).unwrap();
    let p2 = scheduler.pending_queue.pop_front().unwrap();
    scheduler.try_start_prefill(p2.seq_id, p2.request).unwrap();
    scheduler.update_sequences(
        &ExecutionOutput {
            next_tokens: vec![101],
            seq_ids: vec![seq2],
            logprobs: Vec::new(),
        },
        0,
    );
    // 只剩 seq1（decode, 1 block）计数；seq2（context 41, 3 blocks）不计数。
    assert_eq!(scheduler.next_step_growth_reserve(), 1);
}

#[test]
fn test_pending_queue_skips_large_prefill_for_smaller_one() {
    let config = EngineConfig {
        block_size: 16,
        max_num_blocks: 200,
        max_batch_size: 8,
        max_num_seqs: 64,
        max_model_len: 2048,
        max_total_tokens: 100,
        memory_threshold: 0.9,
        ..Default::default()
    };
    let mut scheduler = Scheduler::new(config);

    // 7 个 decode 序列占住批次（每步各 1 token）。
    for i in 0..7 {
        let seq = scheduler
            .add_request(create_test_request(i + 1, 16))
            .unwrap();
        let pending = scheduler.pending_queue.pop_front().unwrap();
        scheduler
            .try_start_prefill(pending.seq_id, pending.request)
            .unwrap();
        scheduler.transition_prefill_to_decode(seq);
    }

    // 96 token 的大 pending 排在 1 token 的小 pending 之前。
    let large_seq = scheduler.add_request(create_test_request(100, 96)).unwrap();
    let small_seq = scheduler.add_request(create_test_request(200, 1)).unwrap();

    let output = scheduler.schedule();

    // 小请求本步应被启动（进入 prefill），大请求仍留在 pending 等待后续步骤。
    assert!(
        output
            .prefill_sequences
            .iter()
            .any(|s| s.seq_id == small_seq),
        "small pending request must be started this step"
    );
    assert!(
        !output
            .prefill_sequences
            .iter()
            .any(|s| s.seq_id == large_seq),
        "large pending request must not be started this step"
    );
    assert!(scheduler.has_pending_request(large_seq));
    assert!(!scheduler.has_pending_request(small_seq));
}

mod property_tests {
    use super::*;
    use crate::test_utils::{create_test_config_with_limits, create_test_request_with_params};
    use proptest::prelude::*;
    use std::collections::HashSet;

    use std::collections::BTreeMap;

    proptest! {
        // 小池内混合不同长度的请求，覆盖正常结束、提前 EOS、取消和预算不足。
        #[test]
        fn prop_tight_kv_pool(
            block_shift in 0u32..=4,
            blocks in 1u32..=32,
            batch_size in 1u32..=8,
            token_budget in 1u32..=80,
            watermark in 1u32..=10,
            requests in prop::collection::vec((1usize..=60, 1u32..=16, 1u32..=20), 1..=24),
            cancellations in prop::collection::vec(0u64..36, 0..=24),
        ) {
            let config = EngineConfig {
                block_size: 1 << block_shift,
                memory_threshold: watermark as f32 / 10.0,
                ..create_test_config_with_limits(batch_size, token_budget, blocks)
            };
            let mut scheduler = Scheduler::new(config.clone());
            let mut live = BTreeMap::new();
            let mut max_steps = 0;
            for (id, (prompt, limit, eos_at)) in requests.into_iter().enumerate() {
                let request = create_test_request_with_params(id as u64, prompt, limit);
                let sid = scheduler.add_request(request).unwrap();
                prop_assert!(live.insert(sid, (id as u64, eos_at, 0)).is_none());
                max_steps += limit as usize;
            }

            // 每轮至少生成一个 token 或终止一个请求，串行生成全部 token 是步数上界。
            for step in 0..max_steps {
                if !scheduler.has_pending_work() {
                    break;
                }
                if let Some(&id) = cancellations.get(step) {
                    scheduler.cancel_by_request_id(id);
                }
                let batch = scheduler.schedule();
                prop_assert!(batch.total_tokens <= token_budget);
                prop_assert!(batch.num_sequences() <= batch_size as usize);
                let mut tokens = batch.decode_sequences.len();
                for row in &batch.prefill_sequences {
                    tokens += row.input_tokens.len();
                    prop_assert_eq!(row.context_len as usize, row.input_tokens.len());
                    prop_assert_eq!(row.block_table.len() as u32, row.context_len.div_ceil(config.block_size));
                }
                prop_assert_eq!(tokens, batch.total_tokens as usize);
                for row in &batch.decode_sequences {
                    prop_assert_eq!(row.position, row.context_len.checked_sub(1));
                    prop_assert_eq!(row.block_table.len() as u32, row.context_len.div_ceil(config.block_size));
                }

                let mut owned = HashSet::new();
                for seq in scheduler.prefill_sequences.values().chain(scheduler.decode_sequences.values()) {
                    for block in &seq.logical_blocks {
                        prop_assert!(block.block_idx < blocks && owned.insert(block.block_idx));
                    }
                }
                let stats = scheduler.kv_cache.get_memory_stats();
                prop_assert_eq!(stats.used_blocks as usize, owned.len());
                prop_assert_eq!(stats.used_blocks + stats.free_blocks, blocks);

                let mut result = ExecutionOutput::default();
                for sid in batch.seq_ids() {
                    let (_, eos_at, count) = live.get_mut(&sid).unwrap();
                    *count += 1;
                    result.seq_ids.push(sid);
                    result.next_tokens.push(if *count == *eos_at { 2 } else { 77 });
                }
                scheduler.update_sequences(&result, 2);
                let finished = scheduler.take_completed_with_seq_ids();
                prop_assert!(!batch.is_empty() || !finished.is_empty());
                for (sid, request) in finished {
                    let (id, eos_at, count) = live.remove(&sid).unwrap();
                    prop_assert_eq!(id, request.id);
                    prop_assert_eq!(count as usize, request.output_tokens.len());
                    match &request.state {
                        RequestState::Completed => prop_assert_eq!(count, eos_at.min(request.params.max_tokens)),
                        RequestState::Cancelled(_) => prop_assert_eq!(cancellations.get(step), Some(&id)),
                        RequestState::Failed(_) if count == 0 => {
                            let prompt = request.input_tokens.len() as u32;
                            let usable = (blocks as f32 * config.memory_threshold) as u32;
                            prop_assert!(prompt > token_budget || prompt.div_ceil(config.block_size) > usable);
                        }
                        RequestState::Failed(reason) => {
                            prop_assert!(reason.starts_with("Failed to allocate KV block"));
                            prop_assert_eq!((request.total_tokens() - 1) % config.block_size as usize, 0);
                        }
                        _ => prop_assert!(false, "non-terminal request in completion queue"),
                    }
                }
            }
            prop_assert!(live.is_empty());
            prop_assert!(!scheduler.has_pending_work());
            prop_assert_eq!(scheduler.kv_cache.get_memory_stats().free_blocks, blocks);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(100))]

        #[test]
        fn prop_request_id_uniqueness(
            num_requests in 1usize..50,
            tokens_per_request in 1usize..64,
        ) {
            let config = create_test_config_with_limits(32, 4096, 500);
            let mut scheduler = Scheduler::new(config);
            let mut assigned_ids: HashSet<SeqId> = HashSet::new();

            for i in 0..num_requests {
                let request = create_test_request_with_params(i as u64, tokens_per_request, 10);
                let _ = scheduler.add_request(request);
            }

            loop {
                let output = scheduler.schedule();
                if output.is_empty() {
                    break;
                }

                for seq in &output.prefill_sequences {
                    prop_assert!(
                        !assigned_ids.contains(&seq.seq_id),
                        "Duplicate sequence ID: {}",
                        seq.seq_id
                    );
                    assigned_ids.insert(seq.seq_id);
                }
                for seq in &output.decode_sequences {
                    assigned_ids.insert(seq.seq_id);
                }

                let seq_ids: Vec<SeqId> = output
                    .prefill_sequences
                    .iter()
                    .map(|s| s.seq_id)
                    .chain(output.decode_sequences.iter().map(|s| s.seq_id))
                    .collect();
                if !seq_ids.is_empty() {
                    let exec_output = ExecutionOutput {
                        next_tokens: vec![100; seq_ids.len()],
                        logprobs: Vec::new(),
                        seq_ids,
                    };
                    scheduler.update_sequences(&exec_output, 0);
                }
            }
        }

        #[test]
        fn prop_scheduler_queue_state_consistency(
            num_requests in 1usize..20,
            tokens_per_request in 1usize..32,
            num_steps in 1usize..10,
        ) {
            let config = create_test_config_with_limits(16, 1024, 200);
            let mut scheduler = Scheduler::new(config);

            for i in 0..num_requests {
                let request = create_test_request_with_params(i as u64, tokens_per_request, 50);
                let _ = scheduler.add_request(request);
            }

            for _ in 0..num_steps {
                let output = scheduler.schedule();

                for seq in &output.prefill_sequences {
                    prop_assert!(
                        scheduler.is_in_exactly_one_queue(seq.seq_id),
                        "Sequence {} is not in exactly one queue",
                        seq.seq_id
                    );
                }

                for seq in &output.decode_sequences {
                    prop_assert!(
                        scheduler.is_in_exactly_one_queue(seq.seq_id),
                        "Sequence {} is not in exactly one queue",
                        seq.seq_id
                    );
                }

                let mut next_tokens = Vec::new();
                let mut seq_ids = Vec::new();

                for seq in &output.prefill_sequences {
                    next_tokens.push(100u32);
                    seq_ids.push(seq.seq_id);
                }
                for seq in &output.decode_sequences {
                    next_tokens.push(100u32);
                    seq_ids.push(seq.seq_id);
                }

                if !seq_ids.is_empty() {
                    let exec_output = ExecutionOutput {
                        next_tokens,
                        seq_ids,
                        logprobs: Vec::new(),
                    };
                    scheduler.update_sequences(&exec_output, 0);
                }
            }
        }

        #[test]
        fn prop_batch_size_constraints(
            max_batch_size in 1u32..16,
            max_total_tokens in 64u32..512,
            num_requests in 1usize..30,
            tokens_per_request in 1usize..64,
        ) {
            let config = create_test_config_with_limits(max_batch_size, max_total_tokens, 500);
            let mut scheduler = Scheduler::new(config);

            for i in 0..num_requests {
                let request = create_test_request_with_params(i as u64, tokens_per_request, 10);
                let _ = scheduler.add_request(request);
            }

            for _ in 0..5 {
                let output = scheduler.schedule();

                let num_sequences = output.num_sequences();
                prop_assert!(
                    num_sequences <= max_batch_size as usize,
                    "Batch has {} sequences, max is {}",
                    num_sequences,
                    max_batch_size
                );

                prop_assert!(
                    output.total_tokens <= max_total_tokens,
                    "Batch has {} tokens, max is {}",
                    output.total_tokens,
                    max_total_tokens
                );

                let mut next_tokens = Vec::new();
                let mut seq_ids = Vec::new();

                for seq in &output.prefill_sequences {
                    next_tokens.push(100u32);
                    seq_ids.push(seq.seq_id);
                }
                for seq in &output.decode_sequences {
                    next_tokens.push(100u32);
                    seq_ids.push(seq.seq_id);
                }

                if !seq_ids.is_empty() {
                    let exec_output = ExecutionOutput {
                        next_tokens,
                        seq_ids,
                        logprobs: Vec::new(),
                    };
                    scheduler.update_sequences(&exec_output, 0);
                }
            }
        }

        #[test]
        fn prop_decode_priority_over_prefill(
            num_decode in 1usize..10,
            num_pending in 1usize..10,
            tokens_per_request in 4usize..32,
        ) {
            let config = create_test_config_with_limits(32, 2048, 500);
            let mut scheduler = Scheduler::new(config);

            for i in 0..num_decode {
                let request = create_test_request_with_params(i as u64, tokens_per_request, 100);
                scheduler.add_request(request).unwrap();
            }

            for _ in 0..num_decode {
                let output = scheduler.schedule();

                let mut next_tokens = Vec::new();
                let mut seq_ids = Vec::new();

                for seq in &output.prefill_sequences {
                    next_tokens.push(100u32);
                    seq_ids.push(seq.seq_id);
                }

                if !seq_ids.is_empty() {
                    let exec_output = ExecutionOutput {
                        next_tokens,
                        seq_ids,
                        logprobs: Vec::new(),
                    };
                    scheduler.update_sequences(&exec_output, 0);
                }
            }

            for i in num_decode..(num_decode + num_pending) {
                let request = create_test_request_with_params(i as u64, tokens_per_request, 100);
                scheduler.add_request(request).unwrap();
            }

            let output = scheduler.schedule();

            // decode 优先且批次上限（32）远大于 decode 数量（<10）：
            // 每个在途 decode 序列都必须被调度，一个都不能落下。
            let decode_count = scheduler.num_decode_sequences();
            prop_assert_eq!(
                output.decode_sequences.len(),
                decode_count,
                "every in-flight decode sequence must be scheduled each step"
            );
        }

        #[test]
        fn prop_prefill_to_decode_transition(
            num_requests in 1usize..10,
            tokens_per_request in 4usize..32,
        ) {
            let config = create_test_config_with_limits(16, 1024, 200);
            let mut scheduler = Scheduler::new(config);

            for i in 0..num_requests {
                let request = create_test_request_with_params(i as u64, tokens_per_request, 50);
                scheduler.add_request(request).unwrap();
            }

            let output = scheduler.schedule();
            let prefill_seq_ids: Vec<SeqId> = output.prefill_sequences.iter().map(|s| s.seq_id).collect();

            let next_tokens: Vec<u32> = prefill_seq_ids.iter().map(|_| 100).collect();
            let exec_output = ExecutionOutput {
                next_tokens,
                seq_ids: prefill_seq_ids.clone(),
                logprobs: Vec::new(),
            };

            scheduler.update_sequences(&exec_output, 0);

            for seq_id in &prefill_seq_ids {
                prop_assert!(
                    scheduler.has_decode_sequence(*seq_id),
                    "Sequence {} should be in decode after prefill",
                    seq_id
                );
                prop_assert!(
                    !scheduler.has_prefill_sequence(*seq_id),
                    "Sequence {} should not be in prefill after transition",
                    seq_id
                );
            }
        }

        #[test]
        fn prop_completion_conditions(
            max_tokens in 1u32..20,
            tokens_per_request in 4usize..16,
            eos_position in 0usize..25,
        ) {
            let config = create_test_config_with_limits(8, 512, 100);
            let mut scheduler = Scheduler::new(config);

            let request = create_test_request_with_params(1, tokens_per_request, max_tokens);
            scheduler.add_request(request).unwrap();

            let output = scheduler.schedule();
            let seq_id = output.prefill_sequences[0].seq_id;

            let exec_output = ExecutionOutput {
                next_tokens: vec![100],
                seq_ids: vec![seq_id],
                logprobs: Vec::new(),
            };
            scheduler.update_sequences(&exec_output, 0);

            let eos_token: TokenId = 0;
            let mut generated = 1u32;

            while scheduler.has_decode_sequence(seq_id) && generated < max_tokens + 5 {
                scheduler.schedule();

                let token = if generated as usize == eos_position {
                    eos_token
                } else {
                    100 + generated
                };

                let exec_output = ExecutionOutput {
                    next_tokens: vec![token],
                    seq_ids: vec![seq_id],
                    logprobs: Vec::new(),
                };
                scheduler.update_sequences(&exec_output, eos_token);
                generated += 1;
            }

            let completed = scheduler.get_completed();

            if !completed.is_empty() {
                let req = &completed[0];
                let hit_max = req.output_tokens.len() >= max_tokens as usize;
                let hit_eos = req.output_tokens.last() == Some(&eos_token);

                prop_assert!(
                    hit_max || hit_eos,
                    "Completion should be due to max_tokens or EOS"
                );
            }
        }

        #[test]
        fn prop_memory_pressure_response(
            num_initial_requests in 5usize..15,
            tokens_per_request in 16usize..64,
        ) {
            let config = EngineConfig {
                block_size: 16,
                max_num_blocks: 20,
                max_batch_size: 16,
                max_num_seqs: 32,
                max_model_len: 2048,
                max_total_tokens: 1024,
                memory_threshold: 0.5,
                ..Default::default()
            };
            let mut scheduler = Scheduler::new(config);

            for i in 0..num_initial_requests {
                let request = create_test_request_with_params(i as u64, tokens_per_request, 100);
                let _ = scheduler.add_request(request);
                let _ = scheduler.schedule();
            }

            let utilization = scheduler.get_memory_utilization();

            if utilization >= 0.5 {
                let new_request = create_test_request_with_params(999, tokens_per_request, 100);
                let result = scheduler.add_request(new_request);

                // 利用率达到阈值后，add_request 必须确定性地拒绝（MemoryPressure），
                // 而不是"可能拒绝也可能接受"。
                prop_assert!(
                    matches!(result, Err(EngineError::MemoryPressure)),
                    "utilization {} >= threshold 0.5 must reject with MemoryPressure, got {:?}",
                    utilization,
                    result
                );
            }
        }

        /// **穷举场景：请求在任意阶段被取消/失败后资源必须全部归还**
        ///
        /// 交替执行「随机取消/失败某个请求」与「推进一步」，覆盖 pending /
        /// prefill / decode 各阶段的终止路径；最终所有请求必须到达终态
        /// （无悬挂、无遗留 pending），KV 块全部归还，内存利用率回到基线。
        #[test]
        fn prop_resources_reclaimed_after_cancel_and_failure(
            num_requests in 1usize..8,
            tokens_per_request in 1usize..16,
            max_tokens in 1u32..6,
            ops in prop::collection::vec(0u8..3, 0..40),
            targets in prop::collection::vec(0usize..8, 0..40),
        ) {
            let config = create_test_config_with_limits(16, 4096, 500);
            let mut scheduler = Scheduler::new(config);

            for i in 0..num_requests {
                scheduler
                    .add_request(create_test_request_with_params(
                        i as u64,
                        tokens_per_request,
                        max_tokens,
                    ))
                    .unwrap();
            }

            // 交替执行「取消/失败某个请求」与「推进一步」，直到没有待处理工作。
            let mut step = 0usize;
            let mut completed_count = 0usize;
            while scheduler.has_pending_work() {
                if let Some(&op) = ops.get(step) {
                    let target = if targets.is_empty() {
                        0
                    } else {
                        (targets[step % targets.len()] % num_requests) as u64
                    };
                    match op {
                        0 => {} // 仅推进
                        1 => {
                            let _ = scheduler.cancel_by_request_id(target);
                        }
                        _ => {
                            scheduler.fail_by_request_id(target, "property-test failure");
                        }
                    }
                }

                let output = scheduler.schedule();
                if !output.is_empty() {
                    let seq_ids = output.seq_ids();
                    let exec_output = ExecutionOutput {
                        next_tokens: vec![100; seq_ids.len()],
                        seq_ids,
                        logprobs: Vec::new(),
                    };
                    scheduler.update_sequences(&exec_output, 0);
                }
                // 排出本步到达终态的请求（取消/失败/正常完成）并累计
                completed_count += scheduler.get_completed().len();
                step += 1;
                prop_assert!(step < 200, "generation must terminate");
            }

            // 不变式：所有请求到达终态，且资源全部归还
            prop_assert_eq!(
                completed_count,
                num_requests,
                "every request (completed, cancelled or failed) must reach a terminal state"
            );
            prop_assert_eq!(
                scheduler.num_active_sequences(),
                0,
                "no sequence may remain active"
            );
            let stats = scheduler.kv_cache.get_memory_stats();
            prop_assert_eq!(stats.used_blocks, 0, "all KV blocks must be reclaimed");
            prop_assert_eq!(
                stats.used_blocks + stats.free_blocks,
                stats.total_blocks,
                "block count invariant must hold"
            );
            prop_assert_eq!(
                scheduler.get_memory_utilization(),
                0.0,
                "memory utilization must return to baseline"
            );
        }
    }
}
