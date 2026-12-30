# 隐藏测试依据表

`hidden/test_hidden.py` 有 14 条测试，共 158 个情形（`cases.py`），一条测试里任一情形失败即失败，报告列出所有失败情形及其条款号。每个情形限 12 秒处理器时间（test_13 为 60 秒），不受机器忙闲影响。
期望值来自契约公式或 `model.py`。**`model.py` 是只凭 `docs/CONTRACT.md` 写成的独立模型，与参考解不共享代码**：编写时没有读过参考实现；它用纯 Python 列表计算，不使用设备层。
`programs.py` 生成随机程序，在模型和被测实现上各执行一遍，并用模型算出每一步的成本上限。

题面依据：“every statement in both parts must hold for all sequences of calls that Part I allows, not only for the samples above.” 除 test_13 比较规模放大 4 倍时的 CPU 时间之比（连续三次都超才算失败）外，全部用计量器读数或数值判定，不受机器快慢影响。

## 按测试

| 测试 | 情形数 | 契约条款与原文 |
|---|---|---|
| test_01_shared_subgraphs | 8 | 3.3 “one *contribution* for every time a used op has it as an input”；9.1 “passes its contributions on once per call”；9.2；题面现象 1 |
| test_02_only_used_ops | 12 | 3.2 “Tensors that are not reached take no part: their hooks are not called”；9.1 “only for its reached inputs” |
| test_03_handling_order_and_hooks | 13 | 3.4 “the one created last first”；3.5 “once per call, with the complete gradient”；1.1 “the argument of a hook” |
| test_04_consume_and_failure | 11 | 3.7 “raises `GradError` before anything else happens”；3.8 “No `x.grad` has changed then”；7.4 “before the next tensor is handled” |
| test_05_values_are_independent | 13 | 1.1 “Changing one tensor in place never changes what can be read from any other tensor”；1.2；1.3；7.1 “do no work and allocate nothing”；题面“reading `x.grad` or calling `detach()`” |
| test_06_in_place_storage | 11 | 7.2 “write into the storage that is there … unless the old value is held by something else at that moment”，“Something that held the value earlier, but no longer does, does not count” |
| test_07_what_ops_save | 10 | 7.3 表格逐行；“An op does not keep the *values* of its inputs beyond this table”；7.5 上限；8 |
| test_08_release_during_call | 10 | 9.3 “plus the cells of the *pending* gradients, plus 4 times the size of the op”；7.4；题面“`backward` peaks” |
| test_09_rows_and_slices | 10 | 9 “for `x[...]` and `take`, the cells of the result only”；9.2；9.3 “All contributions to a tensor together are one pending gradient”；题面现象 2 |
| test_10_higher_order | 13 | 3.9 “differentiated again, to any order”，“that addition is recorded as well”；9.2 “With `create_graph` …” |
| test_11_checkpoint | 17 | 6、6.1 “`fn` is called once by `checkpoint` itself, and once in each call that uses the op”；6.2 “a single op”；7.6 |
| test_12_optimizers | 13 | 4.1 至 4.3 的公式；7.2；10 “never has more than 2 L + 64 cells more than before live”；题面“optimizer steps that allocate the model several times over” |
| test_13_depth_and_width | 9 | 5 “limited by memory only, in particular not by Python's recursion limit”；9.4 “grows in proportion”；题面“`RecursionError` in long chains” |
| test_14_random_programs | 8 | 整份契约：每条指令后的值、grad、异常类型、hook 记录、fn 调用次数与独立模型比较，并检查 7.1、7.2、7.5、9.2、9.3、10 的上限 |

## 按情形

说明以条款号开头。

### test_01_shared_subgraphs

- `case_diamond_values`：3.3: a gradient is the sum of one contribution per use; here z = 2 x^4.
- `case_same_input_twice`：3.3: each time an op has a tensor as an input gives one contribution.
- `case_doubling_paths`：9.1, 9.2: 2^30 paths, but every op passes on once: work stays linear.
- `case_squaring_paths`：9.1, 9.2: a chain y = y*y has 2^30 paths.
- `case_nested_diamonds`：3.3, 9.1: diamonds in a row keep the gradient and the cost of one pass.
- `case_fan_out`：3.3, 9.2: a hundred uses of one tensor, linear work and allocation.
- `case_shared_matmul`：3.3, 9.1, 9.2: a product used four times is differentiated once.
- `case_two_outputs_shared`：3.1, 3.3: two outputs over a shared subgraph add up; each op is used once.

### test_02_only_used_ops

- `case_unused_branch_not_computed`：3.2, 9.2: ops that lead to no input of grad() are not used and cost nothing.
- `case_unused_branch_not_consumed`：3.2, 3.7: grad() consumes only the ops it uses.
- `case_ops_below_inputs`：3.2: an op none of whose inputs is reached is not used, so it is not consumed.
- `case_unreached_input`：3.6: an unreached input gives None with allow_unused, else GradError before anything else.
- `case_unreached_hooks_silent`：3.2: tensors that are not reached take no part: their hooks are not called.
- `case_one_sided_matmul`：3.2, 9.1: only the reached side of a matmul gets a contribution.
- `case_grad_leaves_x_grad`：3.6: grad() changes no x.grad.
- `case_same_input_listed_twice`：3.6, 1.1: the same tensor may be listed twice; each result has a value of its own.
- `case_output_is_input`：3.3: the gradient of an output includes its seed.
- `case_irrelevant_output`：3.2: an output that leads to no input is not reached: no hooks, nothing consumed.
- `case_consumed_op_that_is_not_used`：3.2, 3.7: a consumed op none of whose inputs leads to an input of grad() is not used by it.
- `case_constants_and_recording`：2.2: recorded iff recording is on and an input requires a gradient; all else are leaves.

### test_03_handling_order_and_hooks

- `case_order_last_created_first`：3.4: reached tensors are handled, the one created last first.
- `case_hooks_chain`：3.5: hooks run in registration order; each gets the replacement of the one before.
- `case_hook_once_per_call_total`：3.5: a hook runs once per call with the complete gradient.
- `case_replacement_reaches_everything`：3.5: the op of x, x.grad and the result of grad get the replacement.
- `case_hook_on_output_sees_seed`：3.3, 3.5: the complete gradient of an output is its seeds plus contributions.
- `case_hook_bad_returns`：3.5: TypeError for a non-tensor, ValueError for another shape, None keeps the gradient.
- `case_hook_argument_state`：3.5, 3.9: without create_graph hooks run unrecorded on a tensor that needs no gradient.
- `case_hook_mutating_argument`：1.1, 3.5: changing the argument in place and returning None leaves the gradient as it is.
- `case_saved_hook_argument`：1.1: a tensor a hook keeps does not change with later calls or other changes.
- `case_hook_returns_own_tensor`：1.1: a returned tensor is used with its value of that moment and is never changed.
- `case_hook_starts_other_call`：3.5: a hook may start calls on a graph that does not take part.
- `case_handles`：3.5: remove() takes one hook away; a tensor without gradient refuses hooks.
- `case_hook_of_dropped_tensor`：3.2, 3.4: an intermediate the program no longer holds is still reached and its hooks run.

### test_04_consume_and_failure

- `case_second_backward`：3.7: a consumed op makes the call fail before anything happens.
- `case_retain_graph`：3.7: retain_graph keeps the graph; its default is create_graph.
- `case_partly_consumed`：3.7: a call that meets one consumed op consumes nothing and calls no hook.
- `case_consumed_without_saved_values`：3.7: ops that need nothing but the gradient are consumed like the others.
- `case_hook_raises`：3.8: a raising hook changes no grad and consumes all ops of the call.
- `case_hook_raises_retained`：3.8: with retain_graph the graph can be used as before.
- `case_bad_return_consumes`：3.8: a return value that is not allowed fails like an exception.
- `case_failure_releases`：7.4: when a call fails, all its ops are released before the exception reaches the caller.
- `case_release_before_next_tensor`：7.4, 9.3: a consumed op releases what it saved before the next tensor is handled.
- `case_consumed_op_releases_inputs`：7.4, 7.5: after consumption the op no longer holds its inputs, so their grads go with them.
- `case_seed_errors`：3.1: GradError for an output without gradient or a missing seed, ValueError for a wrong shape.

### test_05_values_are_independent

- `case_detach_independent`：1.1, 7.1: detach shares the value for free and neither side sees the other change.
- `case_clone_independent`：1.1, 7.1: clone does no work, recorded or not.
- `case_reshape_independent`：1.1, 7.1: reshape does no work and allocates nothing; the values are separate.
- `case_grad_attribute_independent`：1.1, 7.1: reading and setting x.grad is free; copies change independently.
- `case_grad_results_independent`：1.1: results of grad and the seed have values of their own.
- `case_grads_of_one_call_independent`：1.1: two grads written by one call accumulate and change separately.
- `case_seed_changed_afterwards`：1.1, 7.1: the seed is used with the value it has at the call.
- `case_state_dict_independent`：1.1, 4.2: state_dict entries and load_state_dict sources are not tied to the optimizer.
- `case_assign`：1.1, 1.2, 7.1: assign_ shares for free, returns the tensor, later changes stay local.
- `case_recorded_values_kept`：1.3: ops keep the values their inputs had; the gradient still goes to the input.
- `case_recorded_constants_kept`：1.3: a constant input changed afterwards does not change the gradient.
- `case_in_place_rules`：1.2: in place only on leaves (GradError), same shape (ValueError), returns self, not recorded.
- `case_grad_setter_rules`：3.6: x.grad takes only the value; ValueError for another shape, GradError without gradient.

### test_06_in_place_storage

- `case_sole_holder`：7.2: with one holder every in-place method writes into the storage that is there.
- `case_held_by_detach`：7.2: another live tensor forces one new value; when it is gone, nothing again.
- `case_holder_gives_up`：7.2: what held the value earlier, but no longer does, does not count.
- `case_held_by_reshape_and_clone`：7.1, 7.2: reshape and clone hold the same value, so a change on either side copies once.
- `case_held_by_grad`：7.1, 7.2: a grad that holds the value counts as a holder.
- `case_saved_by_op`：7.2, 7.3: an op that saved the value counts until it is consumed.
- `case_released_by_consumption`：7.2, 7.4: a consumed op no longer holds what it saved; a retained one does.
- `case_released_by_dropping`：7.2, 7.4: an op whose result can no longer be reached is released at once.
- `case_not_saved_by_op`：7.3, 7.2: ops that save nothing for any input leave the storage to the leaf.
- `case_one_sided_saves`：7.3: only the operand the other gradient needs is saved.
- `case_accumulate_in_place`：7.2: adding to an existing x.grad writes into it unless something else holds its value.

### test_07_what_ops_save

- `case_saves_mul_div`：7.3: a*b saves the other operand; a/b saves b, and for b also the result.
- `case_saves_matmul`：7.3: matmul saves the other factor, for each side that needs a gradient.
- `case_saves_result`：7.3: exp, sqrt, tanh and relu save the result only; the input value is released.
- `case_saves_result_of_dropped`：7.3, 7.5: the saved result stays when the program drops the tensor.
- `case_saves_log_logsumexp`：7.3: log saves the input, logsumexp the input and the result.
- `case_saves_nothing_arithmetic`：7.3: + - neg and ops with a number save nothing of those inputs.
- `case_saves_nothing_shapes`：7.3, 7.1: sum, mean, reshape, clone and T save nothing.
- `case_saves_nothing_rows`：7.3, 7.5: indexing, slicing, take and concat save nothing; row lists are not cells.
- `case_saves_chain`：7.3, 7.5: a chain of ops that save nothing holds its last value only.
- `case_saves_nothing_unrecorded`：2.2, 7.3: unrecorded ops keep nothing of their inputs.

### test_08_release_during_call

- `case_release_step_by_step`：9.3, 7.4: while hooks run, only unreleased saves and pending gradients are held.
- `case_peak_of_long_chain`：9.3: gradients of handled tensors are not kept; the peak is bounded by one op.
- `case_pending_freed_before_leaf`：9.3: at the last hook only the destination's gradient is pending.
- `case_peak_with_saved_constants`：9.3, 7.5: a constant saved by many ops counts once; gradients do not pile up.
- `case_retained_grads_end`：7.5, 9.3: a retained grad lasts while its tensor or an unreleased op using it does.
- `case_grad_holds_results_only`：7.5, 3.6: after grad() only the program's tensors and the results remain.
- `case_dropped_graph_freed`：7.4, 7.5: dropping a graph frees it by reference counting alone.
- `case_hook_on_graph_freed`：7.4: hooks do not keep a dropped graph or its saved values alive.
- `case_matmul_chain_release`：9.3, 7.4: saved factors go as soon as their product has been differentiated.
- `case_replaced_gradient_not_kept`：9.3, 3.5: once a hook has replaced a gradient, only the replacement is pending.

### test_09_rows_and_slices

- `case_rows_in_a_loop`：9.2, 9.3: indexing row by row costs the rows, not the whole tensor each time.
- `case_slices_sliding`：9.2, 2.1: overlapping slices add up and stay linear.
- `case_take_in_a_loop`：9.2, 3.3: repeated rows count each time; take costs its result.
- `case_take_repeated`：2.1, 3.3: take with repeated and negative rows.
- `case_rows_mixed_with_dense`：3.3, 1.1: rows and whole contributions add up without touching other gradients.
- `case_rows_with_seed`：1.1, 3.3: a seed that becomes a gradient is not changed by rows added to it.
- `case_rows_hook_complete`：3.5: the hook of a sliced tensor runs once, after all rows arrived.
- `case_rows_of_non_leaf`：9.2, 3.6: rows of an intermediate stay linear; retain_grad sees the sum.
- `case_index_semantics`：2.1: indices, slices and rows mean what they mean for a Python sequence.
- `case_concat_of_rows`：2.1, 3.3, 9.2: rows put together again give the same value and gradient.

### test_10_higher_order

- `case_cubic_three_orders`：3.9: gradients can be differentiated again, to any order.
- `case_second_exp_tanh`：3.9, 3.3: second derivatives of exp and tanh.
- `case_second_log_div_sqrt`：3.9, 3.3: second derivatives of log, division and sqrt.
- `case_second_logsumexp_matmul`：3.9: Hessian-vector products through logsumexp and matmul.
- `case_second_shape_ops`：3.9: second derivatives through rows, concat, reshape, sum, mean and T.
- `case_backward_accumulates_history`：3.9: adding to an existing x.grad under create_graph is recorded.
- `case_history_dropped_without_create_graph`：3.9, 1.1: without create_graph an x.grad that is added to has no history afterwards.
- `case_create_graph_under_no_grad`：3.9: with create_graph recording is on during the call.
- `case_hook_under_create_graph`：3.5, 3.9: a replacement computed in a hook is part of the history.
- `case_seed_with_history`：3.1, 3.9: the seed is the given tensor, so a gradient can be differentiated in it.
- `case_create_graph_cost_and_release`：9.2, 7.4: with create_graph rows include their input; dropping the gradient frees it.
- `case_history_in_grad_is_freed`：7.4, 7.5: an x.grad with history does not keep a graph alive once everything is dropped.
- `case_second_through_consumed`：3.7, 7.3: a gradient of exp leads back into exp's op; consumed, it raises.

### test_11_checkpoint

- `case_checkpoint_equals_direct`：6.1: values and gradients are those of calling fn directly.
- `case_checkpoint_call_counts`：6.1, 3.2: fn runs once in checkpoint and once in each call that uses the op.
- `case_checkpoint_nested_counts`：6.1: an inner fn runs in each call of the outer fn and once more for its own contributions.
- `case_checkpoint_captured`：6, 6.1: captured tensors, leaf or not and ancestors of args or their descendants, get gradients.
- `case_checkpoint_argument_by_closure`：6.1: an argument fn also reaches by its closure gets both parts of the gradient.
- `case_checkpoint_hooks`：6.2, 3.4, 3.5: hooks of args and captured run once each, complete, in their turn.
- `case_checkpoint_replacement_into_fn`：6.2, 3.5: a replacement at the result is what the op passes on.
- `case_checkpoint_partial_inputs`：9.1, 3.2: grad() of one side calls only the hooks that are reached.
- `case_checkpoint_args_saved`：6.3, 1.3, 7.3: all args are saved, so changing an argument later does not matter.
- `case_checkpoint_recording_rules`：6, 2.2: the result is recorded only if recording is on and an arg or captured needs it.
- `case_checkpoint_second_order`：6.1: values and gradients to any order.
- `case_checkpoint_storage`：6.1, 7.3, 7.5: after checkpoint only the args and the result are held.
- `case_checkpoint_first_call_saves_nothing`：7.6: while checkpoint calls fn, the ops in fn save nothing.
- `case_checkpoint_release_after_call`：7.4: a consumed checkpoint lets go of its args and of what fn captured.
- `case_checkpoint_in_place_after`：7.2, 7.3: the saved args, also constant ones, count until the op is consumed.
- `case_checkpoint_cost`：9: for a checkpoint the size is that of all ops in fn, which count once more.
- `case_checkpoint_unused_inner_not_called`：3.2, 6.1: an inner checkpoint that leads to no input of grad() passes nothing on.

### test_12_optimizers

- `case_sgd_plain_and_decay`：4.1: p -= lr * (grad + wd * p); no momentum, no state.
- `case_sgd_momentum`：4.1: v = d first, then momentum*v + d; nesterov uses d + momentum*v.
- `case_adam_formulas`：4.1: the Adam update with weight decay, t counted per parameter.
- `case_adam_skips_without_grad`：4.1, 4.2: a step without grad does not count and creates no state.
- `case_lr_and_duplicates`：4: lr can change between steps; a tensor listed twice counts once.
- `case_step_uses_current_values`：4.1, 1.3: a step records nothing and earlier ops keep the values they were recorded with.
- `case_step_storage_and_work`：10, 7.2: at most 16P+64 work, 2L+64 temporary cells; only new states stay.
- `case_step_copies_shared`：7.2, 10: a parameter or state held elsewhere gets one new value; the holder keeps the old.
- `case_state_round_trip`：4.2, 7.1: state_dict and load_state_dict are free and restore lr, t, m and v.
- `case_zero_grad_and_state_release`：4.2, 7.1, 7.5: zero_grad is free and sets None; optimizer states end with the optimizer.
- `case_clip`：4.3, 10: the norm over all grads, scaled only above max_norm; at most 4P+64 work.
- `case_clip_shared_grads`：1.1, 4.3, 7.2: grads that share a value are each scaled once; the source is untouched.
- `case_clip_drops_history`：4.3, 3.9: clip records nothing; a grad it changes has no history.

### test_13_depth_and_width

- `case_deep_chain`：5: 20000 ops can be recorded, differentiated and dropped.
- `case_deep_drop_frees`：5, 7.4: a deep graph is freed without recursion and without the collector.
- `case_wide_fan_out`：5: a tensor used many times.
- `case_deep_second_order`：5, 3.9: second derivatives of a long chain.
- `case_deep_inside_checkpoint`：5, 6: a checkpoint over a long chain.
- `case_time_chain`：9.4: backward over a chain is linear.
- `case_time_fan_out`：9.4: many uses of one tensor and many hooks on the way are linear.
- `case_time_many_inputs`：9.4: many inputs and outputs of one call, and an op with many inputs.
- `case_time_rows`：9.4: a row by row loop is linear in the number of ops.

### test_14_random_programs

- `case_random_graphs`：1-3, 7-9: ops and calls only.
- `case_random_in_place`：1, 7.2: in-place changes and aliases.
- `case_random_hooks`：3.5, 3.8: hooks, also failing ones.
- `case_random_checkpoints`：6, 7.6: checkpoints.
- `case_random_higher_order`：3.9: second order.
- `case_random_optimizers`：4, 10: optimizers, clip and state dicts.
- `case_random_everything_a`：1-10: all of the contract on integer values.
- `case_random_everything_b`：1-10: all of the contract, with inexact ops.
