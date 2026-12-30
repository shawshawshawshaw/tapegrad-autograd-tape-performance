# tapegrad contract

This document is the reference for tapegrad. Part I says what the framework computes; the code in this repository already does all of it. Part II says
what that may cost; the code in this repository misses most of it. Both parts hold for every sequence of calls that Part I allows, not only for typical training loops.

Numbers are 64-bit floats. Where this document gives a formula, a relative error of 1e-9 (or an absolute one of 1e-12) is allowed. When all inputs and
intermediate results are integers below 2^50 in magnitude, results are exact.

---

# Part I. Behaviour

## 1. Tensors are values

`Tensor(data, requires_grad=False)` has a fixed `shape` and a value. `tolist()` and `item()` read the value. `shape`, `requires_grad` and `is_leaf` are read-only.

**1.1** Every tensor has a value of its own. Changing one tensor in place never changes what can be read from any other tensor, whatever way the
other one was obtained: `detach`, `clone`, `reshape`, `x.grad`, the argument of a hook, the result of `grad`, an entry of `state_dict()`, and so on.
The same holds for tensors handed to the framework (`backward(gradient)`, `grad(..., grad_outputs)`, `x.grad = g`, `load_state_dict`, `assign_`, the return
value of a hook): the framework uses the value they have at that moment, and never changes them.

**1.2** In-place methods: `assign_(other)`, `add_(other, alpha=1.0)`, `mul_(other)`, `fill_(number)`, `zero_()`. `other` is a tensor of the same shape
(`ValueError` otherwise); for `mul_` it may also be a number. They return the tensor itself and are not recorded: they change the value and nothing else.
They are allowed on leaves only, whether or not these require a gradient; on any other tensor they raise `GradError`.

**1.3** A recorded op works with the values its inputs had when it was recorded. Changing an input in place afterwards affects neither the gradients
computed through that op nor where they go: the gradient still goes to that input.

## 2. Recording

**2.1** The *ops* are `+ - * /` (with broadcasting; one side may be a number), unary `-`, `exp`, `log`, `sqrt`, `tanh`, `relu`, `matmul` (or `@`; two matrices, with
`transpose_a` and `transpose_b`), `T`, `reshape`, `clone`, `sum(axis=None, keepdims=False)`, `mean`, `logsumexp` (last axis, kept with length 1), `x[i]` and `x[start:stop]` (axis 0; no step),
`take(rows)` (axis 0; rows may repeat), `concat(tensors)` (axis 0) and `checkpoint` (section 6). The derivative of `relu` at 0 is 0. Each of them
returns a new tensor, its *result*. Indices, slices and rows mean what they mean for a Python sequence (negative ones count from the end,
`IndexError` if out of range). Everything else (`nn`, the losses) is put together from these.

**2.2** An op is *recorded* if recording is on and at least one input requires a gradient. Its result then requires a gradient and is not a leaf. All other
tensors are leaves. Recording is on by default; `no_grad()` turns it off and `enable_grad()` on, for the duration of a `with` block. `detach()` returns a leaf that
does not require a gradient.

## 3. Differentiation

`x.backward(gradient=None, retain_graph=None, create_graph=False)` and `grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False)`.
Below, *call* means one call of either.

**3.1 Seeds.** The outputs (for `backward`, `x`) must require a gradient, else `GradError`. The seed of an output is the given tensor, which must have the shape of
the output (`ValueError` otherwise), or 1 if the output has exactly one cell (`GradError` if none is given and it has more). An output that is given twice counts twice.

**3.2 Reached tensors.** For `backward`, a tensor is *reached* if it requires a gradient and is `x` or can be found from `x` by going from results to inputs. For `grad`, it must also be
one of `inputs`, or lead to one of them in the same way. An op is *used* if its result is reached and, for `grad`, at least one of its inputs is too.
Tensors that are not reached take no part: their hooks are not called.

**3.3 Gradients.** The gradient of a reached tensor is the sum of its seeds and of one *contribution* for every time a used op has it as an input. The contribution
is the usual derivative, applied to the gradient of the result of the op.

**3.4 Order.** Reached tensors are handled one after the other, the one created last first (the constructor and the ops create tensors; a result is created when its op is finished).
Handling a tensor means: its gradient is complete; its hooks are called; if it is the result of a used op, the op passes its contributions on.

**3.5 Hooks.** `x.register_hook(fn)` (`GradError` if `x` does not require a gradient) returns a handle with `remove()`. When `x` is handled, its hooks are called in the order
in which they were registered, once per call, with the complete gradient. A hook returns `None` to leave the gradient as it is, or a tensor of the same shape to replace it
(`TypeError` for other things, `ValueError` for another shape). The next hook, the op of `x`, `x.grad` and the result of `grad` get the replacement. Unless `create_graph` is set, recording is off while hooks run, and the
tensor they are given does not require a gradient. A gradient that a hook replaces is released as soon as the hook returns. Hooks may start other calls, on graphs that do not take part in this one. They may not add or remove hooks of reached tensors.

**3.6 `backward`** adds the gradient of every reached leaf to its `grad`, and also that of reached non-leaves for which `retain_grad()` was called. `x.grad` is `None` until there is something to
add to. Reading `x.grad` gives a tensor with the value it has now, and with its history if it has one (3.9). `x.grad` may be set to `None` or to a tensor of the same shape, of which it takes the value only (`ValueError` for another shape; `GradError` if `x` does not require
a gradient). **`grad`** returns a tuple with the gradient of each input, and changes no `x.grad`. For an input that is not reached it returns `None` if `allow_unused` is set and
raises `GradError` otherwise, before anything else happens. The same tensor may be listed more than once.

**3.7 Use of the graph.** A call *consumes* the ops it uses, unless `retain_graph` is true. `retain_graph` defaults to the value of `create_graph`. A call that would use an op that has
been consumed raises `GradError` before anything else happens: no hook is called, no op is consumed, no `grad` changes. This holds for all ops alike, also for those that need nothing but the gradient.

**3.8 Failure.** If a hook raises, or returns something that is not allowed, the exception goes to the caller. No `x.grad` has changed then. The ops used by the call are all consumed,
unless `retain_graph` is true, in which case the graph can be used as before.

**3.9 `create_graph`.** With `create_graph=True` recording is on during the call, and the gradients (in hooks, in `x.grad`, returned by `grad`) are results of recorded ops, so that they can be
differentiated again, to any order. (2.2 applies to these ops too: a gradient that depends on no tensor that requires a gradient, like the second derivative of `x * x`, does not require one.) When `backward` adds to an existing `x.grad`, that addition is recorded as well. Without `create_graph` gradients have no history, and an `x.grad` that is added to has none
afterwards.

## 4. Optimizers

`SGD(params, lr, momentum=0.0, weight_decay=0.0, nesterov=False)` and `Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`. `lr` can be changed between steps. A tensor that is
listed twice counts once.

**4.1** `step()` changes the value of every parameter `p` whose `grad` is not `None`, as follows, and changes no `grad`. With `d = p.grad + weight_decay * p`:

- SGD without momentum: `p -= lr * d`. With momentum: `v = d` in the first step of `p` and `v = momentum * v + d` later; then `p -= lr * v`, or with `nesterov`, `p -= lr * (d + momentum * v)`.
- Adam: `t += 1`, `m = b1 * m + (1 - b1) * d`, `v = b2 * v + (1 - b2) * d * d`, `p -= lr * (m / (1 - b1**t)) / (sqrt(v / (1 - b2**t)) + eps)`. `t`, `m` and `v` start at 0 and belong to `p`: steps in which `p` has no
  `grad` do not count and change nothing.

**4.2** `zero_grad()` sets every `grad` to `None`. `state_dict()` returns `{"lr": lr, "state": [...]}` with one dict per parameter, in order: empty before the first step of that parameter, else `{"v": tensor}` (SGD
with momentum) or `{"t": int, "m": tensor, "v": tensor}` (Adam). `load_state_dict` takes such a dict.

**4.3** `clip_grad_norm_(params, max_norm)` returns the root `n` of the sum of the squares of all cells of all `grad`s (a tensor listed twice counts once). If `n > max_norm`, every `grad` is multiplied by `max_norm / n`.

Optimizers and `clip_grad_norm_` record nothing. A `grad` they change has no history.

## 5. Size and depth

The number of ops that can be recorded, differentiated and dropped is limited by memory only, in particular not by Python's recursion limit. That goes for chains of ops as well as for tensors that are used
many times. *(This one the present code does not keep either.)*

## 6. Checkpoints

`checkpoint(fn, *args)` calls `fn` with tensors that have the shapes and values of `args`, and returns what `fn` returns, which must be one tensor computed by at least one op in `fn`. It is one op. Its inputs are the `args` and the *captured* tensors: those
that require a gradient and are used by ops inside `fn` although they are neither `args` nor computed by `fn`.

**6.1** Values and gradients are those of calling `fn(*args)` directly, to any order. The op saves its arguments, not what is computed inside. To pass its contributions on, it calls `fn` again.
`fn` is called once by `checkpoint` itself, and once in each call that uses the op. (If `fn` has a checkpoint inside, that one's function is called by each of these calls of `fn`, and once more when it passes on its own contributions.)

**6.2** Seen from outside it is a single op, handled when its result is handled. Hooks of `args` and captured tensors are called as section 3 says: once, with the complete gradient, in their turn.

**6.3** `fn` must compute the same thing each time, and must not change tensors in place, start calls or register hooks. Captured tensors must keep their values
as long as the op may be used. (For `args` this is not required: 1.3 holds.)

---

# Part II. Cost

Cost is what the meter of `tapegrad/device.py` counts, in cells. *Cells of* a tensor means the number of its cells. `device.array` and `device.tolist`, when called to pass in data or read it out, are not part of any limit below.

## 7. Storage

**7.1 Sharing.** `detach`, `clone`, `reshape`, `assign_`, reading and setting `x.grad`, `zero_grad`, `state_dict`, `load_state_dict` and creating a seed from a given tensor do no work and allocate nothing: the tensors involved *hold the same value*.

**7.2 Changing in place.** An in-place method, adding to an existing `x.grad`, `clip_grad_norm_` and the parameter updates and states of an optimizer write into the storage that is there, and allocate nothing for the new value,
unless the old value is held by something else at that moment: another live tensor, a `grad`, the state of an optimizer, or an op that saved it and has not released it. Only then is storage for one new value allocated.
Something that held the value earlier, but no longer does, does not count.

**7.3 What ops save.** A recorded op saves, for the inputs that require a gradient, only what this table lists. It saves nothing for the others.

| op | for the first input | for the second input |
|---|---|---|
| `a * b` | b | a |
| `a / b` | b | b and the result |
| `matmul(a, b)` | b | a |
| `exp`, `sqrt`, `tanh`, `relu` | the result | |
| `log` | the input | |
| `logsumexp` | the input and the result | |
| `checkpoint` | all `args`, always | |
| all others | nothing | nothing |

Numbers, shapes and row lists are not cells. An op does not keep the *values* of its inputs beyond this table, even though it has to remember where gradients go. `checkpoint` also keeps its function, and with it
whatever that function refers to, until the op is released. (Where this closes a cycle, because the function refers to a tensor whose `grad` has the checkpoint in its history, 7.4 and 7.5 make no promise.)

**7.4 Release.** A consumed op releases what it saved, and also its inputs, as soon as it has passed its contributions on, before the next tensor is handled. If the call fails, all ops it uses are released before the exception reaches the caller.
An op that is no longer needed, because neither its result nor a result computed from it can be reached by the program, is released at once.

**7.5 Limit.** Between calls into the framework, `live` is at most 64 cells more than the sum of the cells of all values that are held by

- live tensors,
- `grad`s, where the `grad` of a tensor exists as long as that tensor or an unreleased op that has it as an input,
- recorded ops that have not been released, according to 7.3,
- the states of optimizers, according to 4.2 (after a step without a `grad`: none),

where a value that is held several times counts once, except that `grad`s written by one call, and the states of optimizers, always count separately. All this works by reference counting alone, without the garbage collector (`gc.disable()`).

**7.6 First call of a checkpoint.** While `checkpoint` calls `fn`, the ops in `fn` save nothing.

## 8. Ops

An op outside a call allocates its result and at most 8 cells more. `no_grad` or not makes no difference to this. (For `checkpoint`: the ops in `fn` do.)

## 9. Differentiation

The *size* of a used op is: the cells of its result plus the cells of its reached inputs; for `x[...]` and `take`, the cells of the result only. For `matmul` its *product* is
rows * inner * columns. For a checkpoint both are the totals for all ops in `fn`, and the ops in `fn` count once more for being computed again,
this time with the cells of all their inputs, reached or not.

**9.1** Each used op passes its contributions on once per call, and only for its reached inputs.

**9.2** Let A be the sum of the sizes of all used ops and of the cells of all reached tensors, and M the sum of the products. A call allocates at most 4A + 64 cells and does at most 8 (A + M) + 64 cells of work.
With `create_graph`, the size of `x[...]` and `take` includes the cells of the reached input like that of the others.

**9.3** Without `create_graph` and `retain_graph`, `live` during a call stays within the limit of 7.5, plus 64, plus the cells of the *pending* gradients, plus 4 times the size of the op that is
passing its contributions on (while hooks run: nothing). Pending are the gradients of the reached tensors that have received a seed or contribution and whose handling is not finished, and until the end of the call those that
go to an `x.grad` or a result of `grad`. All contributions to a tensor together are one pending gradient; one that a hook replaces stops being pending as soon as the hook returns.

**9.4** The time a call takes in Python grows in proportion to the number of used ops and their inputs (sorting them is fine).

## 10. Optimizers

For P the cells of all parameters that have a `grad` and L those of the largest one: `step()` does at most 16 P + 64 cells of work and `clip_grad_norm_` at most 4 P + 64. Apart from what 7.2 allows and new states in the first
step of a parameter, `step()` never has more than 2 L + 64 cells more than before live at any time, and keeps none of them afterwards. `clip_grad_norm_` allocates at most 64.
