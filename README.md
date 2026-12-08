# LLM RL post-training lab

CPU-reproducible experiments for diagnosing low-precision updates, scheduling rollout seeds, and understanding the PyTorch building blocks used in LLM post-training.

## Quickstart

Use Python 3.10–3.13 and a CPU build of PyTorch. The verified version is PyTorch 2.7.1.

~~~bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m diagnostics.bf16_underflow_lab
python -m diagnostics.seed_collision_audit
python -m components.flow_matching_toy
python -m pytest -v
~~~

## BF16 update rounding

A fixed-gradient SGD experiment separates the precision of a forward operator from the precision of parameter storage. Both paths start from the same representable values. The CPU BF16 autocast path retains an FP32 parameter for the optimizer. At a learning rate of 1e-6, the first update leaves **99.00%** of the BF16 parameters and **0.00%** of the FP32 master parameters unchanged. The weights in this fixture are deliberately split across two magnitude ranges. The small update is absorbed when it falls below half the local representable spacing. The rounded forward view can still look unchanged while the master weight moves.

![Percentage of changed weights and RMS movement over 64 SGD steps](assets/bf16_updates.png)

## Seed allocation

Adjacent parent seeds overlap when child samples use consecutive offsets. The scheduler hashes an explicit namespace and prompt ID into 256-aligned blocks within a 63-bit seed space. Sorted allocation and deterministic probing resolve hash ties and guarantee disjoint seeds within one call for a unique prompt set. For distributed runs, allocate the complete set together and share the mapping with the workers.

| Rollouts per prompt | Repeated seeds with adjacent parents | Repeated seeds with allocation |
| ---: | ---: | ---: |
| 4 | 381 | 0 |
| 8 | 889 | 0 |
| 16 | 1,905 | 0 |

Each row uses 128 synthetic prompt IDs. Counts measure repeated occurrences beyond the first.

## Components

| Component | Behavior verified by tests |
| --- | --- |
| [Causal attention](components/attention.py) | MHA, GQA, rotary position encoding and compact KV caching. Cached chunk outputs match full causal attention. |
| [LoRA](components/lora.py) | Frozen base weights, zero-initialized update and an equivalent merged inference layer. |
| [GRPO loss](components/grpo_loss.py) | Within-prompt reward normalization, clipping, a sampled reference KL penalty, and masked per-completion reduction. |
| [Flow matching](components/flow_matching_toy.py) | A learned two-dimensional velocity field and a simple Euler sampler with deterministic synthetic input. |

**21 tests passed** on Windows with Python 3.12 and PyTorch 2.7.1 CPU. These are standalone teaching components operating on synthetic tensors.

## References

[DeepSeekMath and GRPO](https://arxiv.org/abs/2402.03300) · [Grouped-query attention](https://arxiv.org/abs/2305.13245) · [RoFormer](https://arxiv.org/abs/2104.09864) · [LoRA](https://arxiv.org/abs/2106.09685) · [Flow Matching](https://arxiv.org/abs/2210.02747)
