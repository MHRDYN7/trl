# trl progress

This file tracks which tasks of the task trail in `explanation.md` are done.

Last updated: 31 Dec 2026, 9:32 AM (Dhaka)

Current task: Task 1

Done: 0 of 79

Status is one of: not started, in progress, done.


## Stage 1: The front door

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 1. Open the SFT script | not started | |
| 2. See how the trl command picks a subcommand | not started | |
| 3. Follow trl sft to the script | not started | |
| 4. Find the parser the script builds | not started | |

## Stage 2: Arguments and settings

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 5. Read TrlParser | not started | |
| 6. Trace a config file | not started | |
| 7. Read the SFT settings | not started | |
| 8. See what TRL changes from transformers | not started | |
| 9. Read the script and model settings | not started | |
| 10. See how model settings become PEFT and quantization configs | not started | |

## Stage 3: Building SFTTrainer

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 11. Follow SFTTrainer to its base classes | not started | |
| 12. List what the SFT trainer sets up | not started | |
| 13. Load the model from a name | not started | |
| 14. Find the tokenizer or processor | not started | |
| 15. Attach a PEFT adapter | not started | |
| 16. Choose the data collator | not started | |
| 17. Decide completion-only loss | not started | |
| 18. Find the training chat template | not started | |

## Stage 4: Preparing the SFT data

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 19. Trace dataset preparation | not started | |
| 20. Tell conversational data apart | not started | |
| 21. Tokenize a prompt and completion | not started | |
| 22. Build the labels | not started | |
| 23. Truncate and drop empty examples | not started | |
| 24. Pack sequences | not started | |
| 25. Collate a batch | not started | |
| 26. Keep packed sequences apart | not started | |

## Stage 5: One SFT training step

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 27. Trace compute_loss | not started | |
| 28. See the fused LM head | not started | |
| 29. Compute the loss and average it | not started | |
| 30. Scale the loss across devices | not started | |
| 31. Wrap the training step | not started | |
| 32. Log the SFT metrics | not started | |

## Stage 6: DPO

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 33. Open the DPO script | not started | |
| 34. Prepare preference pairs | not started | |
| 35. Collate chosen and rejected together | not started | |
| 36. Find the reference model | not started | |
| 37. Use the base model as the reference with PEFT | not started | |
| 38. Precompute the reference log-probabilities | not started | |
| 39. Get the policy log-probabilities | not started | |
| 40. Compute the log ratios | not started | |
| 41. Compute the sigmoid loss | not started | |
| 42. Compare other loss types | not started | |
| 43. Read the DPO reward metrics | not started | |

## Stage 7: Setting up GRPO

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 44. Open the GRPO script | not started | |
| 45. Set up the reward functions | not started | |
| 46. Read a reward function | not started | |
| 47. Decide whether GRPO needs a reference model | not started | |
| 48. See why GRPO has no collator | not started | |
| 49. Repeat prompts for groups | not started | |
| 50. Size the generation batch | not started | |

## Stage 8: GRPO generation and rewards

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 51. Reuse generated completions | not started | |
| 52. Group completions by length | not started | |
| 53. Trace generate | not started | |
| 54. Compare the generation backends | not started | |
| 55. Set up vLLM in colocate or server mode | not started | |
| 56. Copy the trained weights into vLLM | not started | |
| 57. Put the colocated engine to sleep | not started | |
| 58. Start a vLLM server | not started | |
| 59. Score the completions | not started | |
| 60. Gather rewards across processes | not started | |
| 61. Compute group advantages | not started | |
| 62. Compare the advantage options | not started | |
| 63. Handle unscorable completions | not started | |

## Stage 9: The GRPO loss

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 64. Trace the GRPO loss | not started | |
| 65. Find the old log-probabilities | not started | |
| 66. Compute the importance sampling ratio | not started | |
| 67. Clip the ratio | not started | |
| 68. Compare other GRPO loss types | not started | |
| 69. Add the KL penalty | not started | |
| 70. Reduce the loss | not started | |
| 71. Correct for vLLM sampling | not started | |
| 72. Mask off-policy and low-entropy tokens | not started | |

## Stage 10: Logging, callbacks, distributed training and the whole journey

| Task | Status | Tricky or still unclear |
| --- | --- | --- |
| 73. Log GRPO metrics and completions | not started | |
| 74. Sync the reference model | not started | |
| 75. Log completions with a callback | not started | |
| 76. Unwrap the model for generation | not started | |
| 77. Prepare a reference model for DeepSpeed or FSDP | not started | |
| 78. Launch on several GPUs | not started | |
| 79. Tell the journey of one GRPO step | not started | |
