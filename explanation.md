# trl: a task trail through the code

You don't need to know anything about TRL's internals to start. Task 1 opens `trl/scripts/sft.py`, the script behind `trl sft`, and each task sends you to the next place. The trail follows the main path through three trainers: SFT, then DPO, then GRPO in the most depth, since you have already run GRPO alignment work. Other trainers (reward modeling, KTO, RLOO, distillation, async GRPO) and the vision-language paths are left out. By the end you will have opened the files, classes and methods on that main path.

How to use it:

1. Do the tasks in order. Each one starts from where the last one sent you.
2. Find the code yourself, using "go to definition" and search in Cursor.
3. Write your findings under Notes, and name the file and method where you found them.
4. At the end of each stage, stop and get your notes checked before moving on.

## Stage 1: The front door

Level: find it. You need to know nothing yet.

### Task 1. Open the SFT script

Look at: `trl/scripts/sft.py`, the function `main`

Figure out: Read `main` from top to bottom. Write down what it loads, what it builds, and what it does at the end.

Notes:

Next: The command `trl sft` runs this script. The `trl` command is declared in `pyproject.toml` under `[project.scripts]`. Follow it to `trl/cli/main.py`.

### Task 2. See how the trl command picks a subcommand

Look at: `trl/cli/main.py`, `main` and `_build_parser`, and `trl/cli/commands/__init__.py`

Figure out: List the subcommands the `trl` command offers. Find which class handles `trl sft`.

Notes:

Next: Open `trl/cli/commands/training.py` and read `TrainingCommand.run`.

### Task 3. Follow trl sft to the script

Look at: `trl/cli/commands/training.py`, `TrainingCommand.run`

Figure out: Find the three ways this method can start the training script. Write what decides between them.

Notes:

Next: Back in `trl/scripts/sft.py`, look at the block under `if __name__ == "__main__":` and at `make_parser`.

### Task 4. Find the parser the script builds

Look at: `trl/scripts/sft.py`, `make_parser`

Figure out: List the four dataclasses the parser is built from. Write what `main` receives from `parse_args_and_config`.

Notes:

Next: The parser class is `TrlParser`. Open `trl/scripts/utils.py` and find it.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 2: Arguments and settings

Level: find it, then explain it. Start in `TrlParser`.

### Task 5. Read TrlParser

Look at: `trl/scripts/utils.py`, `TrlParser.__init__` and `TrlParser.parse_args_and_config`

Figure out: Find which class `TrlParser` inherits from, and in which file that class lives. Find the one field name a dataclass is not allowed to have.

Notes:

Next: `parse_args_and_config` looks for `--config` in the arguments. Read that branch.

### Task 6. Trace a config file

Look at: `trl/scripts/utils.py`, `TrlParser.parse_args_and_config` and `TrlParser.set_defaults_with_config`

Figure out: A YAML config has an `env` section and a setting such as `learning_rate: 1e-5`. Trace what happens to each. Then say which wins if the command line also passes `--learning_rate 2e-5`.

Notes:

Next: One of the four dataclasses is `SFTConfig`. Open `trl/trainer/sft_config.py`.

### Task 7. Read the SFT settings

Look at: `trl/trainer/sft_config.py`, the class `SFTConfig`

Figure out: List the settings that `SFTConfig` adds for data preprocessing, with their defaults: `dataset_text_field`, `max_length`, `packing`, `packing_strategy`, `padding_free`, `completion_only_loss` and `assistant_only_loss`.

Notes:

Next: `SFTConfig` inherits from `_BaseConfig`. Open `trl/trainer/base_config.py`.

### Task 8. See what TRL changes from transformers

Look at: `trl/trainer/base_config.py`, the class `_BaseConfig`

Figure out: Find the class `_BaseConfig` inherits from, and which library it comes from. List the settings whose defaults TRL changes.

Notes:

Next: The other dataclasses hold the script and model settings. Look at `ScriptArguments` in `trl/scripts/utils.py` and `ModelConfig` in `trl/trainer/model_config.py`.

### Task 9. Read the script and model settings

Look at: `trl/scripts/utils.py`, `ScriptArguments`; `trl/trainer/model_config.py`, `ModelConfig`

Figure out: List the `ScriptArguments` fields that name the dataset and its splits. List the `ModelConfig` fields that turn on LoRA or quantization.

Notes:

Next: In `trl/scripts/sft.py`, `main` passes `get_peft_config(model_args)` and `get_quantization_config(model_args)` to the trainer. Find both functions in `trl/trainer/utils.py`.

### Task 10. See how model settings become PEFT and quantization configs

Look at: `trl/trainer/utils.py`, `get_peft_config` and `get_quantization_config`

Figure out: Find which `ModelConfig` field decides whether `get_peft_config` returns a config or `None`. Do the same for `get_quantization_config`.

Notes:

Next: Now go into the trainer that `main` builds. Open `trl/trainer/sft_trainer.py` and find `SFTTrainer`.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 3: Building SFTTrainer

Level: find it, then explain it. Start in `SFTTrainer.__init__`.

### Task 11. Follow SFTTrainer to its base classes

Look at: `trl/trainer/sft_trainer.py`, the class `SFTTrainer`; `trl/trainer/base_trainer.py`, the class `_BaseTrainer`

Figure out: Write the chain of classes from `SFTTrainer` up to `transformers.Trainer`.

Notes:

Next: Read `SFTTrainer.__init__` from top to bottom, using its comment lines as signposts.

### Task 12. List what the SFT trainer sets up

Look at: `trl/trainer/sft_trainer.py`, `SFTTrainer.__init__`

Figure out: List the comment blocks of `__init__` in order, such as `# Model` and `# PEFT`. For each, write one line on what it does.

Notes:

Next: Near the top, `__init__` accepts `model` as a string. Find that branch.

### Task 13. Load the model from a name

Look at: `trl/trainer/sft_trainer.py`, the `# Model` part of `SFTTrainer.__init__`

Figure out: When `model` is a string, find which class loads it and where `model_init_kwargs` comes from.

Notes:

Next: Next comes the `# Processing class` part.

### Task 14. Find the tokenizer or processor

Look at: `trl/trainer/sft_trainer.py`, the `# Processing class` part of `SFTTrainer.__init__`

Figure out: Find how the trainer decides whether it is working with a vision-language model. Find what `args.chat_template_path` can point to, and what happens in each case.

Notes:

Next: Then comes the `# PEFT` part.

### Task 15. Attach a PEFT adapter

Look at: `trl/trainer/sft_trainer.py`, the `# PEFT` part of `SFTTrainer.__init__`

Figure out: Find the function that wraps the model with the adapter. Find why `set_seed` is called before the model is created.

Notes:

Next: Later, the `# Data collator` part builds the object that turns a list of examples into one batch.

### Task 16. Choose the data collator

Look at: `trl/trainer/sft_trainer.py`, the `# Data collator` part of `SFTTrainer.__init__`, and the class `DataCollatorForLanguageModeling`

Figure out: Find when the trainer refuses a custom `data_collator`. Find which token is used for padding when the tokenizer has no pad token.

Notes:

Next: Just above the collator choice, `__init__` decides `self.completion_only_loss`.

### Task 17. Decide completion-only loss

Look at: `trl/trainer/sft_trainer.py`, the lines that set `self.completion_only_loss` in `SFTTrainer.__init__`

Figure out: When `completion_only_loss` is left unset, find what decides its value. Write the two dataset formats involved.

Notes:

Next: Just above that, `assistant_only_loss` may swap in a training chat template. Find `get_training_chat_template` in `trl/chat_template_utils.py`.

### Task 18. Find the training chat template

Look at: `trl/trainer/sft_trainer.py`, the `assistant_only_loss` lines in `SFTTrainer.__init__`; `trl/chat_template_utils.py`, `get_training_chat_template` and `has_generation_markers`

Figure out: Find what a training chat template adds that marks the assistant's answer. Find the warning printed when the end-of-turn token is left out of the loss.

Notes:

Next: Near the end of `__init__`, the trainer prepares the dataset. Find where `_prepare_dataset` is called.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 4: Preparing the SFT data

Level: explain it, then work it out with numbers. Start in `_prepare_dataset`.

### Task 19. Trace dataset preparation

Look at: `trl/trainer/sft_trainer.py`, `SFTTrainer._prepare_dataset`

Figure out: List the steps `_prepare_dataset` applies to the dataset, in order, from the formatting function to the final shuffle.

Notes:

Next: One step checks whether the dataset is conversational. Find `is_conversational` in `trl/data_utils.py`.

### Task 20. Tell conversational data apart

Look at: `trl/data_utils.py`, `is_conversational`

Figure out: Predict whether `{"messages": [{"role": "user", "content": "Hi"}]}` and `{"text": "Hi"}` are conversational, then check against the function.

Notes:

Next: Back in `_prepare_dataset`, find the inner function `tokenize_fn`.

### Task 21. Tokenize a prompt and completion

Look at: `trl/trainer/sft_trainer.py`, `tokenize_fn` inside `SFTTrainer._prepare_dataset`

Figure out: For a prompt-completion example, list the two tokenizations it makes. Find how `common_prefix_length` in `trl/data_utils.py` is used to build `completion_mask`.

Notes:

Next: After tokenizing, the trainer builds a `labels` column.

### Task 22. Build the labels

Look at: `trl/trainer/sft_trainer.py`, `build_labels` inside `SFTTrainer._prepare_dataset`

Figure out: An example has `input_ids` of 6 tokens and a `completion_mask` of `[0, 0, 0, 1, 1, 1]`. With completion-only loss on, work out its `labels`. Then say what the labels are when no mask applies.

Notes:

Next: Then the dataset is truncated to `max_length`, unless packing is on.

### Task 23. Truncate and drop empty examples

Look at: `trl/trainer/sft_trainer.py`, the truncation part of `SFTTrainer._prepare_dataset`

Figure out: Compare `truncation_mode="keep_start"` and `"keep_end"`. Find which examples are dropped after truncation, and why.

Notes:

Next: Then, if packing is on, the dataset goes through `pack_dataset` in `trl/data_utils.py`.

### Task 24. Pack sequences

Look at: `trl/data_utils.py`, `pack_dataset`, `_pack_bfd` and `_pack_wrapped`

Figure out: Sequences of lengths 4, 3, 2 and 1 are packed with `seq_length=4`. Using the docstring examples as a guide, work out the packed rows and their `seq_lengths` for `"bfd"`, then for `"bfd_split"`.

Notes:

Next: The packed examples reach `DataCollatorForLanguageModeling.torch_call`.

### Task 25. Collate a batch

Look at: `trl/trainer/sft_trainer.py`, `DataCollatorForLanguageModeling.torch_call`

Figure out: List the keys the collator returns for a normal padded batch. List the keys it returns instead when `padding_free` is on or the examples are packed.

Notes:

Next: Packed sequences in one row must not attend to each other. Find `get_position_ids_from_packed_seq_lengths`.

### Task 26. Keep packed sequences apart

Look at: `trl/trainer/sft_trainer.py`, `DataCollatorForLanguageModeling.get_position_ids_from_packed_seq_lengths`

Figure out: A packed row has `seq_lengths` of `[3, 2]`. Work out the `position_ids` it gets. Explain how these position IDs help keep the sequences apart.

Notes:

Next: The batch now reaches the loss. Read `SFTTrainer.compute_loss`.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 5: One SFT training step

Level: explain it, then work it out with numbers. Start in `compute_loss`.

### Task 27. Trace compute_loss

Look at: `trl/trainer/sft_trainer.py`, `SFTTrainer.compute_loss`

Figure out: Find the three ways the loss can be computed: a custom `compute_loss_func`, label smoothing, or the default path. Write which one runs by default.

Notes:

Next: The default path calls the model with `fused_lm_head=True`. Find `add_fused_lm_head` in `trl/trainer/utils.py`.

### Task 28. See the fused LM head

Look at: `trl/trainer/utils.py`, `add_fused_lm_head`; the `add_fused_lm_head` call in `SFTTrainer.__init__`

Figure out: Find what the fused LM head returns instead of the full logits, and why that saves memory.

Notes:

Next: In the default path, the per-token loss is `-outputs.log_probs`, unless `loss_type` is `"dft"`.

### Task 29. Compute the loss and average it

Look at: `trl/trainer/sft_trainer.py`, the default path of `SFTTrainer.compute_loss`

Figure out: Write how the per-token losses become one loss. A batch has per-token losses 1.0, 2.0 and 3.0 on three trainable tokens, and the rest are ignored. Work out the loss. Then find what `"dft"` multiplies each token's loss by.

Notes:

Next: Just below, the loss may be multiplied when `average_tokens_across_devices` is on.

### Task 30. Scale the loss across devices

Look at: `trl/trainer/sft_trainer.py`, the `average_tokens_across_devices` lines in `SFTTrainer.compute_loss`

Figure out: Find what the loss is multiplied by, and why tensor parallel ranks are counted separately.

Notes:

Next: `compute_loss` is called from the training step. Read `SFTTrainer.training_step`.

### Task 31. Wrap the training step

Look at: `trl/trainer/sft_trainer.py`, `SFTTrainer.training_step`; `trl/models/activation_offloading.py`, `get_act_offloading_ctx_manager`

Figure out: Find what `training_step` adds around the parent training step, and when that addition does nothing.

Notes:

Next: After some steps, the trainer logs. Read `SFTTrainer.log`.

### Task 32. Log the SFT metrics

Look at: `trl/trainer/sft_trainer.py`, `SFTTrainer.log`

Figure out: Find how the stored metrics are averaged, and what happens to them after logging. Find how evaluation metrics get their prefix.

Notes:

Next: Now move to preference training. Open `trl/scripts/dpo.py`.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 6: DPO

Level: explain it, then work it out with numbers. Start in the DPO script.

### Task 33. Open the DPO script

Look at: `trl/scripts/dpo.py`, `main` and `make_parser`

Figure out: Compare it with `trl/scripts/sft.py`. List what is different: the dataclasses, the trainer, and the arguments passed to it.

Notes:

Next: Open `trl/trainer/dpo_trainer.py` and read `DPOTrainer._prepare_dataset`.

### Task 34. Prepare preference pairs

Look at: `trl/trainer/dpo_trainer.py`, `DPOTrainer._prepare_dataset`

Figure out: List the columns a prepared example ends up with. Find how the prompt length is found for the chosen and the rejected answer.

Notes:

Next: The prepared examples are joined into batches by `DataCollatorForPreference`.

### Task 35. Collate chosen and rejected together

Look at: `trl/trainer/dpo_trainer.py`, `DataCollatorForPreference.torch_call`

Figure out: A batch has 2 examples. Work out how many rows `input_ids` has, and in what order the chosen and rejected rows are placed. Write how `completion_mask` marks the prompt.

Notes:

Next: In `DPOTrainer.__init__`, find where the reference model is set up.

### Task 36. Find the reference model

Look at: `trl/trainer/dpo_trainer.py`, the reference model part of `DPOTrainer.__init__`

Figure out: List the cases where `self.ref_model` is set to `None`, and the case where a separate reference model is loaded with `create_model_from_path`.

Notes:

Next: With PEFT, the reference can come from the model itself. Read the comment above the `"ref"` adapter code in `DPOTrainer.__init__`.

### Task 37. Use the base model as the reference with PEFT

Look at: `trl/trainer/dpo_trainer.py`, the PEFT reference part of `DPOTrainer.__init__`; `DPOTrainer._compute_loss`

Figure out: Find the two ways a PEFT model gives reference log-probabilities: disabling the adapter, or a `"ref"` adapter. Find when each is used.

Notes:

Next: The reference log-probabilities can also be computed once before training. Find `_precompute_ref_logps`.

### Task 38. Precompute the reference log-probabilities

Look at: `trl/trainer/dpo_trainer.py`, `DPOTrainer._precompute_ref_logps` and `DPOTrainer.compute_ref_log_probs`

Figure out: Find which columns are added to the dataset, and how `_compute_loss` uses them when `precompute_ref_logps` is on.

Notes:

Next: Now read `DPOTrainer._compute_loss` from the top.

### Task 39. Get the policy log-probabilities

Look at: `trl/trainer/dpo_trainer.py`, the start of `DPOTrainer._compute_loss`

Figure out: Find how `labels` are built from `completion_mask`. Find how the per-token log-probabilities are summed into one number per sequence, and how they are split into chosen and rejected.

Notes:

Next: After the reference log-probabilities, the trainer computes log ratios and scores.

### Task 40. Compute the log ratios

Look at: `trl/trainer/dpo_trainer.py`, the log ratio and `f_divergence_type` part of `DPOTrainer._compute_loss`

Figure out: Write how `chosen_logratios` is computed. With the default `f_divergence_type`, write what `delta_score` is.

Notes:

Next: Then a loop computes one or more losses.

### Task 41. Compute the sigmoid loss

Look at: `trl/trainer/dpo_trainer.py`, the `loss_type == "sigmoid"` branch in `DPOTrainer._compute_loss`

Figure out: Write the formula. With `beta = 0.1` and `delta_score = 2.0`, work out the loss. Then say what happens to the loss as `delta_score` grows.

Notes:

Next: The same loop handles other loss types, such as `"ipo"`, `"hinge"` and `"sft"`.

### Task 42. Compare other loss types

Look at: `trl/trainer/dpo_trainer.py`, the loss loop in `DPOTrainer._compute_loss`

Figure out: Pick two other loss types. For each, write what it uses that `"sigmoid"` does not. Find how several loss types are combined with `loss_weights`.

Notes:

Next: At the end of `_compute_loss`, the trainer records rewards.

### Task 43. Read the DPO reward metrics

Look at: `trl/trainer/dpo_trainer.py`, the metrics part of `DPOTrainer._compute_loss`

Figure out: Write how `rewards/chosen` and `rewards/rejected` are computed from the log ratios. Write what `rewards/accuracies` and `rewards/margins` measure.

Notes:

Next: Now move to GRPO. Open `trl/scripts/grpo.py`.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 7: Setting up GRPO

Level: explain it. Start in the GRPO script.

### Task 44. Open the GRPO script

Look at: `trl/scripts/grpo.py`, `GRPOScriptArguments` and `main`

Figure out: List the reward function names the script knows. Find how a reward function given as a dotted import path is loaded.

Notes:

Next: Open `trl/trainer/grpo_trainer.py` and find the `# Reward functions` part of `GRPOTrainer.__init__`.

### Task 45. Set up the reward functions

Look at: `trl/trainer/grpo_trainer.py`, the `# Reward functions` and `# Reward weights` parts of `GRPOTrainer.__init__`

Figure out: A reward function can be a string, a model, or a Python function. Find what happens to a string. Find the default `reward_weights` when none are given.

Notes:

Next: Look at one built-in reward function, `accuracy_reward` in `trl/rewards/accuracy_rewards.py`.

### Task 46. Read a reward function

Look at: `trl/rewards/accuracy_rewards.py`, `accuracy_reward`; `trl/rewards/format_rewards.py`, `think_format_reward`

Figure out: List the arguments a reward function receives. Write what `accuracy_reward` returns for one completion, and when it returns `None`.

Notes:

Next: Further down `__init__`, the trainer sets up the reference model.

### Task 47. Decide whether GRPO needs a reference model

Look at: `trl/trainer/grpo_trainer.py`, the `# Reference model` part of `GRPOTrainer.__init__`

Figure out: Find the two cases where `self.ref_model` is `None`. Compare them with the DPO cases from Task 36.

Notes:

Next: GRPO uses no data collator. Find `data_collator=identity` in the `super().__init__` call, and `identity` in `trl/trainer/utils.py`.

### Task 48. See why GRPO has no collator

Look at: `trl/trainer/grpo_trainer.py`, the `super().__init__` call in `GRPOTrainer.__init__`; `trl/trainer/utils.py`, `identity`

Figure out: Write what `identity` returns. Explain why GRPO can pass raw dataset rows to the next step, using what you find in `_generate_and_score_completions`.

Notes:

Next: The prompts are repeated so each one gets several completions. Read `GRPOTrainer._get_train_sampler`.

### Task 49. Repeat prompts for groups

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer._get_train_sampler`; `trl/trainer/utils.py`, `RepeatSampler`

Figure out: Read the ASCII figure in the docstring. With `num_generations=2`, write how many times each prompt index appears in one row, and which GPU gets which prompts.

Notes:

Next: The figure also shows `steps_per_generation`. Look at how `get_train_dataloader` sets the batch size.

### Task 50. Size the generation batch

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer.get_train_dataloader`; `trl/trainer/grpo_config.py`, `generation_batch_size` and `steps_per_generation`

Figure out: With `per_device_train_batch_size=3`, 2 GPUs and `steps_per_generation=4`, work out the generation batch size. Find how `generation_batch_size` and `steps_per_generation` are tied together.

Notes:

Next: The dataloader feeds `_prepare_inputs`, which decides when to generate. Read it.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 8: GRPO generation and rewards

Level: trace it. Start in `_prepare_inputs`.

### Task 51. Reuse generated completions

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer._prepare_inputs`

Figure out: Find how often completions are generated, in terms of `steps_per_generation` and `num_iterations`. Find how the generated batch is split and which slice is returned.

Notes:

Next: In the same method, the generated batch is shuffled and reordered by completion length.

### Task 52. Group completions by length

Look at: `trl/trainer/grpo_trainer.py`, the reordering and trimming in `GRPOTrainer._prepare_inputs`; `trl/trainer/utils.py`, `shuffle_sequence_dict` and `permute_sequence_dict`

Figure out: Find why rows are ordered by completion length before splitting. Find what the trimming at the end removes.

Notes:

Next: Generation starts in `_generate_and_score_completions`, which calls `_generate`.

### Task 53. Trace generate

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer._generate`

Figure out: List the paths `_generate` can take: a custom `rollout_func`, or `_tokenize_prompts` followed by `_generate_single_turn`. Find how completions are decoded into text or messages.

Notes:

Next: `_generate_single_turn` has three generation backends. Read it.

### Task 54. Compare the generation backends

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer._generate_single_turn`

Figure out: List the three backends. For the plain transformers path, find why prompts are padded on the left, and how tokens after the first EOS are removed.

Notes:

Next: The vLLM backend first calls `sync_weights`. Open `trl/generation/vllm_generation.py`.

### Task 55. Set up vLLM in colocate or server mode

Look at: `trl/generation/vllm_generation.py`, `VLLMGeneration.__init__` and `VLLMGeneration._init_vllm`

Figure out: Compare `mode="colocate"` and `mode="server"`. Write where the vLLM engine runs in each case, and which settings apply only to colocate mode.

Notes:

Next: Read `VLLMGeneration.sync_weights`.

### Task 56. Copy the trained weights into vLLM

Look at: `trl/generation/vllm_generation.py`, `VLLMGeneration.sync_weights`; `GRPOTrainer._generate_single_turn`

Figure out: Find when `_generate_single_turn` calls `sync_weights`. Find how weights reach vLLM in colocate mode, in server mode, and when only a LoRA adapter is synced.

Notes:

Next: After the rollout, `_generate` calls `self.vllm_generation.sleep()`.

### Task 57. Put the colocated engine to sleep

Look at: `trl/generation/vllm_generation.py`, `VLLMGeneration.sleep`; `trl/generation/vllm_generation.py`, the sleep mode lines in `_init_vllm`

Figure out: Find when `sleep` does something, and what it frees. Find how the weights are woken before the next sync.

Notes:

Next: A separate vLLM server is started with `trl vllm-serve`. Look at `trl/cli/commands/vllm_serve.py` and `trl/scripts/vllm_serve.py`.

### Task 58. Start a vLLM server

Look at: `trl/cli/commands/vllm_serve.py`, `VllmServeCommand.run`; `trl/scripts/vllm_serve.py`, `build_command` and `main`

Figure out: Find what command `trl vllm-serve` builds, and where unknown arguments go.

Notes:

Next: Back in `_generate_and_score_completions`, the completions are scored by `_calculate_rewards`.

### Task 59. Score the completions

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer._calculate_rewards`

Figure out: Find how a reward model scores a completion, and how a Python reward function is called. List the extra keyword arguments passed to Python reward functions.

Notes:

Next: At the end of `_calculate_rewards`, the rewards are gathered.

### Task 60. Gather rewards across processes

Look at: `trl/trainer/grpo_trainer.py`, the end of `GRPOTrainer._calculate_rewards`

Figure out: Find why rewards must be gathered from every process before they are normalized.

Notes:

Next: Then `_generate_and_score_completions` turns rewards into advantages.

### Task 61. Compute group advantages

Look at: `trl/trainer/grpo_trainer.py`, the `sum_then_normalize` part of `GRPOTrainer._generate_and_score_completions`

Figure out: One prompt has 4 completions with rewards 1, 0, 1 and 0. With `scale_rewards="group"`, work out the four advantages, ignoring the small `1e-4`.

Notes:

Next: `scale_rewards` can also be `"batch"` or `"none"`, and `multi_objective_aggregation` can be `"normalize_then_sum"`.

### Task 62. Compare the advantage options

Look at: `trl/trainer/grpo_trainer.py`, the advantage part of `GRPOTrainer._generate_and_score_completions`

Figure out: Explain how `"batch"` and `"none"` differ from `"group"`. Explain how `"normalize_then_sum"` treats each reward function.

Notes:

Next: Some completions cannot be scored. Find `unscorable_mask`.

### Task 63. Handle unscorable completions

Look at: `trl/trainer/grpo_trainer.py`, `unscorable_mask` and the `nan_to_num` line in `GRPOTrainer._generate_and_score_completions`

Figure out: Find when a completion is unscorable, how it is kept out of the group baseline, and what advantage it gets.

Notes:

Next: At the end, the method returns a dict with `advantages` and the token IDs. That dict reaches the loss.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 9: The GRPO loss

Level: work it out. Start in `_compute_loss`.

### Task 64. Trace the GRPO loss

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer.compute_loss` and the start of `GRPOTrainer._compute_loss`

Figure out: Find what `compute_loss` refuses to do. List the tensors `_compute_loss` reads from `inputs`, and what `_get_per_token_logps_and_entropies` returns.

Notes:

Next: Find where `old_per_token_logps` comes from, both in `_compute_loss` and in `_generate_and_score_completions`.

### Task 65. Find the old log-probabilities

Look at: `trl/trainer/grpo_trainer.py`, the `old_per_token_logps` lines in `GRPOTrainer._compute_loss` and `GRPOTrainer._generate_and_score_completions`

Figure out: Find when `old_per_token_logps` is computed at generation time, and when `per_token_logps.detach()` is used instead.

Notes:

Next: Then the trainer computes `log_ratio` and the importance weights.

### Task 66. Compute the importance sampling ratio

Look at: `trl/trainer/grpo_trainer.py`, the `log_ratio` part of `GRPOTrainer._compute_loss`

Figure out: Write how `coef_1` is computed. Compare `importance_sampling_level="token"` and `"sequence"`, and write the shape of `coef_1` in each case.

Notes:

Next: The default loss clips this ratio.

### Task 67. Clip the ratio

Look at: `trl/trainer/grpo_trainer.py`, the `loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]` branch of `GRPOTrainer._compute_loss`

Figure out: With `epsilon_low = epsilon_high = 0.2`, a token has `coef_1 = 1.5` and advantage `2.0`. Work out `per_token_loss`. Repeat with advantage `-2.0`. Find what `delta` adds.

Notes:

Next: Other loss types replace the clipping, such as `"cispo"` and `"sapo"`.

### Task 68. Compare other GRPO loss types

Look at: `trl/trainer/grpo_trainer.py`, the `"cispo"` and `"sapo"` branches of `GRPOTrainer._compute_loss`

Figure out: For each, write how it treats the ratio differently from the clipped loss.

Notes:

Next: When `beta` is not zero, a KL term is added.

### Task 69. Add the KL penalty

Look at: `trl/trainer/grpo_trainer.py`, the KL part of `GRPOTrainer._compute_loss`, and the reference log-probability part of `GRPOTrainer._generate_and_score_completions`

Figure out: Write the formula for `per_token_kl`. Check that it is zero when the model and reference log-probabilities are equal. Find how `beta` scales it in the loss.

Notes:

Next: Then each loss type reduces the per-token losses to one number in its own way.

### Task 70. Reduce the loss

Look at: `trl/trainer/grpo_trainer.py`, the loss reduction part of `GRPOTrainer._compute_loss`

Figure out: Compare how `"grpo"`, `"bnpo"` and `"dr_grpo"` average the per-token losses. Say which one divides by a fixed `max_completion_length`.

Notes:

Next: When vLLM generates the completions, its log-probabilities can differ from the trainer's. Find the vLLM importance sampling correction.

### Task 71. Correct for vLLM sampling

Look at: `trl/trainer/grpo_trainer.py`, the `vllm_importance_sampling_ratio` part of `GRPOTrainer._compute_loss`

Figure out: Write how the ratio between the old log-probabilities and the sampling log-probabilities is computed. Compare the truncate modes and the mask modes.

Notes:

Next: Two more masks can zero out parts of the loss: `get_off_policy_mask` and `get_high_entropy_mask`.

### Task 72. Mask off-policy and low-entropy tokens

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer.get_off_policy_mask` and `GRPOTrainer.get_high_entropy_mask`

Figure out: Find which sequences the off-policy mask keeps. Find which tokens the high-entropy mask keeps.

Notes:

Next: Now look at what gets logged and at training on several GPUs.

Check before moving on: stop here and get your notes for this stage checked before you start the next stage.

## Stage 10: Logging, callbacks, distributed training and the whole journey

Level: connect the pieces.

### Task 73. Log GRPO metrics and completions

Look at: `trl/trainer/grpo_trainer.py`, `GRPOTrainer.log`

Figure out: Find how NaN metrics are handled. Find where logged completions are saved, and which logging backends receive them.

Notes:

Next: DPO and GRPO can move the reference model toward the trained model. Find `SyncRefModelCallback` in `trl/trainer/callbacks.py`.

### Task 74. Sync the reference model

Look at: `trl/trainer/callbacks.py`, `SyncRefModelCallback`; the `sync_ref_model` part of `DPOTrainer.__init__`

Figure out: Write the update rule in `_sync_target_model`. Find how often it runs, and which settings it cannot be combined with.

Notes:

Next: `LogCompletionsCallback` logs generated answers during evaluation.

### Task 75. Log completions with a callback

Look at: `trl/trainer/callbacks.py`, `LogCompletionsCallback` and `_generate_completions`

Figure out: Find what the trainer must have for this callback to work, and how often it logs.

Notes:

Next: Generation under DeepSpeed or FSDP needs the full weights. Find `unwrap_model_for_generation` in `trl/models/utils.py`.

### Task 76. Unwrap the model for generation

Look at: `trl/models/utils.py`, `unwrap_model_for_generation`; `trl/distributed.py`, `DistributedBackend`

Figure out: Find what `DistributedBackend.gather_params` and `summon_full_params` do, and on which backends each one is a no-op.

Notes:

Next: The reference model and reward models are prepared separately. Find `prepare_deepspeed`.

### Task 77. Prepare a reference model for DeepSpeed or FSDP

Look at: `trl/models/utils.py`, `prepare_deepspeed` and `prepare_fsdp`; the reference model preparation in `GRPOTrainer.__init__`

Figure out: Find when `prepare_deepspeed` keeps ZeRO stage 3 and when it sets stage 0. Find why the optimizer and scheduler are removed from the config.

Notes:

Next: The launch itself is chosen by the CLI. Look back at `trl/cli/commands/training.py` and list `trl/accelerate_configs`.

### Task 78. Launch on several GPUs

Look at: `trl/cli/commands/training.py`, `TrainingCommand.run`; `trl/accelerate_configs/`

Figure out: List the config files in `trl/accelerate_configs`. Find how many processes `trl sft` starts when no launch arguments are given.

Notes:

Next: Finally, tell the whole story with the code closed.

### Task 79. Tell the journey of one GRPO step

Look at: nothing, keep the code closed

Figure out: Tell the full journey of one GRPO training step, from `trl grpo` to the logged metrics. Name each class and method it passes through, and say what each one does.

Notes:

Next: Then use the checklist below to tick every file, class and method you opened.

Check before moving on: stop here and get your notes for the whole journey checked.

## Checklist

Tick each item once you have opened it and written notes on it.

- [ ] `pyproject.toml`
  - [ ] `[project.scripts]`

- [ ] `trl/cli/main.py`
  - [ ] `main`
  - [ ] `_build_parser`

- [ ] `trl/cli/commands/__init__.py`

- [ ] `trl/cli/commands/training.py`
  - [ ] `TrainingCommand.run`

- [ ] `trl/cli/commands/vllm_serve.py`
  - [ ] `VllmServeCommand.run`

- [ ] `trl/scripts/sft.py`
  - [ ] `main`
  - [ ] `make_parser`

- [ ] `trl/scripts/dpo.py`
  - [ ] `main`
  - [ ] `make_parser`

- [ ] `trl/scripts/grpo.py`
  - [ ] `GRPOScriptArguments`
  - [ ] `main`
  - [ ] `make_parser`

- [ ] `trl/scripts/vllm_serve.py`
  - [ ] `build_command`
  - [ ] `main`

- [ ] `trl/scripts/utils.py`
  - [ ] `ScriptArguments`
  - [ ] `TrlParser`
  - [ ] `TrlParser.__init__`
  - [ ] `TrlParser.parse_args_and_config`
  - [ ] `TrlParser.set_defaults_with_config`

- [ ] `trl/trainer/model_config.py`
  - [ ] `ModelConfig`

- [ ] `trl/trainer/base_config.py`
  - [ ] `_BaseConfig`

- [ ] `trl/trainer/sft_config.py`
  - [ ] `SFTConfig`

- [ ] `trl/trainer/grpo_config.py`

- [ ] `trl/trainer/base_trainer.py`
  - [ ] `_BaseTrainer`

- [ ] `trl/trainer/sft_trainer.py`
  - [ ] `DataCollatorForLanguageModeling`
  - [ ] `DataCollatorForLanguageModeling.torch_call`
  - [ ] `DataCollatorForLanguageModeling.get_position_ids_from_packed_seq_lengths`
  - [ ] `SFTTrainer`
  - [ ] `SFTTrainer.__init__`
  - [ ] `SFTTrainer._prepare_dataset`
  - [ ] `SFTTrainer.compute_loss`
  - [ ] `SFTTrainer.training_step`
  - [ ] `SFTTrainer.log`

- [ ] `trl/trainer/dpo_trainer.py`
  - [ ] `DataCollatorForPreference`
  - [ ] `DataCollatorForPreference.torch_call`
  - [ ] `DPOTrainer.__init__`
  - [ ] `DPOTrainer._prepare_dataset`
  - [ ] `DPOTrainer._precompute_ref_logps`
  - [ ] `DPOTrainer.compute_ref_log_probs`
  - [ ] `DPOTrainer._compute_loss`

- [ ] `trl/trainer/grpo_trainer.py`
  - [ ] `GRPOTrainer.__init__`
  - [ ] `GRPOTrainer.get_train_dataloader`
  - [ ] `GRPOTrainer._get_train_sampler`
  - [ ] `GRPOTrainer._prepare_inputs`
  - [ ] `GRPOTrainer._calculate_rewards`
  - [ ] `GRPOTrainer._generate_single_turn`
  - [ ] `GRPOTrainer._generate`
  - [ ] `GRPOTrainer._generate_and_score_completions`
  - [ ] `GRPOTrainer.compute_loss`
  - [ ] `GRPOTrainer.get_off_policy_mask`
  - [ ] `GRPOTrainer.get_high_entropy_mask`
  - [ ] `GRPOTrainer._compute_loss`
  - [ ] `GRPOTrainer.log`

- [ ] `trl/trainer/callbacks.py`
  - [ ] `SyncRefModelCallback`
  - [ ] `LogCompletionsCallback`
  - [ ] `_generate_completions`

- [ ] `trl/trainer/utils.py`
  - [ ] `disable_dropout_in_model`
  - [ ] `get_quantization_config`
  - [ ] `get_peft_config`
  - [ ] `RepeatSampler`
  - [ ] `shuffle_sequence_dict`
  - [ ] `permute_sequence_dict`
  - [ ] `identity`
  - [ ] `create_model_from_path`
  - [ ] `use_adapter`
  - [ ] `add_fused_lm_head`

- [ ] `trl/data_utils.py`
  - [ ] `is_conversational`
  - [ ] `common_prefix_length`
  - [ ] `pack_dataset`
  - [ ] `_pack_bfd`
  - [ ] `_pack_wrapped`

- [ ] `trl/chat_template_utils.py`
  - [ ] `has_generation_markers`
  - [ ] `get_training_chat_template`

- [ ] `trl/rewards/accuracy_rewards.py`
  - [ ] `accuracy_reward`

- [ ] `trl/rewards/format_rewards.py`
  - [ ] `think_format_reward`

- [ ] `trl/generation/vllm_generation.py`
  - [ ] `VLLMGeneration`
  - [ ] `VLLMGeneration.__init__`
  - [ ] `VLLMGeneration._init_vllm`
  - [ ] `VLLMGeneration.sync_weights`
  - [ ] `VLLMGeneration.sleep`

- [ ] `trl/models/utils.py`
  - [ ] `unwrap_model_for_generation`
  - [ ] `prepare_deepspeed`
  - [ ] `prepare_fsdp`

- [ ] `trl/models/activation_offloading.py`
  - [ ] `get_act_offloading_ctx_manager`

- [ ] `trl/distributed.py`
  - [ ] `DistributedBackend`

- [ ] `trl/accelerate_configs/`
