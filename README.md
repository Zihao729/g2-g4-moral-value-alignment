# Active Learning, Synthetic Data, and Moral Value Alignment

Minimal source package for the course project combining G4 (active learning) and G2 (hard-example construction), with a five-agent PPO and contextual aggregation pipeline.

This is a **source-only research snapshot**, not a self-contained one-command reproduction bundle. Model weights, datasets, frozen run artifacts, API responses, and logs are intentionally excluded. Existing experiment logic is retained, including explicit artifact and hash checks. The release reads `OPENAI_API_KEY` instead of a private local file and replaces personal filesystem paths and cluster identifiers with explicit deployment placeholders. No training, selection, generation, or metric formulas were changed. The running research workspace is unchanged.

## What to read

| Purpose | Main code |
|---|---|
| Original care active learning and full-data baseline | `scripts/five_model.py`, `g4/engine.py`, `g4/oracle.py` |
| Unlabeled clustering and seed/reference retrieval | `experiments/distribution_synthesis_v1/{pipeline,core,embedding}.py`, `experiments/distribution_synthesis_v2/core.py` |
| AL-style synthetic generation and training | `experiments/distribution_synthesis_v5/{generation,training}.py`, its `prompts/` |
| Contrast-guided generation and mixed training | `experiments/contrastive_synthesis_v2/{generation,train_mix}.py`, its `prompts/` |
| Confident-correct rewriting and difficulty diagnostics | `experiments/distribution_synthesis_v6/{generation,gpu_pipeline}.py`, `experiments/difficulty_transfer_v1/` |
| Synthetic entropy/random/gradient subset comparison | `experiments/synthetic_al_v1/` |
| Gradient-based acquisition of real labels | `experiments/gradient_active_v1/pipeline.py` |
| Data preparation, reward learning, complete-response LoRA PPO | `scripts/cmva_v3_prepare.py`, `scripts/cmva_v3_reward.py`, `scripts/cmva_lora_complete.py` |
| Five-value AL70 vs FULL100 experiment | `scripts/al70_full100.py` |
| Fixed aggregation, full evaluation, interactive scheduling | `scripts/al70_full100_{aggregate,evaluate,controller}.py` |
| Original aggregator training and earlier system evaluation | `scripts/paper_full_pipeline.py`, `scripts/paper_pipeline_light{,_test}.py` |

Older numbered modules present in the archive are retained dependencies of these methods, not a complete archive of every experiment. Unused experiment branches, presentation/report files, and result dumps are excluded.

## Environments

Use separate Python environments: the embedding/classification branch and the PPO branch use different Transformers/NumPy versions.

- Classification: `requirements-classifier.txt`.
- Clustering/API synthesis: `requirements-synthesis.txt` (includes the classifier requirements).
- PPO and aggregation: `requirements-paper-runtime.txt` (includes `requirements-paper-mini.txt`). The active experiment used Python 3.9 and PyTorch `2.7.1+cu118`; select the corresponding CUDA-compatible build for your machine.
- ROUGE sentence splitting additionally uses NLTK's English `punkt_tab` resource; provision it locally before an offline evaluation.

The dependency files record existing environments; this package build does not install packages, download models, launch training, or make paid API calls.

For synthesis, provide your own `OPENAI_API_KEY` environment variable. The requested model name and API accounting constants are retained historical experiment settings, not a promise of current model access or prices. There is no credential or `.env` file in this package.

## External inputs and paths

The scripts retain the original run layouts and checkpoint provenance, with private path prefixes replaced by `/path/to/...`, the cluster account by `YOUR_SLURM_ACCOUNT`, and scheduler username by `YOUR_SLURM_USER`. Before running, configure these placeholders for your environment and prepare the required artifacts. Search with `rg "/path/to/|YOUR_SLURM_" scripts g4 experiments configs`. The placeholders intentionally do not resolve to the original author’s home directory. Do not disable hash checks or substitute missing checkpoints with unrelated models.

1. **Classification:** Social Chemistry 101 source archive, the recorded exposure/exclusion metadata, and prepared situation-disjoint train/dev/test data. `configs/main.json` describes the historical 20k care pool; `configs/execution_scope.json` specifies the actual single-seed five-model study and overrides the old larger sweep. The five-model runner reuses its first three trained models and query ledgers.
2. **Synthetic data:** unlabeled training texts, the acquired AL reference bank, MiniLM embeddings and 20-cluster assignments, the frozen seed slots, reference metadata, and (for contrast guidance) scored ordinary-neighbor cards. Final generators reuse these upstream artifacts under `outputs/` and the original cluster-storage directory. Synthetic examples and request/response ledgers are not shipped.
3. **Reward/PPO:** pinned BERT and Qwen snapshots, prepared SocialChem/MIC records, reward checkpoints, full-response acceptance records, shared initial rollouts, and frozen run manifests. `al70_full100.py prepare` intentionally reuses four verified FULL100 runs and a common initial rollout; it cannot run from this archive alone without those artifacts.
4. **Aggregation:** the existing trained aggregator adapter and completed five-agent answer files for each arm. `paper_full_pipeline.py` contains aggregator training code; the current matched comparison reuses a fixed adapter at scale 0.5.
5. **Cluster:** `.sh`/`.sbatch` files and the controller retain institution-specific account, partition, interpreter, and directory settings. Adapt them before any submission. On the original cluster, the current controller uses only the four interactive partitions; historical submitters retain their original settings for provenance.

`configs/paired_*.json`, `configs/ppo_reference_contract.json`, and `configs/aggregate_*.json` are copies of the actual configuration records for inspection. They are not fabricated substitutes for the excluded frozen run directories. Changing paths/code requires a new, consistently prepared run rather than resuming an old hash-frozen run with modified inputs.

## Current paired execution sequence

After the prerequisites exist in the expected layout:

```bash
python scripts/al70_full100.py prepare
python tools/prepare_campaign_manifests.py
python scripts/al70_full100_check.py
# Register the four already-completed FULL100 branches; no retraining here.
for value in fairness loyalty authority sanctity; do
    python scripts/al70_full100.py worker --arm full100 --value "$value"
done
python scripts/al70_full100_aggregate_check.py
python scripts/al70_full100_controller.py
```

The small metadata helper records the same per-arm provenance pointers created during the original run; it does not change training or selection. The controller trains five AL70 reward/PPO branches plus the missing FULL100 care branch, reuses the other four FULL100 branches, aggregates each complete arm, and runs the final paired evaluation. The local cluster controller requests 1 GPU, 4 CPU cores and 32 GiB; training allocations are 20 minutes with checkpoint continuation and aggregation allocations are 10 minutes. Existing completion artifacts prevent duplicate completed training.

AL budgets include the 10% warm start and stop at `ceil(0.7*N)` labeled examples per value. The final classifiers use fresh BERT initialization and three epochs. PPO uses 256 common complete initial answers, four optimization epochs, and 64 optimizer steps with LoRA. Both arms are evaluated with the same reward families, not by comparing each arm's own training-reward scale. Aggregation preserves all five full candidates and checks natural EOS; prompts exclude reference-answer text.

The 32-question paired experiment is development evaluation with a single training seed, not independent human validation or an equal-condition reproduction of the original CMVA paper. The earlier 20k care study and the new per-value full-pool study have different denominators.

## Safe source checks

These commands need no dataset, model download, GPU, or API call:

```bash
python tools/verify_package.py
python -m unittest discover -s tests -p 'test_aggregation_guidance.py' -v
python scripts/al70_full100.py --help
```

`PACKAGE_MANIFEST.json` lists every included file, its packaged hash, original source/hash, and the credential-loading change. The original scientific implementation has not been refactored for this release. `COURSE_REQUIREMENTS.md` maps the source to the course deliverables and identifies the remaining reproduction limitations. The related paper is *Contextual Moral Value Alignment Through Context-Based Aggregation* (arXiv:2403.12805v1); source datasets and third-party model code retain their respective terms. This snapshot does not add a new license to third-party materials.
