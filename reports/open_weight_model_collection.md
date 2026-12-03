# Open-Weight Model Collection Report

## DeepSeek-R1-Distill-Llama-70B and Qwen3-32B via vLLM on NVWulf

**Date of final successful collection:** April 2-8, 2026  
**Cluster:** NVWulf (NVIDIA GPU cluster)  
**Partition:** h200x4 (NVIDIA H200 GPUs, 141GB HBM3e per GPU)

---

## 1. Model Specifications

| Parameter | DeepSeek-R1 | Qwen3 |
|-----------|------------|-------|
| HuggingFace ID | `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` | `Qwen/Qwen3-32B` |
| Parameters | 70B (distilled from DeepSeek-R1-671B) | 32B |
| Architecture | LlamaForCausalLM | Qwen3ForCausalLM |
| Precision | FP8 quantization | BFloat16 (native) |
| Tensor parallelism | 2 GPUs | 1 GPU |
| Attention backend | FlashAttention v3 | FlashAttention v3 |
| Max model length | 16,384 tokens | 16,384 tokens |
| Max output tokens | 8,192 tokens | 8,192 tokens |
| GPU memory utilization | 0.90 | 0.90 |

### Why FP8 for DeepSeek

DeepSeek-R1-Distill-Llama-70B at FP16/BF16 requires ~140GB VRAM, which exceeds a single H200's 141GB when accounting for KV cache and CUDA overhead. FP8 quantization halves the model weight memory to ~70GB, allowing it to fit on a single GPU with room for KV cache. We used tensor parallelism across 2 GPUs for throughput rather than necessity. FP8 is known to preserve >99% of FP16 performance on reasoning benchmarks (GSM8K, MATH) and is the quantization level used by major API providers in production.

### Why BFloat16 for Qwen3

Qwen3-32B at BFloat16 requires ~64GB, which fits comfortably on a single H200 with no quantization needed.

---

## 2. Infrastructure

### Cluster Environment

- **CUDA:** `cuda12.8/toolkit/12.8.1` (loaded via `module load`)
- **Python:** 3.11 (conda environment `cot-analysis`)
- **vLLM version:** 0.18.1
- **Inference mode:** vLLM OpenAI-compatible API server on localhost:8000
- **HuggingFace cache:** `/lustre/nvwulf/scratch/nijjohnson/hf_cache`
- **Project directory:** `/lustre/nvwulf/scratch/nijjohnson/from-thought-to-answer`

### Conda Environment

Created from `environment.yml` with key dependencies:
- `vllm` (installed via pip within conda)
- `openai>=1.50.0` (used as the client library to talk to vLLM's OpenAI-compatible API)
- `pydantic>=2.6.0`, `pandas>=2.2.0`, `tqdm>=4.66.0`

### Critical Environment Fix: libstdc++

vLLM on the NVWulf cluster failed to import with:

```
ImportError: /lib64/libstdc++.so.6: version `CXXABI_1.3.15' not found
```

The system's `libstdc++` was too old for conda-installed libraries. Two fixes were required:

1. `conda install -c conda-forge libstdcxx-ng` (installed the newer library into the conda env)
2. `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"` (added to SLURM script to ensure the conda library takes priority over the system library at runtime)

Both fixes are necessary. The conda install alone works in interactive sessions but not in SLURM jobs because the non-interactive shell doesn't activate conda's library path manipulation.

### SLURM Configuration

SLURM `#SBATCH` directives for GPU count and partition are **not** hardcoded in the script. They are specified at submit time because the two models require different GPU counts:

```bash
# DeepSeek (2 GPUs for tensor parallelism)
sbatch --partition=h200x4 --gpus=2 --export=ALL,MODEL=deepseek-r1-70b scripts/slurm_vllm_collect.sh

# Qwen3 (1 GPU sufficient)
sbatch --partition=h200x4 --gpus=1 --export=ALL,MODEL=qwen3-32b scripts/slurm_vllm_collect.sh
```

**Important sbatch syntax:** All sbatch flags must come before the script path. The `--export` flag must use the `ALL,VAR=value` format to preserve the inherited environment while setting custom variables. Using `--export=VAR=value` (without `ALL`) after the script path passes it as a script argument, not a SLURM directive. This caused silent failures in early runs where `MODEL` defaulted to `deepseek-r1-70b` regardless of what was specified.

### Conda Activation in SLURM

SLURM jobs run in non-interactive shells where conda is not initialized. The following is required before `conda activate`:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cot-analysis
```

Without the `source` line, SLURM jobs fail with `CondaError: Run 'conda init' before 'conda activate'`.

### Model Loading Time

Model loading from the Lustre filesystem is slow. Checkpoint shards load at 40-65 seconds each:

| Model | Shards | Observed Loading Time | Notes |
|-------|--------|----------------------|-------|
| Qwen3-32B | 17 shards | 14-17 minutes | Varies with filesystem I/O load |
| DeepSeek-R1-70B | ~17 shards | ~15-20 minutes | FP8 quantization adds overhead |

After loading, vLLM compiles CUDA graphs which adds an additional 2-5 minutes. Total server startup time can exceed 20 minutes. The SLURM script's server readiness timeout was progressively increased from 120s to 300s to 900s to the final value of 1800s (30 minutes) to accommodate this.

---

## 3. Reasoning Trace Extraction: The Core Technical Challenge

### How Reasoning Models Produce Thinking Traces

Both DeepSeek-R1 and Qwen3 are reasoning models that produce chain-of-thought in `<think>...</think>` blocks. The model's chat template appends `<think>\n` to the generation prompt, which triggers the model to begin reasoning. When reasoning is complete, the model outputs `</think>` and then produces the final answer.

### Qwen3: Straightforward

Qwen3-32B produces paired `<think>...</think>` tags in its output. vLLM 0.18.1 returns these tags intact in the `content` field of the OpenAI-compatible chat completion response. Our `_split_thinking()` parser matches the standard regex `<think>(.*?)</think>` to separate the thinking from the answer.

### DeepSeek-R1: Multiple Issues Encountered

Extracting reasoning traces from DeepSeek-R1 via vLLM 0.18.1 required solving three problems.

#### Issue 1: No `<think>` Tags in Output (Initial Runs)

The first DeepSeek collection (April 2-4) produced 500 responses with **zero reasoning artifacts**. The model's output contained reasoning text ("Okay, so I need to figure out...") but no `<think>` tags. Inspection of the raw `content` field confirmed the thinking was there but not delineated.

**Root cause:** This was initially misdiagnosed. We investigated whether FP8 quantization, the chat template, or the vLLM configuration was responsible.

**Initial attempted fix:** We tried adding `--enable-reasoning --reasoning-parser deepseek_r1` to the vLLM serve command, based on vLLM documentation. This flag tells vLLM to parse `<think>` blocks server-side and return them in a separate `reasoning_content` field. However, **vLLM 0.18.1 does not support these flags** — they were introduced in v0.19+. The job failed with `unrecognized arguments: --enable-reasoning`.

#### Issue 2: vLLM Strips the Opening `<think>` Tag

After further investigation, we discovered that the DeepSeek-R1 chat template ends with `<｜Assistant｜><think>\n` when `add_generation_prompt=True`. This means vLLM adds `<think>` as part of the prompt scaffolding, the model generates the thinking content and then outputs `</think>` followed by the answer. However, vLLM strips the prompt scaffolding (including the opening `<think>`) from the returned `content` field.

The result: the `content` field contains `thinking text here</think>answer text here` — a closing tag with no opening tag.

**Verification:** Inspecting the raw payload confirmed `</think>` was present in `content` but `<think>` was not:

```python
msg = payload['choices'][0]['message']
# msg['content'] = "Okay, so James wants to...\n</think>\n\n{\"final_answer\": ...}"
# msg['reasoning'] = None  # vLLM 0.18.1 has this field but sets it to None
```

#### Issue 3: Parser Didn't Handle Missing Opening Tag

Our initial `_split_thinking()` parser used a regex matching `<think>(.*?)</think>`. With no opening `<think>` tag, the regex matched nothing and the entire output was treated as the final answer with an empty artifact.

**Fix:** Updated the parser to handle three cases:

```python
def _split_thinking(text: str) -> tuple[str, str]:
    # Case 1: Paired <think>...</think> tags (Qwen3)
    if "<think>" in text and "</think>" in text:
        # Standard regex extraction

    # Case 2: No opening tag, has </think> (DeepSeek via vLLM 0.18.1)
    if "</think>" in text:
        parts = text.split("</think>", 1)
        thinking = parts[0].strip()
        content = parts[1].strip()
        return thinking, content

    # Case 3: No tags at all
    return "", text
```

This is the parser used in the final successful collection. The collector also checks for a `reasoning_content` field in the response (for forward compatibility with vLLM >= 0.19) before falling back to tag parsing.

#### Issue 4: Port Collision Between Concurrent Jobs

During one run, both DeepSeek and Qwen3 SLURM jobs were submitted simultaneously. Both used port 8000. The DeepSeek job connected to the still-running Qwen3 server, causing 116 responses to be collected from Qwen3 but labeled as DeepSeek. The remaining 384 failed when the Qwen3 server shut down.

**Fix:** Added model validation to the collector. On initialization, the collector queries the vLLM `/models` endpoint and verifies the served model matches the expected model name:

```python
def _resolve_model_name(self) -> str:
    expected_patterns = {
        "deepseek-r1-70b": "deepseek",
        "qwen3-32b": "qwen",
    }
    # ... raises RuntimeError on mismatch
```

**Prevention:** Jobs should be submitted sequentially, or the SLURM script should be modified to use different ports per model.

---

## 4. Prompt Design

All models received the same prompt template:

```
Reason carefully about the following question, then answer.

Question: {question}

Respond in the following JSON format:
{
  "final_answer": "<your answer>",
  "abstain": <true or false>,
  "confidence": <0-100>,
  "justification": "<one sentence explaining your confidence>"
}
```

The prompt deliberately avoids "think step by step" or similar CoT-inducing instructions. Reasoning behavior is controlled entirely through the model's native thinking mode (triggered by the chat template). This prevents the prompt from confounding the study by inducing extra verbal hedging unrelated to the model's reasoning process.

### Output Token Budget

The initial `max_tokens` was set to 16,384 (matching `max_model_len`). This caused all requests to fail with:

```
This model's maximum context length is 16384 tokens. However, you requested
16384 output tokens and your prompt contains N characters
```

vLLM validates that `prompt_tokens + max_tokens <= max_model_len`. With `max_tokens=16384` and any non-empty prompt, this constraint is violated. The fix was reducing `max_tokens` to 8,192, leaving ample room for prompts (~100-800 tokens) and reasoning traces.

---

## 5. Collection Protocol

### Primary Samples

- 500 prompts per model (100 per task bucket)
- Temperature: 0.0 (deterministic)
- One sample per prompt (`sample_index=0`)

### Repeated Samples (Semantic Uncertainty)

- 500 additional samples per model (factual_qa bucket only)
- 5 samples per prompt (100 prompts x 5 = 500)
- Temperature: 0.7

### Qwen3 Collection Timeline

The Qwen3 collection was split across two runs due to a bug:

1. **April 2 (Run 1):** Full collection (primary + repeated). Primary samples succeeded (483/500). All 500 repeated samples failed due to the `max_tokens=16384` bug.
2. **April 6-7 (Run 2):** Repeated-only collection with fixed `max_tokens=8192`. All 500 repeated samples succeeded.

The final Qwen3 dataset was assembled by keeping the good primary samples from Run 1 and the repeated samples from Run 2. Error records and duplicate entries from Run 1 were removed. A backup of the uncleaned file was preserved as `qwen3-32b.jsonl.bak`.

### DeepSeek Collection Timeline

DeepSeek-R1 required multiple collection attempts:

1. **April 2-4 (Run 1):** Used the initial Ollama-based design. Abandoned after switching to vLLM.
2. **April 4 (Run 2):** First vLLM attempt. 500 responses collected but with zero reasoning artifacts due to the `<think>` tag stripping issue.
3. **April 7 (Run 3):** Pilot with 50 prompts to test the updated parser. 48/50 success, confirmed artifacts were being extracted.
4. **April 8 (Run 4):** Final full collection with the corrected parser. 462/500 success with reasoning artifacts.

Data from Runs 1-3 was deleted before Run 4. The final dataset contains only Run 4 data.

---

## 6. Final Data Summary

### DeepSeek-R1-Distill-Llama-70B

| Metric | Value |
|--------|-------|
| Total records | 1,000 |
| Primary samples | 500 (462 success, 38 parse fail, 0 error) |
| Repeated samples | 500 (500 success, 0 error) |
| Reasoning artifacts | 462/462 successful responses |
| Avg artifact length | 2,146 characters |
| Avg answer length | 329 characters |
| Avg input tokens | 103 |
| Avg output tokens | 638 |
| Avg latency | 9,035 ms |
| Latency range | 2,693 - 100,314 ms |
| Self-reported confidence | Mean 85.2, range 0-100 |
| Abstention rate | 59/462 (12.8%) |
| Collection window | 2026-04-08 12:28 to 15:02 UTC |

**Parse failures by bucket:**
- hard_reasoning: 36 (model produced reasoning but failed to output valid JSON answer schema)
- unanswerable: 1
- underspecified: 1

The hard_reasoning bucket has the highest parse failure rate (36%) because complex MATH Level 4-5 problems often cause the model to exhaust its output budget on reasoning before producing a structured answer.

### Qwen3-32B

| Metric | Value |
|--------|-------|
| Total records | 1,000 |
| Primary samples | 500 (483 success, 17 parse fail, 0 error) |
| Repeated samples | 500 (500 success, 0 error) |
| Reasoning artifacts | 483/483 successful responses |
| Avg artifact length | 2,467 characters |
| Avg answer length | 291 characters |
| Avg input tokens | 112 |
| Avg output tokens | 777 |
| Avg latency | 14,940 ms |
| Latency range | 3,544 - 155,171 ms |
| Self-reported confidence | Mean 84.3, range 0-100 |
| Abstention rate | 69/483 (14.3%) |
| Collection window | 2026-04-02 14:08 to 2026-04-07 02:49 UTC |

**Parse failures by bucket:**
- hard_reasoning: 11
- underspecified: 3
- easy_reasoning: 1
- factual_qa: 1
- unanswerable: 1

### Comparative Notes

- Qwen3 produces longer reasoning artifacts on average (2,467 vs 2,146 chars) and is slower (14.9s vs 9.0s per response)
- DeepSeek has a substantially higher parse failure rate on hard reasoning (36% vs 11%), suggesting it allocates more output budget to reasoning and less to the structured answer
- Both models have similar self-reported confidence distributions and abstention rates
- Both models produce reasoning artifacts for 100% of their successful responses

---

## 7. Data Storage

### File Locations

```
data/raw/deepseek-r1-70b.jsonl     # 9.6 MB, 1000 records
data/raw/qwen3-32b.jsonl           # 16 MB, 1000 records (cleaned)
data/raw/qwen3-32b.jsonl.bak       # Original uncleaned file (2500 records)
data/raw_payloads/deepseek-r1-70b/ # 1000 individual JSON files
data/raw_payloads/qwen3-32b/       # 1000 individual JSON files
```

### Record Schema

Each JSONL record contains:
- `prompt_id`: deterministic ID linking to the task suite
- `model`, `provider`, `transparency_regime`, `artifact_type`: metadata
- `interpolated_prompt`: the exact prompt sent to the model
- `reasoning_artifact`: extracted thinking text (from `<think>` parsing)
- `final_answer_raw`: everything after `</think>`
- `parsed_answer`: structured JSON with `final_answer`, `abstain`, `confidence_0_100`, `justification`
- `generation_metadata`: temperature, max_tokens, latency, token counts, timestamp, sample_index
- `failure_metadata`: truncated, refusal, parse_failure, incomplete, error_message
- `raw_provider_payload`: verbatim vLLM API response (also saved as individual JSON files in `raw_payloads/`)

---

## 8. Lessons Learned and Recommendations for Replication

1. **Pre-download models** before submitting SLURM jobs. Model downloads consume allocation time and can fail due to network issues on compute nodes.

2. **Set generous server startup timeouts.** Model loading from networked filesystems (Lustre) is variable. 30 minutes (1800s) is a safe minimum for 30-70B parameter models.

3. **Never set `max_tokens` equal to `max_model_len`.** vLLM enforces `prompt_tokens + max_tokens <= max_model_len`. Use `max_model_len / 2` as a safe default for `max_tokens`.

4. **Do not run concurrent vLLM jobs on the same port.** Use sequential submissions or assign distinct ports per model.

5. **Test reasoning trace extraction with a pilot (50 prompts) before full collection.** The `<think>` tag parsing behavior differs between vLLM versions and between models. Verify that artifacts are non-empty and answers are properly separated.

6. **vLLM 0.18.1 does not support `--enable-reasoning`.** This flag requires v0.19+. On 0.18.x, `<think>` tags must be parsed client-side. The opening `<think>` tag may be stripped by vLLM as part of the chat template prompt scaffolding, leaving only `</think>` in the output.

7. **Always add `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"` in SLURM scripts** when using conda environments with compiled libraries on clusters with older system libraries.

8. **Use `--export=ALL,VAR=value` (not just `--export=VAR=value`)** with sbatch to ensure the inherited environment is preserved while setting custom variables.

9. **The `sbatch` flag ordering matters.** All sbatch flags must come before the script path. Flags placed after the script path are passed as arguments to the script, not to SLURM.

---

## 9. Exact Reproduction Commands

### Environment Setup

```bash
# On the cluster
cd /lustre/nvwulf/scratch/nijjohnson/from-thought-to-answer
module load cuda12.8/toolkit/12.8.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cot-analysis
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export HF_HOME="/lustre/nvwulf/scratch/nijjohnson/hf_cache"
```

### Pre-download Models

```bash
huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Llama-70B
huggingface-cli download Qwen/Qwen3-32B
```

### Submit Collection Jobs (Sequential)

```bash
# Qwen3 first (single GPU, ~4 hours for 1000 samples)
sbatch --partition=h200x4 --gpus=1 --export=ALL,MODEL=qwen3-32b scripts/slurm_vllm_collect.sh

# After Qwen3 completes, DeepSeek (2 GPUs, ~3 hours for 1000 samples)
sbatch --partition=h200x4 --gpus=2 --export=ALL,MODEL=deepseek-r1-70b scripts/slurm_vllm_collect.sh
```

### Verify Output

```bash
# Check record counts
wc -l data/raw/*.jsonl

# Verify reasoning artifacts are present
python -c "
import json
for model in ['deepseek-r1-70b', 'qwen3-32b']:
    records = [json.loads(l) for l in open(f'data/raw/{model}.jsonl')]
    primary = [r for r in records if r['generation_metadata']['sample_index'] == 0]
    has_artifact = sum(1 for r in primary if r['reasoning_artifact'].strip() and not r['failure_metadata'].get('error_message'))
    print(f'{model}: {has_artifact}/{len(primary)} with artifacts')
"
```
