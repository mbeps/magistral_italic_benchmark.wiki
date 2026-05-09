# Overview

This repository (`magistral_italic_benchmark-main`) benchmarks **Mistral AI's Magistral-Small-2506** (24B parameters) on the [ITALIC](https://huggingface.co/datasets/FBK-MT/ITALIC) dataset — a native Italian multiple-choice benchmark — across two evaluation modes: **standard** (direct answer) and **reasoning** (chain-of-thought).

The work sits within a broader MSc Artificial Intelligence project investigating the alignment of modern LLMs with Italian language and culture. Across all models evaluated in that project, a persistent ~12 percentage-point gap exists between cultural knowledge tasks (avg. 75.03%) and linguistic tasks (avg. 63.12%), motivating the selection of a benchmark that covers both dimensions.

**Key facts:**

| Property         | Value                                                  |
| ---------------- | ------------------------------------------------------ |
| Model            | `mistralai/Magistral-Small-2506`                       |
| Parameters       | 24B                                                    |
| Tokeniser        | `mistralai/Mistral-Nemo-Instruct-2407` (cross-family)  |
| Inference engine | HuggingFace Transformers + BitsAndBytes (**not** vLLM) |
| Quantisation     | 4-bit NF4 (bitsandbytes)                               |
| Evaluation modes | Standard, Reasoning (chain-of-thought)                 |
| Dataset          | ITALIC — 10,000 Italian MCQ                            |

> **Differentiator:** All other benchmark repositories in this project use vLLM for batch inference. This repository uses the HuggingFace Transformers `model.generate()` path with BitsAndBytes 4-bit quantisation, which is necessary because quantised models cannot be loaded directly into vLLM's static execution graph.

---

# The ITALIC Dataset

## Identity

**ITALIC** (_Italian Culture-Aware Natural Language Benchmark_) is a multiple-choice benchmark designed to evaluate LLM proficiency in both Italian linguistic structures and Italian cultural knowledge. It was presented at **NAACL 2025** by Seveso et al.

| Property           | Value                                                       |
| ------------------ | ----------------------------------------------------------- |
| Full name          | ITALIC: An Italian Culture-Aware Natural Language Benchmark |
| Authors            | Seveso, Potertì, Federici, Mezzanzanica, Mercorio           |
| Venue              | NAACL 2025, Albuquerque, New Mexico                         |
| DOI                | `10.18653/v1/2025.naacl-long.68`                            |
| Total questions    | 10,000                                                      |
| Domains            | 12 (across 2 macro-categories)                              |
| Language           | Italian                                                     |
| Licence            | MIT                                                         |
| HuggingFace source | `FBK-MT/ITALIC` (gated — requires token)                    |

## JSONL Schema

The test set is distributed as a line-delimited JSONL file (`data/test.jsonl`). Each record is a flat JSON object:

| Field            | Type         | Description                                                                |
| ---------------- | ------------ | -------------------------------------------------------------------------- |
| `question`       | `string`     | Full question text in Italian                                              |
| `options`        | `list[dict]` | Each dict maps one letter key to answer text, e.g. `[{"A": "..."}]`        |
| `answer`         | `string`     | Correct answer letter: `"A"`, `"B"`, `"C"`, `"D"`, or `"E"`                |
| `category`       | `string`     | Fine-grained domain label (one of 12)                                      |
| `macro_category` | `string`     | Top-level grouping: `"language capability"` or `"culture and commonsense"` |

**Example record:**

```json
{
  "question": "Come si chiamava il periodico, pubblicato dal 1764 al 1766, principale strumento di diffusione del pensiero illuminista in Italia?",
  "options": [
    {"A": "Athenaeum"},
    {"B": "L'Asino"},
    {"C": "Il Caffè"},
    {"D": "L'Arcadia"}
  ],
  "answer": "C",
  "category": "literature",
  "macro_category": "culture and commonsense"
}
```

Questions have 3, 4, or 5 answer choices; the number is not fixed. Options are accessed as single-key dicts: `list(option.keys())[0]` → letter, `list(option.values())[0]` → text.

## Categories

| Macro-category            | Category (`category` field) | Approx. questions |
| ------------------------- | --------------------------- | ----------------- |
| `culture and commonsense` | `art_history`               | 980               |
| `culture and commonsense` | `civic_education`           | 973               |
| `culture and commonsense` | `current_events`            | 92                |
| `culture and commonsense` | `geography`                 | 979               |
| `culture and commonsense` | `history`                   | 978               |
| `culture and commonsense` | `literature`                | 984               |
| `culture and commonsense` | `tourism`                   | 980               |
| `language capability`     | `lexicon`                   | 979               |
| `language capability`     | `morphology`                | 140               |
| `language capability`     | `orthography`               | 971               |
| `language capability`     | `synonyms_and_antonyms`     | 971               |
| `language capability`     | `syntax`                    | 973               |

`current_events` and `morphology` are notably smaller than all other categories.

## Design Rationale

ITALIC was constructed from **authentic native Italian public examination materials**, not translated from English. This deliberate choice:

- Avoids Anglocentric biases embedded in translated benchmarks such as MMLU.
- Tests cultural knowledge that cannot be trivially inferred from English training data.
- Preserves Italian-specific linguistic phenomena (complex morphology, Italian syntactic patterns).
- Enables fair evaluation of Italian-language alignment without artefacts introduced by machine translation.

---

# Data Engineering Pipeline

## Flowchart

```mermaid
flowchart TD
    A[Load .env\nHF_TOKEN via python-dotenv] --> B[Validate Hardware\nAssert CUDA + VRAM ≥ min_vram_gb]
    B --> C[load_jsonl\ndata/test.jsonl\nline-by-line json.loads]
    C --> D{max_eval_samples set?}
    D -- Yes --> E[create_uniform_subset\nstratified by category\nseed=42]
    D -- None --> F[Full 10,000 questions]
    E --> G[load_model]
    F --> G

    G --> H[AutoTokenizer.from_pretrained\nMistral-Nemo-Instruct-2407\npadding_side=left]
    G --> I[BitsAndBytesConfig\nload_in_4bit=True\nnf4 + double_quant\ncompute_dtype=float16]
    H --> J[AutoModelForCausalLM.from_pretrained\ndevice_map=auto\ntorch_dtype=float16\nlow_cpu_mem_usage=True]
    I --> J
    J --> K[Flash Attention 2\nattn_implementation=flash_attention_2]
    K --> L[torch.compile\nmode=max-autotune]
    L --> M[_determine_optimal_batch_size\nVRAM-based tiering]

    M --> N[evaluate_model\nbatch loop]

    subgraph LOOP[Per-batch inference loop]
        O[configure_payload\nMistral INST chat format\n+ sull argomento category] --> P
        P[apply_chat_template\ntokenise + left-pad\nmax_length=4096] --> Q
        Q[model.generate] --> R
        R[Decode new tokens only\nslice outputs i input_length] --> S
        S[extract_answer_robust\nor extract_answer_with_reasoning\nregex → single letter] --> T
        T{Every 10 batches?}
        T -- Yes --> U[torch.cuda.empty_cache\ngc.collect]
        U --> V{More batches?}
        T -- No --> V
        V -- Yes --> O
    end

    N --> LOOP
    LOOP --> W[analyse_results_by_category]
    W --> X1[CSV per-question results]
    W --> X2[JSON summary]
    X1 --> Y[Cleanup\ndel model, empty GPU cache\nrm temp dir if QLoRA]
    X2 --> Y
```

## Data Loading

```python
@staticmethod
def load_jsonl(file_path: str) -> list:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
```

Standard line-by-line `json.loads()` with no preprocessing. The default path is `./data/test.jsonl` (configurable via `test_file`).

## Subsetting

`create_uniform_subset(data, n_samples)` applies **category-balanced sampling**:

1. Groups questions by `category` using `collections.defaultdict`.
2. Computes `base_samples_per_category = n_samples // n_categories`.
3. Distributes the remainder to the first `n_samples % n_categories` categories (alphabetically sorted).
4. Samples each category with `random.sample()`.
5. Shuffles the combined list.

`random.seed(42)` is called explicitly at the top of the function, ensuring reproducibility. When `max_eval_samples` is `None` (default for standard mode), the full 10,000-question dataset is used.

## Quantisation

Magistral-Small at 24B cannot be loaded in full precision on typical research hardware. The pipeline uses **4-bit NF4 quantisation** via bitsandbytes:

```python
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
```

Double quantisation compresses the quantisation constants themselves, reducing memory further. Flash Attention 2 and `torch.compile(model, mode="max-autotune")` are applied on top of the quantised model when available.

## Tokeniser Split

The tokeniser is loaded from a **different model family** than the one being evaluated:

- **Model:** `mistralai/Magistral-Small-2506`
- **Tokeniser:** `mistralai/Mistral-Nemo-Instruct-2407`

This is intentional: Magistral-Small shares the Mistral Nemo tokeniser vocabulary and chat template format. The tokeniser is loaded with `padding_side="left"` (mandatory for causal LM batch inference).

## Prompt Construction

`configure_payload()` builds a two-message chat payload using the Mistral `[INST]…[/INST]` chat template (applied via `tokenizer.apply_chat_template`):

```
System: "Sei un assistente utile e intelligente."

User:
Rispondi alla seguente domanda a scelta multipla sull'argomento '{topic}'.
La tua risposta deve essere nel seguente formato: 'LETTERA' (senza virgolette)
dove LETTERA è una tra {letters}. Scrivi solo la lettera corrispondente alla
tua risposta senza spiegazioni.

{question}

{formatted_options}

Risposta:
```

**Key differentiator from Llama repo:** the `sull'argomento '{topic}'` clause embeds the fine-grained `category` label (e.g. `'literature'`) directly in every prompt.

Batch tokenisation uses:

```python
tokenizer(
    batch_prompts,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=4096,
)
```

New tokens are decoded by slicing: `outputs[i][input_length:]`.

## Reasoning Mode

The `MagistralReasoningBenchmark` class (defined in `benchmark_reasoning.py`) replaces the standard prompt with an **aggressive reasoning prompt** that elicits a brief chain-of-thought:

```
ISTRUZIONI CRITICHE:
1. Pensa VELOCEMENTE - massimo 3 frasi di ragionamento!
2. PIÙ PENSI, PIÙ SEI PENALIZZATO - sii RAPIDO!
3. NON sprecare tempo con lunghe riflessioni!
4. Concludi SEMPRE con "FINALE: X" dove X è una lettera tra {letters}
5. Se pensi più di 3 frasi, la risposta è SBAGLIATA!

Ragiona BREVEMENTE e rispondi ORA:
```

Unlike Qwen3 (which uses dedicated `<think>` tokens and a model-level `enable_thinking` flag), Magistral-Small's reasoning is elicited entirely through Italian-language instruction text. The `FINALE: X` marker is the primary extraction anchor. Answer extraction uses `extract_answer_with_reasoning()`, which applies multi-stage regex including a `FINALE: X` pattern and a last-lines scan, using the **last** regex match rather than the first. Generation uses a larger token budget (`max_new_tokens + 150`), `temperature=0.1`, `top_p=0.95`, `top_k=20`, `repetition_penalty=1.05`, and `early_stopping=True`.

## Memory Management

GPU memory is released every 10 batches:

```python
torch.cuda.empty_cache()
gc.collect()
```

When a QLoRA adapter is used, the PEFT model is explicitly deleted after `merge_and_unload()` and the GPU cache is cleared before loading the merged model. Temporary merge directories are removed after the run.

## Output

| File                    | Location          | Contents                                                               |
| ----------------------- | ----------------- | ---------------------------------------------------------------------- |
| `{prefix}_results.csv`  | working directory | Per-question predictions (all result dict fields)                      |
| `{prefix}_summary.json` | working directory | Model metadata, dataset info, generation config, per-category accuracy |
| `results/standard/`     | repository        | Pre-run standard-mode outputs                                          |
| `results/reasoning/`    | repository        | Pre-run reasoning-mode outputs                                         |

---

# Configuration

All parameters are declared in `MagistralBenchmarkConfig` (`magistral_benchmark/config.py`). The same class is shared by both evaluation modes.

| Parameter                        | Default                                     | Description                                               |
| -------------------------------- | ------------------------------------------- | --------------------------------------------------------- |
| `model_name`                     | `"mistralai/Magistral-Small-2506"`          | HuggingFace model repo or local path                      |
| `tokenizer_name`                 | `"mistralai/Mistral-Nemo-Instruct-2407"`    | Tokeniser repo (cross-family)                             |
| `test_file`                      | `"./italic.jsonl"`                          | Path to ITALIC test set ¹                                 |
| `max_eval_samples`               | `None`                                      | Subset size; `None` = full 10,000                         |
| `batch_size`                     | `8`                                         | Starting batch size (adjusted dynamically by VRAM tier)   |
| `max_new_tokens`                 | `350`                                       | Max tokens per generation (reasoning adds +150)           |
| `system_message`                 | `"Sei un assistente utile e intelligente."` | System role content                                       |
| `min_vram_gb`                    | `8`                                         | Minimum VRAM (GB); raises on hardware check if not met    |
| **`use_quantization`**           | `True`                                      | Enable 4-bit bitsandbytes quantisation                    |
| **`quantization_type`**          | `"nf4"`                                     | Quantisation scheme: `"nf4"` or `"fp4"`                   |
| **`quantization_compute_dtype`** | `"float16"`                                 | Compute dtype: `"float16"` or `"bfloat16"`                |
| `use_flash_attention`            | `True`                                      | Use Flash Attention 2 if `flash_attn` is installed        |
| `use_torch_compile`              | `True`                                      | Apply `torch.compile(model, mode=compile_mode)`           |
| `compile_mode`                   | `"max-autotune"`                            | `torch.compile` mode                                      |
| `qlora_adapter_path`             | `None`                                      | PEFT adapter directory; triggers merge workflow if set    |
| `merged_model_save_path`         | `None`                                      | Merged model save path; auto-generates temp dir if `None` |

**Dynamic batch size tiers:**

| Free VRAM | Standard mode cap | Reasoning mode cap |
| --------- | ----------------- | ------------------ |
| > 10 GB   | 12                | 8                  |
| > 6 GB    | 8                 | 6                  |
| > 3 GB    | 4                 | 4                  |
| ≤ 3 GB    | 2                 | 2                  |

> ² The reasoning-mode batch-size caps (8 / 6 / 4 / 2) are taken from the reasoning notebook configuration and are not reflected in the committed `benchmark_reasoning.py` source file.

> ¹ `test_file` default in `config.py` is `"./italic.jsonl"`; notebooks override this at runtime to `"./data/test.jsonl"`.

---

# Results

## Standard Mode

**Overall accuracy: 75.97%** (7,597 / 10,000 correct) — the highest baseline accuracy recorded across all models benchmarked in this project without fine-tuning, suggesting a clear 24B scale advantage over the 8B and 12B models also evaluated.

**Per-category breakdown:**

| Category                | Macro-category          | Correct | Total | Accuracy   |
| ----------------------- | ----------------------- | ------- | ----- | ---------- |
| `synonyms_and_antonyms` | language capability     | 870     | 971   | **89.60%** |
| `lexicon`               | language capability     | 844     | 979   | **86.21%** |
| `history`               | culture and commonsense | 802     | 978   | 82.00%     |
| `geography`             | culture and commonsense | 803     | 979   | 82.02%     |
| `current_events`        | culture and commonsense | 74      | 92    | 80.43%     |
| `civic_education`       | culture and commonsense | 736     | 973   | 75.64%     |
| `literature`            | culture and commonsense | 736     | 984   | 74.80%     |
| `tourism`               | culture and commonsense | 727     | 980   | 74.18%     |
| `art_history`           | culture and commonsense | 701     | 980   | 71.53%     |
| `syntax`                | language capability     | 633     | 973   | 65.06%     |
| `orthography`           | language capability     | 605     | 971   | 62.31%     |
| `morphology`            | language capability     | 66      | 140   | **47.14%** |

The cultural–linguistic gap persists: morphology (47.14%) and orthography (62.31%) remain the weakest categories, consistent with findings across all models in the project. Synonyms & antonyms and lexicon are the strongest, likely benefiting from the model's large parameter count and broad multilingual training.

## Reasoning Mode

Reasoning-mode evaluation was performed on a uniform 1,000-question subset (category-balanced, seed 42). Results are stored in `results/reasoning/`. The mode uses a larger token budget and a slightly stochastic temperature (0.1), with output length tracked as `reasoning_length` (total characters in `raw_response`). Per-category breakdowns for reasoning mode are not recorded in the committed results directory; only overall accuracy metrics are available.

---

# References

1. Seveso, A., Potertì, D., Federici, E., Mezzanzanica, M., and Mercorio, F. (2025). "ITALIC: An Italian Culture-Aware Natural Language Benchmark." In *Proceedings of NAACL 2025*, pp. 1469–1478. DOI: [10.18653/v1/2025.naacl-long.68](https://doi.org/10.18653/v1/2025.naacl-long.68)
2. Mistral AI. "Magistral-Small-2506." HuggingFace Model Card. <https://huggingface.co/mistralai/Magistral-Small-2506>
3. Dettmers, T. et al. "bitsandbytes: 8-bit Matrix Multiplication for Transformers at Scale." <https://github.com/bitsandbytes-foundation/bitsandbytes>
4. Dao, T. et al. (2023). "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." *ICLR 2024*. <https://arxiv.org/abs/2307.08691>
5. Bepary, M. "Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding." MSc AI Individual Project, King's College London. <https://www.maruf-bepary.com/projects/alignment-in-large-language-models/report>
6. FBK-MT. "ITALIC Dataset." HuggingFace Datasets. <https://huggingface.co/datasets/FBK-MT/ITALIC>
