# African Small Language Model Tool Calling Hackathon

[![Codabench](https://img.shields.io/badge/Codabench-Competition-blue)](https://www.codabench.org/competitions/18354/#/results-tab)

This repository contains the solution that achieved **7th place** in the **African Small Language Model Tool Calling Hackathon**:

**Competition:** [CodaBench leaderboard](https://www.codabench.org/competitions/18354/#/results-tab)

The task is to fine-tune a compact language model so it can convert natural-language requests into structured tool calls. The model receives a request and a set of available tools, then predicts the correct JSON tool call or sequence of tool calls.

## Project Result

- **Placement:** 7th
- **Competition:** African Small Language Model Tool Calling Hackathon
- **Leaderboard:** [CodaBench results](https://www.codabench.org/competitions/18354/#/results-tab)
- **Model family:** Google Gemma 3
- **Training approach:** 4-bit QLoRA / parameter-efficient fine-tuning
- **Best submission setup:** 4B model, LoRA rank 64, augmentation, and a staged/continued-training strategy

## Problem Overview

For each request, the model must decide:

1. Which tool or tools to call.
2. Which parameters to provide.
3. When a parameter is not stated, whether it should be `null`.
4. The correct order when multiple actions are requested.

The benchmark contains 10 African-focused tools, including:

- `send_money`
- `buy_airtime`
- `buy_data`
- `check_balance`
- `buy_electricity_token`
- `report_outage`
- `get_crop_price`
- `get_weather`
- `convert_currency`
- `set_reminder`

Predictions are compared using exact-match canonical JSON accuracy. Numbers, text, currency codes, dates, times, phone numbers, tool names, and parameter values must therefore be generated consistently.

## Repository Structure

```text
02_train_eval_submit.ipynb  Main training, evaluation, and submission notebook
hack_train.py               Model loading, LoRA/QLoRA, training, and inference
hack_utils.py               Data loading, prompts, scoring, verification, and augmentation
data/
  dev.jsonl                 Development data
  tools.json                Tool definitions
  sample_submission.json    Submission format example
data_test/
  test.jsonl                Final test requests
submission_*.zip            Example final submissions
```

## Approach

### 1. Parameter-efficient Gemma 3 fine-tuning

The solution uses **LoRA** or **4-bit QLoRA** depending on the available GPU:

- Gemma 3 4B is the primary model.
- On GPUs with native bfloat16 support, the model can be trained in bf16 with LoRA.
- On memory-constrained GPUs such as a T4, 4-bit NF4 QLoRA is used with fp16 compute.
- LoRA targets the language-model projection layers rather than the 4B model's unused vision tower.

The 4B preset uses:

- LoRA rank and alpha: 64
- Learning rate: 1.5e-4
- 4-bit NF4 quantization
- Gradient checkpointing
- Gradient accumulation
- AdamW with `bfloat16`-careful settings: `(beta1=0.9, beta2=0.95, eps=1e-6)`
- Gradient clipping and weight decay

### 2. Long-context-safe training

Training sequences longer than the configured maximum are excluded. The implementation also uses:

- Similar-length micro-batch grouping to reduce padding
- Gradient accumulation for a larger effective batch
- Chunked cross-entropy to avoid constructing an enormous logits tensor for Gemma's 262k-token vocabulary
- Answer-only loss masking
- Optimizer checkpointing for recovery after disconnections

### 3. Data augmentation

`hack_utils.py` includes label-preserving entity and task augmentation. Generated examples are checked with the rule-based verifier before they are retained.

Augmentation is designed to increase coverage of:

- Names and recipients
- Countries and currencies
- Numbers and amounts
- Dates and times
- Phone and meter numbers
- Different tool combinations

### 4. Prompt engineering

The notebook supports two prompt versions:

- `v1`: direct instruction to return a JSON list of tool calls, using `null` for missing values.
- `v2`: an expanded instruction set that adds explicit formatting rules for amounts, currencies, phones, dates, times, and recipient names.

The chat template combines tool signatures with the user's request, so the model sees both available tools and the parameters each tool accepts.

### 5. Deterministic verification and repair

The project includes a verifier that checks model outputs against dataset rules, including:

- Whether the requested tool is allowed
- Required parameter names
- Amount and currency consistency
- Digit-only phone and meter numbers
- Valid date and time formats
- Recipient-name formatting
- Tool-call order
- Multiple-action structure

The repair stage makes conservative, rule-based corrections only when the verifier identifies an error. A holdout test was used to ensure that repairs do not alter gold labels.

### 6. Sampling and submission

Inference produces one greedy prediction and, when enabled, additional sampled candidates. Candidates can be ranked by:

1. Passing verifier hard rules.
2. Agreement across sampled outputs.
3. Greedy prediction as a tie-breaker.

The final zip contains a `predictions.json` object keyed by request ID.

## Installation

### Requirements

- Python 3.10+
- PyTorch
- Transformers
- PEFT
- Accelerate
- Safetensors
- BitsAndBytes (for 4-bit QLoRA)
- pandas

Install the main dependencies:

```bash
pip install torch transformers peft accelerate safetensors pandas
pip install bitsandbytes
```

For the fastest setup, open `02_train_eval_submit.ipynb` in Google Colab with a T4, L4, or A100 GPU.

## Reproducing the Solution

1. Install the dependencies and log in to Hugging Face if the selected Gemma model requires access.
2. Place the data files in `data/`.
3. Open `02_train_eval_submit.ipynb`.
4. Update the `CONFIG` cell to select the Gemma 3 4B QLoRA preset.
5. Set augmentation and epoch options in the notebook.
6. Run the training and evaluation cells.
7. Generate `predictions.json` and submit the resulting zip on CodaBench.

The notebook is designed to append every experiment to `experiments.csv`, including:

- Preset and model
- Epochs and learning rate
- LoRA rank
- Augmentation count
- Prompt version
- Validation metrics
- Template-shift validation metrics
- Early-stop step

## Data Format

Each test or development example contains an ID, the user's request, and the tools offered for that request:

```json
{
  "id": "test-00001",
  "request": "Send 5000 naira to Ada",
  "tools": ["send_money"]
}
```

A submission maps each ID to a tool call or list of tool calls:

```json
{
  "test-00001": {
    "tool": "send_money",
    "parameters": {
      "recipient": "Ada",
      "amount": 5000,
      "currency": "NGN"
    }
  }
}
```

## Evaluation

The development and validation scoring uses canonical exact-match comparison:

- Numeric values are converted to floats.
- Text values are lowercased and normalized.
- Punctuation is removed.
- Parameter order is ignored.
- Tool calls are compared by tool name and parameters.

The official test ranking uses exact-match accuracy.

## Submission Artifacts

The repository includes example submission archives generated from the 4B QLoRA pipeline:

- `submission_D_4B_QLORA_augv3_0_v1_ep1_FINAL_st2_test.zip`
- `submission_D_4B_QLORA_augv3_0_v1_ep2_FINAL_st5_test.zip`
- `submissionss_D_4B_QLORA_augv3_8000_v2_ep1_FINAL_r1.zip`

Each archive contains `predictions.json`.

## Key Lessons

- Parameter-efficient 4B training is practical on a single T4 with 4-bit QLoRA.
- Training only the language model avoids wasting memory on the Gemma 3 vision tower.
- Answer-only loss and chunked cross-entropy substantially reduce memory pressure.
- Label-preserving augmentation can improve robustness to entity and task variations.
- Deterministic verification catches formatting and consistency errors that exact-match scoring penalizes heavily.
- A template-shift validation set is more useful than a saturated development split for estimating hidden-test performance.
