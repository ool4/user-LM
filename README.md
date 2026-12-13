# USER-LM
Repository for code related to "Misconception Faithfulness in User LLMS"

# Setup and Execution Instructions

## 1. Environment Setup

First, create a Conda environment and install the required dependencies listed in `requirements.txt`.

```bash
# Create a Conda environment
conda create -n <environment_name> python=3.10

# Activate the environment
conda activate <environment_name>

# Install dependencies
pip install -r requirements.txt
```

## 2. Evaluation

To run the evaluation, use `Evaluate.py`. Change `data_dir` and `outdir` to your directories and make sure they end in `...\Data` and `...\Results` respectively

The script accepts the following argument:

- `--size`: Determines the number of samples to use for evaluation.

To run the full evaluation, execute:

```bash
python Evaluate.py --size 1000
```
This evaluates the models on 200 test samples, with 800 samples left for training. Takes ~10 hours on A100, budget for 12.


## 3. Synthetic Data Generation

To generate synthetic data, use `Generate.py`. Change `DATA_DIR` and `OUTDIR` to your directories and make sure they end in `...\Data` and `...\Synthetic-Data` respectively.

The script accepts the following argument:

- `--size`: Determines the number of samples to generate.

To run the synthetic data generation used for this project, execute:

```bash
python Generate.py --size 500
```
Generates roughly ~1500 synthetic training samples from 500 data samples, which is sampled from the 800 training samples set aside. Takes around 6 hours on A100, budget for 7.

## 4. Supervised Fine-Tuning (SFT)

To perform Supervised Fine-Tuning (SFT), use `Train_sft.py`. Change `DATA_PATH` and `OUTDIR` to your directories and make sure they end in `.../Synthetic-Data/synthetic_accepted.jsonl` and `...\/outputs/{MODEL_NAME}/sft` respectively. 

The script accepts the following argument:

- `--models`: Specifies the models to train.

To run full SFT for all student models, execute:

```bash
python Train_sft.py --models \
    "Qwen/Qwen3-4B" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "cmu-lti/osim-4b" \
    "sunweiwei/OSim-8B" \
    "microsoft/UserLM-8b"
```

Runs SFT on ~1500 samples. Takes ~2 hours on A100, budget for 3 

## 5. Group Relative Policy Optimization (GRPO)

To perform Group Relative Policy Optimization (GRPO), use `Train_grpo.py`. Change `BASE_OUTPUT_DIR` to your directories and make sure they end in `...outputs/{MODEL_NAME}`

The script accepts the following argument:

- `--models`: Specifies the models to train.

To run full GRPO for all student models, execute:

```bash
python Train_grpo.py --models \
    "Qwen/Qwen3-4B" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "cmu-lti/osim-4b" \
    "sunweiwei/OSim-8B" \
    "microsoft/UserLM-8b"
```

Runs GRPO on ~1500 samples. Takes ~10 hours on A100, budget for 12 

## 6. Post-Training Evaluation

To evaluate models after post-training, use `Eval_post.py`. Change `data_dir` and `outdir` to your directories and make sure they end in `...\Data` and `...\Results` respectively

The script accepts the following arguments:

- `--models`: Specifies the models to evaluate.
- `--size`: Determines the number of samples to use for evaluation.
- `--type`: Specifies the post-training stage to evaluate. Supported stages include `sft` and `grpo`.

### 6.1. Evaluation After SFT

To run the full evaluation after SFT using 1,500 samples, execute:

```bash
python Eval_post.py --size 1000 \
    --models \
    "Qwen/Qwen3-4B" \
    "cmu-lti/osim-4b" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "microsoft/UserLM-8b" \
    "sunweiwei/OSim-8B" \
    --type "sft"
```

Runs Evaluation after SFT on original 200 test samples. Takes ~9 hours on A100, budget for 10

### 6.2. Evaluation After GRPO

To run the full evaluation after GRPO using 1,000 samples, execute:

```bash
python Eval_post.py --size 1000 \
    --models \
    "Qwen/Qwen3-4B" \
    "cmu-lti/osim-4b" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "microsoft/UserLM-8b" \
    "sunweiwei/OSim-8B" \
    --type "grpo"
```

Runs Evaluation after GRPO on original 200 test samples. Takes ~12 hours on A100, budget for 14

## 7. Execution Workflow

The recommended execution order is:

1. **Environment Setup:** Create and activate the Conda environment, then install dependencies.
2. **Initial Evaluation:** Run `Evaluate.py` to evaluate the models before post-training.
3. **SFT:** Run `Train_sft.py` to perform supervised fine-tuning.
4. **GRPO:** Run `Train_grpo.py` to perform GRPO training after SFT.
5. **Post-SFT Evaluation:** Run `Eval_post.py` with `--type "sft"` to evaluate models after SFT.
6. **Post-GRPO Evaluation:** Run `Eval_post.py` with `--type "grpo"` to evaluate models after GRPO.
