# user-LM
Repository for code related to "Misconception Faithfulness in User LLMS"

Setup and Usage
1. Environment Setup

Create a Conda environment and install the required dependencies from requirements.txt.

bash
conda create -n <env_name> python=<version>
conda activate <env_name>
pip install -r requirements.txt

2. Evaluation

To run the evaluation, use Evaluate.py. It accepts the following argument:

--size: Number of samples to use for evaluation.

To run the full evaluation (1,000 samples), execute:

bash
python Evaluate.py --size 1000

3. Supervised Fine-Tuning (SFT)

To perform Supervised Fine-Tuning (SFT), use Train_sft.py. It accepts the following argument:

--models: List of models to train.

To run full SFT for all student models, execute:

bash
python Train_sft.py --models \
    "Qwen/Qwen3-4B" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "cmu-lti/osim-4b" \
    "sunweiwei/OSim-8B" \
    "microsoft/UserLM-8b"

4. Group Relative Policy Optimization (GRPO)

To perform Group Relative Policy Optimization (GRPO), use Train_grpo.py. It accepts the following argument:

--models: List of models to train.

To run full GRPO for all student models, execute:

bash
python Train_grpo.py --models \
    "Qwen/Qwen3-4B" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "cmu-lti/osim-4b" \
    "sunweiwei/OSim-8B" \
    "microsoft/UserLM-8b"

5. Post-Training Evaluation

To evaluate models after post-training, use Eval_post.py. It accepts the following arguments:

--models: List of models to evaluate.
--size: Number of samples to use for evaluation.
--type: Post-training stage to evaluate. Supported stages are sft and grpo.
Evaluation After SFT

To run the full evaluation (1,000 samples) after SFT, execute:

bash
python Eval_post.py --size 1000 \
    --models \
    "Qwen/Qwen3-4B" \
    "cmu-lti/osim-4b" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "microsoft/UserLM-8b" \
    "sunweiwei/OSim-8B" \
    --type "sft"

Evaluation After GRPO

To run the full evaluation (1,000 samples) after GRPO, execute:

bash
python Eval_post.py --size 1000 \
    --models \
    "Qwen/Qwen3-4B" \
    "cmu-lti/osim-4b" \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "microsoft/UserLM-8b" \
    "sunweiwei/OSim-8B" \
    --type "grpo"


