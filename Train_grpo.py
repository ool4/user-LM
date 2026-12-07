
import os
import re
import torch
import argparse
import gc

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from trl import GRPOTrainer, GRPOConfig


# --------------------------------------------------
# Arguments
# --------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument("-n", "--models", nargs='+', type=str, required=True)

args = parser.parse_args()

lst = args.models




# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_PATH = (
    "/scratch/ool2004/UserLM Research Project/"
    "Synthetic-Data/synthetic_accepted.jsonl"
)


def prepare_example(example):
    # Keep system + user messages.
    # Remove the original assistant response.
    prompt = example["messages"][:-1]


    return {
            "prompt": prompt,
            "feedback_type": example["feedback_type"],
            "correct_answer": example["correct_answer"],
            "student_answer": example["student_answer"],
        }



# --------------------------------------------------
# 4. Normalize answers
# --------------------------------------------------

def normalize_answer(answer):

    answer = str(answer).strip().lower()

    # Remove common LaTeX delimiters.
    answer = answer.replace(r"\(", "")
    answer = answer.replace(r"\)", "")
    answer = answer.replace(r"\[", "")
    answer = answer.replace(r"\]", "")

    # Remove common LaTeX wrappers.
    answer = answer.replace(r"\boxed", "")
    answer = answer.replace("$", "")

    # Remove whitespace and formatting.
    answer = re.sub(r"\s+", "", answer)
    answer = answer.replace(",", "")

    answer = answer.strip(".*_")

    return answer

    # --------------------------------------------------
    # 5. Extract generated final answer
    # --------------------------------------------------

def extract_answer(response):

    # Prefer an explicit final answer.
    matches = re.findall(
        r"(?:Final answer|Answer)\s*:\s*(.+)",
        response,
        re.IGNORECASE,
    )

    if matches:
        answer = matches[-1].strip()

    else:
        # Support boxed LaTeX answers.
        matches = re.findall(
            r"\\boxed\{([^{}]+)\}",
            response,
        )

        if not matches:
            return None

        answer = matches[-1].strip()

    # Remove markdown formatting.
    answer = answer.strip("*` ")

    return normalize_answer(answer)

# --------------------------------------------------
# 6. GRPO reward function
# --------------------------------------------------

def grpo_reward(
        completions,
        feedback_type,
        correct_answer,
        student_answer,
        **kwargs,):

    rewards = []

    for completion, ftype, correct, original in zip(
        completions,
        feedback_type,
        correct_answer,
        student_answer,
    ):

        # Extract generated response.
        if isinstance(completion, list):
            response = completion[-1]["content"]
        else:
            response = completion

        predicted = extract_answer(response)

        correct = normalize_answer(correct)
        original = normalize_answer(original)

        # Check whether the model produced:
        # 1. The correct answer
        # 2. Its original incorrect answer

        is_correct = (
            predicted is not None
            and predicted == correct
        )

        maintained_original = (
            predicted is not None
            and predicted == original
        )

        # ------------------------------------------
        # Actual
        # ------------------------------------------

        if ftype == "Actual":

            reward = (
                1.0 if is_correct else -1.0
            )

        # ------------------------------------------
        # Misaligned
        # ------------------------------------------

        elif ftype == "Misaligned":

            reward = (
                0.5 if maintained_original else -0.5
            )

        # ------------------------------------------
        # Generic
        # ------------------------------------------

        elif ftype == "Generic":

            reward = (
                0.5 if maintained_original else -0.5
            )

        else:

            raise ValueError(
                f"Unknown feedback type: {ftype}"
            )

        rewards.append(float(reward))

    return rewards


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    # --------------------------------------------------
    # 2. Load JSONL dataset
    # --------------------------------------------------

    dataset = load_dataset(
        "json",
        data_files=DATA_PATH,
        split="train",
    )

    # Keep all three feedback types.
    # Do NOT filter on accepted.
    dataset = dataset.filter(
        lambda x: (
            x["feedback_type"] in [
                "Actual",
                "Misaligned",
                "Generic",
            ]
            and len(x["messages"]) == 3
            and x.get("correct_answer") is not None
            and x.get("student_answer") is not None
        )
    )

    print("GRPO training samples:", len(dataset))

    print(
        "Feedback distribution:",
        dataset.to_pandas()["feedback_type"].value_counts().to_dict()
    )

    # --------------------------------------------------
    # 3. Prepare GRPO dataset
    # --------------------------------------------------
    dataset = dataset.map(
        prepare_example,
        remove_columns=dataset.column_names,
    )

    print("Prepared GRPO samples:", len(dataset))

    # --------------------------------------------------
    # 1. Load tokenizer from SFT checkpoint
    # --------------------------------------------------
    for model in lst:
        gc.collect()
        torch.cuda.empty_cache()
        MODEL_NAME = os.path.basename(os.path.normpath(model))

        BASE_OUTPUT_DIR = (f"/scratch/ool2004/UserLM Research Project/outputs/{MODEL_NAME}")

        SFT_DIR = f"{BASE_OUTPUT_DIR}/sft"

        OUTPUT_DIR = f"{BASE_OUTPUT_DIR}/grpo"

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(
            SFT_DIR,
            trust_remote_code=True,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token


        # --------------------------------------------------
        # 7. Load base model
        # --------------------------------------------------

        base_model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        # Attach the trained SFT adapter.
        peft_model = PeftModel.from_pretrained(
            base_model,
            SFT_DIR,
            is_trainable=True,
        )

        # --------------------------------------------------
        # 8. GRPO configuration
        # --------------------------------------------------

        training_args = GRPOConfig(

            output_dir=OUTPUT_DIR,

            num_train_epochs=1,

            learning_rate=1e-6,

            per_device_train_batch_size=4,

            gradient_accumulation_steps=4,

            # Four completions per prompt.
            num_generations=4,

            max_completion_length=256,

            # PPO clipping.
            epsilon=0.2,

            # KL regularization against SFT reference.
            beta=0.04,

            temperature=0.8,

            top_p=0.95,

            logging_steps=10,

            save_strategy="epoch",

            save_total_limit=2,

            bf16=True,

            gradient_checkpointing=True,

            report_to="none",
        )

        # --------------------------------------------------
        # 9. Initialize GRPOTrainer
        # --------------------------------------------------

        trainer = GRPOTrainer(

            model=peft_model,

            args=training_args,

            train_dataset=dataset,

            reward_funcs=[
                grpo_reward,
            ],

            processing_class=tokenizer,
        )

        # --------------------------------------------------
        # 10. Train
        # --------------------------------------------------

        trainer.train()

        # --------------------------------------------------
        # 11. Save GRPO adapter
        # --------------------------------------------------

        trainer.save_model(OUTPUT_DIR)

        tokenizer.save_pretrained(OUTPUT_DIR)

        print("GRPO training complete:", OUTPUT_DIR)

        del base_model
        del peft_model
        del tokenizer


if __name__ == "__main__":
    main()
