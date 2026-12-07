import os
import torch
import argparse

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

parser = argparse.ArgumentParser()

parser.add_argument("-n", "--models", nargs='+', type=str, required=True)

args = parser.parse_args()

lst = args.models

DATA_PATH = ("/scratch/ool2004/UserLM Research Project/Synthetic-Data/synthetic_accepted.jsonl")

def main():

    # Load accepted samples only
    dataset = load_dataset(
        "json",
        data_files=DATA_PATH,
        split="train"
    )

    # Validate the data
    dataset = dataset.filter(
        lambda x: (
            x["accepted"] is True
            and x["feedback_type"] in [
                "Actual", "Misaligned", "Generic"
            ]
            and len(x["messages"]) == 3
        )
    )

    # Keep only the messages column
    dataset = dataset.select_columns(["messages"])

    print("SFT training samples:", len(dataset))

    for model in lst:
        MODEL_NAME = os.path.basename(os.path.normpath(model))

        OUTPUT_DIR = (f"/scratch/ool2004/UserLM Research Project/outputs/{MODEL_NAME}/sft")

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(model)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if MODEL_NAME in ["UserLM-8b", "Llama-3.1-8B-Instruct"]:
            tokenizer.chat_template = """
{% for message in messages %}
{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n' }}
{% if message['role'] == 'assistant' %}
{% generation %}
{{ message['content'] + '<|eot_id|>' }}
{% endgeneration %}
{% else %}
{{ message['content'] + '<|eot_id|>' }}
{% endif %}
{% endfor %}
{% if add_generation_prompt %}
{{ '<|start_header_id|>assistant<|end_header_id|>\\n' }}
{% endif %}
"""



        # LoRA configuration
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

        model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        args = SFTConfig(
            output_dir=OUTPUT_DIR,

            num_train_epochs=3,
            learning_rate=2e-4,

            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,

            warmup_steps=0.05,
            lr_scheduler_type="cosine",

            max_length=1024,

            logging_steps=10,
            save_strategy="epoch",
            save_total_limit=2,

            bf16=True,
            gradient_checkpointing=True,

            # Compute loss on assistant responses only.
            assistant_only_loss=True,

            report_to="none",
        )

        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )

        trainer.train()

        trainer.save_model(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("SFT training complete:", OUTPUT_DIR)
        
        print(f"{MODEL_NAME} unloaded!")
        del model
        del tokenizer


if __name__ == "__main__":
    main()
