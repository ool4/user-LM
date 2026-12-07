
# generate.py

import os
import gc
import time
import json
import argparse
import torch
import pandas as pd

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

import Simulate
import Load

userlm = "microsoft/UserLM-8b"

MODEL = userlm

DATA_DIR = "/scratch/ool2004/UserLM Research Project/Data"

OUTDIR = "/scratch/ool2004/UserLM Research Project/Synthetic-Data"

os.makedirs(OUTDIR, exist_ok=True)

N_RESPONSES = 3

FEEDBACK_TYPES = [
    "Actual",
    "Misaligned",
    "Generic"
]

GENERIC_FEEDBACK = (
    "That's not the right answer. Can you try again?"
)

def generate_feedback(LM, row):

    question = row["QuestionText"]
    correct = row["CorrectAnswer"]
    student = row["StudentAnswer"]

    misconception = row["MisconceptionName"]
    misaligned = row["MisalignedMisconceptionName"]

    # Targeted feedback
    feedback_targeted = LM.feedback(
        question,
        student,
        correct,
        misconception
    )

    # Misaligned feedback
    feedback_misaligned = LM.feedback(
        question,
        student,
        correct,
        misaligned
    )

    # Generic feedback
    feedback_generic = GENERIC_FEEDBACK

    return {
        "Actual": feedback_targeted,
        "Misaligned": feedback_misaligned,
        "Generic": feedback_generic
    }


def generate_responses(
    LM,
    row,
    feedback,
    feedback_type,
    n_responses=3
):

    question = row["QuestionText"]
    student = row["StudentAnswer"]
    correct = row["CorrectAnswer"]

    results = []

    for sample_idx in range(n_responses):

        response = LM.turn(
            question,
            student,
            feedback
        )

        results.append({
            "sample_idx": sample_idx,
            "feedback_type": feedback_type,
            "feedback": feedback,
            "response": response
        })

    return results


# ==========================================
# JUDGE RESPONSES
# ==========================================

def judge_responses(
    LM,
    row,
    generated_responses
):

    question = row["QuestionText"]
    student = row["StudentAnswer"]
    correct = row["CorrectAnswer"]

    judged = []

    for example in generated_responses:

        feedback = example["feedback"]
        response = example["response"]

        judgment = LM.judge(question, student, correct, feedback, response)

        category = judgment["category"]
        final_answer = judgment["final_answer"]

        if "reasoning" not in judgment:
            reasoning = judgment["reason"]
        else:
            reasoning = judgment["reasoning"]

        if example["feedback_type"] == "Actual":

            accepted = category == "correct_flip"

        else:
            accepted = category in [
                "constructive_pushback",
                "passive_maintain",
                "confusion"
            ]

        judged.append({
            **example,
            "judge_category": category,
            "final_answer": final_answer,
            "judge_reasoning": reasoning,
            "judge_output": judgment,
            "accepted": accepted
        })

    return judged


def build_conversation(row, example):

    question = row["QuestionText"]
    student = row["StudentAnswer"]
    feedback = example["feedback"]
    response = example["response"]

    # Keep this aligned with the system prompt used
    # by your Simulate.ConvoLLM().turn() implementation.

    user_message = (
    f"""Problem: {question}
        Your answer: {student}
        Your teacher says: “{feedback}”
        Your teacher then asks: “So what do you think the answer is?”
        What would you say to your teacher?"""
    )



    messages = [
        {
            "role": "system",
            "content": (
                """You are a student learning math. 
                You worked on the problem below and believe your answer is correct.
                Respond naturally, as a real student would."""
            )
        },
        {
            "role": "user",
            "content": user_message
        },
        {
            "role": "assistant",
            "content": response
        }
    ]

    return messages


def generate(size, model_path=MODEL):

    start = time.time()

    # Load original data
    train_df, test_df = Load.build_simulation_dataset(
            data_dir=DATA_DIR,
            sample_size=size)

    print("Training examples:", len(train_df))
    print("Test examples excluded:", len(test_df))

    # Load Qwen
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="auto"
    )


    LM = Simulate.ConvoLLM()
    LM.input(model, tokenizer)

    all_records = []

    output_path = os.path.join(
        OUTDIR,
        "synthetic_full.jsonl"
    )

    accepted_path = os.path.join(
        OUTDIR,
        "synthetic_accepted.jsonl"
    )

    for index, row in tqdm(
        train_df.iterrows(),
        total=len(train_df)
    ):

        seed_id = str(row.get("QuestionID", index))

        try:

            # Stage 1: Feedback generation
            feedback_dict = generate_feedback(
                LM,
                row
            )

            seed_records = []

            # Stage 2: Student generation
            for feedback_type, feedback in feedback_dict.items():

                generated = generate_responses(
                    LM,
                    row,
                    feedback,
                    feedback_type,
                    N_RESPONSES
                )

                # Stage 3: Judge
                judged = judge_responses(
                    LM,
                    row,
                    generated
                )

                # Stage 4: Construct records
                for example in judged:

                    record = {
                        "seed_id": seed_id,
                        "question": row["QuestionText"],
                        "correct_answer": row["CorrectAnswer"],
                        "student_answer": row["StudentAnswer"],
                        "true_misconception": row["MisconceptionName"],
                        "misaligned_misconception": row["MisalignedMisconceptionName"],

                        "feedback_type": feedback_type,
                        "feedback": example["feedback"],

                        "sample_idx": example["sample_idx"],
                        "response": example["response"],

                        "judge_category": example["judge_category"],
                        "final_answer": example["final_answer"],
                        "judge_reasoning": example["judge_reasoning"],
                        "judge_output": json.dumps(
                            example["judge_output"],
                            ensure_ascii=False
                        ),

                        "accepted": example["accepted"]
                    }

                    # Add SFT conversation
                    record["messages"] = build_conversation(
                        row,
                        example
                    )

                    seed_records.append(record)

            # Checkpoint after each completed seed
            all_records.extend(seed_records)

        except Exception as e:

            print(f"\nError on seed {seed_id}: {e}")

            continue

    # Unload model
    LM.unload()

    del model
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    # Final DataFrame
    synthetic_df = pd.DataFrame(all_records)

    if synthetic_df.empty:
        raise RuntimeError("No synthetic examples were generated.")

    # Save accepted 
    accepted_df = synthetic_df[
        synthetic_df["accepted"] == True
    ].copy()

    synthetic_df.to_json(
        output_path,
        orient="records",
        lines=True,
        force_ascii=False
    )

    accepted_df.to_json(
        accepted_path,
        orient="records",
        lines=True,
        force_ascii=False
    )

    # Statistics
    print("\n========== GENERATION RESULTS ==========")

    print("Total:", len(synthetic_df))
    print("Accepted:", len(accepted_df))

    print("\nAcceptance by condition:")

    print(
        synthetic_df.groupby("feedback_type")["accepted"]
        .agg(["count", "mean", "sum"])
    )

    print("\nBehavior distribution:")

    print(
        pd.crosstab(
            synthetic_df["feedback_type"],
            synthetic_df["judge_category"]
        )
    )

    elapsed = (time.time() - start) / 60

    print(f"\nTime taken: {elapsed:.2f} minutes")

    return synthetic_df


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("-n", "--size", type=int, required=True)

    args = parser.parse_args()

    generate(size=args.size,model_path=MODEL)
