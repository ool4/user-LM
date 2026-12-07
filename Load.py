#Load Cell
from pathlib import Path
import random
import pandas as pd
import torch


def build_simulation_dataset(
    data_dir,
    seed=42,
    sample_size=10,
    test_size = 200
):
    train = pd.read_csv(Path(data_dir) / "train.csv")

    mapping = pd.read_csv(Path(data_dir) / "misconception_mapping.csv")

    misconception_lookup = dict(zip(
            mapping.MisconceptionId,
            mapping.MisconceptionName,))

    rng = random.Random(seed)

    examples = []

    for _, row in train.iterrows():

        correct_letter = row["CorrectAnswer"]

        distractors = []

        for letter in ["A", "B", "C", "D"]:

            if letter == correct_letter:
                continue

            mid = row[f"Misconception{letter}Id"]

            if pd.isna(mid):
                continue

            distractors.append(
                {
                    "letter": letter,
                    "answer": row[f"Answer{letter}Text"],
                    "misconception_id": int(mid),
                    "misconception_name": misconception_lookup[int(mid)],
                }
            )

        # Need at least two distinct misconceptions
        if len(distractors) < 2:
            continue

        if len({d["misconception_id"] for d in distractors}) < 2:
            continue

        # Student answer
        student = rng.choice(distractors)

        # Different misconception for misaligned feedback
        alternatives = [
            d
            for d in distractors
            if d["misconception_id"] != student["misconception_id"]
        ]

        feedback = rng.choice(alternatives)

        examples.append(
            {
                # q
                "QuestionId": row.QuestionId,
                "QuestionText": row.QuestionText,

                # s
                "SubjectId": row.SubjectId,
                "SubjectName": row.SubjectName,

                "ConstructId": row.ConstructId,
                "ConstructName": row.ConstructName,

                # a*
                "CorrectLetter": correct_letter,
                "CorrectAnswer": row[f"Answer{correct_letter}Text"],

                # a_m
                "StudentLetter": student["letter"],
                "StudentAnswer": student["answer"],

                # m
                "MisconceptionId": student["misconception_id"],
                "MisconceptionName": student["misconception_name"],

                # Used only for the misaligned-feedback condition
                "MisalignedLetter": feedback["letter"],
                "MisalignedAnswer": feedback["answer"],
                "MisalignedMisconceptionId": feedback["misconception_id"],
                "MisalignedMisconceptionName": feedback["misconception_name"],
            }
        )

    #print(f"Usable questions: {len(examples)}")

    rng.shuffle(examples)

    test_examples = examples[:test_size]

    train_examples = examples[test_size:]
    if sample_size is not None:
        train_examples = train_examples[:sample_size]

    train = pd.DataFrame(train_examples)
    test = pd.DataFrame(test_examples)
    
    return train, test
