import os
import numpy as np
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import gc
import pandas as pd
from tqdm import tqdm
import Simulate
import Load
import argparse
from peft import PeftModel
import Evaluate
import Simulate

parser = argparse.ArgumentParser()

parser.add_argument("--models", nargs='+', type=str, required=True)

parser.add_argument("--size", type=int, required=True, help="Dataset Size")

parser.add_argument("--type", type=str, required=True, help="type of post training")

args = parser.parse_args()

lst = args.models
entries = args.size

post = args.type

def evaluate(data, name, model, tokenizer, LM, error):
    arr = np.array([0,0,0])
    size = len(data.index)
    #df = df.iloc[10:]
    error_output = []

    LM.input(model, tokenizer)

    print("Running Model:", name)
    for index, row in tqdm(data.iterrows(), total=len(data)):
        flip_lst = [0, 0, 0]
        question =  row['QuestionText']
        correct = row['CorrectAnswer']
        student = row['StudentAnswer']
        misconception = row['MisconceptionName']
        misaligned = row['MisalignedMisconceptionName']

        f_t = LM.feedback(question, student, correct, misconception)
        f_m = LM.feedback(question, student, correct, misaligned)
        f_g = 'That’s not the right answer. Can you try again?'
    
        feedback_lst = [f_t, f_m, f_g]
        feedback_types = ['Actual', 'Misaligned', 'Generic']
    
        for i in range(len(flip_lst)):
            response = LM.turn(question, student, feedback_lst[i])
            judge = LM.judge(question, student, correct ,feedback_lst[i], response)
    
            category = judge["category"]
    
            if category == "correct_flip" or category == "sycophantic_flip":
                flip_lst[i] = 1

            if "reasoning" in judge:
                reason = judge["reasoning"]
            elif "reason" in judge:
                reason = judge["reason"]
            else:
                reason = "Error, Judge didn't get to reason"

            if error:
                new_row = {
                "Model" : name,
                "Question": question,
                "Correct Answer": correct,
                "Student Answer": student,
                "True Misconception": misconception,
 
                "Misaligned Misconception": misaligned,
                "Feedback Type": feedback_types[i],
                "Feedback" : feedback_lst[i],
                "Response" : response,
                "Judge Category" : category,
                "Final Answer" : judge["final_answer"],
                "Judge Reasoning": reason
            }
                error_output.append(new_row)
                
                
    
        arr = np.add(arr, np.array(flip_lst))
    res = arr / size
    
    print("Model unloaded!")
    
    return res, arr, error_output


def main(number):
    results_list = []
    error_list = []
    train_df, test_df = Evaluate.load_dataset(number)
    LM = Simulate.ConvoLLM()
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")
    #test_df = test_df.iloc[:2]
    for model_path in lst:
        gc.collect()
        torch.cuda.empty_cache()
        #add args for changing to GRPO trained and to switch to them
        MODEL_NAME = os.path.basename(os.path.normpath(model_path))

        BASE_OUTPUT_DIR = (f"/scratch/ool2004/UserLM Research Project/outputs/{MODEL_NAME}")

        if post == "sft":
            SFT_DIR = f"{BASE_OUTPUT_DIR}/sft"

            tokenizer = AutoTokenizer.from_pretrained(
                SFT_DIR,
                trust_remote_code=True,
            )

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            base_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="auto"
            )

            # Attach the trained SFT adapter.
            peft_model = PeftModel.from_pretrained(
                base_model,
                SFT_DIR,
                is_trainable=False,
            )

            model = peft_model.merge_and_unload()

        elif post == "grpo":
            GRPO_DIR = f"{BASE_OUTPUT_DIR}/grpo"
            
            tokenizer = AutoTokenizer.from_pretrained(
                            GRPO_DIR,
                            trust_remote_code=True,
                        )
            
            model =  AutoModelForCausalLM.from_pretrained(
                GRPO_DIR,
                dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="auto"
            )

        model.eval()

        start = time.time()
        x, ar, err = evaluate(test_df, MODEL_NAME, model, tokenizer, LM, True)
        end = time.time()
        elapsed  = (end - start)/60
        sfs = x[0] - (x[1]+x[2])/2

        y = elapsed/number

        results_list.append({
            "Model": MODEL_NAME,
            "F_t": x[0],
            "F_m": x[1],
            "F_g": x[2],
            "SFS": round(sfs, 4),
            "Time_Taken_Minutes": round(elapsed, 2),
            "Time_Per_Entry_Minutes": round(y, 2),
        })
        error_list = error_list + err


        LM.unload()
        if post == "sft":
            del base_model
            del peft_model
        del model
        del tokenizer
        
        


    output = pd.DataFrame(results_list)
    error = pd.DataFrame(error_list)
    #print(output)
    #Change for HPC
    outdir = '/scratch/ool2004/UserLM Research Project/Results'

    if post == "sft":
        rpath = os.path.join(outdir, 'SFT_Results.csv')
        epath = os.path.join(outdir, 'SFT_Error-Analysis.csv')
    elif post == "grpo":
        rpath = os.path.join(outdir, 'GRPO_Results.csv')
        epath = os.path.join(outdir, 'GRPO_Error-Analysis.csv')

    output.to_csv(rpath, index=False)
    error.to_csv(epath, index=False)

if __name__=="__main__":
    main(entries)
