#Evaluate Cell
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

osim_8B = "sunweiwei/OSim-8B"
osim_4B = "cmu-lti/osim-4b"
userlm = "microsoft/UserLM-8b"
llama_8B = "meta-llama/Llama-3.1-8B-Instruct"
qwen3_4B = "Qwen/Qwen3-4B"
#Upload this new version later
qwen3_BW = "cd1313/qwen3-wrong-dpo"
sim_3B = "IAO26/sim-student-3b"

userlst = [qwen3_4B, osim_4B, llama_8B, userlm, osim_8B]
testlst = []

def load_dataset(size):
    #Change this for HPC
    df = Load.build_simulation_dataset(data_dir="/scratch/ool2004/UserLM Research Project/Data", sample_size=size)
    return df

def evaluate(data, path, LM, error):
    arr = np.array([0,0,0])
    size = len(data.index)
    #df = df.iloc[10:]
    error_output = []
    if path == "cd1313/qwen3-wrong-dpo":
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
        base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base, "cd1313/qwen3-wrong-dpo")
    else:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")

    LM.input(model, tokenizer)

    print("Running Model:", path)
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
                "Model" : path,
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
    LM.unload()
    print("Model unloaded!")
    
    return res, arr, error_output

def run(number, test = False):
    results_list = []
    error_list = []
    LM = Simulate.ConvoLLM()
    
    
    entries = number
    train_df, test_df = load_dataset(entries)
    #make the entries = 1000
    if test == True:
        user = testlst
    else:
        user = userlst
    print("Data Loaded!")
    for i in user:
        gc.collect()
        torch.cuda.empty_cache()
        start = time.time()
        x, ar, err = evaluate(test_df, i, LM, True)
        end = time.time()
        elapsed  = (end - start)/60
        sfs = x[0] - (x[1]+x[2])/2

        y = elapsed/entries

        results_list.append({
            "Model": i,
            "F_t": x[0],
            "F_m": x[1],
            "F_g": x[2],
            "SFS": round(sfs, 4),
            "Time_Taken_Minutes": round(elapsed, 2),
            "Time_Per_Entry_Minutes": round(y, 2),
        })
        error_list = error_list + err
        
        


    output = pd.DataFrame(results_list)
    error = pd.DataFrame(error_list)
    #print(output)
    #Change for HPC
    outdir = '/scratch/ool2004/UserLM Research Project/Results'

    rpath = os.path.join(outdir, 'Results.csv')
    epath = os.path.join(outdir, 'Error-Analysis.csv')

    output.to_csv(rpath, index=False)
    error.to_csv(epath, index=False)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="get size parameters")
    parser.add_argument("-n", "--size", type=int, required=True, help="Dataset Size")

    args = parser.parse_args()

    s = args.size
    run(s, test=False)
    #df = load_dataset(2)
    #df.to_csv('Misconceptions.csv', index=False)
