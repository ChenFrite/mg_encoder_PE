'''
Test the Mariogpt
'''

import torch
import os
import sys
import argparse
import glob
import re
import importlib.util

# Add parent directory to path so mg_encoder_PE can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mg_encoder_PE.utils import view_level, convert_level_to_png, join_list_of_list, characterize
from mg_encoder_PE import MarioDataset, MarioLM, TrainingConfig, MarioGPTTrainer

import random
import numpy as np
import torch


# ======== 固定隨機種子 ========
def set_seed(seed=42):
    random.seed(seed)               # Python
    np.random.seed(seed)            # NumPy
    torch.manual_seed(seed)         # PyTorch (CPU)
    torch.cuda.manual_seed(seed)    # PyTorch (單卡 GPU)
    torch.cuda.manual_seed_all(seed)# PyTorch (多卡 GPU)
    # 保證 cudnn 決定性（會稍微慢一點）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)  # 你可以改成自己要的數字
# =================================

# Argument parser
parser = argparse.ArgumentParser(description='Test MarioGPT model')
parser.add_argument('--MODEL_PATH', type=str, required=True, 
                    help='Model path in format: Mario-GPT2-700-context-length_{mid} or Mario-GPT2-700-context-length_{mid}/iteration_{tid}')
parser.add_argument('--sample_mode', type=int, default=0, 
                    help='Model path in format: Mario-GPT2-700-context-length_{mid} or Mario-GPT2-700-context-length_{mid}/iteration_{tid}')
parser.add_argument('--expert_collapse_mode', type=int, default=0, help='0:no collapse, 1:collapse, 2:collapse_to_allowed_and_dash')
parser.add_argument('--expert_masked_loss_mode', type=int, default=0, help='0: no_masked_lm_loss, 1: masked_lm_loss_allowed, 2: masked_lm_loss_allowed_and_dash')
parser.add_argument('--prompts_file', type=str, default=None,
                    help='Path to Python file containing evaluate_prompts dict (default: mg_encoder_PE.test_train_prompter)')
args = parser.parse_args()

# Load evaluate_prompts from specified file or default
if args.prompts_file:
    spec = importlib.util.spec_from_file_location("prompts_module", args.prompts_file)
    prompts_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompts_module)
    evaluate_prompts = prompts_module.evaluate_prompts
    print(f"Loaded evaluate_prompts from: {args.prompts_file}")
else:
    from mg_encoder_PE.test_train_prompter import evaluate_prompts
    print("Using default evaluate_prompts from mg_encoder_PE.test_train_prompter")

sample_mode = args.sample_mode
collapse_mode = args.expert_collapse_mode
masked_loss_mode = args.expert_masked_loss_mode

MODEL_PATH = args.MODEL_PATH.rstrip('/')

BASE = "distilgpt2"
tokenizer_path = "shyamsn97/Mario-GPT2-700-context-length"

from transformers import AutoConfig, AutoModelWithLMHead

# Check if MODEL_PATH is already an iteration folder
if re.search(r'iteration_\d+$', MODEL_PATH):
    # MODEL_PATH is an iteration folder, test only this one
    iteration_folders = [MODEL_PATH]
    # Extract mid from parent folder
    parent_path = os.path.dirname(MODEL_PATH)
    mid = parent_path.split('Mario-GPT2-700-context-length_')[1]
    print(f"Testing single iteration: {MODEL_PATH}")
else:
    # MODEL_PATH is the parent folder, find iterations with id = 3000*X
    mid = MODEL_PATH.split('Mario-GPT2-700-context-length_')[1]
    all_iterations = sorted(glob.glob(os.path.join(MODEL_PATH, "iteration_*")))
    
    # Filter to only include iterations where id is a multiple of 3000
    iteration_folders = []
    for folder in all_iterations:
        tid_str = os.path.basename(folder).split('iteration_')[1]
        try:
            tid_int = int(tid_str)
            if tid_int % 3000 == 0 and tid_int > 0:
                iteration_folders.append(folder)
        except ValueError:
            continue
    
    print(f"Found {len(iteration_folders)} iterations (multiples of 3000) in {MODEL_PATH}")

temp_mario_lm = MarioLM(lm_path="random", tokenizer_path=tokenizer_path)
dataset = MarioDataset(temp_mario_lm.tokenizer)
del temp_mario_lm
torch.cuda.empty_cache()

for iteration_folder in iteration_folders:
    tid = os.path.basename(iteration_folder).split('iteration_')[1]
    print(f"\n{'='*50}")
    print(f"Loading model from: {iteration_folder}")
    print(f"{'='*50}")
    
    # Load model for this iteration
    mario_lm = MarioLM(lm_path=iteration_folder, tokenizer_path=tokenizer_path)
    
    # Move model to GPU for inference
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    mario_lm = mario_lm.to(device)
    
    # Create output folder
    output_folder = f"test_{mid}/iteration_{tid}"
    os.makedirs(output_folder, exist_ok=True)
    
    # Loop through all prompts in evaluate_prompts
    for prompt_name, prompt_string_list in evaluate_prompts.items():
        prompt_string = prompt_string_list[0]  # Get the first element of the list
        print(f"\n===== Testing prompt: {prompt_name} =====")
        print(f"Prompt string: {prompt_string}")
        
        generated_level = mario_lm.sample(
            prompts=[prompt_string],
            num_steps=1400,  # 50 width * 14 height = 700 tokens
            temperature=1.0,
            use_tqdm=True,     
        )

        s = generated_level.level
        with open(f"{output_folder}/{prompt_name}.txt", "w") as f:
            f.write('\n'.join(s))
        
        print(f"Saved to: {output_folder}/{prompt_name}.txt")
    
    print(f"\n===== Iteration {tid} completed! Results saved to {output_folder}/ =====")

print(f"\n===== All iterations completed! =====")