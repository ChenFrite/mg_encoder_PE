import os,sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import MarioDataset
from prompter import Prompter  
from lm import MarioLM

# Load your model and dataset
mario_lm = MarioLM()  # Assuming you have a valid MarioLM instance
dataset = MarioDataset(mario_lm.tokenizer)

# Create an instance of the Prompter
prompter = Prompter(level_tokenizer=mario_lm.tokenizer)

# Invoke dataset_statistics to observe coin thresholds
statistics = prompter.dataset_statistics(dataset, test_num=-1)

# Print the statistics for coins
print("Statistics:", statistics)

