1. exp params
config.py:
"PE_method": 0, #2, 
(PE0, PE2)

dataset.py
LEFTCOL_PIPE_CUT = False , True  
(Left column pipe cutting:LPC0, LPC1)

2. train

>> python test_train_start.py --MODEL_PATH 'random' --save_prefix 9000 --save_iteration 3000 --total_train_steps 9001  --train_mode_phase_full --train_mode_expert 0
 
>> ls Mario-GPT2-700-context-length

drwxr-xr-x 5 isslab isslab 4096 Jan 19 16:35 Mario-GPT2-700-context-length_9000_LPC0_PE0
drwxr-xr-x 3 isslab isslab 4096 Jan 19 10:25 Mario-GPT2-700-context-length_9000_LPC0_PE2
drwxr-xr-x 4 isslab isslab 4096 Jan 19 01:40 Mario-GPT2-700-context-length_9000_LPC1_PE2
drwxr-xr-x 2 isslab isslab 4096 Jan 19 15:05 mario-gpt

3. test

>> python test.py --MODEL_PATH Mario-GPT2-700-context-length/Mario-GPT2-700-context-length_9000/iteration_9000/  --sample_mode 0 --prompts_file test_train_prompter2.py

>> ls test_9000*

(py39) isslab@DESKTOP-E7OMSH6:~/Downloads/mg_encoder_PE/mg_encoder_PE$ ls test_9000* -ltd
drwxr-xr-x 3 isslab isslab 4096 Jan 19 12:31 test_9000_LPC0_PE0
drwxr-xr-x 3 isslab isslab 4096 Jan 19 01:42 test_9000_LPC1_PE2
