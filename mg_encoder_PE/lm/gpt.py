from __future__ import annotations

import os,sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Add util path for config import
util_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', 'util'))
sys.path.insert(0, util_path)

from typing import Any, Dict, List, Optional

import torch
from transformers import (
    AutoConfig,
    AutoModelWithLMHead,
    AutoTokenizer,
    GPT2Model,
    GPT2Tokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from mg_encoder_PE.lm.base import BaseMarioLM
from mg_encoder_PE.prompter import Prompter
from mg_encoder_PE.sampler import GPTSampler, SampleOutput
from mg_encoder_PE.lm.gpt2_2dpos_model import GPT2With2DSinusoids, GPT2With1DSinusoids, GPT2With2DFixSinusoids, GPT2DefaultPE
from mg_encoder_PE.lm.gpt2_hybrid_pe_model import GPT2HybridPE, EnhancedGPT2HybridPE, GPT2HybridPE_CountingHead
from mg_encoder_PE.util.config import config

# Import PE_method from config
try:
    USE_HYBRID_PE = config.get('PE_method', 2)
    print(f">>> Loaded PE_method from config: {USE_HYBRID_PE}")
except ImportError:
    USE_HYBRID_PE = 2
    print(f">>> Config not found, using default USE_HYBRID_PE: {USE_HYBRID_PE}")

PRETRAINED_MODEL_PATH = "shyamsn97/Mario-GPT2-700-context-length"

# USE_HYBRID_PE options:
# 0: Default learnable 1D PE (main-project '0', original GPT2)
# 1: HybridPE (2dRelPosSpace RoPE + learnable 1D column)
# 2: EnhancedHybridPE (2dRelPosSpace RoPE + learnable 1D seq + learnable 1D col)
# 3: 1D sinusoidal encoding (main-project '1d')
# 4: 2D fixed sinusoidal encoding (main-project '2dFix')
# 5: HybridPE with CountingHead (RoPE + 1D col + multi-head classification)

# PE method names for display
PE_NAMES = {
    0: "Default learnable 1D (project '0')",
    1: "HybridPE (RoPE + learnable 1D col)",
    2: "EnhancedHybridPE (RoPE + seq + col)",
    3: "1D sinusoidal (project '1d')",
    4: "2D fixed sinusoidal (project '2dFix')",
    5: "HybridPE + CountingHead (RoPE + col + counting)"
}

# Model class mapping
PE_MODEL_CLASSES = {
    0: GPT2DefaultPE,
    1: GPT2HybridPE,
    2: EnhancedGPT2HybridPE,
    3: GPT2With1DSinusoids,
    4: GPT2With2DFixSinusoids,
    5: GPT2HybridPE_CountingHead
}

class MarioGPT(BaseMarioLM):
    PRETRAINED_LM_PATH = PRETRAINED_MODEL_PATH
    PRETRAINED_TOKENIZER_PATH = PRETRAINED_MODEL_PATH

    BASE_LM_PATH = "distilgpt2"
    BASE_TOKENIZER_PATH = "distilgpt2"

    def __init__(
        self,
        lm: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        context_len: int = 700,
        prompter: Optional[Prompter] = None,
        lm_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        lm_kwargs: Dict[str, Any] = {},
        tokenizer_kwargs: Dict[str, Any] = {},
    ):
        super().__init__(
            lm,
            tokenizer,
            context_len,
            lm_path,
            tokenizer_path,
            lm_kwargs,
            tokenizer_kwargs,
        )
        self.prompter = prompter
        if prompter is None:
            self.prompter = Prompter(self.tokenizer)

        # Print PE mode message
        print(f">>> USE_HYBRID_PE = {USE_HYBRID_PE}: {PE_NAMES.get(USE_HYBRID_PE, 'Unknown')}")
        print(">>> After load, model class =", type(self.lm))
        
        #get GPT_PE_Class corresponding to USE_HYBRID_PE
        #e.g.  for USE_HYBRID_PE=1, use GPT2HybridPE
        # Verify model class matches USE_HYBRID_PE setting
        expected_cls = PE_MODEL_CLASSES.get(USE_HYBRID_PE)
        if expected_cls is not None:
            assert isinstance(self.lm, expected_cls), \
                f"Expected {expected_cls.__name__}, got {type(self.lm)}"

    def generate_seed(self, length: int, batch_size: Optional[int] = None):
        """
        This line converts the string "X" into a token ID tensor:
        ## self.tokenizer("X", return_tensors="pt") - Tokenizes "X" and returns PyTorch tensors
        ##input_ids - Extracts the token IDs from the tokenizer output
        ##squeeze() - Removes dimensions of size 1, converting from shape (1, 1) to scalar tensor
        The result is a single token ID representing "X" that can be used as the starting token for level generation.
        """
        seed = self.tokenizer("X", return_tensors="pt").input_ids.squeeze()

        """
        If no batch_size, creates 1D tensor with length copies of "X" token
        """
        if batch_size is None:
            return seed.repeat(length)
        
        """
        If batch_size provided, creates 2D tensor of shape 
        (batch_size, length) where each row contains length "X" tokens
        """
        return seed.view(1, 1).repeat(batch_size, length)

    def load_pretrained_lm(self, path: str, lm_kwargs):
        model_cls = PE_MODEL_CLASSES.get(USE_HYBRID_PE, GPT2With2DSinusoids)
        model_name = model_cls.__name__
            
        if path == "random":
            print(f"Initializing random {model_name} weights...")
            config = AutoConfig.from_pretrained(self.BASE_LM_PATH, **{**lm_kwargs, "add_cross_attention": True})
            model = model_cls.from_config(config)
            return model
        
        print(f"------ Loading pretrained model from {path} into {model_name}")
        config = AutoConfig.from_pretrained(path, **{**lm_kwargs, "add_cross_attention": True})
        model = model_cls.from_pretrained(path, config=config)
        return model
    
    def load_pretrained_tokenizer(
        self, path: str, tokenizer_kwargs: Dict[str, Any]
    ) -> GPT2Tokenizer:
        if path == "random":
            return AutoTokenizer.from_pretrained(
                self.BASE_TOKENIZER_PATH, **tokenizer_kwargs
            )
        print(f"------ Loading pretrained tokenizer from {path}")
        return AutoTokenizer.from_pretrained(path, **tokenizer_kwargs)

    def sample(
        self,
        seed: Optional[torch.Tensor] = None,
        prompts: Optional[List[str]] = None,
        num_steps: int = 1,
        temperature: float = 2.0,
        encoder_hidden_states: torch.Tensor = None,
        use_tqdm: bool = False,
        return_tensor: bool = False,
        level_height: int = 14,
    ) -> SampleOutput:
        sampler = GPTSampler(self, temperature, 16, self.context_len, use_tqdm)
        return sampler(
            seed=seed,
            prompts=prompts,
            num_steps=num_steps,
            encoder_hidden_states=encoder_hidden_states,
            return_tensor=return_tensor,
            )