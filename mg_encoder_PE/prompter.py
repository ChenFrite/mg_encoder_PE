from __future__ import annotations

import os,sys

from dataclasses import dataclass, field
from enum import Enum
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy import stats
from transformers import pipeline

from mg_encoder_PE.dataset import MarioDataset
from mg_encoder_PE.utils import view_level

DEBUG = False

STATISTICS = {
    "enemy": np.array([1.0, 3.0, 7.0]),
    "pipe": np.array([0.0, 2.0, 5.0]),
    "block": np.array([50.0, 75.0, 176.0]),
    "coin": np.array([0.0, 2.0, 12.0]),  # Same thresholds as pipes
}

FEATURE_EXTRACTION_MODEL = "facebook/bart-base"


# =========================
# PromptSpec (Single source of truth for feature order + mask)
# =========================
class FeatureKey(str, Enum):
    PIPE = "pipe"
    ENEMY = "enemy"
    BLOCK = "block"
    COIN = "coin"
    ELEVATION = "elevation"


FEATURE_ORDER: List[FeatureKey] = [
    FeatureKey.PIPE,
    FeatureKey.ENEMY,
    FeatureKey.BLOCK,
    FeatureKey.COIN,
    FeatureKey.ELEVATION,
]


@dataclass
class PromptSpec:
    values: Dict[FeatureKey, Optional[str]] = field(default_factory=dict)

    def __post_init__(self):
        normalized: Dict[FeatureKey, Optional[str]] = {k: None for k in FEATURE_ORDER}
        for k, v in self.values.items():
            if isinstance(k, FeatureKey):
                normalized[k] = v
            elif isinstance(k, str):
                normalized[FeatureKey(k)] = v
            else:
                raise TypeError(f"PromptSpec key must be FeatureKey/str, got {type(k)}")
        self.values = normalized

    @classmethod
    def from_prompt_string(cls, p: str) -> "PromptSpec":
        items = [x.strip().strip(",") for x in p.split(",") if x.strip()]
        d: Dict[FeatureKey, Optional[str]] = {k: None for k in FEATURE_ORDER}
        for it in items:
            if "pipe" in it:
                d[FeatureKey.PIPE] = it
            elif "enem" in it: #??enemy+enemies
                d[FeatureKey.ENEMY] = it
            elif "block" in it:
                d[FeatureKey.BLOCK] = it
            elif "coin" in it:
                d[FeatureKey.COIN] = it
            elif "elevation" in it:
                d[FeatureKey.ELEVATION] = it
        return cls(values=d)

    @classmethod
    def from_dict(cls, d: Dict[str, str]) -> "PromptSpec":
        return cls(values={FeatureKey(k): v for k, v in d.items()})

    def to_list(self) -> List[Optional[str]]:
        return [self.values.get(k, None) for k in FEATURE_ORDER]

    def to_mask_tensor(self, device: torch.device) -> torch.Tensor:
        """
        Slot mask for cross-attention.
        Use float/bool to be safe with HF attention masking.
        """
        m = [1.0 if self.values.get(k, None) is not None else 0.0 for k in FEATURE_ORDER]
        return torch.tensor(m, dtype=torch.float32, device=device)  # [5]

    def to_prompt_string(self) -> str:
        parts = [self.values[k] for k in FEATURE_ORDER if self.values.get(k) is not None]
        return ", ".join(parts) + ("," if parts else "")
    
@dataclass
class PromptSpec0:
    values: Dict[FeatureKey, Optional[str]] = field(default_factory=dict)

    def __post_init__(self):
        # normalize keys + ensure all keys exist
        normalized: Dict[FeatureKey, Optional[str]] = {k: None for k in FEATURE_ORDER}
        for k, v in self.values.items():
            if isinstance(k, FeatureKey):
                normalized[k] = v
            elif isinstance(k, str):
                normalized[FeatureKey(k)] = v
            else:
                raise TypeError(f"PromptSpec key must be FeatureKey/str, got {type(k)}")
        self.values = normalized

    #?? pipe, pipes: different feature names?
    #
    @classmethod
    def from_prompt_string(cls, p: str) -> "PromptSpec":
        items = [x.strip().strip(",") for x in p.split(",") if x.strip()]
        d: Dict[FeatureKey, Optional[str]] = {k: None for k in FEATURE_ORDER}
        for it in items:
            # NOTE: match your prompt style exactly
            if "pipe" in it: d[FeatureKey.PIPE] = it
            elif "enemy" in it: d[FeatureKey.ENEMY] = it
            elif "block" in it: d[FeatureKey.BLOCK] = it
            elif "coin" in it: d[FeatureKey.COIN] = it
            elif "elevation" in it: d[FeatureKey.ELEVATION] = it
        return cls(values=d)

    @classmethod
    def from_dict(cls, d: Dict[str, str]) -> "PromptSpec":
        return cls(values={FeatureKey(k): v for k, v in d.items()})

    def to_list(self) -> List[Optional[str]]:
        return [self.values.get(k, None) for k in FEATURE_ORDER]

    def to_mask_tensor(self, device: torch.device) -> torch.Tensor:
        m = [1 if self.values.get(k, None) is not None else 0 for k in FEATURE_ORDER]
        return torch.tensor(m, dtype=torch.long, device=device)  # [5]

    def to_prompt_string(self) -> str:
        parts = [self.values[k] for k in FEATURE_ORDER if self.values.get(k) is not None]
        return ", ".join(parts) + ("," if parts else "")

"""
The Prompter class analyzes Mario levels and generates text prompts with feature embeddings for conditional generation:

Key Components:

## Uses BART model for feature extraction (line 36-41)
Counts level features: pipes (<>), blocks (X, S, ?, Q), and 
elevation (line 62-94)

##Converts counts to descriptive keywords using thresholds: 
"no/little/some/many" for pipes/blocks, "low/high" for elevation

Main Function (__call__):

##Takes a level tensor and generates prompts like "some pipes, many blocks, 
high elevation"

##Returns the text prompt, BART hidden embeddings, prompt dictionary, and 
string level

##Can also sample random prompts when sample_prompt=True
This enables conditional level generation by providing semantic descriptions of desired level characteristics.
"""
class Prompter:
    def __init__(
        self,
        level_tokenizer,
        prompter_model: str = FEATURE_EXTRACTION_MODEL,
        use_raw_counts: bool = False,
        statistics: Optional[Dict[str, Any]] = None,
    ):
        self.prompter_model = prompter_model
        self.feature_extraction = pipeline(
            "feature-extraction",
            model=prompter_model,
            tokenizer=prompter_model,
            framework="pt",
        )

        self.level_tokenizer = level_tokenizer
        self.use_raw_counts = use_raw_counts
        self.statistics = statistics if statistics is not None else STATISTICS

        # unified feature order (optional attribute for external use)
        self.feature_order = FEATURE_ORDER

    @property
    def pipe_thresholds(self) -> Tuple[List[int], List[str]]:
        thresholds = self.statistics["pipe"]
        keywords = ["no", "little", "some", "many"]
        return thresholds, keywords

    @property
    def enemy_thresholds(self) -> Tuple[List[int], List[str]]:
        thresholds = self.statistics["enemy"]
        keywords = ["no", "little", "some", "many"]
        return thresholds, keywords

    @property
    def block_thresholds(self) -> Tuple[List[int], List[str]]:
        thresholds = self.statistics["block"]
        keywords = ["little", "little", "some", "many"]
        return thresholds, keywords

    @property
    def coin_thresholds(self) -> Tuple[List[int], List[str]]:
        thresholds = self.statistics["coin"]
        keywords = ["no", "little", "some", "many"]
        return thresholds, keywords

    def count_pipes(self, flattened_level: str) -> int:
        return flattened_level.count("<>")

    def count_enemies(self, flattened_level: str) -> int:
        return flattened_level.count("E") + flattened_level.count("B")

    def count_blocks(self, flattened_level: str) -> int:
        return np.sum([flattened_level.count(char) for char in ["X", "S", "?", "Q"]])

    def count_coins(self, flattened_level: str) -> int:
        return flattened_level.count("o")

    def _flatten_level(self, string_level: List[str]) -> str:
        return "".join(string_level)

    def pipe_prompt(self, flattened_level: str, level: str) -> Tuple[str, str]:
        count = self.count_pipes(flattened_level)
        keyword = f"{count}"
        if not self.use_raw_counts:
            thresholds, keywords = self.pipe_thresholds
            threshold = np.digitize(count, thresholds, right=True)
            keyword = keywords[threshold]
        return f"{keyword} pipes", keyword

    def enemy_prompt(self, flattened_level: str, level: str) -> Tuple[str, str]:
        count = self.count_enemies(flattened_level)
        keyword = f"{count}"
        if not self.use_raw_counts:
            thresholds, keywords = self.enemy_thresholds
            threshold = np.digitize(count, thresholds, right=True)
            keyword = keywords[threshold]
        return f"{keyword} enemies", keyword

    def block_prompt(self, flattened_level: str, level: str) -> Tuple[str, str]:
        count = self.count_blocks(flattened_level)
        keyword = f"{count}"
        if not self.use_raw_counts:
            thresholds, keywords = self.block_thresholds
            threshold = np.digitize(count, thresholds, right=True)
            keyword = keywords[threshold]
        return f"{keyword} blocks", keyword

    def coin_prompt(self, flattened_level: str, level: str) -> Tuple[str, str]:
        count = self.count_coins(flattened_level)
        keyword = f"{count}"
        if not self.use_raw_counts:
            thresholds, keywords = self.coin_thresholds
            threshold = np.digitize(count, thresholds, right=True)
            keyword = keywords[threshold]
        return f"{keyword} coins", keyword

    def elevation_prompt(self, flattened_level: str, level: str) -> Tuple[str, str]:
        top_levels = level[:6]
        for t in top_levels:
            if "X" in t or "<" in t or ">" in t:
                return "high elevation", "high"
        return "low elevation", "low"

    def zero_non_expert_slots(
        self,
        hidden: torch.Tensor,          # [5,768]
        expert_slot_mask: torch.Tensor # [5]  1=keep, 0=zero
    ) -> torch.Tensor:
        """
        Zero out non-expert slots while keeping shape S=5 fixed.
        This is model-agnostic and future-proof.
        """
        assert hidden.dim() == 2 and hidden.size(0) == 5
        assert expert_slot_mask.shape == (5,)

        mask = expert_slot_mask.to(hidden.device).view(5, 1)  # [5,1]
        return hidden * mask
    
    def encode_prompt_spec(
        self,
        spec: PromptSpec,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
        hidden: [5, D]
        mask  : [5]  (1 for valid slot)
        """

        hidden_list = []
        for p in spec.to_list():  # always length 5
            if p is None:
                h = torch.zeros(768)
            else:
                feats = self.feature_extraction(p, return_tensors="pt")[0]
                feats = torch.as_tensor(feats)
                if feats.dim() == 2:
                    h = feats.mean(0)
                else:
                    h = feats.mean(1).squeeze(0)
            hidden_list.append(h)

        hidden = torch.stack(hidden_list, dim=0).to(device)   # [5,768]

        # FULL mask (do not encode expert logic here)
        mask = torch.ones(5, dtype=torch.float32, device=device)

        return hidden, mask

    # ===== PromptSpec encoding (new, single entry) =====
    def encode_prompt_spec000(
            self,
            spec: PromptSpec,
            device: torch.device,
        ) -> Tuple[torch.Tensor, torch.Tensor]:

            def output_hidden_multi(
                prompts: list,
                device: torch.device = torch.device("cpu"),
                return_mask: bool = False,
            ):
                hidden_list = []
                mask_list = []
                for p in prompts:
                    if p is None:
                        h = torch.zeros(768)
                        mask_list.append(0.0)
                    else:
                        feats = self.feature_extraction(p, return_tensors="pt")[0]
                        feats = torch.as_tensor(feats)
                        if feats.dim() == 2:
                            h = feats.mean(0)
                        elif feats.dim() == 3:
                            h = feats.mean(1).squeeze(0)
                        else:
                            raise ValueError(f"Unexpected feats shape: {feats.shape}")
                        mask_list.append(1.0)
                    hidden_list.append(h)

                hidden = torch.stack(hidden_list, dim=0).to(device)  # [5,768]
                if return_mask:
                    mask = torch.tensor(mask_list, dtype=torch.float32, device=device)  # [5]
                    return hidden, mask
                return hidden

            slot_list = spec.to_list()  # [5]
            hidden, _mask_raw = output_hidden_multi(slot_list, device=device, return_mask=True)

            # IMPORTANT: use spec-derived mask (consistent with slots)
            mask = spec.to_mask_tensor(device=device)  # [5]
            return hidden, mask  # [5,768], [5]
        
    def build_specs_from_mode(
            self,
            prompt_dict: Dict[str, str],
            mode: int,
            flattened_level: str,
        ) -> List[PromptSpec]:
            # Always return full spec; ignore mode / flattened_level (kept for API compatibility)
            return [PromptSpec.from_dict(prompt_dict)]

    def __call__(
        self,
        level: torch.Tensor,
    ):
        device = level.device

        str_level = view_level(level, self.level_tokenizer)
        flattened_level = self._flatten_level(str_level)

        pipe_prompt, _ = self.pipe_prompt(flattened_level, str_level)
        enemy_prompt, _ = self.enemy_prompt(flattened_level, str_level)
        block_prompt, _ = self.block_prompt(flattened_level, str_level)
        coin_prompt, _ = self.coin_prompt(flattened_level, str_level)
        elevation_prompt, _ = self.elevation_prompt(flattened_level, str_level)

        prompt_dict = {
            "pipe": pipe_prompt,
            "enemy": enemy_prompt,
            "block": block_prompt,
            "coin": coin_prompt,
            "elevation": elevation_prompt,
        }

        spec = PromptSpec.from_dict(prompt_dict)
        full_prompt = spec.to_prompt_string()

        hidden, mask = self.encode_prompt_spec(spec, device=device)

        # IMPORTANT:
        # encoded_prompts is ALWAYS length = 1
        encoded_prompts = [(full_prompt, hidden, mask)]

        return full_prompt, prompt_dict, str_level, encoded_prompts

    
    """
    The dataset_statistics() method analyzes a MarioDataset to compute statistical thresholds for feature categorization:
    Process:

    1 Iterate Dataset: Loops through all samples, extracts level tensors via 
    dataset[i]

    2 Convert to String: Uses view_level() to decode tokens back to readable level, 
    then flattens to string
    3 Count Features: Counts pipes (<>) and blocks (X, S, ?, Q) in each level sample

    4 Calculate Quantiles: Computes 33rd, 66th, and 95th percentiles using 
    stats.mstats.mquantiles()

    5 Returns: Dictionary with statistical thresholds:

    {
    "pipe": [q33, q66, q95],  # e.g., [0.0, 2.0, 5.0]
    "block": [q33, q66, q95]  # e.g., [50.0, 75.0, 176.0]
    }
    This generates data-driven thresholds to replace the hardcoded STATISTICS for mapping counts to keywords like "no/little/some/many".
    """

    """
    Game map area used to count features
    dataset[0]: tokens [0:700]
    dataset[1]: tokens [14:714] → 686 tokens overlap (positions 14-699)
    dataset[2]: tokens [28:728] → 672 tokens overlap with dataset[1]
    """
    def dataset_statistics(self, dataset: MarioDataset, test_num=-1):
        enemy_counts = []
        pipe_counts = []
        block_counts = []
        coin_counts = []

        stat_num = len(dataset) if test_num <= 0 else min(len(dataset), test_num)
        print(f"------ Dataset: len(dataset): {stat_num}")

        for i in range(stat_num):
            dataset_item = dataset[i]
            if len(dataset_item) == 3:
                level, _, _ = dataset_item  # (input_ids, attention_mask, position_2d)
            else:
                level, _ = dataset_item  # (input_ids, attention_mask)
            str_level = self._flatten_level(view_level(level, dataset.tokenizer))

            enemy_count = self.count_enemies(str_level)
            pipe_count = self.count_pipes(str_level)
            block_count = self.count_blocks(str_level)
            coin_count = self.count_coins(str_level)

            pipe_counts.append(pipe_count)
            enemy_counts.append(enemy_count)
            block_counts.append(block_count)
            coin_counts.append(coin_count)

        d = {"enemy": {}, "pipe": {}, "block": {}, "coin": {}}

        d["pipe"] = stats.mstats.mquantiles(pipe_counts, [0.33, 0.66, 0.95])
        d["enemy"] = stats.mstats.mquantiles(enemy_counts, [0.33, 0.66, 0.95])
        d["block"] = stats.mstats.mquantiles(block_counts, [0.33, 0.66, 0.95])
        d["coin"] = stats.mstats.mquantiles(coin_counts, [0.33, 0.66, 0.95])
        return d