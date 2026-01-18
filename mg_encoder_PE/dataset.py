from __future__ import annotations

from copy import deepcopy
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

from mg_encoder_PE.level import FULL_LEVEL_STR_WITH_PATHS

DEFAULT_MODEL = "distilgpt2"


def split_given_size(a, size):
    return np.split(a, np.arange(size, len(a), size))


def flip_and_transpose(arr: np.array, flip_first: bool = False):
    if arr.shape[-1] > 1:
        if flip_first:
            return np.flip(arr, -1).transpose()
        return np.flip(arr.transpose(), -1)
    return arr


def join_list_of_list(str_lists):
    return ["".join(s) for s in str_lists]

def characterize(str_lists):
    return [list(s) for s in str_lists]

import torch

class MarioPositionManager:
    def __init__(self, context_len: int = 700, height: int = 14):
        self.T = context_len
        self.H = height
        self.W = context_len // height  # 預設寬度，例如 50
        
        # 預先計算好靜態的 2D 座標模板
        # 這裡遵循：Left-to-Right (col), Bottom-to-Top (row)
        self._position_2d = self._generate_static_2d_coords()
        
        # 預先計算好 1D Sequence 索引
        self._pos_1d_seq = torch.arange(self.T)
        
        # 預先計算好 1D Column 索引
        self._pos_1d_col = torch.arange(self.T) // self.H

    def _generate_static_2d_coords(self):
        """生成 [T, 2] 的座標矩陣"""
        pos_x = torch.arange(self.T) // self.H  # X 軸：列號
        pos_y = torch.arange(self.T) % self.H   # Y 軸：行號
        return torch.stack([pos_x, pos_y], dim=-1)

    def get_coords(self, T: int, device="cpu", offset: int = 0):
        # 透過 offset:offset+T 確保獲取的是「當前窗口」的座標
        return self._position_2d[offset : offset + T].to(device)

    def get_1d_indices(self, T: int, device="cpu", offset: int = 0):
        # 同理，1D 索引也要跟著切片
        return (
            self._pos_1d_seq[offset : offset + T].to(device),
            self._pos_1d_col[offset : offset + T].to(device)
        )
    """
    def get_coords(self, device="cpu"):
        # 回傳 PE mode 2 需要的 position_2d
        return self._position_2d.to(device)

    def get_1d_indices(self, device="cpu"):
        # 回傳 1D 用的索引
        return self._pos_1d_seq.to(device), self._pos_1d_col.to(device)
    """

class MarioDataset(Dataset):
    def __init__(
        self,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        level_string: Optional[str] = None,
        context_len: int = 700,
        height: int = 14,
        remove_start_end_tokens: bool = False,
        sample_all_indices: bool = False,
    ):
        if level_string is None:
            print(
                "No level string specified, using default string FULL_LEVEL_STR_WITH_PATHS..."
            )
            level_string = FULL_LEVEL_STR_WITH_PATHS
        elif ".txt" in level_string:
            with open(level_string, "r") as file:
                level_string = file.read()

        self.character_set = set(level_string)
        if "\n" in self.character_set:
            self.character_set.remove("\n")
        self.vocab_size = len(self.character_set)
        self.sample_all_indices = sample_all_indices

        def get_training_corpus():
            yield list(level_string)

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL)

        self.tokenizer = tokenizer
        if getattr(tokenizer, "train_new_from_iterator", None) is not None:
            self.tokenizer = self.tokenizer.train_new_from_iterator(
                get_training_corpus(), 52000
            )
        elif getattr(tokenizer, "train_from_iterator", None) is not None:
            self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=self.tokenizer)
            self.tokenizer = self.tokenizer.train_new_from_iterator(
                get_training_corpus(), self.vocab_size
            )
        self.context_len = context_len
        self.height = height

        x, self.str_arr = self.convert_level_to_tensor(level_string.split("\n"))
        self.input_ids = x["input_ids"].squeeze()
        self.attention_masks = x["attention_mask"].squeeze()
        
        # dot not remove start/end tokens, let str_arr align with input_ids
        #if remove_start_end_tokens:
        #    self.input_ids = self.input_ids[1:-1]
        #    self.attention_masks = self.attention_masks[1:-1]

        self.indices = self.generate_indices()

        self.unique_tokens, self.unique_counts = self.input_ids.unique(
            return_counts=True
        )
        self.weighted_unique_counts = (
            1.0 / self.unique_counts / torch.sum(self.unique_counts)
        )

        self.token_dict = {}
        string_tokens = list(self.tokenizer.decode(self.unique_tokens))
        for int_token, string_token in zip(self.unique_tokens, string_tokens):
            self.token_dict[string_token] = int_token

        # cache token ids for fast replace
        self._id_dash  = int(self.tokenizer.encode("-", add_special_tokens=False)[0])
        self._id_lt    = int(self.tokenizer.encode("<", add_special_tokens=False)[0])
        self._id_gt    = int(self.tokenizer.encode(">", add_special_tokens=False)[0])
        self._id_lbr   = int(self.tokenizer.encode("[", add_special_tokens=False)[0])
        self._id_rbr   = int(self.tokenizer.encode("]", add_special_tokens=False)[0])

        #
        self.debug_count = 0

    def convert_level_to_tensor(self, level: List[str]):
        str_arr = flip_and_transpose(np.array(characterize(level)))
        str_arr = "".join(join_list_of_list(str_arr))

        x = self.tokenizer(str_arr, return_tensors="pt")
        # HF: 返回的 x 是字典，包含：
        # {
        #     "input_ids": tensor(...),      # token ID 序列
        #     "attention_mask": tensor(...),  # 注意力遮罩
        #     # 可能還有其他鍵如 "token_type_ids"
        # }
        return x, str_arr

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, idx):
        # support list of indices for batch processing
        if not isinstance(idx, int):
            xs, ms = [], []
            for i in idx:
                x, m = self.__getitem_one__(int(i))   # 直接走單筆路徑（含 pipe-fix）
                xs.append(x)
                ms.append(m)
            return torch.stack(xs, dim=0), torch.stack(ms, dim=0)
        # single index
        return self.__getitem_one__(idx)    
    
    def __getitem_one__(self, idx):
        assert isinstance(idx, int), "__getitem_one__ only accepts single integer index"

        indices = self.indices[idx]  # [T]
        x = self.input_ids[indices].clone()
        m = self.attention_masks[indices]

        H = int(self.height)
        T = int(indices.numel())
        if T < H:
            return x, m
        W = T // H  # for 700, W=50

        # Grab window chars as a python list (length T)
        # NOTE: indices are absolute into self.str_arr
        idx_list = indices.tolist()
        chars = [self.str_arr[j] for j in idx_list]

        first_col = chars[0:H]
        last_col  = chars[(W-1)*H : W*H]

        fix = False
        fix_first = False
        fix_last = False

        # If first column contains ']' or '>', pipe was cut from the left
        if ("]" in first_col) or (">" in first_col):
            fix = True
            fix_first = True
            old_chars1 = deepcopy(chars)
            for t in range(H):
                if chars[t] == "]":
                    x[t] = self._id_dash
                    chars[t] = "-"
                elif chars[t] == ">":
                    x[t] = self._id_dash
                    chars[t] = "-"

        # If last column contains '[' or '<', pipe was cut to the right
        if ("[" in last_col) or ("<" in last_col):
            fix = True
            fix_last = True
            old_chars2 = deepcopy(chars)
            base = (W-1) * H
            for t in range(base, base + H):
                if chars[t] == "[":
                    x[t] = self._id_dash
                    chars[t] = "-"
                elif chars[t] == "<":
                    x[t] = self._id_dash
                    chars[t] = "-"

        if fix_first:
            self.debug_count += 1
            if self.debug_count < 5:
                print(f"[MarioDataset] Applied pipe-fix to first column {self.debug_count} times.")
                print(f"\n chars:\n{chars}")
                print(f"\n old_chars:\n{old_chars1}\n")
        if fix_last:
            self.debug_count += 1
            if self.debug_count < 5:
                print(f"[MarioDataset] Applied pipe-fix to last column {self.debug_count} times.")
                print(f"\n chars:\n{chars}")
                print(f"\n old_chars:\n{old_chars2}\n")
        return x, m

    def __getitem0__(self, idx):
        if isinstance(idx, int):
            indices = self.indices[idx]
            
            #detect pipe in first column
            flag_first_col_pipe = False
            flag_last_col_pipe = False
            if ']' in self.str_arr[indices[self.height]] or '>' in self.str_arr[indices[self.height]]:
                str_arr2 = deepcopy(self.str_arr[indices])
                str_arr2 = str_arr2.replace(">", "-")
                str_arr2 = str_arr2.replace("]", "-")
                flag_first_col_pipe = True
            if '[' in self.str_arr[indices[:-self.height]] or '<' in self.str_arr[:-indices[self.height]]:
                if flag_first_col_pipe:
                    str_arr3 = str_arr2
                else:
                    str_arr3 = deepcopy(self.str_arr[indices])
                str_arr3 = str_arr3.replace("<", "-")
                str_arr3 = str_arr3.replace("[", "-")
                flag_last_col_pipe = True

            if not flag_first_col_pipe and not flag_last_col_pipe:
                return self.input_ids[indices], self.attention_masks[indices]

            # re-encode with fixed pipes
            x3 = self.tokenizer(str_arr3, return_tensors="pt")
            self.input_ids = x3["input_ids"].squeeze()
            self.attention_masks = x3["attention_mask"].squeeze()
            return self.input_ids[indices], self.attention_masks[indices]
        else:
            indices = torch.stack([self.indices[i] for i in idx])
            return self.input_ids[indices], self.attention_masks[indices]
    
    def generate_indices(self):
        out = []
        for idx in range(self.input_ids.shape[0] - self.context_len):
            if idx % self.height == 0 or self.sample_all_indices:
                arange = torch.arange(idx, idx + self.context_len)
                out.append(arange)
        return torch.stack(out)

    def sample_indices(self, batch_size):
        out = []
        for _ in range(batch_size):
            start_idx = np.random.randint(0, self.__len__() - self.context_len)
            indices = torch.arange(start_idx, start_idx + self.context_len)
            out.append(indices)
        return torch.stack(out)

    def __str__(self):
        str_list = characterize(self.tokenizer.batch_decode(self.x["input_ids"]))
        string = "\n".join(
            join_list_of_list(flip_and_transpose(np.array(str_list), True))
        )
        return string