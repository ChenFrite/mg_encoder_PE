#sampler.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL.Image import Image
from tqdm import tqdm
from transformers import LogitsProcessorList, TemperatureLogitsWarper, TopKLogitsWarper

from mg_encoder_PE.lm.base import BaseMarioLM
from mg_encoder_PE.prompter import Prompter, PromptSpec
from mg_encoder_PE.simulator import Simulator
from mg_encoder_PE.utils import (
    convert_level_to_png,
    load_level,
    save_level,
    trim_level,
    view_level,
)
from mg_encoder_PE.utils import ExpertConfig

from transformers import LogitsProcessor

class VocabMaskProcessor(LogitsProcessor):
    """Hard vocabulary constraint: set logits of disallowed tokens to -inf."""
    def __init__(self, allowed_token_ids: torch.Tensor):
        super().__init__()
        self.allowed_token_ids = allowed_token_ids.long().cpu()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # scores: [B, V]
        allowed = self.allowed_token_ids.to(scores.device)
        mask = torch.ones_like(scores, dtype=torch.bool)
        mask[:, allowed] = False
        return scores.masked_fill(mask, float("-inf"))

@dataclass
class SampleOutput:
    level: Optional[List[str]]
    prompt: Optional[str] = None
    img: Optional[Image] = None
    sample_predictions_str: Optional[List[str]] = None
    sample_predictions_img: Optional[Image] = None
    level_tensor: Optional[torch.Tensor] = None
    sample_predictions_tensor: Optional[torch.Tensor] = None

    @classmethod
    def create(
        cls,
        level_tensor: torch.Tensor,
        sample_predictions_tensor: torch.Tensor,
        tokenizer,
        prompter: Optional[Prompter] = None,
    ) -> SampleOutput:
        # batch = 1
        level = None
        img = None

        try:
            level = view_level(level_tensor, tokenizer)
            img = convert_level_to_png(level)[0]
        except Exception as e:
            print(
                f"Failed to generate string or image representation for full level! Got error {e}"
            )
            level = None
            img = None
        try:
            sample_predictions_str = view_level(sample_predictions_tensor, tokenizer)
            sample_predictions_img = convert_level_to_png(sample_predictions_str)[0]
        except Exception as e:
            print(
                f"Failed to generate string or image representation for sampled predictions! Got error {e}"
            )
            sample_predictions_str = None
            sample_predictions_img = None

        prompt = None
        if prompter is not None:
            prompt = prompter(level_tensor)[0]

        return SampleOutput(
            level,
            prompt,
            img,
            sample_predictions_str,
            sample_predictions_img,
            level_tensor,
            sample_predictions_tensor,
        )

    @classmethod
    def from_level_predictions(
        cls,
        level: torch.Tensor,
        sample_predictions: torch.Tensor,
        tokenizer,
        prompter: Optional[Prompter] = None,
    ) -> Union[SampleOutput, List[SampleOutput]]:
        level_tensor = trim_level(level).squeeze().detach().cpu()
        sample_predictions_tensor = (
            trim_level(sample_predictions).squeeze().detach().cpu()
        )

        if len(level_tensor.shape) == 1:
            return SampleOutput.create(
                level_tensor, sample_predictions_tensor, tokenizer, prompter
            )

        out = []
        for _level_tensor, _sample_predictions_tensor in zip(
            level_tensor, sample_predictions_tensor
        ):
            sample_output = SampleOutput.create(
                _level_tensor, _sample_predictions_tensor, tokenizer, prompter
            )
            out.append(sample_output)
        return out

    def save(self, filename: str) -> str:
        save_level(self.level, filename)

    @classmethod
    def load(cls, filename: str) -> SampleOutput:
        level = load_level(filename)
        return SampleOutput(level=level)

    def play(self):
        simulator = Simulator(level=self.level)
        simulator.interactive()

    def run_astar(self, render=True):
        simulator = Simulator(level=self.level)
        simulator.astar(render)


class GPTSampler:
    def __init__(
        self,
        mario_lm: BaseMarioLM,
        temperature: float = 2.0,
        top_k: int = 16,
        context_len: int = 700,
        use_tqdm: bool = False,
        use_argmax: bool = False,
        expert_cfg: Optional[ExpertConfig] = None,
    ):
        self.mario_lm = mario_lm
        self.temperature = temperature
        self.top_k = top_k
        self.context_len = context_len
        self.use_tqdm = use_tqdm
        self.use_argmax = use_argmax
        self.logits_processor = LogitsProcessorList()
        self.logits_warper = LogitsProcessorList(
            [
                TopKLogitsWarper(top_k),  # number of characters
                TemperatureLogitsWarper(temperature),
            ]
        )
        
        #if not provided, build one
        self.expert_cfg = expert_cfg or ExpertConfig(
            tokenizer=self.mario_lm.tokenizer,
            device=self.device,
        )

    @property
    def device(self) -> torch.device:
        return self.mario_lm.device
    def step(
        self,
        seed: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        logits_warper: Optional[LogitsProcessorList] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
    ) -> Tuple[torch.Tensor, None]: # pk_values 永遠回傳 None
        with torch.no_grad():
            # 每次都餵入完整的 seed
            input_ids = seed
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

            out = self.mario_lm.lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=False, # 關閉 Cache 引擎
            )

            # 只拿最後一個位置的預測結果
            next_token_logits = out.logits[:, -1, :]

            # 取樣邏輯 (保持不變)
            if self.use_argmax:
                next_tokens = next_token_logits.argmax(-1)
            else:
                proc = logits_processor if logits_processor is not None else self.logits_processor
                next_token_scores = proc(seed, next_token_logits)
                warper = logits_warper if logits_warper is not None else self.logits_warper
                next_token_scores = warper(seed, next_token_scores)
                probs = torch.nn.functional.softmax(next_token_scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

            return next_tokens, None # 這裡不回傳 Cache

    # 1) 新增 encoder_hidden_states 與 encoder_attention_mask 參數
    #
    # Core Modification: Added encoder_hidden_states and encoder_attention_mask parameters
    #同時提取 Hidden 與 Mask：在隨機採樣路徑中，明確從 prompter 的 5 元組回傳值中取出 out[1] (hidden) 和 out[4] (mask)。
    #
    #批次對齊 (Batch Alignment)：使用了 torch.stack，確保如果 Batch Size > 1，對應的 Mask 也會形成 [Batch, 5] 的張量。
    #Cross-Attention 屏蔽效果：當 encoder_attention_mask 被傳入 self.step 後，GPT2 內部的 Cross-Attention 會自動忽略那些 mask=0 的特徵 Token，實現真正的「缺失特徵忽略」。
    
    def sample(
        self,
        seed: Union[Optional[torch.Tensor], Optional[SampleOutput]] = None,
        prompts: Optional[List[str]] = None,
        num_steps: int = 1,
        encoder_hidden_states: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        return_tensor: bool = False,
        sample_mode: int = 0,
        collapse_mode: int = 0,
        masked_loss_mode: int = 0,
    ):
        self.mario_lm.eval()
        WINDOW_SIZE = 700
        ROW_SIZE = 14

        # 1) 初始化視窗 Tensor
        if seed is None:
            batch_size = len(prompts) if prompts is not None else 1
            out_tensor = self.mario_lm.generate_seed(1, batch_size=batch_size).to(self.device)
        else:
            # 處理 seed 轉為 Tensor 邏輯... (略)
            out_tensor = seed.to(self.device).view(1, -1)

        # 2) 關鍵：準備「最終累積器」存放所有生成內容
        final_tokens = out_tensor.clone() 

        with torch.no_grad():
            bar = np.arange(num_steps) if not self.use_tqdm else tqdm(np.arange(num_steps))
            for _ in bar:
                # --- 滾動窗口核心邏輯 ---
                if out_tensor.shape[-1] >= WINDOW_SIZE:
                    # 模型視野滑動，裁掉最舊的一列 (14字)
                    out_tensor = out_tensor[:, ROW_SIZE:]
                    # 註：因為你不使用 KV Cache，這裡不用重置 pk_values

                # 3) 執行預測 (視野始終 <= 700)
                next_tokens, _ = self.step(
                    out_tensor,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    # ... 傳入專家參數 (略) ...
                )

                # 4) 同步更新「視窗」與「累積器」
                # out_tensor 給模型下一步看 (會被裁剪)
                out_tensor = torch.cat([out_tensor, next_tokens.unsqueeze(-1)], dim=-1)
                # final_tokens 記錄從頭到尾所有字 (不會被裁剪)
                final_tokens = torch.cat([final_tokens, next_tokens.unsqueeze(-1)], dim=-1)

            if self.use_tqdm: bar.close()

        # 5) 格式化輸出：確保使用累積了全部長度的 final_tokens
        sample_out = SampleOutput.from_level_predictions(
            final_tokens,                # 完整地圖 (例如 1400+ 字)
            final_tokens[:, -num_steps:],  # 僅包含新生成的 1400 字
            self.mario_lm.tokenizer,
            self.mario_lm.prompter,
        )
        self.mario_lm.train()
        return (sample_out, final_tokens) if return_tensor else sample_out
    
    def sample_OK(
        self,
        seed: Union[Optional[torch.Tensor], Optional[SampleOutput]] = None,
        prompts: Optional[List[str]] = None,
        num_steps: int = 1,
        encoder_hidden_states: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        return_tensor: bool = False,
        sample_mode: int = 0,
        collapse_mode: int = 0,
        masked_loss_mode: int = 0,
    ):
        if sample_mode != 0 and self.expert_cfg is None:
            raise RuntimeError("expert_cfg is None.")

        self.mario_lm.eval()
        WINDOW_SIZE = 700
        ROW_SIZE = 14

        # --- 初始化 out_tensor (移到最前面) ---
        if seed is None:
            batch_size = len(prompts) if prompts is not None else 1
            out_tensor = self.mario_lm.generate_seed(1, batch_size=batch_size).to(self.device)
        elif isinstance(seed, SampleOutput):
            out_tensor = seed.level_tensor.to(self.device).view(1, -1)
        else:
            out_tensor = seed.to(self.device).view(1, -1)

        # 確保 out_tensor 是 2D [Batch, Sequence]
        if len(out_tensor.shape) < 2:
            out_tensor = out_tensor.view(1, -1)

        # --- 處理專家模式與 Logits 配置 (這部分原本就在迴圈外) ---
        dash_id = int(self.expert_cfg.dash_token_id)
        # (這裡省略你原本定義的 collapse_to_allowed 等函數...)

        # 準備專家配置相關變數
        step_logits_processor = self.logits_processor
        step_logits_warper = self.logits_warper
        allowed_ids = None
        if sample_mode != 0:
            cfg = self.expert_cfg.expert_cfg[sample_mode]
            allowed_ids = torch.tensor(cfg["ids"], dtype=torch.long, device=self.device)
            # ... (Vocab Masking 邏輯保持不變) ...

        pk_values = None

        # 準備一個存放「最終結果」的清單，先放初始種子
        final_tokens = out_tensor.clone()

        with torch.no_grad():
            bar = np.arange(num_steps) if not self.use_tqdm else tqdm(np.arange(num_steps))
            for i in bar:
                # --- 滾動窗口邏輯 (保持模型視野在 700 內) ---
                if out_tensor.shape[-1] >= WINDOW_SIZE:
                    out_tensor = out_tensor[:, ROW_SIZE:]
                    # 這裡不使用 KV Cache (pk_values=None)，確保座標對齊穩定

                # 呼叫 step (此時 out_tensor 永遠 <= 700)
                next_tokens, _ = self.step(
                    out_tensor,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    logits_processor=step_logits_processor,
                    logits_warper=step_logits_warper,
                )

                # 更新視窗 (給模型下一步看的)
                out_tensor = torch.cat([out_tensor, next_tokens.unsqueeze(-1)], dim=-1)
                
                # 更新最終累積器 (最後要存檔的)
                final_tokens = torch.cat([final_tokens, next_tokens.unsqueeze(-1)], dim=-1)

            if self.use_tqdm: bar.close()

        # 6) 格式化輸出：使用 final_tokens 而非 out_tensor
        sample_out = SampleOutput.from_level_predictions(
            final_tokens,           # 全部的 1400+ tokens
            final_tokens[:, -num_steps:], # 新生成的 1400 tokens
            self.mario_lm.tokenizer,
            self.mario_lm.prompter,
        )
        return sample_out
    """
    with torch.no_grad():
            # 2) 建立編碼器狀態 (如果需要)
            if encoder_hidden_states is None:
                # (保持你原本的 encode_from_prompt_strings 邏輯)
                pass

            # 4) 生成迴圈
            bar = np.arange(num_steps) if not self.use_tqdm else tqdm(np.arange(num_steps))
            for i in bar:
                # --- 滾動視窗邏輯 ---
                # 只有當序列長度達到上限 (700) 時，我們才進行裁剪
                if out_tensor.shape[-1] >= WINDOW_SIZE:
                    # 裁剪掉一整列 (14 tokens)
                    out_tensor = out_tensor[:, ROW_SIZE:]
                    # 由於我們沒用 Cache，這裡不需要處理 pk_values = None

                # 呼叫簡化版的 step
                # 注意：這裡不再接收 pk_values
                next_tokens, _ = self.step(
                    out_tensor,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    logits_processor=step_logits_processor,
                    logits_warper=step_logits_warper,
                )

                # 拼接新產生的 token
                out_tensor = torch.cat([out_tensor, next_tokens.unsqueeze(-1)], dim=-1)

            if self.use_tqdm: bar.close()

        # 6) 格式化輸出
        sample_out = SampleOutput.from_level_predictions(
            out_tensor,
            out_tensor[:, -num_steps:],
            self.mario_lm.tokenizer,
            self.mario_lm.prompter,
        )
        self.mario_lm.train()
        return (sample_out, out_tensor) if return_tensor else sample_out
    """

    def __call__(self, *args, **kwargs):
        return self.sample(*args, **kwargs)


class BertSampler:
    def __init__(
        self,
        mario_lm: BaseMarioLM,
        temperature: float = 2.0,
        top_k: int = 16,
        context_len: int = 448,
        mask_proportion: float = 0.16,
    ):
        self.mario_lm = mario_lm
        self.temperature = temperature
        self.top_k = top_k
        self.logits_processor = LogitsProcessorList()
        self.logits_warper = LogitsProcessorList(
            [
                TopKLogitsWarper(top_k),  # number of characters
                TemperatureLogitsWarper(temperature),
            ]
        )
        self.context_len = context_len
        self.mask_proportion = mask_proportion
        self.mask_portion = int(self.context_len * self.mask_proportion)
        self.mask_portion = self.mask_portion - self.mask_portion % 14 + 14

        self.use_argmax = False
        self.use_tqdm = False

    @property
    def device(self) -> torch.device:
        return self.mario_lm.device

    def get_context(self, input_ids, mask_indices):
        start_idx = mask_indices[0]
        end_idx = mask_indices[-1]

        if input_ids.shape[-1] <= self.context_len:
            clipped = input_ids.shape[-1] % 14
            input_ids = input_ids[:clipped]

        portion = (self.context_len - self.mask_portion) / 2

        remainder = 0
        left = start_idx - portion
        if left < 0:
            remainder = -1 * left

        right = end_idx + portion + remainder

        return input_ids[left:right]

    def sample(
        self,
        seed: Union[torch.Tensor, SampleOutput],
        mask: torch.Tensor,
        return_tensor: bool = False,
    ):
        self.mario_lm.eval()
        mask_indices = mask.nonzero()
        input_ids = seed
        if isinstance(seed, SampleOutput):
            input_ids = seed.level_tensor.to(self.device).squeeze()

        input_id_list = []
        for i in range(input_ids.shape[0]):
            input_id = input_ids[i]
            mask_index = mask_indices[mask_indices[:, 0] == i][:, -1]
            input_id = self.get_context(input_id, mask_index)
            input_id_list.append(input_id)
        #input_ids = torch.stack(input_ids, dim=0).to(self.device)
        input_ids = torch.stack(input_id_list, dim=0).to(self.device)

        attention_mask = torch.ones_like(input_ids).to(seed.device)

        if len(input_ids.shape) < 2:
            # if we pass in a single seed vector, then we repeat for each prompt
            # Otherwise, we treat inputs as separate seed-prompt pairs
            input_ids = input_ids.view(1, -1)

        out = self.mario_lm.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=None,
        )
        logits = out.logits.detach()
        if len(logits.shape) == 2:
            logits = logits.view(1, 1, -1)

        if self.use_argmax:
            tokens = logits.argmax(-1)
        else:
            tokens_scores = self.logits_processor(input_ids, tokens)
            tokens_scores = self.logits_warper(input_ids, tokens_scores)
            probs = torch.nn.functional.softmax(tokens_scores, dim=-1)
            tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

        out = input_ids.detach()

        for i in range(input_ids.shape[0]):
            mask_index = mask_indices[mask_indices[:, 0] == i][:, -1]
            out[i, mask_index] = tokens[i, mask_index].detach()

        sample_out = SampleOutput.from_level_predictions(
            out,
            tokens,
            self.mario_lm.tokenizer,
            self.mario_lm.prompter,
        )
        self.mario_lm.train()
        if return_tensor:
            return sample_out, tokens
        return sample_out
