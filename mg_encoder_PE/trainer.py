#trainer.py
import os
from dataclasses import asdict, dataclass
from pyexpat import model
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from accelerate import Accelerator
from PIL import ImageDraw
from torch.nn import CrossEntropyLoss  # noqa
from torch.optim.optimizer import Optimizer
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import PreTrainedModel, get_linear_schedule_with_warmup
from torch.optim import AdamW

from mg_encoder_PE.dataset import MarioDataset
from mg_encoder_PE.lm import BaseMarioLM, MarioLM
from mg_encoder_PE.utils import ExpertConfig, get_pipe_token_ids, get_enemy_token_ids, get_coin_token_ids, get_blockele_token_ids, get_dash_token_ids

DEBUG = True #False


@dataclass
class TrainingConfig:
    gradient_accumulation_steps: int = 1
    mixed_precision: str = (
        "no"  # `no` for float32, `fp16` for automatic mixed precision
    )
    output_dir: str = (
        "Mario-GPT2-700-context-length"  # the model name locally and on the HF Hub
    )
    learning_rate: float = 5e-4
    epsilon: float = 1e-9
    lr_warmup_steps: int = 1000
    batch_size: int = 4
    total_steps: int = 50000
    #full+expert mode
    train_mode_phase_full: bool = True
    train_mode_expert: int = 0

    # ----------------------------
    # expert behavior switches
    # ----------------------------
    # collapse_mode:
    # 0: no_collapse
    # 1: collapse_to_allowed
    # 2: collapse_to_allowed_and_dash
    collapse_mode: int = 2

    # masked_loss_mode:
    # 0: no_masked_lm_loss
    # 1: masked_lm_loss_allowed
    # 2: masked_lm_loss_allowed_and_dash
    masked_loss_mode: int = 2

    mask_proportion: float = 0.0
    eval_iteration: int = 1000
    save_iteration: int = 5000
    save_prefix: int = 0
    
    def pretty_print(self):
        print("================== Training Config ==================")
        d = asdict(self)
        for k in d:
            print(f"{k} -- {d[k]}")
        print("================== MarioLM ==================")

class MarioGPTTrainer:
    def __init__(
        self,
        mario_lm: BaseMarioLM,
        train_dataset: MarioDataset,
        config: Optional[TrainingConfig] = None,
        optimizer: Optional[Optimizer] = None,
        lr_scheduler: Optional[Any] = None,
    ):
        self.mario_lm = mario_lm
        self.train_dataset = train_dataset

        self.config = config

        if config is None:
            self.config = TrainingConfig()

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        if optimizer is None:
            self.optimizer = self.create_optimizer(self.config)
        if lr_scheduler is None:
            self.lr_scheduler = self.create_lr_scheduler(self.config, self.optimizer)

        self.accelerator = self.create_accelerator(self.config)

        if DEBUG:
            self.debug_count = 0

        self.expert_cfg = ExpertConfig(
            tokenizer=self.mario_lm.tokenizer, device=self.accelerator.device )

    def prepare(self) -> Tuple[PreTrainedModel, Optimizer, Any]:
        return self.accelerator.prepare(
            self.mario_lm.lm, self.optimizer, self.lr_scheduler
        )

    def create_optimizer(self, config: Any) -> Optimizer:
        # 獲取所有參數
        model_to_train = self.mario_lm.lm
        params = list(model_to_train.named_parameters())
        
        # Debug: 確認 alpha 是否在裡面
        param_names = [n for n, p in params]
        if 'alpha' in param_names:
            print(">>> [Optimizer] Success: 'alpha' parameter found and will be optimized.")
        else:
            print(">>> [Optimizer] Warning: 'alpha' NOT found in model parameters!")
            # 如果沒找到，可能是因為 alpha 沒有被正確定義為 nn.Parameter
        
        return AdamW(model_to_train.parameters(), lr=config.learning_rate, eps=config.epsilon)

    def create_lr_scheduler(self, config: Any, optimizer: Optimizer) -> Any:
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.lr_warmup_steps,
            num_training_steps=config.total_steps,
        )

    def create_accelerator(self, config: Any) -> Accelerator:
        return Accelerator(
            mixed_precision=config.mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            log_with="tensorboard",
            project_dir=config.output_dir,
        )

    def unwrap(self) -> BaseMarioLM:
        return MarioLM(
            lm=self.accelerator.unwrap(self.mario_lm.lm),
            tokenizer=self.mario_lm.tokenizer,
            context_len=self.mario_lm.context_len,
            prompter=self.mario_lm.prompter,
        )

    def sample_from_dataset(
        self, dataset: Dataset, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        indices = list(
            torch.randint(low=0, high=len(dataset), size=(batch_size,)).long()
        )
        return dataset[indices]

    def train_iter(
        self,
        accelerator,
        model,
        train_dataset,
        optimizer,
        scheduler,
        batch_size=4,
        train_mode: int = 0,
        expert_collapse_mode: int = 0,     # NEW
        expert_masked_loss_mode: int = 0,  # NEW
    ):
        #def train_iter(self, accelerator, model, train_dataset, 
        # optimizer, scheduler, batch_size=4, train_mode:int=0):
        import torch
        import torch.nn.functional as F
        from torch.nn import CrossEntropyLoss

        if DEBUG:
            self.debug_count += 1

        device = accelerator.device
        dash_id = int(self.expert_cfg.dash_token_id)

        def collapse_to_allowed_and_dash(x_ids: torch.Tensor, allowed_ids: torch.Tensor, dash_id: int) -> torch.Tensor:
            keep = torch.isin(x_ids, allowed_ids) | (x_ids == dash_id)
            return torch.where(keep, x_ids, torch.full_like(x_ids, dash_id))

        def collapse_to_allowed(x_ids: torch.Tensor, allowed_ids: torch.Tensor, dash_id: int) -> torch.Tensor:
            # not in allowed => dash
            keep = torch.isin(x_ids, allowed_ids)
            return torch.where(keep, x_ids, torch.full_like(x_ids, dash_id))

        def masked_lm_loss_allowed_and_dash(
            logits: torch.Tensor,      # [B,T,V]
            labels: torch.Tensor,      # [B,T]
            allowed_ids: torch.Tensor, # [K]
            eps: float = 1e-8,
        ) -> torch.Tensor:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            )

            mask = torch.isin(shift_labels, allowed_ids) | (shift_labels == dash_id)
            mask_f = mask.float().view(-1)
            return (ce * mask_f).sum() / (mask_f.sum() + eps)

        def masked_lm_loss_allowed(
            logits: torch.Tensor,      # [B,T,V]
            labels: torch.Tensor,      # [B,T]
            allowed_ids: torch.Tensor, # [K]
            eps: float = 1e-8,
        ) -> torch.Tensor:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            )

            mask = torch.isin(shift_labels, allowed_ids) # | (shift_labels == dash_id)
            mask_f = mask.float().view(-1)
            return (ce * mask_f).sum() / (mask_f.sum() + eps)

        # -------------------------
        # decide mode
        # -------------------------
        is_expert_train = (train_mode in self.expert_cfg.expert_cfg)

        # sample batch
        indices = torch.randint(low=0, high=len(train_dataset), size=(batch_size,), device=device).long().tolist()
        batch = train_dataset[indices]
        b_input_ids = batch[0].view(batch_size, -1).to(device)
        b_labels    = batch[0].view(batch_size, -1).to(device)
        attention_masks = batch[1].to(device)

        # -------------------------
        # build encoder hidden states (K=1, S=5 fixed)
        # -------------------------
        hs, ms, active_idx = [], [], []

        # expert configs
        if is_expert_train:
            cfg = self.expert_cfg.expert_cfg[train_mode]  # IMPORTANT: use train_mode, not self.prompt_aug
            current_allowed_ids = torch.tensor(cfg["ids"], dtype=torch.long, device=device)
            forced_mask_5 = cfg["forced_mask_tensor"].to(device)  # [5] float32
        else:
            current_allowed_ids = None
            forced_mask_5 = None

        for i in range(batch_size):
            level = b_input_ids[i]

            full_prompt, prompt_dict, str_level, encoded_prompts = self.mario_lm.prompter(
                level,
            )
            # encoded_prompts = [(full_prompt, h_full, m_full)]
            _, h_full, _m_full = encoded_prompts[0]   # h_full: [5,768]
            h_full = h_full.to(device)

            if is_expert_train:
                # skip sample if it contains no expert tokens in labels
                if not torch.isin(b_labels[i], current_allowed_ids).any().item():
                    continue

                # zero + mask
                h_x = self.mario_lm.prompter.zero_non_expert_slots(h_full, forced_mask_5)  # [5,768]
                m_x = forced_mask_5  # [5]
            else:
                h_x = h_full
                m_x = torch.ones(5, dtype=torch.float32, device=device)  # FULL mask

            hs.append(h_x)
            ms.append(m_x)
            active_idx.append(i)

        if len(active_idx) == 0:
            return None, {}

        sub_input_ids = b_input_ids[active_idx]
        sub_labels    = b_labels[active_idx]
        sub_attn      = attention_masks[active_idx]

        encoder_hidden_states = torch.stack(hs, dim=0).to(device)   # [B',5,768]
        encoder_attention_mask = torch.stack(ms, dim=0).to(device)  # [B',5]

        # -------------------------
        # expert collapse (Phase II only; controlled by expert_collapse_mode)
        # -------------------------
        if is_expert_train:
            if expert_collapse_mode == 0:
                pass  # no_collapse
            elif expert_collapse_mode == 1:
                sub_input_ids = collapse_to_allowed(sub_input_ids, current_allowed_ids, dash_id)
                sub_labels    = collapse_to_allowed(sub_labels,    current_allowed_ids, dash_id)
            elif expert_collapse_mode == 2:
                sub_input_ids = collapse_to_allowed_and_dash(sub_input_ids, current_allowed_ids, dash_id)
                sub_labels    = collapse_to_allowed_and_dash(sub_labels,    current_allowed_ids, dash_id)
            else:
                raise ValueError(f"Unknown expert_collapse_mode={expert_collapse_mode}, expected 0/1/2")

        if DEBUG and is_expert_train and self.debug_count < 3:
            print("=== DEBUG after collapse ===")
            print(sub_input_ids[:2, :40])
            print(sub_labels[:2, :40])

        total_loss = 0.0
        total_terms = 0

        with accelerator.accumulate(model):
            optimizer.zero_grad(set_to_none=True)

            outputs = model(
                input_ids=sub_input_ids,
                attention_mask=sub_attn,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
            )

            if is_expert_train:
                if expert_masked_loss_mode == 0:
                    # no_masked_lm_loss => normal LM loss on all tokens
                    shift_logits = outputs.logits[..., :-1, :].contiguous()
                    shift_labels = sub_labels[..., 1:].contiguous()
                    loss = CrossEntropyLoss()(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

                elif expert_masked_loss_mode == 1:
                    loss = masked_lm_loss_allowed(outputs.logits, sub_labels, current_allowed_ids)

                elif expert_masked_loss_mode == 2:
                    loss = masked_lm_loss_allowed_and_dash(outputs.logits, sub_labels, current_allowed_ids)

                else:
                    raise ValueError(f"Unknown expert_masked_loss_mode={expert_masked_loss_mode}, expected 0/1/2")

            else:
                shift_logits = outputs.logits[..., :-1, :].contiguous()
                shift_labels = sub_labels[..., 1:].contiguous()
                loss = CrossEntropyLoss()(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            accelerator.backward(loss)

            bs = sub_input_ids.size(0)
            total_loss += float(loss.item()) * bs
            total_terms += bs

            if accelerator.sync_gradients:
                optimizer.step()
                scheduler.step()

        # 計算梯度總和（現有的邏輯）
        grad_dict = {}
        for n, W in model.named_parameters():
            if W.grad is not None:
                grad_dict[f"{n}_grad"] = float(torch.sum(W.grad).item())

        # --- 加入 Alpha 監控 ---
        # 檢查模型是否有 alpha 屬性（因為如果是 Mode 0 或 1 可能沒有）
        if hasattr(model, "alpha"):
            curr_alpha = model.alpha.item()
            grad_dict["alpha"] = curr_alpha  # 記錄到 dict，讓 Tensorboard 繪圖
            if self.debug_count % self.config.eval_iteration == 0:   # 每 10 次 print 一次，避免洗屏
                print(f"Current Alpha (Seq vs Col): {curr_alpha:.4f}")

        avg_loss = total_loss / max(total_terms, 1)
        return avg_loss, grad_dict
    
    def train(
        self,
    ): 

        expert_collapse_mode = getattr(self.config, "collapse_mode", 0)
        expert_masked_loss_mode = getattr(self.config, "masked_loss_mode", 0)
        print(f"expert_collapse_mode={expert_collapse_mode}, expert_masked_loss_mode={expert_masked_loss_mode}")

        total_steps = self.config.total_steps
        batch_size = self.config.batch_size
        train_mode_phase_full = self.config.train_mode_phase_full
        train_mode_expert = self.config.train_mode_expert

        self.accelerator.init_trackers("mario-gpt")

        run_dir = os.path.join(self.config.output_dir, f"Mario-GPT2-700-context-length_{self.config.save_prefix}")
        logdir = os.path.abspath(self.accelerator.logging_dir)

        print(f"Training for {total_steps} Iterations and batch_size {batch_size}")
        if getattr(self.config, "pretty_print", None) is not None:
            self.config.pretty_print()
        print(f"Follow tensorboard with: python -m tensorboard.main --logdir {logdir}")

        model, optimizer, lr_scheduler = self.prepare()

        bar = tqdm(np.arange(total_steps))
        model.train()

        print('1111111111111111111111111')
        print(f'train_mode_phase_full={train_mode_phase_full}, train_mode_expert={train_mode_expert}')

        #Train Phase 1: Full Mode
        for i in bar:
            #Phase I: Full Mode
            if train_mode_phase_full:
                if DEBUG and self.debug_count < 5:
                    print(f"=== TRAIN: Phase I: STEP {i} ===")
                loss, grad_dict = self.train_iter(
                    self.accelerator,
                    model,
                    self.train_dataset,
                    optimizer,
                    lr_scheduler,
                    batch_size,
                    train_mode=0,               # full mode
                    expert_collapse_mode=0,      # Phase I: no_collapse
                    expert_masked_loss_mode=0,   # Phase I: no_masked_lm_loss
                )
                if loss is not None:
                    logs = {"loss": loss, "last_lr": lr_scheduler.get_last_lr()[0]}
                    bar.set_description(f"{logs}")
                    self.accelerator.log({**logs, **grad_dict}, step=i)

            #Phase II: Expert Mode
            if train_mode_expert in self.expert_cfg.expert_cfg:
                if DEBUG and self.debug_count < 5:
                    print(f"=== TRAIN: Phase II: STEP {i} ===")
                loss, grad_dict = self.train_iter(
                    self.accelerator,
                    model,
                    self.train_dataset,
                    optimizer,
                    lr_scheduler,
                    batch_size,
                    train_mode=train_mode_expert,
                    expert_collapse_mode=expert_collapse_mode,
                    expert_masked_loss_mode=expert_masked_loss_mode,
                )
                if loss is not None:
                    logs = {"loss": loss, "last_lr": lr_scheduler.get_last_lr()[0]}
                    bar.set_description(f"{logs}")
                    self.accelerator.log({**logs, **grad_dict}, step=i)

            if (i + 1) % self.config.save_iteration == 0:
                self.mario_lm.save_model(run_dir, i+1)
