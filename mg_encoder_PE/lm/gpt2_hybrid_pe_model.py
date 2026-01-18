#gpt2_hybrid_pe_model.py
import torch
import torch.nn as nn
import math
from transformers import PreTrainedModel, GPT2Config, GPT2Model
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention
from mg_encoder_PE.dataset import MarioPositionManager

def rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    x_rot = torch.stack((-x2, x1), dim=-1)
    return x_rot.flatten(-2)


class RopeGPT2Attention(GPT2Attention):
    """
    GPT2Attention with 2D RoPE for (row, col) positions.
    """
    def __init__(self, config):
        super().__init__(config)

        self.head_dim = self.split_size // self.num_heads
        assert self.head_dim % 2 == 0, "head_dim must be even"

        inv_freq_x = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim // 2).float() / (self.head_dim // 2)))
        inv_freq_y = 1.0 / (2800.0 ** (torch.arange(0, self.head_dim // 2).float() / (self.head_dim // 2)))
        self.register_buffer("inv_freq_x", inv_freq_x)
        self.register_buffer("inv_freq_y", inv_freq_y)

        self._rope_position_2d = None

    def _apply_rope_2d(self, q, k, position_2d):
        device = q.device
        B, nH, T, Dh = q.shape
        assert Dh == self.head_dim

        x_pos = position_2d[..., 0].to(device=device, dtype=self.inv_freq_x.dtype)
        y_pos = position_2d[..., 1].to(device=device, dtype=self.inv_freq_y.dtype)

        freqs_x = torch.einsum("bt,d->btd", x_pos, self.inv_freq_x)
        freqs_y = torch.einsum("bt,d->btd", y_pos, self.inv_freq_y)

        cos_x = torch.cos(freqs_x).unsqueeze(1)
        sin_x = torch.sin(freqs_x).unsqueeze(1)
        cos_y = torch.cos(freqs_y).unsqueeze(1)
        sin_y = torch.sin(freqs_y).unsqueeze(1)

        qx, qy = q[..., :Dh//2], q[..., Dh//2:]
        kx, ky = k[..., :Dh//2], k[..., Dh//2:]

        qx_rot = (qx * cos_x) + (rotate_half(qx) * sin_x)
        qy_rot = (qy * cos_y) + (rotate_half(qy) * sin_y)
        kx_rot = (kx * cos_x) + (rotate_half(kx) * sin_x)
        ky_rot = (ky * cos_y) + (rotate_half(ky) * sin_y)

        q_rot = torch.cat([qx_rot, qy_rot], dim=-1)
        k_rot = torch.cat([kx_rot, ky_rot], dim=-1)
        return q_rot, k_rot

    def forward(
        self,
        hidden_states,
        layer_past=None,
        attention_mask=None,
        head_mask=None,
        use_cache=False,
        output_attentions=False,
    ):
        qkv = self.c_attn(hidden_states)
        query, key, value = qkv.split(self.split_size, dim=2)

        query = self._split_heads(query, self.num_heads, self.head_dim)
        key = self._split_heads(key, self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        if self._rope_position_2d is not None:
            position_2d = self._rope_position_2d
            if position_2d.size(1) != query.size(2):
                position_2d = position_2d[:, :query.size(2), :]
            query, key = self._apply_rope_2d(query, key, position_2d)

        if layer_past is not None:
            past_key, past_value = layer_past
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)

        present = (key, value) if use_cache else None

        attn_output, attn_weights = self._attn(
            query, key, value, attention_mask, head_mask
        )

        attn_output = self._merge_heads(attn_output, self.num_heads, self.head_dim)
        attn_output = self.c_proj(attn_output)

        outputs = (attn_output, present)
        if output_attentions:
            outputs += (attn_weights,)
        return outputs


class GPT2HybridPE(PreTrainedModel):
    """
    Hybrid Position Encoding: 1D learnable PE (by column) + 2D ROPE (by row, col)
    
    Final token embedding = token_embed + pe_1d[col] + 2D_ROPE_in_attention
    """
    config_class = GPT2Config

    def __init__(self, config, max_columns=100, level_height=14):
        super().__init__(config)
        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        self.level_height = level_height
        self.max_columns = max_columns
        
        self.pe_1d_col = nn.Embedding(max_columns, config.n_embd)
        nn.init.normal_(self.pe_1d_col.weight, mean=0.0, std=0.02)

        for i, block in enumerate(self.transformer.h):
            rope_attn = RopeGPT2Attention(config)
            rope_attn.load_state_dict(block.attn.state_dict(), strict=False)
            self.transformer.h[i].attn = rope_attn

        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.wte

    def set_input_embeddings(self, new_embeddings):
        self.transformer.wte = new_embeddings

    def _get_column_indices(self, seq_len, position_2d=None):
        """
        Get column indices for each position in the sequence.
        position_2d: [B, T, 2] where position_2d[..., 0] is column (x)
        """
        if position_2d is not None:
            col_indices = position_2d[..., 0].long()
            col_indices = col_indices.clamp(0, self.max_columns - 1)
            return col_indices
        
        col_indices = torch.arange(seq_len, device=self.transformer.wte.weight.device)
        col_indices = col_indices // self.level_height
        col_indices = col_indices.clamp(0, self.max_columns - 1)
        return col_indices

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_2d=None,
        inputs_embeds=None,
        labels=None,
        weight_mask=None,
        **kwargs,
    ):
        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.transformer.wte(input_ids)
            input_ids = None # Clear input_ids to avoid double embedding

        B, T, D = inputs_embeds.shape
        
        col_indices = self._get_column_indices(T, position_2d)
        
        if col_indices.dim() == 1:
            col_indices = col_indices.unsqueeze(0).expand(B, -1)
        
        col_indices = col_indices.to(inputs_embeds.device)
        pe_1d = self.pe_1d_col(col_indices)
        inputs_embeds = inputs_embeds + pe_1d

        if position_2d is not None:
            for block in self.transformer.h:
                block.attn._rope_position_2d = position_2d
        else:
            for block in self.transformer.h:
                block.attn._rope_position_2d = None

        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            if weight_mask is not None:
                # Weighted loss: apply weight_mask to each token's loss
                loss_fct = nn.CrossEntropyLoss(reduction='none')
                loss_flat = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
                # Shift weight_mask to match labels
                weight_mask_shifted = weight_mask[..., 1:].contiguous().view(-1)
                # Weighted mean
                weighted_loss = loss_flat * weight_mask_shifted
                loss = weighted_loss.sum() / weight_mask_shifted.sum()
            else:
                # Standard cross-entropy loss
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config, **kwargs)


class EnhancedGPT2HybridPE(GPT2HybridPE):
    """
    Enhanced Hybrid Position Encoding:
    - 1D sequence PE (pure counting)
    - 1D column PE (spatial grouping by column)
    - 2D RoPE in attention (by row, col)
    - 自動管理內部座標，支援 KV Cache 推理
    """
    
    def __init__(self, config, max_columns=100, level_height=14):
        super().__init__(config, max_columns, level_height)
        # optimize 1D column PE
        self.alpha = nn.Parameter(torch.tensor(0.5))
        
        # 實例化 Manager
        self.pos_manager = MarioPositionManager(
            context_len=config.n_positions, 
            height=level_height
        )

        # 1D sequence encoding
        self.pe_1d_seq = nn.Embedding(config.n_positions, config.n_embd)
        nn.init.normal_(self.pe_1d_seq.weight, mean=0.0, std=0.02)
        
        # Learnable alpha balance
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        labels=None,
        weight_mask=None,
        past_key_values=None,  # 必須加入此參數以支援 KV Cache
        use_cache=None,
        **kwargs,
    ):
        # A. 優先處理 Embeddings
        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.transformer.wte(input_ids)
        
        # --- 關鍵修正處：強制將 input_ids 設為 None ---
        # 這樣傳給內部 transformer 時才不會衝突
        current_input_ids = None

        # 1. 取得 Batch size (B) 與 當前輸入序列長度 (T)
        if input_ids is not None:
            B, T = input_ids.shape
            device = input_ids.device
        else:
            B, T = inputs_embeds.shape[:2]
            device = inputs_embeds.device

        # 2. 計算 KV Cache Offset (對應推理生成)
        past_length = 0
        if past_key_values is not None:
            # past_key_values[0][0] shape: [Batch, Heads, Past_T, Head_Dim]
            past_length = past_key_values[0][0].size(-2)

        # 3. 獲取座標切片與 1D 索引
        # 使用你定義的 Manager，傳入 offset 確保推理時位置正確
        position_2d = self.pos_manager.get_coords(T, device=device, offset=past_length)
        seq_indices, col_indices = self.pos_manager.get_1d_indices(T, device=device, offset=past_length)

        # 擴展維度以符合 Batch 計算
        position_2d = position_2d.unsqueeze(0).expand(B, -1, -1)
        seq_indices = seq_indices.unsqueeze(0).expand(B, -1)
        col_indices = col_indices.unsqueeze(0).expand(B, -1)

        # 4. 處理 Token Embeddings
        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.transformer.wte(input_ids)

        # 5. 計算並融合 1D PE
        pe_seq = self.pe_1d_seq(seq_indices)
        pe_col = self.pe_1d_col(col_indices)
        pe_1d_combined = self.alpha * pe_seq + (1 - self.alpha) * pe_col
        inputs_embeds = inputs_embeds + pe_1d_combined

        # 6. 將 2D 座標注入到各層的 RoPE 模組中
        for block in self.transformer.h:
            block.attn._rope_position_2d = position_2d

        # 7. 呼叫 Transformer 主體 (傳入 past_key_values 和 use_cache)
        # C. 調用內部 transformer
        outputs = self.transformer(
            input_ids=current_input_ids,  # 確保這裡是 None
            past_key_values=kwargs.get("past_key_values"),
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,   # 使用我們加工過的 Embeddings
            use_cache=kwargs.get("use_cache"),
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        # 8. Loss 計算邏輯 (與你原始碼一致)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            if weight_mask is not None:
                loss_fct = nn.CrossEntropyLoss(reduction='none')
                loss_flat = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                weight_mask_shifted = weight_mask[..., 1:].contiguous().view(-1)
                weighted_loss = loss_flat * weight_mask_shifted
                loss = weighted_loss.sum() / (weight_mask_shifted.sum() + 1e-8)
            else:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    
    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config, **kwargs)


class GPT2HybridPE_CountingHead(GPT2HybridPE):
    """
    Hybrid Position Encoding with Counting Heads (inherits from GPT2HybridPE):
    - 1D learnable PE (by column) + 2D ROPE (by row, col)
    - Multi-head classification for counting features (pipe, enemy, block, rect, coin, elevation)
    
    Final token embedding = token_embed + pe_1d[col] + 2D_ROPE_in_attention
    """

    def __init__(self, config, max_columns=100, level_height=14):
        super().__init__(config, max_columns, level_height)

        # ===== Counting heads (multi-head classification) =====
        # keys must match your prompter prompt_dict: pipe/enemy/block/rect/coin/elevation
        # Classes: no=0, little=1, some=2, many=3 (4 classes for most features)
        # elevation: low=0, high=1 (2 classes)
        self.count_head_specs = {
            "pipe": 4,      # no, little, some, many
            "enemy": 4,     # no, little, some, many
            "coin": 4,      # no, little, some, many
            "rect": 4,      # no, little, some, many
            "block": 4,     # little, little, some, many (levels always have blocks)
            "elevation": 2, # low, high
        }
        self.count_heads = nn.ModuleDict({
            name: nn.Linear(config.n_embd, n_cls)
            for name, n_cls in self.count_head_specs.items()
        })
        # default weight (can be overridden at forward)
        self.count_loss_weight = 0.1

        # init heads
        for _, head in self.count_heads.items():
            nn.init.normal_(head.weight, mean=0.0, std=0.02)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    def _masked_mean_pool(self, hidden_states: torch.Tensor, attention_mask):
        """
        hidden_states: [B, T, D]
        attention_mask: [B, T] with 1 for valid tokens
        return pooled: [B, D]
        """
        if attention_mask is None:
            return hidden_states.mean(dim=1)
        mask = attention_mask.to(dtype=hidden_states.dtype, device=hidden_states.device)  # [B,T]
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (hidden_states * mask.unsqueeze(-1)).sum(dim=1) / denom
        return pooled

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_2d=None,
        inputs_embeds=None,
        labels=None,
        count_labels=None,
        count_loss_weight=None,
        **kwargs,
    ):
        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.transformer.wte(input_ids)
            input_ids = None  # avoid double embedding

        B, T, D = inputs_embeds.shape

        # 1D column PE (inherited from GPT2HybridPE)
        col_indices = self._get_column_indices(T, position_2d)
        if col_indices.dim() == 1:
            col_indices = col_indices.unsqueeze(0).expand(B, -1)
        col_indices = col_indices.to(inputs_embeds.device)

        pe_1d = self.pe_1d_col(col_indices)
        inputs_embeds = inputs_embeds + pe_1d

        # set 2D RoPE positions
        if position_2d is not None:
            for block in self.transformer.h:
                block.attn._rope_position_2d = position_2d
        else:
            for block in self.transformer.h:
                block.attn._rope_position_2d = None

        # transformer forward
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state            # [B,T,D]
        logits = self.lm_head(hidden_states)                 # [B,T,V]

        # ===== LM loss =====
        lm_loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            lm_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        # ===== Counting head forward + loss =====
        count_logits = None
        count_loss = None

        if (count_labels is not None) and hasattr(self, "count_heads"):
            pooled = self._masked_mean_pool(hidden_states, attention_mask)  # [B,D]

            count_logits = {}
            losses = []

            for name, head in self.count_heads.items():
                if name not in count_labels:
                    continue
                y = count_labels[name].to(device=pooled.device).long()   # [B]
                # 建議 1: 驗證 batch 對齊（避免 prompt augmentation 展開後錯位）
                assert y.shape[0] == pooled.shape[0], \
                    f"[CountingHead] {name}: label batch {y.shape[0]} != pooled batch {pooled.shape[0]}"
                lg = head(pooled)                                        # [B,C]
                count_logits[name] = lg
                losses.append(nn.CrossEntropyLoss()(lg, y))

            if len(losses) > 0:
                count_loss = torch.stack(losses).mean()

        # ===== total loss (建議 0: 正確處理 None 情況) =====
        total_loss = lm_loss
        if count_loss is not None:
            w = self.count_loss_weight if count_loss_weight is None else float(count_loss_weight)
            if total_loss is None:
                total_loss = count_loss.new_zeros(())
            total_loss = total_loss + w * count_loss

        out = CausalLMOutputWithPast(
            loss=total_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

        # attach extras for debugging / captum
        out.count_logits = count_logits
        out.count_loss = count_loss
        out.lm_loss = lm_loss
        return out

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config, **kwargs)