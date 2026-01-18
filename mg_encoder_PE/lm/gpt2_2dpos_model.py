import torch
import torch.nn as nn
import math
from transformers import PreTrainedModel, GPT2Config, GPT2Model
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention

DEBUG = False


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


# =============================================================================
# USE_HYBRID_PE = 0: GPT2With2DSinusoids (Learnable 1D, original 2dRelPosSpace RoPE)
# =============================================================================
class GPT2With2DSinusoids(PreTrainedModel):
    """
    Original 2dRelPosSpace model using 2D RoPE in attention.
    """
    config_class = GPT2Config
    position_encoding_method = "2dRelPosSpace"

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        for i, block in enumerate(self.transformer.h):
            rope_attn = RopeGPT2Attention(config)
            rope_attn.load_state_dict(block.attn.state_dict(), strict=False)
            self.transformer.h[i].attn = rope_attn

        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.wte

    def set_input_embeddings(self, new_embeddings):
        self.transformer.wte = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_2d=None,
        inputs_embeds=None,
        labels=None,
        **kwargs,
    ):
        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.transformer.wte(input_ids)
            input_ids = None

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


# =============================================================================
# USE_HYBRID_PE = 3: GPT2With1DSinusoids (1D sinusoidal encoding)
# =============================================================================
class GPT2With1DSinusoids(PreTrainedModel):
    """
    1D positional encoding: Maps 2D position (x, y) to 1D index = x * level_height + y
    Uses standard sinusoidal encoding on the 1D index.
    """
    config_class = GPT2Config
    position_encoding_method = "1D"

    def __init__(self, config, max_width=200, max_height=20):
        super().__init__(config)
        self.max_width = max_width
        self.max_height = max_height

        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.n_embd = config.n_embd
        self.level_height = 14

        Dx = config.n_embd // 2
        Dy = config.n_embd // 2
        base_x = 10000.0
        base_y = 1000.0
        self.register_buffer("x_freqs", self._build_freqs(self.max_width, Dx, base=base_x))
        self.register_buffer("y_freqs", self._build_freqs(self.max_height, Dy, base=base_y))

        print(f'GPT2With1DSinusoids: level_height = {self.level_height}')
        self.post_init()

    def _build_freqs(self, max_len, dim, base=10000.0):
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-torch.log(torch.tensor(base)) / dim))
        sinusoid = torch.zeros((max_len, dim))
        sinusoid[:, 0::2] = torch.sin(position * div_term)
        sinusoid[:, 1::2] = torch.cos(position * div_term)
        return sinusoid

    def build_2d_sinusoidal(self, position_2d: torch.Tensor) -> torch.Tensor:
        """
        Maps 2D position (x, y) to 1D sinusoidal encoding.
        1D index = x * level_height + y
        """
        if DEBUG:
            print("1d sinusoidal")
        B, T, _ = position_2d.shape
        x = position_2d[:, :, 0]
        y = position_2d[:, :, 1]
        index_1d = x * self.level_height + y

        dim = self.config.hidden_size
        device = self.transformer.wte.weight.device

        pos = index_1d.unsqueeze(-1).to(device).long()
        i = torch.arange(0, dim, 2, device=device).unsqueeze(0)

        angle_rates = 1.0 / (10000 ** (i / dim))
        angle_rads = pos * angle_rates

        sin = torch.sin(angle_rads)
        cos = torch.cos(angle_rads)
        pos_enc = torch.zeros(B, T, dim, device=device)
        pos_enc[:, :, 0::2] = sin
        pos_enc[:, :, 1::2] = cos
        return pos_enc.to(device)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_2d=None,
        inputs_embeds=None,
        labels=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        **kwargs,
    ):
        if position_2d is not None:
            if inputs_embeds is None:
                tok = self.transformer.wte(input_ids)
                input_ids = None
            else:
                tok = inputs_embeds
            pe2d = self.build_2d_sinusoidal(position_2d)
            inputs_embeds = tok + pe2d

        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            **kwargs,
        )
        hidden_states = transformer_outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(
            loss=loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config, **kwargs)


# =============================================================================
# USE_HYBRID_PE = 4: GPT2With2DFixSinusoids (2D fixed sinusoidal encoding)
# =============================================================================
class GPT2With2DFixSinusoids(PreTrainedModel):
    """
    2D fixed sinusoidal encoding: Separate sinusoidal for x and y, then interleaved.
    """
    config_class = GPT2Config
    position_encoding_method = "2DFix"

    def __init__(self, config, max_width=200, max_height=20):
        super().__init__(config)
        self.max_width = max_width
        self.max_height = max_height

        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.n_embd = config.n_embd
        self.level_height = 14

        Dx = config.n_embd // 2
        Dy = config.n_embd // 2
        base_x = 10000.0
        base_y = 1000.0
        self.register_buffer("x_freqs", self._build_freqs(self.max_width, Dx, base=base_x))
        self.register_buffer("y_freqs", self._build_freqs(self.max_height, Dy, base=base_y))

        print(f'GPT2With2DFixSinusoids: level_height = {self.level_height}')
        self.post_init()

    def _build_freqs(self, max_len, dim, base=10000.0):
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-torch.log(torch.tensor(base)) / dim))
        sinusoid = torch.zeros((max_len, dim))
        sinusoid[:, 0::2] = torch.sin(position * div_term)
        sinusoid[:, 1::2] = torch.cos(position * div_term)
        return sinusoid

    def build_2d_sinusoidal(self, position_2d: torch.Tensor) -> torch.Tensor:
        """
        2D fixed sinusoidal encoding with interleaved x and y embeddings.
        """
        if position_2d.dim() == 2 and position_2d.size(-1) == 2:
            position_2d = position_2d.unsqueeze(0)
        elif not (position_2d.dim() == 3 and position_2d.size(-1) == 2):
            raise ValueError(f"position_2d shape must be (T,2) or (B,T,2), got {tuple(position_2d.shape)}")
        B, T, _ = position_2d.shape

        assert self.config.n_embd % 2 == 0
        device = self.transformer.wte.weight.device
        pos = position_2d.to(device).long()

        x_pos = pos[..., 0].clamp_(0, self.x_freqs.size(0)-1)
        y_pos = pos[..., 1].clamp_(0, self.y_freqs.size(0)-1)

        x_freqs = self.x_freqs.to(device)
        y_freqs = self.y_freqs.to(device)

        Dh = x_freqs.size(1)
        flat_x = x_pos.reshape(-1)
        flat_y = y_pos.reshape(-1)

        x_emb = x_freqs.index_select(0, flat_x).view(B, T, Dh)
        y_emb = y_freqs.index_select(0, flat_y).view(B, T, Dh)

        D = Dh * 2
        pos_emb = torch.empty(B, T, D, device=device, dtype=x_emb.dtype)
        pos_emb[..., 0::2] = x_emb
        pos_emb[..., 1::2] = y_emb

        return pos_emb

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_2d=None,
        inputs_embeds=None,
        labels=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        **kwargs,
    ):
        if position_2d is not None:
            if inputs_embeds is None:
                tok = self.transformer.wte(input_ids)
                input_ids = None
            else:
                tok = inputs_embeds
            pe2d = self.build_2d_sinusoidal(position_2d)
            inputs_embeds = tok + pe2d

        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            **kwargs,
        )
        hidden_states = transformer_outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(
            loss=loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config, **kwargs)


# =============================================================================
# USE_HYBRID_PE = 0: GPT2DefaultPE (Original GPT2 with learnable 1D PE)
# =============================================================================
class GPT2DefaultPE(PreTrainedModel):
    """
    Original GPT2 with default learnable 1D positional encoding.
    This is the same as shyamsn97's original Mario-GPT model.
    Uses GPT2's built-in learnable position embeddings (wpe).
    """
    config_class = GPT2Config
    position_encoding_method = "Default1D"

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        print(f'GPT2DefaultPE: Using default learnable 1D positional encoding')
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.wte

    def set_input_embeddings(self, new_embeddings):
        self.transformer.wte = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_2d=None,  # Ignored - uses default 1D positions
        inputs_embeds=None,
        labels=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        weight_mask=None,
        **kwargs,
    ):
        # Use standard GPT2 forward (ignores position_2d, uses built-in wpe)
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            **kwargs,
        )
        hidden_states = transformer_outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            if weight_mask is not None:
                loss_fct = nn.CrossEntropyLoss(reduction='none')
                loss_flat = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                weight_mask_shifted = weight_mask[..., 1:].contiguous().view(-1)
                weighted_loss = loss_flat * weight_mask_shifted
                loss = weighted_loss.sum() / weight_mask_shifted.sum()
            else:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(
            loss=loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config, **kwargs)