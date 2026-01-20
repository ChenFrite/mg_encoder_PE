import torch

# 定位配置字典
config = {
    # ==========================================
    # 位置編碼模式 (Position Encoding Method)
    # 0: Default learnable 1D (original GPT2)
    # 1: HybridPE (2dRelPosSpace RoPE + learnable 1D column)
    # 2: EnhancedHybridPE (RoPE + learnable 1D seq + learnable 1D col)
    # 3: 1D sinusoidal encoding
    # 4: 2D fixed sinusoidal encoding
    # 5: HybridPE + CountingHead
    # ==========================================
    "PE_method": 0, #2, 

    # 針對 PE Mode 2 (EnhancedHybridPE) 的特定設定
    "pe_params": {
        "level_height": 14,      # 瑪利歐關卡標準高度
        "max_columns": 1000,     # 預期生成的最大關卡長度
        "n_positions": 1024,     # GPT2 原始序列最大長度
        "rope_inv_freq_base_x": 10000.0,
        "rope_inv_freq_base_y": 2800.0,
    },

    # 其他模型配置
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "context_len": 700,
}

# 輔助函式：讓你在呼叫時更方便
def get_pe_mode_name(mode_id: int) -> str:
    names = {
        0: "Default 1D Learnable",
        1: "Hybrid (RoPE + Col)",
        2: "Enhanced Hybrid (RoPE + Seq + Col)",
        3: "1D Sinusoidal",
        4: "2D Fixed Sinusoidal",
        5: "Hybrid + CountingHead"
    }
    return names.get(mode_id, "Unknown Mode")