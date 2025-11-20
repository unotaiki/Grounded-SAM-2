import torch

# ==============================================================================
# ★ モデル・レジストリ
# ==============================================================================
MODEL_REGISTRY = {
    "gdino": {
        "swin_t": {
            "config": "../../grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            "checkpoint": "../../gdino_checkpoints/groundingdino_swint_ogc.pth"
        },
        "swin_b": {
            "config": "../../grounding_dino/groundingdino/config/GroundingDINO_SwinB_cfg.py",
            "checkpoint": "./gdino_checkpoints/groundingdino_swinb_cogcoor.pth"
        }
    },
    "sam2": {
        "large": {
            "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
            "checkpoint": "../../checkpoints/sam2.1_hiera_large.pt"
        },
        "base": {
            "config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
            "checkpoint": "../../checkpoints/sam2.1_hiera_base_plus.pt"
        }
    }
}

# ==============================================================================
# ★ 設定 (CONFIG)
# ==============================================================================
CONFIG = {
    "model_name": "swin_b", 
    "sam2_type": "large",

    "sam2_prompt_type": "box",
    "multimask_output": True,
    
    # ★ 追加: SAM2への入力バッチサイズ (OOM回避用)
    "sam_batch_size": 256,

    "save_bbox_visualization": True,

    "white_prompt": "ground. sand. grass. rock. soil. dry land. sandbank. tree. branch. marker. machine. box. tripod. white grain. white sand.",
    "white_box_threshold": 0.30,
    "white_text_threshold": 0.25,

    "black_prompt": "river. water. liquid. lake. sea. pond. canal.",
    "black_box_threshold": 0.25,
    "black_text_threshold": 0.25,
    
    "input_dir": "../../../data",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_03",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_04",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_05_oblique",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_06_manual",

    "output_base_dir": "output_masks_global_sam",
    
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "tile_size": 2048,
    "overlap": 512,
    "iou_threshold": 0.4
}