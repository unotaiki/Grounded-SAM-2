import os
import sys
from ..utils import * 


# --- ライブラリのインポート確認 ---
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print("[Error] SAM 2 library not found. Please install it.")
    sys.exit(1)

try:
    from groundingdino.util.inference import load_model
except ImportError:
    print("[Error] Grounding DINO library not found. Please install it.")
    sys.exit(1)


def get_model_paths(model_registry, gdino_name, sam2_name):
    if gdino_name not in model_registry["gdino"]:
        raise ValueError(f"Unknown GDINO model: {gdino_name}")
    if sam2_name not in model_registry["sam2"]:
        raise ValueError(f"Unknown SAM2 model: {sam2_name}")
    
    gdino_conf = model_registry["gdino"][gdino_name]
    sam2_conf = model_registry["sam2"][sam2_name]
    
    paths = {
        "gdino_config": gdino_conf["config"],
        "gdino_checkpoint": gdino_conf["checkpoint"],
        "sam2_config": sam2_conf["config"],
        "sam2_checkpoint": sam2_conf["checkpoint"]
    }
    
    check_files = [paths["gdino_config"], paths["gdino_checkpoint"], paths["sam2_checkpoint"]]
    missing = [p for p in check_files if not os.path.exists(p)]
    if missing:
        print("\n[Error] Missing model files:")
        for m in missing: print(f"  - {m}")
        sys.exit(1)
        
    return paths

def init_models(paths, device):
    print(f"Initializing models on {device}...")
    gdino_model = load_model(paths["gdino_config"], paths["gdino_checkpoint"], device=device)
    sam2_model = build_sam2(paths["sam2_config"], paths["sam2_checkpoint"], device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)
    return gdino_model, sam2_predictor