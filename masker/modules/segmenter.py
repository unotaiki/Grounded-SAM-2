import torch
import numpy as np

def predict_masks_batched(sam2_predictor, boxes, image_shape, config):
    """
    SAM2の推論をバッチ処理で行う。
    """
    if boxes is None or len(boxes) == 0:
        return np.zeros(image_shape[:2], dtype=bool)

    h, w = image_shape[:2]
    total_masks = []
    
    batch_size = config.get("sam_batch_size", 32)
    num_boxes = len(boxes)
    
    # print(f"    - Running SAM2 on {num_boxes} boxes (Batch size: {batch_size})...")

    # バッチ処理ループ
    for i in range(0, num_boxes, batch_size):
        batch_boxes = boxes[i : i + batch_size] 
        
        input_boxes = None
        input_points = None
        input_labels = None
        
        prompt_type = config.get("sam2_prompt_type", "box")

        if prompt_type == "box":
            input_boxes = batch_boxes
        elif prompt_type == "point":
            cx = (batch_boxes[:, 0] + batch_boxes[:, 2]) / 2
            cy = (batch_boxes[:, 1] + batch_boxes[:, 3]) / 2
            centers = torch.stack([cx, cy], dim=1)
            input_points = centers.unsqueeze(1).cpu().numpy()
            input_labels = np.ones((input_points.shape[0], 1), dtype=np.int32)

        with torch.inference_mode():
            masks, scores, _ = sam2_predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                box=input_boxes,
                multimask_output=config["multimask_output"],
            )
        
        # Post-process batch
        if masks.ndim == 4:
            if masks.shape[1] > 1:
                best_idx = np.argmax(scores, axis=1)
                batch_masks = masks[np.arange(masks.shape[0]), best_idx, :, :]
            else:
                batch_masks = masks.squeeze(1)
        else:
            batch_masks = masks
            
        total_masks.append(batch_masks)

    # 全バッチの結果を結合 (N, H, W)
    if not total_masks:
        return np.zeros((h, w), dtype=bool)
        
    all_masks_np = np.concatenate(total_masks, axis=0)
    # 画像全体でのOR演算 (いずれかのBoxでマスクならTrue)
    combined_mask = np.any(all_masks_np, axis=0)
    
    return combined_mask