import torch
import torchvision
from PIL import Image
import groundingdino.datasets.transforms as T
from groundingdino.util.inference import predict
from .utils import box_cxcywh_to_xyxy

def get_dino_boxes_on_crop(gdino_model, crop_img_rgb, prompt, box_thresh, text_thresh, device):
    h, w = crop_img_rgb.shape[:2]
    if h == 0 or w == 0:
        return None, None, None

    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    pil_img = Image.fromarray(crop_img_rgb) 
    img_tensor, _ = transform(pil_img, None)
    img_tensor = img_tensor.to(device)

    boxes, logits, phrases = predict(
        model=gdino_model,
        image=img_tensor,
        caption=prompt,
        box_threshold=box_thresh,
        text_threshold=text_thresh,
        device=device,
        remove_combined=True
    )

    if len(boxes) == 0:
        return None, None, None

    # Norm -> Pixel Local
    boxes_cxcywh = boxes.to(device)
    boxes_xyxy_norm = box_cxcywh_to_xyxy(boxes_cxcywh)
    scale = torch.Tensor([w, h, w, h]).to(device)
    boxes_xyxy_pixel = boxes_xyxy_norm * scale

    return boxes_xyxy_pixel, logits.to(device), phrases

def detect_boxes_tiled(gdino_model, full_img_rgb, prompt, box_thresh, text_thresh, config):
    """
    タイリングしてDINOを実行し、Global NMS後のBoxを返す。
    Config辞書を受け取る設計に変更。
    """
    device = config["device"]
    full_h, full_w = full_img_rgb.shape[:2]
    
    TILE_SIZE = config["tile_size"]
    OVERLAP = config["overlap"]
    stride = TILE_SIZE - OVERLAP
    
    global_boxes_list = []
    global_logits_list = []
    global_phrases_list = []

    # タイリングループ
    for y in range(0, full_h, stride):
        for x in range(0, full_w, stride):
            x_end = min(x + TILE_SIZE, full_w)
            y_end = min(y + TILE_SIZE, full_h)
            
            crop_img = full_img_rgb[y:y_end, x:x_end]
            
            local_boxes, local_logits, local_phrases = get_dino_boxes_on_crop(
                gdino_model, crop_img, prompt, box_thresh, text_thresh, device
            )
            
            if local_boxes is not None:
                offset = torch.Tensor([x, y, x, y]).to(device)
                global_boxes = local_boxes + offset
                
                global_boxes_list.append(global_boxes)
                global_logits_list.append(local_logits)
                global_phrases_list.extend(local_phrases)

    if not global_boxes_list:
        return None, None, None

    all_boxes = torch.cat(global_boxes_list, dim=0).to(device)
    all_logits = torch.cat(global_logits_list, dim=0).to(device)
    
    # Global NMS
    iou_thresh = config.get("iou_threshold", 0.5)
    keep_indices = torchvision.ops.nms(all_boxes, all_logits, iou_thresh)
    
    final_boxes = all_boxes[keep_indices]
    final_logits = all_logits[keep_indices]
    final_phrases = [global_phrases_list[i] for i in keep_indices.cpu().numpy()]
    
    return final_boxes, final_logits, final_phrases