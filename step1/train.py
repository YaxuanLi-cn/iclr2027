import argparse
import json
import math
import os
import re
import time
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
from torch.utils.data import DataLoader, Dataset

# 用于监控模型性能的工具函数
def count_parameters(model):
    """计算模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def get_gpu_memory_usage(device):
    """获取 GPU 显存使用情况（MB）"""
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device) / 1024 / 1024
        reserved = torch.cuda.memory_reserved(device) / 1024 / 1024
        return allocated, reserved
    return 0, 0

def print_model_info(model, device):
    """打印模型信息"""
    total_params, trainable_params = count_parameters(model)
    allocated, reserved = get_gpu_memory_usage(device)
    
    print("\n" + "="*60)
    print("MODEL INFORMATION")
    print("="*60)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"GPU Memory Allocated: {allocated:.2f} MB")
    print(f"GPU Memory Reserved: {reserved:.2f} MB")
    print("="*60 + "\n")

def dist_loss(pred_logd, target_logd):
    # L_dist = (d_hat - sign(d)*log(1 + |d|/gamma))^2, Eq.(3)
    return ((pred_logd - target_logd) ** 2).mean()

def rot_loss(pred_sc, target_sc):
    # L_rot = (s_hat - sin)^2 + (c_hat - cos)^2, Eq.(4)
    return ((pred_sc - target_sc) ** 2).sum(dim=-1).mean()

def range_to_target(d, gamma):
    # Signed logarithmic parameterization of the (signed) distance, Eq.(3):
    #   t = sign(d) * log(1 + |d|/gamma)
    # The signed form is required because d is signed (range in [-132, 132]);
    # it compresses the dynamic range while preserving sign and fine short-range
    # resolution, and reduces to log(1 + d/gamma) when d >= 0.
    return torch.sign(d) * torch.log1p(d.abs() / gamma)

def target_to_range(t, gamma):
    # Inverse of range_to_target: d = sign(t) * gamma * (exp(|t|) - 1).
    return torch.sign(t) * (torch.expm1(t.abs()) * gamma)

def build_displacement_field(x_src, y_src, dx, dy, w, H, W, sigma, eps=1e-6):
    """Diffuse sparse confidence-weighted displacements into a dense field (Eq.1).

    Splatting the weighted displacements onto a grid and applying a separable
    Gaussian filter to both numerator and denominator is equivalent to the
    Gaussian-kernel weighted average with local normalization alpha(p): the
    kernel normalization constant cancels in the ratio. In poorly matched
    regions the denominator tends to zero, so D(p) shrinks towards zero.
    """
    num_x = np.zeros((H, W), dtype=np.float32)
    num_y = np.zeros((H, W), dtype=np.float32)
    den = np.zeros((H, W), dtype=np.float32)

    if x_src.size > 0:
        xi = np.clip(np.round(x_src), 0, W - 1).astype(np.int64)
        yi = np.clip(np.round(y_src), 0, H - 1).astype(np.int64)
        np.add.at(num_x, (yi, xi), w * dx)
        np.add.at(num_y, (yi, xi), w * dy)
        np.add.at(den, (yi, xi), w)

        num_x = gaussian_filter(num_x, sigma=sigma, mode='constant')
        num_y = gaussian_filter(num_y, sigma=sigma, mode='constant')
        den = gaussian_filter(den, sigma=sigma, mode='constant')

    Dx = num_x / (den + eps)
    Dy = num_y / (den + eps)
    return Dx, Dy

def wrapped_range_error(pred_range, target_range):

    pred_range = pred_range.float()
    target_range = target_range.float()

    #print(pred_range, target_range)
    diff = pred_range - target_range

    mse = (diff ** 2).mean().item() 
    mae = diff.abs().mean().item()   
    return mae, mse

def wrapped_angle_error_deg(pred_xy, target_vec):

    p = F.normalize(pred_xy, dim=-1)
    t = F.normalize(target_vec, dim=-1)

    cos_d = (p * t).sum(dim=-1).clamp(-1.0, 1.0)
    sin_d = p[:, 0] * t[:, 1] - p[:, 1] * t[:, 0]
    delta_rad = torch.atan2(sin_d, cos_d)          
    delta_deg = torch.rad2deg(delta_rad)             

    mae_deg = delta_deg.abs().mean()
    mse_deg = (delta_deg ** 2).mean()

    pred_rad = torch.atan2(p[:, 1], p[:, 0])
    pred_deg = torch.rad2deg(pred_rad)
    true_rad = torch.atan2(t[:, 1], t[:, 0])
    true_deg = torch.rad2deg(true_rad)

    return mae_deg, mse_deg, pred_deg, true_deg


min_test_mae_seen = 1000000
min_test_mae_unseen = 1000000

parser = argparse.ArgumentParser(description='')
parser.add_argument('--batch_size', default=256, type=int)
parser.add_argument('--num_workers', default=2021, type=int)
parser.add_argument('--seed', default=32, type=int)
parser.add_argument('--print_freq', default=10, type=int)
parser.add_argument('--lr', '--learning-rate', default=1e-4, type=float, help='peak AdamW lr for the pretrained backbone')
parser.add_argument('--lr_regressor', default=1e-3, type=float, help='peak AdamW lr for the new patch-embed channels and regression head')
parser.add_argument('--momentum', default=0.9, type=float)
parser.add_argument('--wd', default=0.05, type=float, dest='weight_decay')
parser.add_argument('--epochs', default=4, type=int)
parser.add_argument('--head_hidden', default=512, type=int, help='hidden width of the MLP regression head')
parser.add_argument('--dropout', default=0.1, type=float, help='dropout in the MLP regression head')
parser.add_argument('--warmup_ratio', default=0.03, type=float, help='fraction of total steps used for linear warmup')
parser.add_argument('--amp', action='store_true', default=True, help='use mixed-precision training')
parser.add_argument('--model_path', default='../models/dino_resnet', type=str, help='path to dino_resnet pretrained model')
parser.add_argument('--train_image_dir', default='../pairUAV/tours', type=str, help='path to shared tours images dir')
parser.add_argument('--train_json_dir', default='../pairUAV/train', type=str, help='path to train json dir')
parser.add_argument('--test_image_dir', default='../pairUAV/tours', type=str, help='path to shared tours images dir')
parser.add_argument('--test_json_dir', default='../pairUAV/test', type=str, help='path to test json dir')
parser.add_argument('--match_dir', default='./matches_data', type=str, help='path to shared SuperGlue matches dir (train & test share tours images)')
parser.add_argument('--sample_n', default=20, type=int, help='number of samples written to the per-epoch step1 sample json')
parser.add_argument('--conf_thresh', default=0.3, type=float, help='SuperGlue confidence threshold tau')
parser.add_argument('--gauss_sigma', default=3.0, type=float, help='Gaussian kernel bandwidth sigma (Eq.1)')
parser.add_argument('--disp_scale', default=1.0, type=float, help='displacement scale lambda in Eq.(2)')
parser.add_argument('--dist_gamma', default=20.0, type=float, help='distance scale gamma in Eq.(3)')
parser.add_argument('--rot_weight', default=1.0, type=float, help='rotation loss weight lambda in Eq.(5)')
parser.add_argument('--save_dir', default='./checkpoints', type=str, help='directory to save model weights')
parser.add_argument('--quick_eval_freq', default=100, type=int, help='run a quick test every N training iters (<=0 disables)')
parser.add_argument('--quick_eval_n', default=1000, type=int, help='number of (first) test samples used for the quick test')
parser.add_argument('--curve_path', default='./training_curves.png', type=str, help='path to save the live loss / quick-test curve figure')
parser.add_argument('--history_path', default='./quick_eval_history.json', type=str, help='path to save the recorded quick-test history')

class TourFrameDataset(Dataset):
    def __init__(self, image_dir, json_dir, match_dir, model_path='/root/dreamNav/models/dino_resnet', has_gt=True, force_image_ext=None,
                 conf_thresh=0.2, gauss_sigma=3.0, disp_scale=1.0):
        super().__init__()
        from torchvision import transforms
        from transformers import AutoImageProcessor
        # Reuse the pretrained processor's normalization statistics but force a
        # plain 224x224 resize (no center crop) so the RGB channels stay aligned
        # with the 224x224 SuperGlue displacement field for any backbone.
        _proc = AutoImageProcessor.from_pretrained(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(_proc.image_mean), std=list(_proc.image_std)),
        ])
        self.image_dir = image_dir
        self.match_dir = match_dir
        self.has_gt = has_gt
        self.force_image_ext = force_image_ext
        self.sx, self.sy = 224.0 / 640.0, 224.0 / 480.0
        self.conf_thresh = conf_thresh
        self.gauss_sigma = gauss_sigma
        self.disp_scale = disp_scale

        self.json_paths = []
        for name in os.listdir(json_dir):
            sub_path = os.path.join(json_dir, name)
            if os.path.isdir(sub_path):
                for f in os.listdir(sub_path):
                    if f.endswith('.json'):
                        self.json_paths.append(os.path.join(sub_path, f))
            elif name.endswith('.json'):
                self.json_paths.append(sub_path)

        self.json_paths.sort(key=self._json_path_sort_key)

    @staticmethod
    def _extract_int(value):
        m = re.search(r'\d+', str(value))
        if m:
            return int(m.group())
        return float('inf')

    @classmethod
    def _json_path_sort_key(cls, json_path):
        p = Path(json_path)
        group_name = p.parent.name
        json_name = p.stem
        return (cls._extract_int(group_name), group_name, cls._extract_int(json_name), json_name)

    def _resolve_image_path(self, image_rel_path):
        candidates = []
        image_rel_path = str(image_rel_path)
        image_name = Path(image_rel_path).name
        image_stem = Path(image_name).stem

        candidates.append(os.path.join(self.image_dir, image_rel_path))
        candidates.append(os.path.join(self.image_dir, image_name))
        if self.force_image_ext:
            candidates.append(os.path.join(self.image_dir, image_stem + self.force_image_ext))

        for c in candidates:
            if os.path.exists(c):
                return c
        raise FileNotFoundError(f"Image not found for {image_rel_path}, tried: {candidates}")

    def __len__(self):
        return len(self.json_paths)

    def __getitem__(self, i):
        json_path = self.json_paths[i]
        p = Path(json_path)
        json_id = p.parent.name

        # 读 JSON
        with open(json_path, "rb") as f:
            data = json.load(f)

        a_path = self._resolve_image_path(data["image_a"])
        b_path = self._resolve_image_path(data["image_b"])
        a_name = Path(a_path).stem
        b_name = Path(b_path).stem

        if self.has_gt:
            npz_candidates = [
                os.path.join(self.match_dir, json_id, f"{a_name}_{b_name}_matches.npz"),
            ]
        else:
            npz_candidates = [
                os.path.join(self.match_dir, a_name, f"{b_name}.npz"),
                os.path.join(self.match_dir, a_name, f"{b_name}_matches.npz"),
                os.path.join(self.match_dir, a_name, f"{a_name}_{b_name}_matches.npz"),
            ]

        npz_path = None
        for c in npz_candidates:
            if os.path.exists(c):
                npz_path = c
                break
        if npz_path is None:
            raise FileNotFoundError(f"Match npz not found, tried: {npz_candidates}")

        with np.load(npz_path, allow_pickle=False) as z:
            k0 = z["keypoints0"]          # [N,2], (x,y) in source S
            k1 = z["keypoints1"]          # [M,2], (x,y) in target G
            m  = z["matches"]             # [N], target index, <0 means invalid
            conf = z["match_confidence"]  # [N], SuperGlue confidence in [0,1]

        # Keep valid matches whose confidence exceeds threshold tau
        valid = (m >= 0) & (m < len(k1)) & (conf >= self.conf_thresh)
        src = k0[valid]                     # [K,2]
        dst = k1[m[valid]]                  # [K,2]
        w = conf[valid].astype(np.float32)  # [K], weights w_i

        # Scale pixel coordinates onto the 224x224 grid
        x_src = src[:, 0] * self.sx
        y_src = src[:, 1] * self.sy
        x_dst = dst[:, 0] * self.sx
        y_dst = dst[:, 1] * self.sy

        # Displacement Delta_u = u^G - u^S
        dx = (x_dst - x_src).astype(np.float32)
        dy = (y_dst - y_src).astype(np.float32)

        # Dense displacement field via Gaussian diffusion + local normalization (Eq.1)
        Dx, Dy = build_displacement_field(x_src, y_src, dx, dy, w, 224, 224, self.gauss_sigma)

        # Normalize by image size H x W and scale by lambda (Eq.2)
        Dx = (self.disp_scale * Dx / 224.0).astype(np.float32)
        Dy = (self.disp_scale * Dy / 224.0).astype(np.float32)
        disp_field = np.stack([Dx, Dy], axis=0)  # (2,224,224)
        disp_tensor = torch.from_numpy(disp_field)

        # Source image resized to 224x224 and normalized with the backbone stats.
        with Image.open(a_path) as im:
            im = im.convert("RGB")
            img_t = self.transform(im)

        # Dual-cue representation X in R^{5 x H x W}
        final_input = torch.cat((img_t, disp_tensor), dim=0)  # (3+2,224,224)

        if not self.has_gt:
            return final_input, json_path

        theta_deg = float(data["heading_num"])
        theta_rad = math.radians(theta_deg)

        label_vec = torch.tensor([math.cos(theta_rad), math.sin(theta_rad)], dtype=torch.float32)
        label_deg = torch.tensor(theta_deg, dtype=torch.float32)

        range_num = float(data['range_num'])

        return final_input, label_vec, label_deg, json_path, range_num

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import requests

class OurModel(nn.Module):
    """Backbone-agnostic ViT / DINOv2 encoder over the 5-channel dual-cue input
    X, with an MLP action-regression head predicting (cos, sin, d_hat)."""
    def __init__(self, model_path='facebook/dinov2-base', pretrained=True,
                 head_hidden=512, dropout=0.1, grad_checkpointing=True):
        super(OurModel, self).__init__()

        # AutoModel supports both ViTModel and Dinov2Model. Both expose the same
        # embeddings.patch_embeddings.projection Conv2d and a CLS token at index 0.
        self.backbone = AutoModel.from_pretrained(model_path)

        # DINOv2 (patch14 -> 257 tokens @224) has heavier attention activations
        # than ViT (patch16 -> 197 tokens). Gradient checkpointing keeps the
        # batch size high while fitting a single 32GB GPU.
        if grad_checkpointing:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})

        # Adapt the patch embedding to accept the 5-channel dual-cue input.
        # The patch-embed Conv2d lives in different places across backbones:
        #   ViT / DINOv2 -> embeddings.patch_embeddings.projection
        #   DINOv3       -> embeddings.patch_embeddings (the Conv2d itself)
        # Locate the first Conv2d under embeddings and replace it in place.
        embeddings = self.backbone.embeddings
        parent, attr_name, old_proj = None, None, None
        for name, mod in embeddings.named_modules():
            if isinstance(mod, nn.Conv2d):
                obj = embeddings
                parts = name.split('.')
                for p in parts[:-1]:
                    obj = getattr(obj, p)
                parent, attr_name, old_proj = obj, parts[-1], mod
                break
        if old_proj is None:
            raise RuntimeError('Could not locate patch-embedding Conv2d in backbone')

        new_proj = nn.Conv2d(5, old_proj.out_channels,
                             kernel_size=old_proj.kernel_size,
                             stride=old_proj.stride,
                             padding=old_proj.padding,
                             bias=old_proj.bias is not None)
        with torch.no_grad():
            new_proj.weight[:, :3].copy_(old_proj.weight)
            new_proj.weight[:, 3:].zero_()
            if old_proj.bias is not None:
                new_proj.bias.copy_(old_proj.bias)
        setattr(parent, attr_name, new_proj)
        self.patch_proj = new_proj  # exposed for optimizer param grouping

        # Some backbones validate the channel count against these attributes.
        for m in [embeddings, getattr(embeddings, 'patch_embeddings', None)]:
            if m is not None and hasattr(m, 'num_channels'):
                m.num_channels = 5
        self.backbone.config.num_channels = 5

        hidden = self.backbone.config.hidden_size
        # MLP action-regression head: outputs (cos, sin, d_hat)
        self.head = nn.Sequential(
            nn.Linear(hidden, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 3),
        )

    def forward(self, images_a):
        hidden_states = self.backbone(pixel_values=images_a).last_hidden_state
        cls_token = hidden_states[:, 0]
        output = self.head(cls_token)
        return output 


def main():

    open("output.log", "w").close()
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print('Loading model...', flush=True)
    model = OurModel(model_path=args.model_path, head_hidden=args.head_hidden, dropout=args.dropout)
    model.to(device)
    model = torch.nn.DataParallel(model)
    print(f'Model loaded, using {torch.cuda.device_count()} GPUs', flush=True)
    
    # 打印模型信息
    print_model_info(model, device)

    print('Loading datasets...', flush=True)
    train_dataset = TourFrameDataset(
        args.train_image_dir,
        args.train_json_dir,
        args.match_dir,
        model_path=args.model_path,
        has_gt=True,
        force_image_ext=None,
        conf_thresh=args.conf_thresh,
        gauss_sigma=args.gauss_sigma,
        disp_scale=args.disp_scale,
    )
    test_dataset = TourFrameDataset(
        args.test_image_dir,
        args.test_json_dir,
        args.match_dir,
        model_path=args.model_path,
        has_gt=True,
        force_image_ext=None,
        conf_thresh=args.conf_thresh,
        gauss_sigma=args.gauss_sigma,
        disp_scale=args.disp_scale,
    )
    print('Datasets loaded', flush=True)

    num_workers = min(args.num_workers, os.cpu_count() or 1)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=True,
                                  persistent_workers=True, prefetch_factor=2)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=num_workers, pin_memory=True,
                                 persistent_workers=True, prefetch_factor=2)

    # Fixed subset (first quick_eval_n samples) reused for periodic quick tests.
    quick_loader = None
    if args.quick_eval_freq > 0 and args.quick_eval_n > 0:
        quick_n = min(args.quick_eval_n, len(test_dataset))
        quick_subset = torch.utils.data.Subset(test_dataset, list(range(quick_n)))
        quick_workers = min(num_workers, 4)
        quick_loader = DataLoader(quick_subset, batch_size=args.batch_size, shuffle=False,
                                  num_workers=quick_workers, pin_memory=True,
                                  persistent_workers=(quick_workers > 0), prefetch_factor=2)
        print(f'Quick test enabled: every {args.quick_eval_freq} iters on first {quick_n} test samples', flush=True)

    # Live-recorded training/quick-test history for curve plotting.
    history = {
        'iter': [], 'train_loss': [],
        'q_iter': [], 'q_loss': [], 'q_angle_mae': [], 'q_range_mae': [], 'q_sr': [],
    }

    # The modified patch-embedding (new 5-channel projection) and the MLP head
    # are freshly initialized and trained at a higher LR; the pretrained
    # transformer body is fine-tuned at a lower LR with AdamW.
    proj_params = list(model.module.patch_proj.parameters())
    proj_ids = {id(p) for p in proj_params}
    backbone_params = [p for p in model.module.backbone.parameters() if id(p) not in proj_ids]
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.lr},
        {'params': proj_params, 'lr': args.lr_regressor},
        {'params': model.module.head.parameters(), 'lr': args.lr_regressor}
    ], betas=(0.9, 0.999), weight_decay=args.weight_decay)

    total_steps = len(train_dataloader) * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    print(f'Total steps: {total_steps}, warmup steps: {warmup_steps}, AMP: {args.amp}', flush=True)

    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        train(train_dataloader, model, optimizer, scheduler, scaler, epoch, device, args,
              quick_loader=quick_loader, history=history)

        ckpt = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'args': vars(args),
        }
        ckpt_path = os.path.join(args.save_dir, f'model_epoch{epoch}.pth')
        torch.save(ckpt, ckpt_path)
        print(f'Saved checkpoint to {ckpt_path}', flush=True)

        # Inference + test on the (now labeled) test set after every epoch.
        validate(test_dataloader, model, args, device, epoch, tag='seen')

    final_path = os.path.join(args.save_dir, 'model_final.pth')
    torch.save({'model_state_dict': model.module.state_dict(), 'args': vars(args)}, final_path)
    print(f'Saved final weights to {final_path}', flush=True)

    
def quick_validate(quick_loader, model, args, device):
    """Lightweight test on the fixed first-N subset: mean dir loss, angle MAE
    (deg), range MAE, and success rate (endpoint distance < 10m)."""
    model.eval()
    n = 0
    sum_loss = sum_ang = sum_rng = 0.0
    success = 0
    with torch.no_grad():
        for image_a, label_vec, label_deg, _, label_range in quick_loader:
            image_a = image_a.to(device, non_blocking=True)
            label_vec = label_vec.to(device, non_blocking=True)
            label_range = label_range.to(device, non_blocking=True).float()

            output = model(image_a)
            bs = image_a.size(0)

            loss_dir = rot_loss(output[:, :2], label_vec)
            mae_deg, _, _, _ = wrapped_angle_error_deg(output[:, :2], label_vec)
            pred_range = target_to_range(output[:, 2], args.dist_gamma)
            mae_rag, _ = wrapped_range_error(pred_range, label_range)

            pred_rad = torch.atan2(output[:, 1], output[:, 0])
            true_rad = torch.atan2(label_vec[:, 1], label_vec[:, 0])
            pred_x = pred_range * torch.cos(pred_rad)
            pred_y = pred_range * torch.sin(pred_rad)
            true_x = label_range * torch.cos(true_rad)
            true_y = label_range * torch.sin(true_rad)
            endpoint_dist = torch.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)
            success += (endpoint_dist < 10.0).sum().item()

            sum_loss += float(loss_dir.item()) * bs
            sum_ang += float(mae_deg.item()) * bs
            sum_rng += float(mae_rag) * bs
            n += bs

    n = max(1, n)
    return {
        'loss': sum_loss / n,
        'angle_mae': sum_ang / n,
        'range_mae': sum_rng / n,
        'sr': success / n,
    }


def plot_training_curves(history, out_path, quick_eval_n):
    """Render the live training-loss curve and the quick-test metric curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    if history['iter']:
        ax.plot(history['iter'], history['train_loss'], color='tab:blue', linewidth=1.0, label='train loss')
    ax.set_xlabel('iteration')
    ax.set_ylabel('loss')
    ax.set_title('Training Loss')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

    ax2 = axes[1]
    if history['q_iter']:
        ax2.plot(history['q_iter'], history['q_angle_mae'], marker='o', color='tab:red', label='angle MAE (deg)')
        ax2.plot(history['q_iter'], history['q_range_mae'], marker='s', color='tab:orange', label='range MAE')
        ax2.set_xlabel('iteration')
        ax2.set_ylabel('MAE')
        ax2b = ax2.twinx()
        ax2b.plot(history['q_iter'], [s * 100 for s in history['q_sr']],
                  marker='^', linestyle='--', color='tab:green', label='SR (%)')
        ax2b.set_ylabel('success rate (%)')
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='best')
    ax2.set_title(f'Quick Test (first {quick_eval_n} samples)')
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def train(train_loader, model, optimizer, scheduler, scaler, epoch, device, args,
          quick_loader=None, history=None):
    
    use_accel = True
    batch_time = AverageMeter('Time', use_accel, ':6.3f', Summary.NONE)
    data_time = AverageMeter('Data', use_accel, ':6.3f', Summary.NONE)
    losses_dir = AverageMeter('Loss_dir', use_accel, ':.4e', Summary.NONE)  
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses_dir],
        prefix="Epoch: [{}]".format(epoch))

    end = time.time()
    epoch_start_time = time.time()
    steps_per_epoch = len(train_loader)

    for i, (image_a, label_vec, label_deg, _, label_range) in enumerate(train_loader):
        model.train()
        data_time.update(time.time() - end)

        image_a = image_a.to(device, non_blocking=True)
        label_vec = label_vec.to(device, non_blocking=True)  
        label_range = label_range.to(device, non_blocking=True).float()

        with torch.cuda.amp.autocast(enabled=args.amp):
            output = model(image_a)
            target_logd = range_to_target(label_range, args.dist_gamma)
            rot_lossnum = rot_loss(output[:, :2], label_vec)
            d_lossnum = dist_loss(output[:, 2], target_logd)
            # L_total = L_dist + lambda * L_rot, Eq.(5)
            loss = d_lossnum + args.rot_weight * rot_lossnum

        losses_dir.update(loss.item(), image_a.size(0))
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        batch_time.update(time.time() - end)
        end = time.time()

        global_step = epoch * steps_per_epoch + i + 1

        # Record per-iter training loss for the live loss curve.
        if history is not None:
            history['iter'].append(global_step)
            history['train_loss'].append(float(loss.item()))

        if i % args.print_freq == 0:
            progress.display(i + 1)

        # Periodic quick test on the fixed first-N test subset.
        if (quick_loader is not None and args.quick_eval_freq > 0
                and global_step % args.quick_eval_freq == 0):
            q = quick_validate(quick_loader, model, args, device)
            print(f'[QuickTest][ep{epoch} it{global_step}] '
                  f'loss:{q["loss"]:.4f}  ANGLE mae:{q["angle_mae"]:.2f}  '
                  f'RANGE mae:{q["range_mae"]:.2f}  SR:{q["sr"] * 100:.2f}%', flush=True)
            with open('output.log', 'a') as outf:
                outf.write(f'[QuickTest][ep{epoch} it{global_step}] loss:{q["loss"]:.4f} '
                           f'angle_mae:{q["angle_mae"]:.4f} range_mae:{q["range_mae"]:.4f} '
                           f'sr:{q["sr"] * 100:.2f}%\n')
                outf.flush()
            if history is not None:
                history['q_iter'].append(global_step)
                history['q_loss'].append(q['loss'])
                history['q_angle_mae'].append(q['angle_mae'])
                history['q_range_mae'].append(q['range_mae'])
                history['q_sr'].append(q['sr'])
                with open(args.history_path, 'w') as hf:
                    json.dump(history, hf)
                plot_training_curves(history, args.curve_path, args.quick_eval_n)
            model.train()

    epoch_time = time.time() - epoch_start_time
    print(f'\n===== Epoch {epoch} Finished (Time: {epoch_time:.2f}s) =====')
    with open('output.log', 'a') as outf:
        outf.write(f'\n===== Epoch {epoch} Summary =====\n')
        outf.write(f'Train epoch finished in {epoch_time:.2f}s\n')
        outf.write(f'=====================================\n\n')
        outf.flush()
    
    return 

def get_scheduler(optimizer, warmup_steps, total_steps):
    # Per-step linear warmup followed by cosine decay to zero.
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def validate(val_loader, model, args, device, epoch, tag='seen'):
    """Full inference + test pass over the labeled test set.

    Prints ANGLE/RANGE MAE/MSE and success rate, tracks the best MAE, and
    dumps predictions in the step1_<tag>_sample<N>.json format
    (pred_deg_num / true_deg_num / pred_rag_num / true_rag_num / json_path).
    """
    global min_test_mae_seen
    global min_test_mae_unseen

    use_accel = True
    now_deg_preds = []
    now_deg_trues = []
    now_rag_preds = []
    now_rag_trues = []

    now_jsons = []
    
    success_count = 0
    total_count = 0

    batch_time = AverageMeter('Time', use_accel, ':6.3f', Summary.NONE)
    losses_mse_deg = AverageMeter('MSE_deg', use_accel, ':.4e', Summary.NONE)
    losses_mae_deg = AverageMeter('MAE_deg', use_accel, ':.4e', Summary.NONE)
    losses_mse_rag = AverageMeter('MSE_rag', use_accel, ':.4e', Summary.NONE)
    losses_mae_rag = AverageMeter('MAE_rag', use_accel, ':.4e', Summary.NONE)
    losses_dir = AverageMeter('Loss_dir', use_accel, ':.4e', Summary.NONE)  
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses_dir, losses_mse_deg, losses_mae_deg, losses_mse_rag, losses_mae_rag],
        prefix='Test: ')

    model.eval()
    total_samples = 0
    inference_start_time = time.time()
    
    with torch.no_grad():
        end = time.time()
        for i, (image_a, label_vec, label_deg, json_paths, label_range) in enumerate(val_loader):
            image_a = image_a.to(device, non_blocking=True)
            label_vec = label_vec.to(device, non_blocking=True) 
            label_deg = label_deg.to(device, non_blocking=True) 
            label_range = label_range.to(device, non_blocking=True).float()

            output = model(image_a)  
            total_samples += image_a.size(0)

            loss_dir = rot_loss(output[:, :2], label_vec)
            mae_deg, mse_deg, pred_deg, true_deg = wrapped_angle_error_deg(output[:, :2], label_vec)

            pred_range = target_to_range(output[:, 2], args.dist_gamma)
            mae_rag, mse_rag = wrapped_range_error(pred_range, label_range)

            # 计算成功率：预测终点与真实终点距离 < 10m
            pred_rad = torch.atan2(output[:, 1], output[:, 0])
            true_rad = torch.atan2(label_vec[:, 1], label_vec[:, 0])
            pred_x = pred_range * torch.cos(pred_rad)
            pred_y = pred_range * torch.sin(pred_rad)
            true_x = label_range * torch.cos(true_rad)
            true_y = label_range * torch.sin(true_rad)
            endpoint_dist = torch.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)
            success_count += (endpoint_dist < 10.0).sum().item()
            total_count += image_a.size(0)

            losses_dir.update(loss_dir.item(), image_a.size(0))
            losses_mse_deg.update(mse_deg.item(), image_a.size(0))
            losses_mae_deg.update(mae_deg.item(), image_a.size(0))
            losses_mse_rag.update(mse_rag, image_a.size(0))
            losses_mae_rag.update(mae_rag, image_a.size(0))

            now_deg_preds.extend(pred_deg.detach().cpu().tolist())
            now_deg_trues.extend(true_deg.detach().cpu().tolist())
            now_rag_preds.extend(pred_range.detach().cpu().tolist())
            now_rag_trues.extend(label_range.detach().cpu().tolist())

            now_jsons.extend(list(json_paths))

            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i + 1)

    # 计算推理速度
    inference_time = time.time() - inference_start_time
    throughput = total_samples / inference_time if inference_time > 0 else 0

    success_rate = success_count / total_count if total_count > 0 else 0.0
    now_loss_all = losses_mae_deg.avg + losses_mae_rag.avg

    if tag == "seen":
        is_best = now_loss_all < min_test_mae_seen
        if is_best:
            min_test_mae_seen = now_loss_all
    else:
        is_best = now_loss_all < min_test_mae_unseen
        if is_best:
            min_test_mae_unseen = now_loss_all

    print(f'\n===== Epoch {epoch} Test ({tag}) ===== '
          f'ANGLE: mse:{losses_mse_deg.avg:.2f} | mae:{losses_mae_deg.avg:.2f}  '
          f'RANGE: mse:{losses_mse_rag.avg:.2f} | mae:{losses_mae_rag.avg:.2f}  '
          f'SR:{success_rate * 100:.2f}%  '
          f'Throughput:{throughput:.2f} samples/s{" [BEST]" if is_best else ""}', flush=True)
    with open('output.log', 'a') as outf:
        outf.write(f'[Epoch {epoch}][Test {tag}] ANGLE mse:{losses_mse_deg.avg:.4f} mae:{losses_mae_deg.avg:.4f} '
                   f'RANGE mse:{losses_mse_rag.avg:.4f} mae:{losses_mae_rag.avg:.4f} SR:{success_rate * 100:.2f}%\n')
        outf.flush()

    dump_step1_json(now_deg_preds, now_deg_trues, now_rag_preds, now_rag_trues, now_jsons,
                    tag=tag, epoch=epoch, sample_n=args.sample_n)

    return losses_mse_deg.avg, losses_mae_deg.avg, losses_mse_rag.avg, losses_mae_rag.avg, success_rate


def dump_step1_json(pred_deg, true_deg, pred_rag, true_rag, json_paths, tag, epoch, sample_n):
    """Write predictions in the step1_<tag>_sample<N>.json format.

    Produces a full dump (step1_<tag>_epoch<E>.json) plus a randomly sampled
    subset of size sample_n (step1_<tag>R<E+1>_sample<N>.json), matching the
    layout of step1_seenR1_sample20.json.
    """
    full = {
        'pred_deg_num': pred_deg,
        'true_deg_num': true_deg,
        'pred_rag_num': pred_rag,
        'true_rag_num': true_rag,
        'json_path': list(json_paths),
    }
    with open(f'step1_{tag}_epoch{epoch}.json', 'w') as f:
        json.dump(full, f)

    total = len(pred_deg)
    n = min(sample_n, total)
    idx = sorted(np.random.choice(total, size=n, replace=False).tolist()) if total > 0 else []
    sample = {
        'pred_deg_num': [pred_deg[k] for k in idx],
        'true_deg_num': [true_deg[k] for k in idx],
        'pred_rag_num': [pred_rag[k] for k in idx],
        'true_rag_num': [true_rag[k] for k in idx],
        'json_path': [json_paths[k] for k in idx],
    }
    with open(f'step1_{tag}R{epoch + 1}_sample{n}.json', 'w') as f:
        json.dump(sample, f, indent=2)

class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, use_accel, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.use_accel = use_accel
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):    
        if self.use_accel:
            device = torch.accelerator.current_accelerator()
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)
        
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        
    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


if __name__ == '__main__':
    main()