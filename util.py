#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: util
@Time: 4/5/19 3:47 PM
"""

import numpy as np
import torch
import torch.nn.functional as F
def focal_dice_loss(pred, gold, smoothing=False, gamma=2.0, eps=0.1, lambda_dice=0.1):
    """
    多类语义分割用的 Focal + Dice 组合损失（稳定版）

    参数：
        pred: [N, C] 的 logits（未 softmax）
        gold: [N] 的标签（long）
        smoothing: 是否对 Focal 部分做 label smoothing
        gamma: Focal Loss 的 γ，常用 1.5~2.0
        eps: label smoothing 平滑系数
        lambda_dice: Dice loss 权重，范围建议 0.3~0.7

    返回：
        标量 total_loss
    """
    # 展平标签
    gold = gold.contiguous().view(-1).long()      # [N]
    num_classes = pred.size(1)                    # C

    # ============ 1. 计算稳定的类权重 alpha ============
    with torch.no_grad():
        counts = torch.bincount(gold, minlength=num_classes).float()  # [C]
        counts = counts + 1e-6     # 防止 0

        freq = counts / counts.sum()               # 频率
        freq = torch.clamp(freq, min=1e-6)         # 再保险

        # 用 1/sqrt(freq) 做平滑反比权重
        alpha = 1.0 / torch.sqrt(freq)            # [C]

        # 归一化，让平均权重约为 1
        alpha = alpha / alpha.mean()

        # 非常关键：限制权重范围，防止爆炸
        alpha = torch.clamp(alpha, min=0.5, max=2.0)

    # ============ 2. Focal Loss 部分 ============
    log_probs = F.log_softmax(pred, dim=1)        # [N, C]

    if smoothing:
        # label smoothing 的 one-hot
        with torch.no_grad():
            one_hot = torch.zeros_like(pred).scatter_(1, gold.unsqueeze(1), 1.0)  # [N, C]
            one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (num_classes - 1)
        log_pt = (one_hot * log_probs).sum(dim=1)  # [N]
    else:
        log_pt = log_probs.gather(1, gold.unsqueeze(1)).squeeze(1)  # [N]

    pt = log_pt.exp()                              # 概率 pt ∈ (0,1]
    focal_weight = (1.0 - pt) ** gamma             # [N]
    alpha_t = alpha[gold]                          # [N]

    focal_loss = - alpha_t * focal_weight * log_pt # [N]
    focal_loss = focal_loss.mean()

    # ============ 3. Dice Loss 部分 ============
    probs = log_probs.exp()                        # softmax 概率 [N, C]
    target_one_hot = F.one_hot(gold, num_classes).float()  # [N, C]

    # 按类别求 Dice
    dims = (0,)  # 只对 batch 维求和
    intersection = (probs * target_one_hot).sum(dim=dims)          # [C]
    cardinality  = probs.sum(dim=dims) + target_one_hot.sum(dim=dims)  # [C]

    dice_per_class = (2.0 * intersection + 1e-6) / (cardinality + 1e-6)  # [C]
    dice_loss = 1.0 - dice_per_class.mean()

    # ============ 4. 总损失：Focal + Dice ============
    total_loss = (1.0 - lambda_dice) * focal_loss + lambda_dice * dice_loss

    return total_loss
def cal_loss_focal_dice(logits, target, num_classes=4,
                        gamma=2.0, alpha=None , lam=0.01, eps=1e-6):
    """
    logits: [B, C, N]
    target: [B, N]  (0..C-1)
    """
    '''B, C, N = logits.shape
    assert C == num_classes

    # --------- CE / Focal (基于 log_softmax 更稳定) ---------
    logp = F.log_softmax(logits, dim=1)                 # [B,C,N]
    p = logp.exp().clamp(min=eps, max=1.0 - eps)        # [B,C,N]

    # 取真实类别的 logp 和 p_t
    target_expand = target.unsqueeze(1)                 # [B,1,N]
    logpt = logp.gather(1, target_expand).squeeze(1)    # [B,N]
    pt = p.gather(1, target_expand).squeeze(1)          # [B,N]

    focal_factor = (1.0 - pt).pow(gamma)

    if alpha is not None:
        # alpha: [C]
        at = alpha.to(logits.device).gather(0, target.view(-1)).view(B, N)
        focal = -(at * focal_factor * logpt)
    else:
        focal = -(focal_factor * logpt)

    focal_loss = focal.mean()

    # --------- Dice ---------
    # one-hot: [B,C,N]
    y_onehot = F.one_hot(target, num_classes=num_classes).permute(0,2,1).float()

    intersection = (p * y_onehot).sum(-1)               # [B,C]
    denom = p.sum(-1) + y_onehot.sum(-1)                # [B,C]
    dice_c = (2.0 * intersection + eps) / (denom + eps) # [B,C]

    # 只对 GT 出现过的类求平均
    mask = (y_onehot.sum(-1) > 0).float()               # [B,C]
    dice = (dice_c * mask).sum() / (mask.sum() + eps)
    dice_loss = 1.0 - dice

    loss = (1.0 - lam) * focal_loss + lam * dice_loss'''
    B, C, N = logits.shape
    assert C == num_classes
    vehicle_class = 2

    # --------- Focal（全类，保证整体性能） ---------
    logp = F.log_softmax(logits, dim=1)  # [B,C,N]
    p = logp.exp().clamp(min=eps, max=1.0 - eps)  # [B,C,N]

    target_expand = target.unsqueeze(1)  # [B,1,N]
    logpt = logp.gather(1, target_expand).squeeze(1)  # [B,N]
    pt = p.gather(1, target_expand).squeeze(1)  # [B,N]

    focal_factor = (1.0 - pt).pow(gamma)

    if alpha is not None:
        at = alpha.to(logits.device).gather(0, target.view(-1)).view(B, N)
        focal = -(at * focal_factor * logpt)  # [B,N]
    else:
        focal = -(focal_factor * logpt)  # [B,N]

    focal_loss = focal.mean()

    # --------- Dice（只对车辆类2） ---------
    y_onehot = F.one_hot(target, num_classes=num_classes).permute(0, 2, 1).float()  # [B,C,N]

    # 取车辆类通道
    p_v = p[:, vehicle_class:vehicle_class + 1, :]  # [B,1,N]
    y_v = y_onehot[:, vehicle_class:vehicle_class + 1, :]  # [B,1,N]

    inter = (p_v * y_v).sum(-1)  # [B,1]
    denom = p_v.sum(-1) + y_v.sum(-1)  # [B,1]
    dice = (2.0 * inter + eps) / (denom + eps)  # [B,1]

    # 如果该batch没有车辆点，则不让dice参与（避免噪声）
    has_vehicle = (y_v.sum(-1) > 0).float()  # [B,1]
    dice = (dice * has_vehicle).sum() / (has_vehicle.sum() + eps)
    dice_loss = 1.0 - dice

    loss = (1.0 - lam) * focal_loss + lam * dice_loss
    return loss, focal_loss.detach(), dice_loss.detach()
def focal_loss(pred, gold, smoothing=True, gamma=2.0, eps=0.1):
    """
    多类（语义分割 / 点云分割）用的“类平衡 Focal Loss”：
    - 自动按 batch 中的类别频率计算 alpha（类权重），缓解类别不平衡
    - gamma 控制对“难样本”的关注程度
    - 可选 smoothing=True 时，加入 label smoothing（轻微平滑）

    参数:
        pred: [N, C] 未归一化 logits
        gold: [N]     long 型类别标签
        smoothing:    是否使用 label smoothing
        gamma:        Focal Loss 中的 γ，常用 2.0
        eps:          label smoothing 的平滑系数 (一般 0.1 左右)

    返回:
        标量 loss（mean）
    """
    # ========== 统一维度处理（参考 cal_loss） ==========
    if gold.dim() == 3:
        gold = gold.squeeze(-1)
    gold = gold.long()

    if pred.dim() == 3:
        if pred.shape[1] < pred.shape[2]:  # 大概率是 [B, C, N]
            pred = pred.permute(0, 2, 1)  # -> [B, N, C]
        pred = pred.reshape(-1, pred.shape[-1])  # [M, C]
        gold = gold.reshape(-1)  # [M]
    else:
        pred = pred.reshape(-1, pred.shape[-1])
        gold = gold.reshape(-1)

    # 展开标签
    gold = gold.contiguous().view(-1)
    n_class = pred.size(1)

    # ------- 1. 计算动态 class weight (alpha) -------
    # 按当前 batch 统计每个类别的像素/点数
    with torch.no_grad():
        counts = torch.bincount(gold, minlength=n_class).float()  # [C]
        counts = counts + 1e-6  # 防止除0

        # 频率
        freq = counts / counts.sum()

        alpha = 1.0 / (torch.sqrt(freq) + 1e-6)
        alpha = alpha / alpha.sum() * len(freq)  # 平滑归一化
        alpha = torch.clamp(alpha, min=0.5, max=2.0)  # 防止爆炸

    # ------- 2. 计算 log_softmax -------
    log_probs = F.log_softmax(pred, dim=1)  # [N, C]

    # ------- 3. 选择是否做 label smoothing -------
    if smoothing:
        # 构造平滑 one-hot 标签
        one_hot = torch.zeros_like(pred).scatter_(1, gold.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        # 对所有类求加权 log 概率
        log_pt = (one_hot * log_probs).sum(dim=1)  # [N]
    else:
        # 只取真实标签对应的 log 概率
        log_pt = log_probs.gather(1, gold.view(-1, 1)).squeeze(1)  # [N]

    pt = log_pt.exp()  # 概率 pt = exp(log_pt) ∈ (0,1]

    # ------- 4. Focal 权重 (1 - pt)^gamma -------
    focal_weight = (1.0 - pt) ** gamma  # [N]

    # ------- 5. 类别权重 alpha_t -------
    alpha_t = alpha[gold]  # [N]

    # ------- 6. 最终损失 -------
    loss = - alpha_t * focal_weight * log_pt  # [N]
    loss = loss.mean()

    return loss

def cal_loss(pred, gold, smoothing=False):
    if gold.dim() == 3:
        gold = gold.squeeze(-1)
    gold = gold.long()

    if pred.dim() == 3:
        if pred.shape[1] < pred.shape[2]:
            pred = pred.permute(0, 2, 1).contiguous()
        else:
            pred = pred.contiguous()

        pred = pred.reshape(-1, pred.shape[-1])
        gold = gold.reshape(-1)
    else:
        pred = pred.reshape(-1, pred.shape[-1])
        gold = gold.reshape(-1)

    n_class = pred.size(1)

    assert gold.min().item() >= 0, "gold contains negative labels"
    assert gold.max().item() < n_class, \
        f"gold max {gold.max().item()} >= n_class {n_class}"

    eps = 0.2

    if smoothing:
        one_hot = torch.zeros_like(pred).scatter(1, gold.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        log_prb = torch.log_softmax(pred, dim=1)
        loss = -(one_hot * log_prb).sum(dim=1).mean()
    else:
        loss = F.cross_entropy(pred, gold)

    return loss
def cal_loss_cls(pred, gold, smoothing=False, ignore_index=255):
    ''' Calculate cross entropy loss, apply label smoothing if needed. '''

    gold = gold.contiguous().view(-1)

    if smoothing:
        eps = 0.2
        n_class = pred.size(1)

        one_hot = torch.zeros_like(pred).scatter(1, gold.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        log_prb = F.log_softmax(pred, dim=1)

        loss = -(one_hot * log_prb).sum(dim=1).mean()
    else:
        loss = F.cross_entropy(
            pred, gold, reduction='mean',
            ignore_index=ignore_index)

    return loss

class IOStream():
    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text + '\n')
        self.f.flush()

    def close(self):
        self.f.close()
