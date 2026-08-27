#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: An Tao
@Contact: ta19@mails.tsinghua.edu.cn
@File: main_semseg.py
@Time: 2020/2/24 7:17 PM
"""

from __future__ import print_function
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from data import S3DIS
from kitti import SemanticKITTI
from mydataset import MyDataset
from model import DGCNN_semseg , DGCNN_semseg_pct , DGCNN_SPG_semseg
import numpy as np
from torch.utils.data import DataLoader
from util import cal_loss, IOStream, focal_dice_loss, cal_loss_focal_dice, focal_loss
import sklearn.metrics as metrics
#import visdom
#from pct_seg import get_model
import matplotlib.pyplot as plt
import time
import pandas as pd
#import openpyxl
def _init_():
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
    if not os.path.exists('checkpoints/' + args.exp_name):
        os.makedirs('checkpoints/' + args.exp_name)
    if not os.path.exists('checkpoints/' + args.exp_name + '/' + 'models'):
        os.makedirs('checkpoints/' + args.exp_name + '/' + 'models')
    os.system('cp main_semseg.py checkpoints' + '/' + args.exp_name + '/' + 'main_semseg.py.backup')
    os.system('cp model.py checkpoints' + '/' + args.exp_name + '/' + 'model.py.backup')
    os.system('cp util.py checkpoints' + '/' + args.exp_name + '/' + 'util.py.backup')
    os.system('cp data.py checkpoints' + '/' + args.exp_name + '/' + 'data.py.backup')

def freeze_bn(m):
    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        m.eval()

def calculate_sem_IoU(pred_np, seg_np, num_classes=19, visual=False):
    I_all = np.zeros(num_classes)
    U_all = np.zeros(num_classes)

    for sem_idx in range(seg_np.shape[0]):
        for sem in range(num_classes):
            I = np.sum(np.logical_and(pred_np[sem_idx] == sem, seg_np[sem_idx] == sem))
            U = np.sum(np.logical_or(pred_np[sem_idx] == sem, seg_np[sem_idx] == sem))
            I_all[sem] += I
            U_all[sem] += U

    # 解决 U_all == 0 导致的 NaN 问题
    eps = 1e-8  # 避免除零
    IoU = np.where(U_all > 0, I_all / (U_all + eps), 0.0)
    return IoU

from sklearn.metrics import confusion_matrix


def get_s3dis_color_map():
    """
    Color map for S3DIS 13 classes.
    0: ceiling
    1: floor
    2: wall
    3: beam
    4: column
    5: window
    6: door
    7: chair
    8: table
    9: bookcase
    10: sofa
    11: board
    12: clutter
    """
    color_map = {
        0: [0, 255, 255],        # ceiling: cyan
        1: [128, 128, 128],      # floor: gray
        2: [255, 255, 0],        # wall: yellow
        3: [255, 0, 255],        # beam: magenta
        4: [0, 255, 0],          # column: green
        5: [0, 0, 255],          # window: blue
        6: [255, 128, 0],        # door: orange
        7: [255, 0, 0],          # chair: red
        8: [128, 64, 0],         # table: brown
        9: [0, 128, 255],        # bookcase: light blue
        10: [128, 0, 128],       # sofa: purple
        11: [0, 128, 0],         # board: dark green
        12: [180, 180, 180],     # clutter: light gray
    }
    return color_map
def get_semantic_kitti_color_map():
    """
    Color map for SemanticKITTI 19 classes.
    The label order follows the commonly used SemanticKITTI learning labels:
    0: car
    1: bicycle
    2: motorcycle
    3: truck
    4: other-vehicle
    5: person
    6: bicyclist
    7: motorcyclist
    8: road
    9: parking
    10: sidewalk
    11: other-ground
    12: building
    13: fence
    14: vegetation
    15: trunk
    16: terrain
    17: pole
    18: traffic-sign
    """
    color_map = {
        0: [245, 150, 100],    # car
        1: [245, 230, 100],    # bicycle
        2: [150, 60, 30],      # motorcycle
        3: [180, 30, 80],      # truck
        4: [255, 0, 0],        # other-vehicle
        5: [30, 30, 255],      # person
        6: [200, 40, 255],     # bicyclist
        7: [90, 30, 150],      # motorcyclist
        8: [255, 0, 255],      # road
        9: [255, 150, 255],    # parking
        10: [75, 0, 75],       # sidewalk
        11: [75, 0, 175],      # other-ground
        12: [0, 200, 255],     # building
        13: [50, 120, 255],    # fence
        14: [0, 175, 0],       # vegetation
        15: [0, 60, 135],      # trunk
        16: [80, 240, 150],    # terrain
        17: [150, 240, 255],   # pole
        18: [0, 0, 255],       # traffic-sign
    }
    return color_map
def get_semantic_kitti_class_names():
    class_names = [
        "car",
        "bicycle",
        "motorcycle",
        "truck",
        "other-vehicle",
        "person",
        "bicyclist",
        "motorcyclist",
        "road",
        "parking",
        "sidewalk",
        "other-ground",
        "building",
        "fence",
        "vegetation",
        "trunk",
        "terrain",
        "pole",
        "traffic-sign"
    ]
    return class_names
def labels_to_colors(labels, color_map):
    labels = np.asarray(labels).astype(np.int64).reshape(-1)
    colors = np.zeros((labels.shape[0], 3), dtype=np.uint8)

    for label, color in color_map.items():
        colors[labels == label] = np.array(color, dtype=np.uint8)

    return colors


def save_colored_ply(save_path, xyz, labels, color_map):
    """
    Save colored point cloud as ASCII PLY.
    The file can be opened in CloudCompare, MeshLab, or Open3D.
    """
    xyz = np.asarray(xyz).astype(np.float32)
    labels = np.asarray(labels).astype(np.int64).reshape(-1)
    colors = labels_to_colors(labels, color_map)

    with open(save_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(xyz, colors):
            f.write(
                f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def save_error_ply(save_path, xyz, gt_labels, pred_labels):
    """
    Error visualization:
    Correct points: light gray
    Incorrect points: red
    """
    xyz = np.asarray(xyz).astype(np.float32)
    gt_labels = np.asarray(gt_labels).reshape(-1)
    pred_labels = np.asarray(pred_labels).reshape(-1)

    correct = gt_labels == pred_labels

    colors = np.zeros((xyz.shape[0], 3), dtype=np.uint8)
    colors[correct] = np.array([200, 200, 200], dtype=np.uint8)
    colors[~correct] = np.array([255, 0, 0], dtype=np.uint8)

    with open(save_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(xyz, colors):
            f.write(
                f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def plot_s3dis_confusion_matrix(y_true, y_pred, save_path):
    """
    Plot row-normalized confusion matrix for S3DIS.
    """
    class_names = [
        "ceiling", "floor", "wall", "beam", "column",
        "window", "door", "chair", "table", "bookcase",
        "sofa", "board", "clutter"
    ]

    labels = list(range(len(class_names)))

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(
        cm,
        cm_sum,
        out=np.zeros_like(cm, dtype=float),
        where=cm_sum != 0
    ) * 100.0

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    im = ax.imshow(cm_percent, cmap="Blues", vmin=0, vmax=100)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Percentage (%)", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Normalized Confusion Matrix on S3DIS", fontsize=14, pad=12)

    threshold = cm_percent.max() / 2.0
    for i in range(cm_percent.shape[0]):
        for j in range(cm_percent.shape[1]):
            ax.text(
                j, i, f"{cm_percent[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm_percent[i, j] > threshold else "black"
            )

    ax.set_xticks(np.arange(cm_percent.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(cm_percent.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

    return cm, cm_percent


def plot_semantic_kitti_confusion_matrix(y_true, y_pred, save_path):
    """
    Plot row-normalized confusion matrix for SemanticKITTI 19 classes.
    """
    class_names = get_semantic_kitti_class_names()
    labels = list(range(len(class_names)))

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    # Remove invalid labels if they exist
    valid_mask = (y_true >= 0) & (y_true < len(class_names))
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(
        cm,
        cm_sum,
        out=np.zeros_like(cm, dtype=float),
        where=cm_sum != 0
    ) * 100.0

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(12, 10), dpi=300)
    im = ax.imshow(cm_percent, cmap="Blues", vmin=0, vmax=100)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Percentage (%)", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Normalized Confusion Matrix on SemanticKITTI", fontsize=14, pad=12)

    threshold = cm_percent.max() / 2.0
    for i in range(cm_percent.shape[0]):
        for j in range(cm_percent.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_percent[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if cm_percent[i, j] > threshold else "black"
            )

    ax.set_xticks(np.arange(cm_percent.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(cm_percent.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", linewidth=0.3)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

    return cm, cm_percent


def train(args, io):
    path = 'H:/pointcloud/Py-Projects/DGACN/DGCNN/data/combined/'
    '''train_loader = DataLoader(Mydataset(args.num_points, path),
                              num_workers=0, batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(MyDataset(args.num_points, path, False),
                             num_workers=0, batch_size=args.test_batch_size, shuffle=False, drop_last=False)'''
    '''train_loader = DataLoader(
        S3DIS(
            num_points=args.num_points,
            root=path,
            train=True,
            test_area=5,
            label_col=-1,
            block_size=1.0,
            sample_rate=20
        ),
        num_workers=0,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True
    )
    test_loader = DataLoader(
        S3DIS(
            num_points=args.num_points,
            root=path,
            train=False,
            test_area=5,
            label_col=-1,
            block_size=1.0,
            sample_rate=5
        ),
        num_workers=0,
        batch_size=args.test_batch_size,
        shuffle=False,
        drop_last=False
    )'''
    train_loader = DataLoader(
        SemanticKITTI(
            num_points=args.num_points,
            path=path,
            train=True
        ),
        num_workers=0,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True
    )

    test_loader = DataLoader(
        SemanticKITTI(
            num_points=args.num_points,
            path=path,
            train=False
        ),
        num_workers=0,
        batch_size=args.test_batch_size,
        shuffle=False,
        drop_last=False
    )

    '''train_dataset = MyDataset(args.num_points, path,
                              train=True,
                              augment=True,  # 开启增强
                              balance_minor=True,  # 开启少数类 oversampling
                              minority_classes=(1, 2, 3),
                              min_ratio=0.01,  # 少数类占比>1% 就开始重复
                              max_repeat=3)  # 单个样本最多重复3次

    test_dataset = MyDataset(args.num_points, path,
                             train=False,
                             augment=False,  # 测试集不要增强
                             balance_minor=False)

    train_loader = DataLoader(train_dataset,
                              num_workers=4,
                              batch_size=args.batch_size,
                              shuffle=True,
                              drop_last=True)

    test_loader = DataLoader(test_dataset,
                             num_workers=4,
                             batch_size=args.test_batch_size,
                             shuffle=False,
                             drop_last=False)'''

    device = torch.device("cuda" if args.cuda else "cpu")

    # Try to load models
    if args.model == 'dgcnn':
        model = DGCNN_SPG_semseg(args).to(device)
        #model = DGCNN_semseg_pct(args).to(device)
        #model = DGCNN_semseg(args).to(device)
    else:
        raise Exception("Not implemented")
    # print(str(model))
    # model = get_model(args).to(device)
    model = nn.DataParallel(model)
    print("Let's use", torch.cuda.device_count(), "GPUs!")

    if args.use_sgd:
        print("Use SGD")
        opt = optim.SGD(model.parameters(), lr=args.lr * 100, momentum=args.momentum, weight_decay=1e-4)
    else:
        print("Use Adam")
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.scheduler == 'cos':
        scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=1e-3)
    elif args.scheduler == 'step':
        scheduler = StepLR(opt, 20, 0.5, args.epochs)

    #criterion = cal_loss_focal_dice
    criterion = cal_loss
    #viz = visdom.Visdom(env='DGCNN(4096)')
    best_train_iou = 0
    best_test_iou = 0
    best_test_acc = 0
    train_losses = []
    test_losses = []
    train_mious = []
    test_mious = []

    # 梯度累积（如果batch_size较小）
    accumulation_steps = args.accumulation_steps if hasattr(args, 'accumulation_steps') else 1
    num_classes = args.num_classes
    train_ious_per_class = np.zeros((args.epochs, num_classes))
    test_ious_per_class = np.zeros((args.epochs, num_classes))

    test_miou_list = []

    for epoch in range(args.epochs):
        ####################
        # Train
        ####################
        train_loss = 0.0
        count = 0.0
        model.train()
        model.module.cur_epoch = epoch  # 关键
        # 添加这一行：每个epoch打印一次SPG权重（仅当epoch是10的倍数时）

        #if epoch >= 50:  # 推荐 50~80
        #freeze_bn(model)
        train_true_cls = []
        train_pred_cls = []
        train_true_seg = []
        train_pred_seg = []
        train_label_seg = []
        for data, seg in train_loader:
            data, seg = data.to(device), seg.to(device)
            data = data[:, :, 0:3]
            data = data.permute(0, 2, 1).contiguous()
            batch_size = data.size()[0]
            opt.zero_grad()  # 只保留一个 optimizer

            seg_pred = model(data)  # 期望: [B, C, N]

            # seg 期望: [B, N]
            if seg.dim() == 3:  # 有些数据是 [B,N,1]
                seg = seg.squeeze(-1)
            seg = seg.long()
            # epoch 从0开始
            if epoch < int(args.epochs * 0.6):
                lam = 0.02
            elif epoch < int(args.epochs * 0.8):
                lam = 0.01
            else:
                lam = 0.0  # 后期只用CE/Focal稳定收敛
            #alpha = torch.tensor([1.0, 2.0, 4.0, 2.0], device=device)
            '''loss, focal_l, dice_l = criterion(
                seg_pred, seg,
                num_classes=args.num_classes,
                gamma=2.0,
                alpha=alpha,  # 如果你有类别权重，传进来
                lam=lam,
                eps=1e-6
            )'''
            loss=criterion(seg_pred, seg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            pred = seg_pred.max(dim=1)[1]  # (batch_size, num_points)
            count += batch_size
            train_loss += loss.item() * batch_size
            seg_np = seg.cpu().numpy()  # (batch_size, num_points)
            pred_np = pred.detach().cpu().numpy()  # (batch_size, num_points)
            train_true_cls.append(seg_np.reshape(-1))  # (batch_size * num_points)
            train_pred_cls.append(pred_np.reshape(-1))  # (batch_size * num_points)
            train_true_seg.append(seg_np)
            train_pred_seg.append(pred_np)
        if args.scheduler == 'cos':
            scheduler.step()
        elif args.scheduler == 'step':
            if opt.param_groups[0]['lr'] > 1e-5:
                scheduler.step()
            if opt.param_groups[0]['lr'] < 1e-5:
                for param_group in opt.param_groups:
                    param_group['lr'] = 1e-5
        train_true_cls = np.concatenate(train_true_cls)
        train_pred_cls = np.concatenate(train_pred_cls)
        train_acc = metrics.accuracy_score(train_true_cls, train_pred_cls)
        avg_per_class_acc = metrics.balanced_accuracy_score(train_true_cls, train_pred_cls)
        train_true_seg = np.concatenate(train_true_seg, axis=0)
        train_pred_seg = np.concatenate(train_pred_seg, axis=0)
        train_ious = calculate_sem_IoU(train_pred_seg, train_true_seg,args.num_classes)
        print(train_ious,'train')
        outstr = 'Train %d, loss: %.6f, train acc: %.6f, train avg acc: %.6f, train miou: %.6f' % (epoch,
                                                                                                   train_loss * 1.0 / count,
                                                                                                   train_acc,
                                                                                                   avg_per_class_acc,
                                                                                                   np.mean(train_ious))
        io.cprint(outstr)
        train_ious_per_class[epoch, :] = train_ious

        train_losses.append(train_loss * 1.0 / count)
        train_mious.append(np.mean(train_ious))

        ####################
        # Test
        ####################

        #test_loss = 0.0
        count = 0.0
        model.eval()
        test_true_cls = []
        test_pred_cls = []
        test_true_seg = []
        test_pred_seg = []

        # 性能统计变量
        total_forward_time = 0.0
        total_points = 0
        # 计算模型参数量（只在第一个测试epoch计算）
        if epoch == 0:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            # 计算模型大小（MB）
            param_size = total_params * 4 / (1024 ** 2)  # 假设float32，4字节/参数

            io.cprint("=" * 50)
            io.cprint("模型参数统计:")
            io.cprint(f"总参数量: {total_params:,}")
            io.cprint(f"可训练参数量: {trainable_params:,}")
            io.cprint(f"模型大小: {param_size:.2f} MB")
            io.cprint("=" * 50)

        for data, seg in test_loader:
            data, seg = data.to(device), seg.to(device)
            #data = data[:, :, 0:3]
            data = data.permute(0, 2, 1)
            if seg.dim() == 3:
                seg = seg.squeeze(-1)
            batch_size = data.size()[0]

            num_points = data.size()[2]
            total_points += batch_size * num_points

            # 清理GPU缓存以获得准确的内存统计
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 前向传播时间统计
            start_time = time.time()

            seg_pred = model(data)

            forward_time = time.time() - start_time
            total_forward_time += forward_time


            seg_pred = seg_pred.permute(0, 2, 1).contiguous()

            #loss=criterion(seg_pred.view(-1, args.num_classes), seg.view(-1, 1).squeeze())
            '''loss, focal_l, dice_l = criterion(
                seg_pred, seg,
                num_classes=args.num_classes,
                gamma=2.0,
                alpha=alpha,  # 如果你有类别权重，传进来
                lam=lam,
                eps=1e-6
            )'''

            pred = seg_pred.max(dim=2)[1]
            count += batch_size
            #test_loss += loss.item() * batch_size
            seg_np = seg.cpu().numpy()
            pred_np = pred.detach().cpu().numpy()
            test_true_cls.append(seg_np.reshape(-1))
            test_pred_cls.append(pred_np.reshape(-1))
            test_true_seg.append(seg_np)
            test_pred_seg.append(pred_np)
            # 计算吞吐量（points/sec）
            points_per_second = (batch_size * data.size(2)) / total_forward_time

        test_true_cls = np.concatenate(test_true_cls)
        test_pred_cls = np.concatenate(test_pred_cls)
        test_acc = metrics.accuracy_score(test_true_cls, test_pred_cls)
        avg_per_class_acc = metrics.balanced_accuracy_score(test_true_cls, test_pred_cls)
        test_true_seg = np.concatenate(test_true_seg, axis=0)
        test_pred_seg = np.concatenate(test_pred_seg, axis=0)
        test_ious = calculate_sem_IoU(test_pred_seg, test_true_seg, args.num_classes)

        test_miou = np.mean(test_ious)  # 当前epoch的测试mIoU
        # 将当前epoch的测试mIoU存入列表
        test_miou_list.append({
            'epoch': epoch,
            'test_miou': test_miou
        })

        print(test_ious,'test')
        outstr = 'Test %d,  test acc: %.6f, test avg acc: %.6f, test miou: %.6f' % (epoch,test_acc,avg_per_class_acc,
                                                                                    np.mean(test_ious))
        io.cprint(outstr)
        test_ious_per_class[epoch, :] = test_ious

        '''# 在第一个epoch输出详细的性能指标
        if epoch == 0:
            # 计算内存使用量
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)  # GB
                memory_cached = torch.cuda.memory_reserved(device) / (1024 ** 3)  # GB
                io.cprint(f"GPU内存使用: {memory_allocated:.2f} GB (已分配) / {memory_cached:.2f} GB (缓存)")

            io.cprint(f"推理吞吐量: {points_per_second:.0f} points/sec")
            io.cprint(f"单批次推理时间: {forward_time * 1000:.2f} ms")
        test_losses.append(test_loss * 1.0 / count)
        test_mious.append(np.mean(test_ious))
        # 将acc和val acc画到visdom中
        viz.line(Y=np.column_stack((train_acc, test_acc)),
                 X=np.column_stack((epoch, epoch)),
                 win='Accuracy',
                 update='append',
                 opts=dict(markers=False, legend=['Acc', 'Val Acc']))
        # 将loss和val loss画到visdom中
        viz.line(Y=np.column_stack(((train_loss * 1.0 / count), (test_loss * 1.0 / count))),
                 X=np.column_stack((epoch, epoch)),
                 win='Loss',
                 update='append',
                 opts=dict(markers=False, legend=['Loss', 'Val Loss']))
        # 将mIOU和val mIOU画到visdom中
        viz.line(Y=np.column_stack((np.mean(train_ious), np.mean(test_ious))),
                 X=np.column_stack((epoch, epoch)),
                 win='mIOU',
                 update='append',
                 opts=dict(markers=False, legend=['mIOU', 'Val mIOU']))'''

        if np.mean(test_ious) >= best_test_iou:
            best_test_iou = np.mean(test_ious)
            torch.save(model.state_dict(), 'checkpoints/%s/models/model_SPGKITTI_%s.pth' % (args.exp_name, args.test_area))
    # ========= 训练全部结束后，画 mIoU 曲线 =========
    # 训练结束后，将记录转换为DataFrame并保存为Excel
    '''df = pd.DataFrame(test_miou_list)
    excel_path = os.path.join('checkpoints', args.exp_name, 'DGCNN+AG+POSA+SPG.xlsx')
    os.makedirs(os.path.dirname(excel_path), exist_ok=True)
    print("准备保存测试mIoU到Excel...")
    df.to_excel(excel_path, index=False)
    io.cprint(f"测试mIoU已保存至 {excel_path}")'''
    '''epochs = np.arange(1, args.epochs + 1)

    plt.figure()
    plt.plot(epochs, train_mious, label='Train mIoU')
    plt.plot(epochs, test_mious, label='Test mIoU')
    plt.xlabel('Epoch')
    plt.ylabel('mIoU')
    plt.title('Train/Test mIoU Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'checkpoints/{args.exp_name}/miou_curve_cal-loss-fpn.png', dpi=300)
    # ========= 画各类别 IoU 曲线（Train/Test） =========
    plt.figure()
    # 先把整体 mIoU 也画上作参考（可选）
    plt.plot(epochs, test_mious, label='Test mIoU (mean)', linewidth=2)

    # 每个类别一条线（这里只画 test，也可以加 train）
    for c in range(num_classes):
        plt.plot(epochs,
                 test_ious_per_class[:, c],
                 linestyle='--',
                 label=f'Test class {c} IoU')

    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.title('Per-class Test IoU Curve')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 图例放到右侧，防止挡图
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'checkpoints/{args.exp_name}/per_class_iou_cal_loss_-fpn-curve.png', dpi=300)
    # plt.show()  # 本地可视化时再打开'''


def text(args, io):
    from collections import defaultdict

    path = 'H:/pointcloud/Py-Projects/DGACN/DGCNN/data/combined/'

    '''test_loader = DataLoader(
        S3DIS(
            num_points=args.num_points,
            root=path,
            train=False,
            test_area=5,
            label_col=-1,
            block_size=1.0,
            sample_rate=50
        ),
        num_workers=0,
        batch_size=args.test_batch_size,
        shuffle=False,
        drop_last=False
    )'''
    test_loader = DataLoader(
        SemanticKITTI(
            args.num_points,
            path,
            train=False,
            return_name=True
        ),
        num_workers=0,
        batch_size=args.test_batch_size,
        shuffle=False,
        drop_last=False
    )
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    # ====== build model ======
    if args.model == 'dgcnn':
        model = DGCNN_SPG_semseg(args).to(device)
    else:
        raise Exception("Not implemented")

    model = nn.DataParallel(model)

    ckpt_path = 'H:/pointcloud/Py-Projects/DGACN/DGCNN/checkpoints/exp/models/model_SPGKITTI_all.pth'
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)

    model.eval()

    class_names = get_semantic_kitti_class_names()
    color_map = get_semantic_kitti_color_map()

    # ====== overall eval buffers ======
    all_true_cls = []
    all_pred_cls = []
    all_true_seg = []
    all_pred_seg = []

    # ====== room-wise visualization buffers ======
    room_points_dict = defaultdict(list)
    room_gt_dict = defaultdict(list)
    room_pred_dict = defaultdict(list)

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            # batch = (data, seg, room_names)
            data, seg, room_names = batch

            data = data.to(device, non_blocking=True)
            seg = seg.to(device, non_blocking=True)

            if seg.dim() == 3:
                seg = seg.squeeze(-1)
            seg = seg.long()

            # Save xyz before model input
            xyz = data[:, :, 0:3]

            # If your model uses xyzrgb, keep this:
            data_in = data.permute(0, 2, 1).contiguous()

            # If your model only uses xyz, use this instead:
            # data_model = data[:, :, 0:3]
            # data_in = data_model.permute(0, 2, 1).contiguous()

            seg_pred = model(data_in)                 # [B, num_classes, N]
            pred = seg_pred.argmax(dim=1)             # [B, N]

            seg_np = seg.detach().cpu().numpy()
            pred_np = pred.detach().cpu().numpy()
            xyz_np = xyz.detach().cpu().numpy()

            # ====== overall metrics ======
            all_true_cls.append(seg_np.reshape(-1))
            all_pred_cls.append(pred_np.reshape(-1))
            all_true_seg.append(seg_np)
            all_pred_seg.append(pred_np)

            # ====== room-wise save buffers ======
            batch_size = data.shape[0]

            for b in range(batch_size):
                room_name = room_names[b]

                if isinstance(room_name, bytes):
                    room_name = room_name.decode("utf-8")

                room_points_dict[room_name].append(xyz_np[b].reshape(-1, 3))
                room_gt_dict[room_name].append(seg_np[b].reshape(-1))
                room_pred_dict[room_name].append(pred_np[b].reshape(-1))

    # ====== calculate overall metrics ======
    all_true_cls = np.concatenate(all_true_cls, axis=0)
    all_pred_cls = np.concatenate(all_pred_cls, axis=0)
    all_true_seg = np.concatenate(all_true_seg, axis=0)
    all_pred_seg = np.concatenate(all_pred_seg, axis=0)

    test_acc = metrics.accuracy_score(all_true_cls, all_pred_cls)

    # Use your original balanced accuracy if needed
    try:
        avg_per_class_acc = metrics.balanced_accuracy_score(all_true_cls, all_pred_cls)
    except Exception:
        avg_per_class_acc = 0.0

    test_ious = calculate_sem_IoU(
        all_pred_seg,
        all_true_seg,
        num_classes=args.num_classes
    )

    outstr = ' Test :: test acc: %.6f, test avg acc: %.6f, test miou: %.6f' % (
        test_acc,
        avg_per_class_acc,
        float(np.mean(test_ious))
    )
    io.cprint(outstr)
    io.cprint(f"Per-class IoU: {test_ious}")

    # ====== output directory ======
    vis_dir = os.path.join("checkpoints", args.exp_name, "SPGKITTI_visualization")
    os.makedirs(vis_dir, exist_ok=True)

    # ====== save each scan separately KITTI ======
    for frame_name in sorted(room_points_dict.keys()):
        frame_points = np.concatenate(room_points_dict[frame_name], axis=0)
        frame_gt = np.concatenate(room_gt_dict[frame_name], axis=0)
        frame_pred = np.concatenate(room_pred_dict[frame_name], axis=0)

        safe_frame_name = str(frame_name).replace("/", "_").replace("\\", "_").replace(" ", "_")

        frame_dir = os.path.join(vis_dir, safe_frame_name)
        os.makedirs(frame_dir, exist_ok=True)

        # 1. Save xyz + gt + pred
        raw_result = np.concatenate(
            [
                frame_points,
                frame_gt[:, None].astype(np.int32),
                frame_pred[:, None].astype(np.int32)
            ],
            axis=1
        )

        raw_txt_path = os.path.join(frame_dir, f"{safe_frame_name}_xyz_gt_pred.txt")
        np.savetxt(
            raw_txt_path,
            raw_result,
            fmt="%.6f %.6f %.6f %d %d"
        )

        # 2. Save GT colored point cloud
        gt_ply_path = os.path.join(frame_dir, f"{safe_frame_name}_gt_color.ply")
        save_colored_ply(gt_ply_path, frame_points, frame_gt, color_map)

        # 3. Save prediction colored point cloud
        pred_ply_path = os.path.join(frame_dir, f"{safe_frame_name}_pred_color.ply")
        save_colored_ply(pred_ply_path, frame_points, frame_pred, color_map)

        # 4. Save error map
        error_ply_path = os.path.join(frame_dir, f"{safe_frame_name}_error_map.ply")
        save_error_ply(error_ply_path, frame_points, frame_gt, frame_pred)

        # 5. Save scan-wise confusion matrix
        cm_path = os.path.join(frame_dir, f"{safe_frame_name}_confusion_matrix.png")
        plot_semantic_kitti_confusion_matrix(frame_gt, frame_pred, cm_path)

        io.cprint(f"[Scan saved] {safe_frame_name}")
        io.cprint(f"  GT: {gt_ply_path}")
        io.cprint(f"  Pred: {pred_ply_path}")
        io.cprint(f"  Error: {error_ply_path}")

    # ====== save overall visualization ======
    overall_dir = os.path.join(vis_dir, "overall_semantic_kitti")
    os.makedirs(overall_dir, exist_ok=True)

    overall_points = np.concatenate(
        [np.concatenate(room_points_dict[k], axis=0) for k in room_points_dict.keys()],
        axis=0
    )

    overall_gt = np.concatenate(
        [np.concatenate(room_gt_dict[k], axis=0) for k in room_gt_dict.keys()],
        axis=0
    )

    overall_pred = np.concatenate(
        [np.concatenate(room_pred_dict[k], axis=0) for k in room_pred_dict.keys()],
        axis=0
    )

    overall_raw_path = os.path.join(overall_dir, "semantic_kitti_xyz_gt_pred.txt")
    overall_raw = np.concatenate(
        [
            overall_points,
            overall_gt[:, None].astype(np.int32),
            overall_pred[:, None].astype(np.int32)
        ],
        axis=1
    )
    np.savetxt(
        overall_raw_path,
        overall_raw,
        fmt="%.6f %.6f %.6f %d %d"
    )

    overall_gt_ply = os.path.join(overall_dir, "semantic_kitti_gt_color.ply")
    overall_pred_ply = os.path.join(overall_dir, "semantic_kitti_pred_color.ply")
    overall_error_ply = os.path.join(overall_dir, "semantic_kitti_error_map.ply")
    overall_cm_path = os.path.join(overall_dir, "semantic_kitti_confusion_matrix.png")

    save_colored_ply(overall_gt_ply, overall_points, overall_gt, color_map)
    save_colored_ply(overall_pred_ply, overall_points, overall_pred, color_map)
    save_error_ply(overall_error_ply, overall_points, overall_gt, overall_pred)
    plot_semantic_kitti_confusion_matrix(overall_gt, overall_pred, overall_cm_path)

    io.cprint("=" * 60)
    io.cprint("Saved SemanticKITTI scan-wise visualization results to:")
    io.cprint(vis_dir)
    io.cprint("=" * 60)
    ''''# ====== save each room separately S3DIS======
    for room_name in sorted(room_points_dict.keys()):
        room_points = np.concatenate(room_points_dict[room_name], axis=0)
        room_gt = np.concatenate(room_gt_dict[room_name], axis=0)
        room_pred = np.concatenate(room_pred_dict[room_name], axis=0)

        safe_room_name = room_name.replace("/", "_").replace("\\", "_").replace(" ", "_")

        room_dir = os.path.join(vis_dir, safe_room_name)
        os.makedirs(room_dir, exist_ok=True)

        # 1. Save xyz + gt + pred
        raw_result = np.concatenate(
            [
                room_points,
                room_gt[:, None].astype(np.int32),
                room_pred[:, None].astype(np.int32)
            ],
            axis=1
        )

        raw_txt_path = os.path.join(room_dir, f"{safe_room_name}_xyz_gt_pred.txt")
        np.savetxt(
            raw_txt_path,
            raw_result,
            fmt="%.6f %.6f %.6f %d %d"
        )

        # 2. Save GT colored point cloud
        gt_ply_path = os.path.join(room_dir, f"{safe_room_name}_gt_color.ply")
        save_colored_ply(gt_ply_path, room_points, room_gt, color_map)

        # 3. Save prediction colored point cloud
        pred_ply_path = os.path.join(room_dir, f"{safe_room_name}_pred_color.ply")
        save_colored_ply(pred_ply_path, room_points, room_pred, color_map)

        # 4. Save error map
        error_ply_path = os.path.join(room_dir, f"{safe_room_name}_error_map.ply")
        save_error_ply(error_ply_path, room_points, room_gt, room_pred)

        # 5. Save room-wise confusion matrix
        cm_path = os.path.join(room_dir, f"{safe_room_name}_confusion_matrix.png")
        plot_s3dis_confusion_matrix(room_gt, room_pred, cm_path)

        io.cprint(f"[Room saved] {safe_room_name}")
        io.cprint(f"  GT: {gt_ply_path}")
        io.cprint(f"  Pred: {pred_ply_path}")
        io.cprint(f"  Error: {error_ply_path}")

    # ====== save overall visualization ======
    overall_dir = os.path.join(vis_dir, "overall")
    os.makedirs(overall_dir, exist_ok=True)

    overall_points = np.concatenate(
        [np.concatenate(room_points_dict[k], axis=0) for k in room_points_dict.keys()],
        axis=0
    )
    overall_gt = np.concatenate(
        [np.concatenate(room_gt_dict[k], axis=0) for k in room_gt_dict.keys()],
        axis=0
    )
    overall_pred = np.concatenate(
        [np.concatenate(room_pred_dict[k], axis=0) for k in room_pred_dict.keys()],
        axis=0
    )

    overall_gt_ply = os.path.join(overall_dir, "area5_gt_color.ply")
    overall_pred_ply = os.path.join(overall_dir, "area5_pred_color.ply")
    overall_error_ply = os.path.join(overall_dir, "area5_error_map.ply")
    overall_cm_path = os.path.join(overall_dir, "area5_confusion_matrix.png")

    save_colored_ply(overall_gt_ply, overall_points, overall_gt, color_map)
    save_colored_ply(overall_pred_ply, overall_points, overall_pred, color_map)
    save_error_ply(overall_error_ply, overall_points, overall_gt, overall_pred)
    plot_semantic_kitti_confusion_matrix(overall_gt, overall_pred, overall_cm_path)

    io.cprint("=" * 60)
    io.cprint("Saved room-wise visualization results to:")
    io.cprint(vis_dir)
    io.cprint("=" * 60)'''


if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description='Point Cloud Part Segmentation')
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--model', type=str, default='dgcnn', metavar='N',
                        choices=['dgcnn'], help='Model to use, [dgcnn]')
    parser.add_argument('--dataset', type=str, default='S3DIS', metavar='N',
                        choices=['S3DIS,mydataset,semantic_kitti'])
    parser.add_argument('--test_area', type=str, default='all', metavar='N',
                        choices=['1', '2', '3', '4', '5', '6', 'all'])
    parser.add_argument('--batch_size', type=int, default=8, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=8, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=300, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', type=bool, default=True,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--scheduler', type=str, default='cos', metavar='N',
                        choices=['cos', 'step'],
                        help='Scheduler to use, [cos, step]')
    parser.add_argument('--no_cuda', type=bool, default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--eval', type=bool, default=True,
                        help='evaluate the model')
    parser.add_argument('--num_points', type=int, default=8192,
                        help='num of points to use')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='dropout rate')
    parser.add_argument('--emb_dims', type=int, default=1024, metavar='N',
                        help='Dimension of embeddings')
    parser.add_argument('--k', type=int, default=15, metavar='N',
                        help='Num of nearest neighbors to use')
    parser.add_argument('--model_root', type=str, default='', metavar='N',
                        help='Pretrained model root')
    parser.add_argument('--num_classes', type=int, default=19, help='number of semantic classes')
    # SPG相关参数
    parser.add_argument('--num_superpoints', type=int, default=256,
                        help='Number of superpoints for SPG')
    parser.add_argument('--spg_threshold', type=float, default=0.1,
                        help='Threshold for building SPG graph')
    '''# 训练优化参数（新增）
    parser.add_argument('--accumulation_steps', type=int, default=4,
                        help='Gradient accumulation steps')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping threshold')
    parser.add_argument('--warmup', type=bool, default=True,
                        help='Use learning rate warmup')'''
    args = parser.parse_args()

    _init_()

    io = IOStream('checkpoints/' + args.exp_name + '/run.log')
    io.cprint(str(args))

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    if args.cuda:
        io.cprint(
            'Using GPU : ' + str(torch.cuda.current_device()) + ' from ' + str(torch.cuda.device_count()) + ' devices')
        torch.cuda.manual_seed(args.seed)
    else:
        io.cprint('Using CPU')

    if not args.eval:
        train(args, io)
    else:
        text(args, io)
