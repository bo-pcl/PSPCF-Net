#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: model.py
@Time: 2018/10/13 6:35 PM

Modified by 
@Author: An Tao
@Contact: ta19@mails.tsinghua.edu.cn
@Time: 2020/3/9 9:32 PM
"""

import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from superpoint_graph import SPGModule

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (batch_size, num_points, k)
    return idx



def att_pooling(x):
    # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
    batch_size = x.shape[0]
    d_in = x.shape[1]
    num_points = x.shape[2]
    num_k = x.shape[3]
    x1 = x.permute(0, 2, 3, 1).reshape(-1, num_k, d_in)
    mlp = nn.Linear(d_in, d_in, bias=False).cuda()
    # x = x.permute(0, 2, 3, 1)
    att_activation = mlp(x1)
    att_scores = torch.nn.Softmax(dim=2)(att_activation)
    data_aug = torch.multiply(x1, att_scores)
    # data_aug = torch.mean(data_aug, dim=1)
    data_aug = torch.sum(data_aug, dim=1)
    data_aug = data_aug.reshape(batch_size, num_points, d_in).permute(0, 2, 1)

    return data_aug


class AttPooling(nn.Module):
    """
    输入:  (B, C, N, k)
    输出:  (B, C, N)
    """
    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Linear(channels, channels, bias=False)  # 只定义一次
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x):
        B, C, N, k = x.shape
        x1 = x.permute(0, 2, 3, 1).reshape(-1, k, C)   # (B*N, k, C)
        att = self.mlp(x1)                              # (B*N, k, C)
        att = self.softmax(att)                         # softmax over k
        out = (x1 * att).sum(dim=1)                     # (B*N, C)
        out = out.reshape(B, N, C).permute(0, 2, 1)     # (B, C, N)
        return out


# def get_graph_feature(x, k=20, idx=None, dim9=False):
#     batch_size = x.size(0)
#     num_points = x.size(2)
#     x = x.view(batch_size, -1, num_points)
#     if idx is None:
#         if dim9 == False:
#             idx = knn(x, k=k)  # (batch_size, num_points, k)
#         else:
#             idx = knn(x[:, 6:], k=k)
#     device = torch.device('cuda')
#
#     idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
#
#     idx = idx + idx_base
#
#     idx = idx.view(-1)
#
#     _, num_dims, _ = x.size()
#
#     x = x.transpose(2,
#                     1).contiguous()  # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims) #   batch_size * num_points * k + range(0, batch_size*num_points)
#     feature = x.view(batch_size * num_points, -1)[idx, :]
#     feature = feature.view(batch_size, num_points, k, num_dims)
#     x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
#     linear_layer_q = torch.nn.Linear(num_dims, num_dims).to(device)
#     linear_layer_k = torch.nn.Linear(num_dims, num_dims).to(device)
#
#     q = linear_layer_q(x)
#     k = linear_layer_k(feature)
#     alpha = torch.nn.functional.softmax(torch.sum(q * k, dim=-1, keepdim=True), dim=2)
#     feature = feature * alpha
#     feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2)
#     return feature  # (batch_size, 2*num_dims, num_points, k)
class FeaturePyramidNetwork(nn.Module):
    """
    独立特征金字塔网络模块
    用于多尺度特征融合
    """

    def __init__(self, channels_list=[64, 64, 64, 1024], fusion_channels=128, output_channels=256):
        """
        Args:
            channels_list: 不同层次特征的通道数列表 [C1, C2, C3, C4]
            fusion_channels: 融合特征的通道数
            output_channels: 最终输出通道数
        """
        super(FeaturePyramidNetwork, self).__init__()
        self.fusion_channels = fusion_channels
        self.output_channels = output_channels

        # 横向连接 - 将不同层次特征映射到统一维度
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(channels, fusion_channels, 1, bias=False),
                nn.BatchNorm1d(fusion_channels),
                nn.LeakyReLU(negative_slope=0.2)
            ) for channels in channels_list
        ])

        # 自顶向下的特征融合卷积
        self.fusion_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(fusion_channels, fusion_channels, 3, padding=1, bias=False),
                nn.BatchNorm1d(fusion_channels),
                nn.LeakyReLU(negative_slope=0.2)
            ) for _ in range(len(channels_list))
        ])

        # 最终特征融合
        self.final_fusion = nn.Sequential(
            nn.Conv1d(fusion_channels * len(channels_list), output_channels, 1, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(0.5)
        )

        # 打印初始化信息
        print(f"FeaturePyramidNetwork initialized:")
        print(f"  Input channels: {channels_list}")
        print(f"  Fusion channels: {fusion_channels}")
        print(f"  Output channels: {output_channels}")

    def forward(self, features):
        """
        Args:
            features: 列表，包含不同层次的特征 [f1, f2, f3, f4]
                    每个特征形状: [B, C_i, N]
        Returns:
            fused_features: 融合后的多尺度特征 [B, output_channels, N]
        """
        # 1. 横向连接 - 统一特征维度
        laterals = []
        for i, feat in enumerate(features):
            lateral = self.lateral_convs[i](feat)
            laterals.append(lateral)

        # 2. 自顶向下特征融合
        fused_features = []
        current_feature = None

        # 从最深层开始（最后一个特征）
        for i in range(len(laterals) - 1, -1, -1):
            if current_feature is None:
                # 最深层特征，直接使用
                current_feature = laterals[i]
            else:
                # 上采样深层特征到浅层特征的大小
                target_size = laterals[i].size(2)
                if current_feature.size(2) != target_size:
                    current_feature = F.interpolate(
                        current_feature, size=target_size, mode='nearest'
                    )

                # 特征融合：上采样特征 + 横向连接特征
                current_feature = current_feature + laterals[i]

            # 应用融合卷积
            current_feature = self.fusion_convs[i](current_feature)
            fused_features.append(current_feature)

        # 反转顺序，使浅层特征在前
        fused_features = fused_features[::-1]

        # 3. 拼接所有层次的特征并进行最终融合
        all_features = torch.cat(fused_features, dim=1)  # [B, fusion_channels*len(features), N]
        final_output = self.final_fusion(all_features)  # [B, output_channels, N]

        return final_output


class MultiScaleFeatureFusion(nn.Module):
    """
    多尺度特征融合模块（FPN的简化变体）
    提供不同复杂度的选择
    """

    def __init__(self, channels_list, fusion_type='fpn', fusion_channels=128):
        """
        Args:
            channels_list: 输入特征通道数列表
            fusion_type: 融合类型，可选 'fpn', 'concat', 'add'
            fusion_channels: 融合通道数
        """
        super(MultiScaleFeatureFusion, self).__init__()
        self.fusion_type = fusion_type
        self.num_features = len(channels_list)

        if fusion_type == 'fpn':
            # 使用完整的FPN
            self.fpn = FeaturePyramidNetwork(
                channels_list=channels_list,
                fusion_channels=fusion_channels,
                output_channels=256
            )
            self.output_channels = 256

        elif fusion_type == 'concat':
            # 简单拼接 + 融合
            total_channels = sum(channels_list)
            self.fusion = nn.Sequential(
                nn.Conv1d(total_channels, 256, 1, bias=False),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )
            self.output_channels = 256

        elif fusion_type == 'add':
            # 逐层相加（需要所有特征维度相同）
            assert all(
                c == channels_list[0] for c in channels_list), "All features must have same channels for 'add' fusion"
            self.fusion = nn.Sequential(
                nn.Conv1d(channels_list[0], 256, 1, bias=False),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )
            self.output_channels = 256
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        print(f"MultiScaleFeatureFusion initialized with {fusion_type} fusion")
        print(f"  Input channels: {channels_list}")
        print(f"  Output channels: {self.output_channels}")

    def forward(self, features):
        if self.fusion_type == 'fpn':
            return self.fpn(features)
        elif self.fusion_type == 'concat':
            # 简单拼接所有特征
            concatenated = torch.cat(features, dim=1)
            return self.fusion(concatenated)
        elif self.fusion_type == 'add':
            # 逐层相加
            added = sum(features)
            return self.fusion(added)

def get_graph_feature(x, k=20, idx=None, dim9=False):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    #     if idx is None:
    #         if dim9 == False:
    #             idx = knn(x, k=k)  # (batch_size, num_points, k)
    #         else:
    #             idx = knn(x[:, 6:], k=k)
    if idx is None:
        if dim9 == False:
            idx = knn(x, k=k)  # (batch_size, num_points, k)
        else:
            idx = knn(x[:, 6:], k=k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2,
                    1).contiguous()  # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims) #   batch_size * num_points * k + range(0, batch_size*num_points)
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature


class PointNet(nn.Module):
    def __init__(self, args, output_channels=40):
        super(PointNet, self).__init__()
        self.args = args
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv5 = nn.Conv1d(128, args.emb_dims, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(args.emb_dims)
        self.linear1 = nn.Linear(args.emb_dims, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout()
        self.linear2 = nn.Linear(512, output_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.adaptive_max_pool1d(x, 1).squeeze()
        x = F.relu(self.bn6(self.linear1(x)))
        x = self.dp1(x)
        x = self.linear2(x)
        return x


class DGCNN_cls(nn.Module):
    def __init__(self, args, output_channels=6):
        super(DGCNN_cls, self).__init__()
        self.args = args
        self.k = args.k

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(args.emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(18, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128 * 2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, args.emb_dims, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        # self.linear1 = nn.Linear(args.emb_dims * 2, 512, bias=False)
        self.linear1 = nn.Linear(args.emb_dims, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=args.dropout)
        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=args.dropout)
        self.linear3 = nn.Linear(256, output_channels)

    def forward(self, x):
        batch_size = x.size(0)
        # print(x.shape)
        # x (batch_size, 8, num_points)
        x = get_graph_feature(x, k=self.k)  # (batch_size, 3, num_points) -> (batch_size, 3*2, num_points, k)
        x = self.conv1(x)  # (batch_size, 3*2, num_points, k) -> (batch_size, 64, num_points, k)
        # x1 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
        x1 = att_pooling(x)
        x = get_graph_feature(x1, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv2(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        # x2 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
        x2 = att_pooling(x)
        x = get_graph_feature(x2, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv3(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 128, num_points, k)
        # x3 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 128, num_points, k) -> (batch_size, 128, num_points)
        x3 = att_pooling(x)
        x = get_graph_feature(x3, k=self.k)  # (batch_size, 128, num_points) -> (batch_size, 128*2, num_points, k)
        x = self.conv4(x)  # (batch_size, 128*2, num_points, k) -> (batch_size, 256, num_points, k)
        # x4 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 256, num_points, k) -> (batch_size, 256, num_points)
        x4 = att_pooling(x)
        x = torch.cat((x1, x2, x3, x4), dim=1)  # (batch_size, 64+64+128+256, num_points)

        x = self.conv5(x)  # (batch_size, 64+64+128+256, num_points) -> (batch_size, emb_dims, num_points)

        # x1 = F.adaptive_max_pool1d(x, 1).view(batch_size,
        #                                       -1)  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims)
        # x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size,
        #                                       -1)  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims)
        # x = torch.cat((x1, x2), 1)  # (batch_size, emb_dims*2)
        x = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)

        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)  # (batch_size, emb_dims*2) -> (batch_size, 512)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)  # (batch_size, 512) -> (batch_size, 256)
        x = self.dp2(x)
        x = self.linear3(x)  # (batch_size, 256) -> (batch_size, output_channels)

        return x


class DGCNN_Cls_Ori(nn.Module):
    def __init__(self, args, output_channels=6):
        super(DGCNN_Cls_Ori, self).__init__()
        self.args = args
        self.k = args.k
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(args.emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(16, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128 * 2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, args.emb_dims, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.linear1 = nn.Linear(args.emb_dims * 2, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=args.dropout)
        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=args.dropout)
        self.linear3 = nn.Linear(256, output_channels)

    def forward(self, x):
        batch_size = x.size(0)
        # x (batch_size, 8, num_points)
        x = get_graph_feature(x, k=self.k)  # (batch_size, 3, num_points) -> (batch_size, 3*2, num_points, k)
        x = self.conv1(x)  # (batch_size, 3*2, num_points, k) -> (batch_size, 64, num_points, k)
        x1 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
        x1 = att_pooling(x)
        x = get_graph_feature(x1, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv2(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        x2 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
        # x2 = att_pooling(x)
        x = get_graph_feature(x2, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv3(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 128, num_points, k)
        x3 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 128, num_points, k) -> (batch_size, 128, num_points)
        # x3 = att_pooling(x)
        x = get_graph_feature(x3, k=self.k)  # (batch_size, 128, num_points) -> (batch_size, 128*2, num_points, k)
        x = self.conv4(x)  # (batch_size, 128*2, num_points, k) -> (batch_size, 256, num_points, k)
        x4 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 256, num_points, k) -> (batch_size, 256, num_points)
        # x4 = att_pooling(x)
        x = torch.cat((x1, x2, x3, x4), dim=1)  # (batch_size, 64+64+128+256, num_points)

        x = self.conv5(x)  # (batch_size, 64+64+128+256, num_points) -> (batch_size, emb_dims, num_points)
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size,
                                              -1)  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size,
                                              -1)  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims)
        x = torch.cat((x1, x2), 1)  # (batch_size, emb_dims*2)

        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)  # (batch_size, emb_dims*2) -> (batch_size, 512)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)  # (batch_size, 512) -> (batch_size, 256)
        x = self.dp2(x)
        x = self.linear3(x)  # (batch_size, 256) -> (batch_size, output_channels)

        return x


class Transform_Net(nn.Module):
    def __init__(self, args):
        super(Transform_Net, self).__init__()
        self.args = args
        self.k = 3

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64, 128, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv1d(128, 1024, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))

        self.linear1 = nn.Linear(1024, 512, bias=False)
        self.bn3 = nn.BatchNorm1d(512)
        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bn4 = nn.BatchNorm1d(256)

        self.transform = nn.Linear(256, 3 * 3)
        init.constant_(self.transform.weight, 0)
        init.eye_(self.transform.bias.view(3, 3))

    def forward(self, x):
        batch_size = x.size(0)

        x = self.conv1(x)  # (batch_size, 3*2, num_points, k) -> (batch_size, 64, num_points, k)
        x = self.conv2(x)  # (batch_size, 64, num_points, k) -> (batch_size, 128, num_points, k)
        x = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 128, num_points, k) -> (batch_size, 128, num_points)

        x = self.conv3(x)  # (batch_size, 128, num_points) -> (batch_size, 1024, num_points)
        x = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 1024, num_points) -> (batch_size, 1024)

        x = F.leaky_relu(self.bn3(self.linear1(x)), negative_slope=0.2)  # (batch_size, 1024) -> (batch_size, 512)
        x = F.leaky_relu(self.bn4(self.linear2(x)), negative_slope=0.2)  # (batch_size, 512) -> (batch_size, 256)

        x = self.transform(x)  # (batch_size, 256) -> (batch_size, 3*3)
        x = x.view(batch_size, 3, 3)  # (batch_size, 3*3) -> (batch_size, 3, 3)

        return x


class DGCNN_partseg(nn.Module):
    def __init__(self, args, seg_num_all):
        super(DGCNN_partseg, self).__init__()
        self.args = args
        self.seg_num_all = seg_num_all
        self.k = args.k
        self.transform_net = Transform_Net(args)

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(64)
        self.bn4 = nn.BatchNorm2d(64)
        self.bn5 = nn.BatchNorm2d(64)
        self.bn6 = nn.BatchNorm1d(args.emb_dims)
        self.bn7 = nn.BatchNorm1d(64)
        self.bn8 = nn.BatchNorm1d(256)
        self.bn9 = nn.BatchNorm1d(256)
        self.bn10 = nn.BatchNorm1d(128)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv6 = nn.Sequential(nn.Conv1d(192, args.emb_dims, kernel_size=1, bias=False),
                                   self.bn6,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv7 = nn.Sequential(nn.Conv1d(16, 64, kernel_size=1, bias=False),
                                   self.bn7,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv8 = nn.Sequential(nn.Conv1d(1280, 256, kernel_size=1, bias=False),
                                   self.bn8,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.dp1 = nn.Dropout(p=args.dropout)
        self.conv9 = nn.Sequential(nn.Conv1d(256, 256, kernel_size=1, bias=False),
                                   self.bn9,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.dp2 = nn.Dropout(p=args.dropout)
        self.conv10 = nn.Sequential(nn.Conv1d(256, 128, kernel_size=1, bias=False),
                                    self.bn10,
                                    nn.LeakyReLU(negative_slope=0.2))
        self.conv11 = nn.Conv1d(128, self.seg_num_all, kernel_size=1, bias=False)

    def forward(self, x, l):
        batch_size = x.size(0)
        num_points = x.size(2)

        x0 = get_graph_feature(x, k=self.k)  # (batch_size, 3, num_points) -> (batch_size, 3*2, num_points, k)
        t = self.transform_net(x0)  # (batch_size, 3, 3)
        x = x.transpose(2, 1)  # (batch_size, 3, num_points) -> (batch_size, num_points, 3)
        x = torch.bmm(x, t)  # (batch_size, num_points, 3) * (batch_size, 3, 3) -> (batch_size, num_points, 3)
        x = x.transpose(2, 1)  # (batch_size, num_points, 3) -> (batch_size, 3, num_points)

        x = get_graph_feature(x, k=self.k)  # (batch_size, 3, num_points) -> (batch_size, 3*2, num_points, k)
        x = self.conv1(x)  # (batch_size, 3*2, num_points, k) -> (batch_size, 64, num_points, k)
        x = self.conv2(x)  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points, k)
        x1 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = get_graph_feature(x1, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv3(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        x = self.conv4(x)  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points, k)
        x2 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = get_graph_feature(x2, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv5(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        x3 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = torch.cat((x1, x2, x3), dim=1)  # (batch_size, 64*3, num_points)

        x = self.conv6(x)  # (batch_size, 64*3, num_points) -> (batch_size, emb_dims, num_points)
        x = x.max(dim=-1, keepdim=True)[0]  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims, 1)

        l = l.view(batch_size, -1, 1)  # (batch_size, num_categoties, 1)
        l = self.conv7(l)  # (batch_size, num_categoties, 1) -> (batch_size, 64, 1)

        x = torch.cat((x, l), dim=1)  # (batch_size, 1088, 1)
        x = x.repeat(1, 1, num_points)  # (batch_size, 1088, num_points)

        x = torch.cat((x, x1, x2, x3), dim=1)  # (batch_size, 1088+64*3, num_points)

        x = self.conv8(x)  # (batch_size, 1088+64*3, num_points) -> (batch_size, 256, num_points)
        x = self.dp1(x)
        x = self.conv9(x)  # (batch_size, 256, num_points) -> (batch_size, 256, num_points)
        x = self.dp2(x)
        x = self.conv10(x)  # (batch_size, 256, num_points) -> (batch_size, 128, num_points)
        x = self.conv11(x)  # (batch_size, 256, num_points) -> (batch_size, seg_num_all, num_points)

        return x


class DGCNN_semseg(nn.Module):
    def __init__(self, args):
        super(DGCNN_semseg, self).__init__()
        self.args = args
        self.k = args.k

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(64)
        self.bn4 = nn.BatchNorm2d(64)
        self.bn5 = nn.BatchNorm2d(64)
        self.bn6 = nn.BatchNorm1d(args.emb_dims)
        self.bn7 = nn.BatchNorm1d(512)
        self.bn8 = nn.BatchNorm1d(256)
        self.bn10 = nn.BatchNorm2d(26)
        self.conv1 = nn.Sequential(nn.Conv2d(2 * 3, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))  # 2*6 to 2*3
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv6 = nn.Sequential(nn.Conv1d(192, args.emb_dims, kernel_size=1, bias=False),
                                   self.bn6,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv7 = nn.Sequential(nn.Conv1d(1216, 512, kernel_size=1, bias=False),
                                   self.bn7,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv8 = nn.Sequential(nn.Conv1d(512, 256, kernel_size=1, bias=False),
                                   self.bn8,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.dp1 = nn.Dropout(p=args.dropout)
        self.conv9 = nn.Conv1d(256, args.num_classes, kernel_size=1, bias=False)  # 6 to 9
        self.conv10 = nn.Sequential(nn.Conv2d(26, 26, kernel_size=1, bias=False),
                                    self.bn10, nn.LeakyReLU(negative_slope=0.2))

    def forward(self, x):
        batch_size = x.size(0)
        num_points = x.size(2)

        x = get_graph_feature(x, k=self.k,
                              dim9=False)  # (batch_size, 9, num_points) -> (batch_size, 9*2, num_points, k)

        x = self.conv1(x)  # (batch_size, 9*2, num_points, k) -> (batch_size, 64, num_points, k)

        x = self.conv2(x)  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points, k)
        x1 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = get_graph_feature(x1, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)

        x = self.conv3(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        x = self.conv4(x)  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points, k)
        x2 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = get_graph_feature(x2, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv5(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        x3 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = torch.cat((x1, x2, x3), dim=1)  # (batch_size, 64*3, num_points)

        x = self.conv6(x)  # (batch_size, 64*3, num_points) -> (batch_size, emb_dims, num_points)
        x = x.max(dim=-1, keepdim=True)[0]  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims, 1)

        x = x.repeat(1, 1, num_points)  # (batch_size, 1024, num_points)
        x = torch.cat((x, x1, x2, x3), dim=1)  # (batch_size, 1024+64*3, num_points)

        x = self.conv7(x)  # (batch_size, 1024+64*3, num_points) -> (batch_size, 512, num_points)
        x = self.conv8(x)  # (batch_size, 512, num_points) -> (batch_size, 256, num_points)
        x = self.dp1(x)
        x = self.conv9(x)  # (batch_size, 256, num_points) -> (batch_size, 13, num_points)
        # print()
        return x

class DGCNN_semseg_pct(nn.Module):
    def __init__(self, args):
        super(DGCNN_semseg_pct, self).__init__()
        self.args = args
        self.k = args.k

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(64)
        self.bn4 = nn.BatchNorm2d(64)
        self.bn5 = nn.BatchNorm2d(64)
        self.bn6 = nn.BatchNorm1d(args.emb_dims)
        self.bn7 = nn.BatchNorm1d(512)
        self.bn8 = nn.BatchNorm1d(256)
        # self.pt_last = StackedAttention(64*3)
        self.sa1 = SA_Layer(64)
        self.sa2 = SA_Layer(64)
        self.sa3 = SA_Layer(64)
        self.sa4 = SA_Layer(args.emb_dims)
        self.bn10 = nn.BatchNorm2d(26)
        self.conv1 = nn.Sequential(nn.Conv2d(2 * 3, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))  # 2*6 to 2*3
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv6 = nn.Sequential(nn.Conv1d(192, args.emb_dims, kernel_size=1, bias=False),
                                   self.bn6,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv7 = nn.Sequential(nn.Conv1d(1216, 512, kernel_size=1, bias=False),
                                   self.bn7,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv8 = nn.Sequential(nn.Conv1d(512, 256, kernel_size=1, bias=False),
                                   self.bn8,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.dp1 = nn.Dropout(p=args.dropout)
        self.conv9 = nn.Conv1d(256, args.num_classes, kernel_size=1, bias=False)  # 6 to 9
        self.conv10 = nn.Sequential(nn.Conv2d(26, 26, kernel_size=1, bias=False),
                                    self.bn10, nn.LeakyReLU(negative_slope=0.2))
        self.conv_fuse = nn.Sequential(nn.Conv1d(64*5, 64, kernel_size=1, bias=False),
                                    nn.BatchNorm1d(64),
                                    nn.LeakyReLU(negative_slope=0.2))
    def forward(self, x):
        batch_size = x.size(0)
        num_points = x.size(2)

        x = get_graph_feature(x, k=self.k,
                              dim9=False)  # (batch_size, 9, num_points) -> (batch_size, 9*2, num_points, k)

        x = self.conv1(x)  # (batch_size, 9*2, num_points, k) -> (batch_size, 64, num_points, k)


        x = self.conv2(x)  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points, k)
        #x1 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
        x1 = att_pooling(x)
        x1 = self.sa1(x1)
        # x = torch.cat([x1, x], dim=1)
        # x1 = self.conv_fuse(x)

        x = get_graph_feature(x1, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)

        x = self.conv3(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        x = self.conv4(x)  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points, k)
        #x2 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
        x2 = att_pooling(x)
        x2 = self.sa2(x2)

        x = get_graph_feature(x2, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv5(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        #x3 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)
        x3 = att_pooling(x)
        x3 = self.sa3(x3)

        x = torch.cat((x1, x2, x3), dim=1)  # (batch_size, 64*3, num_points)
        x = self.conv6(x)  # (batch_size, 64*3, num_points) -> (batch_size, emb_dims, num_points)
        x = x.max(dim=-1, keepdim=True)[0]  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims, 1)
        # x = att_pooling(x)
        # x = self.sa4(x)
        x = x.repeat(1, 1, num_points)  # (batch_size, 1024, num_points)
        x = torch.cat((x, x1, x2, x3), dim=1)  # (batch_size, 1024+64*3, num_points)

        x = self.conv7(x)  # (batch_size, 1024+64*3, num_points) -> (batch_size, 512, num_points)
        x = self.conv8(x)  # (batch_size, 512, num_points) -> (batch_size, 256, num_points)
        x = self.dp1(x)
        x = self.conv9(x)  # (batch_size, 256, num_points) -> (batch_size, 13, num_points)
        # print()
        return x


class DGCNN_SPG_semseg(nn.Module):
    def __init__(self, args):
        super(DGCNN_SPG_semseg, self).__init__()
        self.args = args
        self.k = args.k

        # ====== 你的原始 DGCNN 主干 ======
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(64)
        self.bn4 = nn.BatchNorm2d(64)
        self.bn5 = nn.BatchNorm2d(64)
        self.bn6 = nn.BatchNorm1d(args.emb_dims)
        self.bn7 = nn.BatchNorm1d(512)
        self.bn8 = nn.BatchNorm1d(256)
        self.sa1 = SA_Layer(64)
        self.sa2 = SA_Layer(64)
        self.sa3 = SA_Layer(64)
        # ====== 添加Dropout层（定义在init中）======
        self.dropout_local = nn.Dropout(p=0.3)  # 用于EdgeConv内部
        self.dropout_global = nn.Dropout(p=0.4)  # 用于全局特征后
        self.dropout_spg = nn.Dropout(p=0.3)  # 用于SPG投影后
        self.dropout_fusion = nn.Dropout(p=0.2)  # 用于融合前

        self.conv1 = nn.Sequential(nn.Conv2d(2 * 3, 64, 1, bias=False),
                                   self.bn1, nn.LeakyReLU(0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, 1, bias=False),
                                   self.bn2, nn.LeakyReLU(0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 64, 1, bias=False),
                                   self.bn3, nn.LeakyReLU(0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 64, 1, bias=False),
                                   self.bn4, nn.LeakyReLU(0.2))
        self.conv5 = nn.Sequential(nn.Conv2d(64 * 2, 64, 1, bias=False),
                                   self.bn5, nn.LeakyReLU(0.2))
        self.conv6 = nn.Sequential(nn.Conv1d(192, args.emb_dims, 1, bias=False),
                                   self.bn6, nn.LeakyReLU(0.2))

        self.spg_norm = nn.GroupNorm(8, 64)  # 64通道，8组（可改4/8/16）

        # ====== SPG 模块（你原来的） ======
        self.spg = SPGModule(
            input_dim=67,
            feature_dim=64,
            num_superpoints=args.num_superpoints)
            #threshold=args.spg_threshold)

        # ====== SPG 弱注入超参（保留你写的） ======
        self.spg_warmup = 20
        self.spg_ramp = 30
        self.spg_alpha = 0.08   # 建议先 0.05~0.10
        self.spg_drop = 0.30
        self.cur_epoch = 0

        # ====== 关键：门控注入（新增） ======
        # 把局部(x1,x2,x3)压到64维做“注入参照”
        self.local_reduce = nn.Conv1d(192, 64, 1, bias=False)

        # SPG特征投影（稳定训练）
        self.spg_proj = nn.Sequential(
            nn.Conv1d(64, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2)
        )

        # 门控：g∈(0,1)，按点按通道决定注入强度
        self.spg_gate = nn.Sequential(
            nn.Conv1d(128, 64, 1, bias=True),
            nn.Sigmoid()
        )
        # 初始化门控偏置
        nn.init.constant_(self.spg_gate[0].bias, 1.0)
        # ====== 你的输出头 ======
        conv7_input_channels = args.emb_dims + 64 * 3 #+ 64  # 1280 保持不变
        self.conv7 = nn.Sequential(nn.Conv1d(conv7_input_channels, 512, 1, bias=False),
                                   self.bn7, nn.LeakyReLU(0.2))
        self.conv8 = nn.Sequential(nn.Conv1d(512, 256, 1, bias=False),
                                   self.bn8, nn.LeakyReLU(0.2))
        self.dp1 = nn.Dropout(p=args.dropout)
        self.conv9 = nn.Conv1d(256, args.num_classes, 1, bias=False)



    def _spg_weight(self):
        """训练时warmup+ramp，测试时固定最终权重"""
        if not self.training:
            return self.spg_alpha
        if self.cur_epoch < self.spg_warmup:
            return 0.0
        t = (self.cur_epoch - self.spg_warmup) / float(max(1, self.spg_ramp))
        t = 1.0 if t > 1.0 else t
        return self.spg_alpha * t

    def forward(self, x):
        # x: [B,3,N]
        B, _, N = x.shape

        # --- DGCNN stage1 ---
        xg = get_graph_feature(x, k=self.k, dim9=False)
        xg = self.conv1(xg)
        xg = self.conv2(xg)
        x1 = xg.max(dim=-1, keepdim=False)[0]  # [B,64,N]
        #x1 = att_pooling(xg)
        #x1 = self.sa1(x1)
        # --- DGCNN stage2 ---
        xg = get_graph_feature(x1, k=self.k)
        xg = self.conv3(xg)
        xg = self.conv4(xg)
        x2 = xg.max(dim=-1, keepdim=False)[0]  # [B,64,N]
        #x2 = att_pooling(xg)
        #x2 = self.sa2(x2)
        # --- DGCNN stage3 ---
        xg = get_graph_feature(x2, k=self.k)
        xg = self.conv5(xg)
        x3 = xg.max(dim=-1, keepdim=False)[0]  # [B,64,N]
        #x3 = att_pooling(xg)
        #x3 = self.sa3(x3)
        # --- local concat ---
        x_cat = torch.cat([x1, x2, x3], dim=1)  # [B,192,N]
        local64 = self.local_reduce(x_cat)  # [B,64,N]

        # --- global feature ---
        x_emb = self.conv6(x_cat)  # [B,emb,N]
        x_global = x_emb.max(dim=-1, keepdim=True)[0].repeat(1, 1, N)  # [B,emb,N]

        # --- SPG feature (关键修改：xyz + x1.detach) ---
        '''spg_in = torch.cat([x, x1.detach()], dim=1)  # [B,67,N]
        spg = self.spg(spg_in)  # [B,64,N]
        spg = self.spg_proj(spg)  # [B,64,N]

        # weak injection schedule + dropout
        w = self._spg_weight()
        if self.training and w > 0:
            spg = F.dropout(spg, p=self.spg_drop, training=True)

        # gate: use [local64, spg] -> g
        g = self.spg_gate(torch.cat([local64, spg], dim=1))  # [B,64,N]

        # final injected spg branch (作为conv7最后64通道)
        spg_inj = local64 + (w * g * spg)  # residual 注入，避免“硬抹边界”'''
        '''spg_in = torch.cat([x, x1], dim=1)
        spg = self.spg(spg_in)
        spg = self.spg_proj(spg)
        # 在spg_proj后添加Dropout
        spg = self.dropout_spg(spg)  # 新增

        # A: 归一 + 去均值（防抹边界）
        spg = self.spg_norm(spg)
        spg = spg - spg.mean(dim=2, keepdim=True)

        w = self._spg_weight()
        if self.training and w > 0:
            spg = F.dropout(spg, p=self.spg_drop, training=True)

        g = self.spg_gate(torch.cat([local64, spg], dim=1))

        # B: 只注入“难点/边界”
        #diff = torch.abs(local64[:, :, 1:] - local64[:, :, :-1])
        #diff = F.pad(diff, (0, 1), mode='replicate')
        #hard = diff.mean(dim=1, keepdim=True)
        #hard = hard / (hard.amax(dim=2, keepdim=True) + 1e-6)

        spg_inj = local64 + (w * g * spg)'''

        # conv7 输入保持 1280 不变
        fused = torch.cat([x_global, x1, x2, x3 ], dim=1)  # [B,1280,N]

        out = self.conv7(fused)
        out = self.conv8(out)
        out = self.dp1(out)
        out = self.conv9(out)
        return out


class SA_Layer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pos_enc = HybridPositionalEncoding(channels, channels)
        self.conv_0 = nn.Conv1d(channels*2, channels, 1, bias=False)
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight
        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)
        self.se_layer = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Linear(channels, channels // 4),
            nn.ReLU(),
            nn.Linear(channels // 4, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # se_weight = self.se_layer(x).expand_as(x)
        x_pos = self.pos_enc(x)  # 计算位置编码
        x_pos = self.conv_0(x_pos)
        x = x + x_pos
        x_q = self.q_conv(x).permute(0, 2, 1)  # b, n, c
        x_k = self.k_conv(x)  # b, c, n
        x_v = self.v_conv(x)
        energy = x_q @ x_k  # b, n, n

        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdims=True))
        x_r = x_v @ attention  # b, c, n

        # x_r = x_r * se_weight  # (B, C, N)
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        x = x + x_r
        return x


class HybridPositionalEncoding(nn.Module):
    def __init__(self, in_channels, out_channels, k=10, scale=10):
        super().__init__()
        self.k = k
    def forward(self, x):
        pos_knn = get_graph_feature(x, k=self.k)
        pos_knn = pos_knn.max(dim=-1, keepdim=False)[0]

        return pos_knn


class PositionalEncodingKNN(nn.Module):
    def __init__(self, in_channels, out_channels, k=16):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

    def knn(self, x, k):
        """ 计算 KNN 邻居索引 """
        with torch.no_grad():
            inner = -2 * torch.matmul(x.transpose(2, 1), x)
            xx = torch.sum(x**2, dim=1, keepdim=True)
            pairwise_dist = -xx - inner - xx.transpose(2, 1)
            _, knn_idx = pairwise_dist.topk(k=k, dim=-1)
        return knn_idx

    def forward(self, x):
        print(x.shape)
        knn_idx = self.knn(x, self.k)  # (B, N, k)
        batch_indices = torch.arange(x.shape[0]).view(-1, 1, 1).to(x.device)

        x_knn = x[:, :, knn_idx]  # 获取邻居特征
        print(x_knn.shape)
        relative_feature = x.unsqueeze(-1) - x_knn  # 计算相对特征
        pos_encoding = self.mlp(relative_feature.mean(dim=-1))  # 计算位置编码
        return pos_encoding


class StackedAttention(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(channels*4, channels, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)

        self.sa1 = SA_Layer(channels)
        self.sa2 = SA_Layer(channels)
        self.sa3 = SA_Layer(channels)
        self.sa4 = SA_Layer(channels)

        self.relu = nn.ReLU()

    def forward(self, x):
        #
        # b, 3, npoint, nsample
        # conv2d 3 -> 128 channels 1, 1
        # b * npoint, c, nsample
        # permute reshape
        batch_size, _, N = x.size()

        x = self.relu(self.bn1(self.conv1(x)))  # B, D, N
        x = self.relu(self.bn2(self.conv2(x)))

        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)

        # x = torch.cat((x1, x2, x3, x4), dim=1)
        # x = self.conv3(x)
        return x4




def jitter_perturbation_point_cloud(pc, sigma=0.01, clip=0.05):
    """ Randomly jitter points. jittering is per point.
        Input:
          BxNx3 array, original batch of point clouds
        Return:
          BxNx3 array, jittered batch of point clouds
    """
    B, N, C = pc.shape
    assert (clip > 0)
    jittered_data = np.clip(sigma * np.random.randn(B, N, C), -1 * clip, clip)
    jittered_data = torch.from_numpy(jittered_data).type(
        torch.FloatTensor
    ).cuda()
    jittered_data = torch.add(jittered_data, pc)
    return jittered_data
