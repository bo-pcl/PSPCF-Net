import torch
import torch.nn as nn
import numpy as np
from sklearn.cluster import KMeans
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F
'''
class SPGModule(nn.Module):
    """
    Multi-scale deterministic grid superpoint pooling with feature fusion.
    支持多个网格尺度，提取多尺度超点特征并融合，适应不同尺度的物体和稀疏区域。
    """
    def __init__(self, input_dim=67, feature_dim=64, num_superpoints=64, grid_sizes=None):
        super().__init__()
        self.num_superpoints = int(num_superpoints)
        self.feat_dim = int(feature_dim)
        self.eps = 1e-6

        # 多尺度网格大小，若未指定则根据 num_superpoints 自动生成几个典型尺度
        if grid_sizes is None:
            base = max(1, int(round(self.num_superpoints ** (1.0 / 3.0))))
            self.grid_sizes = [max(1, base // 2), base, base * 2]  # 例如 [4,8,16] 如果 base=8
        else:
            self.grid_sizes = grid_sizes

        # 点特征提取网络（所有尺度共享）
        self.point_feat_net = nn.Sequential(
            nn.Conv1d(input_dim, 32, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 多尺度特征融合：输入通道 = feat_dim * 尺度数
        self.fusion = nn.Sequential(
            nn.Conv1d(self.feat_dim * len(self.grid_sizes), self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 后处理网络（与原版保持一致）
        self.post = nn.Sequential(
            nn.Conv1d(self.feat_dim, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

    @torch.no_grad()
    def _grid_assign(self, xyz, grid_size):
        """
        为给定尺度生成超点索引（取模压缩到固定数量）
        xyz: [B, 3, N]
        grid_size: 当前尺度的网格划分参数
        return: sp_idx [B, N] in [0, self.num_superpoints-1]
        """
        B, _, N = xyz.shape
        # 平移到正坐标
        xyz0 = xyz - xyz.amin(dim=2, keepdim=True)
        # 网格坐标
        g = torch.floor(xyz0 / float(grid_size)).long()   # [B,3,N]
        gx, gy, gz = g[:, 0, :], g[:, 1, :], g[:, 2, :]
        # 线性索引（保持空间局部性）
        h = gx * (grid_size**2) + gy * grid_size + gz  # [B,N]
        sp_idx = torch.empty((B, N), device=xyz.device, dtype=torch.long)
        for b in range(B):
            # 压缩到固定超点数量（取模）
            sp_idx[b] = h[b] % self.num_superpoints
        return sp_idx

    def forward(self, x):
        """
        x: [B, Cin, N], 其中前3维必须是 xyz
        """
        B, Cin, N = x.shape
        assert Cin >= 3, f"SPGModule expects Cin>=3, got {Cin}"
        xyz = x[:, :3, :]

        # 提取点级特征
        point_feat = self.point_feat_net(x)  # [B, feat_dim, N]

        # 收集多尺度特征
        multi_scale_feats = []
        for gs in self.grid_sizes:
            sp_idx = self._grid_assign(xyz, gs)   # [B, N]
            S = self.num_superpoints

            # 均值池化并广播回每个点
            out = torch.empty_like(point_feat)
            ones = torch.ones((N,), device=x.device, dtype=point_feat.dtype)
            for b in range(B):
                idx = sp_idx[b]
                sp_sum = torch.zeros((self.feat_dim, S), device=x.device, dtype=point_feat.dtype)
                sp_cnt = torch.zeros((S,), device=x.device, dtype=point_feat.dtype)
                sp_sum.index_add_(1, idx, point_feat[b])
                sp_cnt.index_add_(0, idx, ones)
                sp_mean = sp_sum / (sp_cnt.unsqueeze(0) + self.eps)
                out[b] = sp_mean[:, idx]
            multi_scale_feats.append(out)

        # 拼接多尺度特征
        concat_feats = torch.cat(multi_scale_feats, dim=1)  # [B, feat_dim * L, N]

        # 融合
        fused = self.fusion(concat_feats)  # [B, feat_dim, N]

        return self.post(fused)

'''
class SPGModule(nn.Module):
    """
    Deterministic grid superpoint pooling (stable & reproducible):
    - 超点分配只用 xyz（稳定）
    - 点特征提取用输入 x（可为 xyz 或 xyz+feat）
    - 超点内 mean 聚合 -> broadcast 回点
    输出: [B, feature_dim, N]
    """
    def __init__(self, input_dim=67, feature_dim=64, num_superpoints=64, threshold=0.1):
        super().__init__()
        self.num_superpoints = int(num_superpoints)
        self.threshold = threshold
        self.feat_dim = int(feature_dim)
        self.eps = 1e-6

        # 用于网格分配的尺度（不是物理米，属于“粗分块系数”）
        # 你可以调这个：越大 => 超点更少、更粗；越小 => 超点更多、更细
        # 我这里让它随 num_superpoints 变化，保持分块数量随S变化
        self.grid_size = max(1, int(round(self.num_superpoints ** (1.0 / 3.0))))

        # 点特征提取（输入 Cin=67）
        self.point_feat_net = nn.Sequential(
            nn.Conv1d(input_dim, 32, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.post = nn.Sequential(
            nn.Conv1d(self.feat_dim, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

    @torch.no_grad()
    def _grid_assign(self, xyz):
        """
        xyz: [B, 3, N]
        return: sp_idx [B, N]  in [0, S-1]
        """
        B, _, N = xyz.shape
        # 平移到正坐标（避免负坐标影响 hash）
        xyz0 = xyz - xyz.amin(dim=2, keepdim=True)

        # 用网格坐标离散化
        # 这里除以 grid_size 是一种“粗分块”，grid_size 越大，格子越大
        g = torch.floor(xyz0 / float(self.grid_size)).long()   # [B,3,N]
        gx, gy, gz = g[:, 0, :], g[:, 1, :], g[:, 2, :]

        # hash（确定性）
        h = gx * 73856093 + gy * 19349663 + gz * 83492791  # [B,N]

        sp_idx = torch.empty((B, N), device=xyz.device, dtype=torch.long)
        for b in range(B):
            # unique hash -> inv 0..(num_uniq-1)
            _, inv = torch.unique(h[b], return_inverse=True)
            # 压缩到固定 num_superpoints：取模即可
            sp_idx[b] = inv % self.num_superpoints
        return sp_idx  # [B,N]

    def forward(self, x):
        """
        x: [B, Cin, N], 其中前3维必须是 xyz
        支持 Cin=3 (xyz-only) 或 Cin=3+feat (如 67)
        """
        B, Cin, N = x.shape
        assert Cin >= 3, f"SPGModule expects Cin>=3, but got Cin={Cin}"
        xyz = x[:, :3, :]  # [B,3,N] 只用于分组

        # 点级特征（用 Cin 全部通道，可为 xyz+x1）
        point_feat = self.point_feat_net(x)  # [B, feat_dim, N]

        # 超点索引（固定S个）
        sp_idx = self._grid_assign(xyz)      # [B, N] in [0,S-1]
        S = self.num_superpoints

        out = torch.empty_like(point_feat)   # [B, feat_dim, N]

        # mean pooling per superpoint (per batch)
        # 这里用 index_add 实现 sum/count，再均值
        ones = torch.ones((N,), device=x.device, dtype=point_feat.dtype)

        for b in range(B):
            idx = sp_idx[b]  # [N]
            sp_sum = torch.zeros((self.feat_dim, S), device=x.device, dtype=point_feat.dtype)
            sp_cnt = torch.zeros((S,), device=x.device, dtype=point_feat.dtype)

            sp_sum.index_add_(1, idx, point_feat[b])  # sum: [C,S]
            sp_cnt.index_add_(0, idx, ones)           # count: [S]

            sp_mean = sp_sum / (sp_cnt.unsqueeze(0) + self.eps)  # [C,S]
            out[b] = sp_mean[:, idx]  # broadcast back to points

        return self.post(out)