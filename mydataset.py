from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch

# classes = ['road','build', 'grass', 'tree', 'soil', 'powerline']
classes = ['lb', 'ss', 'wt', 'xz', 'gyl', 'xs']
# class2label = {cls: i for i, cls in enumerate(classes)}
# classes = ['powerline', 'low vegetation', 'impervious', 'car', 'hedge', 'roof', 'facade', 'shrub', 'tree']
class2label = {cls: i for i, cls in enumerate(classes)}


class MyDataset(Dataset):
    def __init__(self, num_points, path, train=True, augment=False,
                 balance_minor=False, minority_classes=(), min_ratio=0.01, max_repeat=3):
        self.train = train
        self.path = path
        self.num_points = num_points
        # 新增：保存增强和平衡相关参数
        self.augment = augment
        self.balance_minor = balance_minor
        self.minority_classes = minority_classes
        self.min_ratio = min_ratio
        self.max_repeat = max_repeat
        # 加载数据
        if self.train:
            self.data = np.load(self.path + '/train_data.npy')
            self.label = np.load(self.path + '/train_label.npy')
        else:
            self.data = np.load(self.path + '/test_data.npy')
            self.label = np.load(self.path + '/test_label.npy')

        # 打印数据形状以进行调试
        print(f"Data shape: {self.data.shape}, Label shape: {self.label.shape}")
        print(f"Number of samples: {len(self.data)}")

        # 确保num_points不超过实际点数
        actual_points = self.data.shape[1]
        if num_points > actual_points:
            print(
                f"Warning: Requested {num_points} points but data only has {actual_points}. Using {actual_points} points.")
            self.num_points = actual_points

    def __getitem__(self, index):
        # 确保索引在有效范围内
        if index >= len(self.data):
            index = index % len(self.data)

        # 获取当前样本的点数
        num_actual_points = self.data.shape[1]

        # 如果实际点数大于所需点数，随机采样
        if num_actual_points > self.num_points:
            if self.train:
                pt_idxs = np.random.choice(num_actual_points, self.num_points, replace=False)
            else:
                rng = np.random.RandomState(index)  # 固定可复现
                pt_idxs = rng.choice(num_actual_points, self.num_points, replace=False)
            #pt_idxs = np.random.choice(num_actual_points, self.num_points, replace=False)
        # 如果实际点数等于所需点数，使用所有点（但打乱顺序）
        elif num_actual_points == self.num_points:
            pt_idxs = np.arange(0, self.num_points)
            np.random.shuffle(pt_idxs)
        # 如果实际点数小于所需点数，重复采样
        else:
            pt_idxs = np.random.choice(num_actual_points, self.num_points, replace=True)

        # 确保索引在有效范围内
        pt_idxs = np.clip(pt_idxs, 0, num_actual_points - 1)

        # 提取点和标签
        current_points = torch.from_numpy(self.data[index, pt_idxs].copy()).type(
            torch.FloatTensor
        )
        current_labels = torch.from_numpy(self.label[index, pt_idxs].copy()).type(
            torch.LongTensor
        )
        # 新增：打印采样后的形状（仅调试用，验证后可删除）
        if index == 0:  # 只打印第一个样本，避免刷屏
            print(f"Sampled points shape: {current_points.shape}")  # 应输出(2048, 3)
            # 数据增强（仅在训练且开启时应用）
        if self.train and self.augment:
            current_points = self._augment(current_points)

        return current_points, current_labels

    def _augment(self, points):
        """
        对单个样本的点云进行数据增强。
        points: [N, 3] 的 numpy 数组（或 torch tensor，取决于类型）
        返回增强后的点云（保持相同维度）。
        """
        # 转换为 numpy 方便操作（如果 points 是 torch tensor，需 .numpy()）
        if torch.is_tensor(points):
            points = points.numpy()
        # 1. 随机旋转（绕Z轴，适用于地形、车辆）
        theta = np.random.uniform(0, 2 * np.pi)
        rot_matrix = np.array([[np.cos(theta), -np.sin(theta), 0],
                               [np.sin(theta), np.cos(theta), 0],
                               [0, 0, 1]])
        points[:, :3] = points[:, :3] @ rot_matrix.T



        return torch.from_numpy(points).float()  # 转回 tensor

    def __len__(self):
        return len(self.label)

if __name__ == '__main__':
    import math

    # path = 'D:/data/land cover classification data/LIDAR-seg/first/nine-dim'
    path = ''
    # dataset = MyDataset(4096, path, train=False)
    dataset = MyDataset(4096, path, train=True)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, pin_memory=True, num_workers=3)
    for data, label in loader:
        # print(data, label.shape)
        print(data.shape)
