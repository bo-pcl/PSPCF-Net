#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: data.py
@Time: 2018/10/13 6:21 PM

Modified by 
@Author: An Tao
@Contact: ta19@mails.tsinghua.edu.cn
@Time: 2020/2/27 9:32 PM
"""
import os
import sys
import glob
# import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import json
from tqdm import tqdm
import torch.utils.data as data
import subprocess
import shlex
import matplotlib.pyplot as plt
import sklearn.metrics as metrics
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# 部分分割数据
def get_segmentation_classes(root):
    catfile = os.path.join(root, 'synsetoffset2category.txt')
    cat = {}
    meta = {}
    with open(catfile, 'r') as f:
        for line in f:
            ls = line.strip().split()
            cat[ls[0]] = ls[1]
        print(cat)
    for item in cat:
        dir_seg = os.path.join(root, cat[item], 'points_label')
        # print(dir_seg)
        dir_point = os.path.join(root, cat[item], 'points')
        # print(dir_point)
        fns = sorted(os.listdir(dir_point))
        # print(fns)
        meta[item] = []
        for fn in fns:
            token = (os.path.splitext(os.path.basename(fn))[0])
            meta[item].append((os.path.join(dir_point, token + '.pts'), os.path.join(dir_seg, token + '.seg')))
    print('0', os.path.dirname(os.path.realpath(__file__)))
    with open(os.path.join(os.path.dirname(os.path.realpath(__file__)), 'num_seg_classes.txt'), 'w') as f:
        for item in cat:
            datapath = []
            num_seg_classes = 0
            print(meta[item])
            for fn in meta[item]:
                datapath.append((item, fn[0], fn[1]))
            print('1', datapath[0][-1])
            for i in tqdm(range(len(datapath))):
                l = len(np.unique(np.loadtxt(datapath[i][-1]).astype(np.uint8)))
                if l > num_seg_classes:
                    num_seg_classes = l
            print("category {} num segmentation classes {}".format(item, num_seg_classes))
            f.write("{}\t{}\n".format(item, num_seg_classes))


def gen_modelnet_id(root):
    classes = []
    with open(os.path.join(root, 'train.txt'), 'r') as f:
        for line in f:
            classes.append(line.strip().split('/')[0])
    classes = np.unique(classes)
    with open(os.path.join(os.path.dirname(os.path.realpath(__file__)), 'modelnet_id.txt'), 'w') as f:
        for i in range(len(classes)):
            f.write('{}\t{}\n'.format(classes[i], i))


class ShapeNetPart(data.Dataset):
    def __init__(self,
                 root,
                 npoints=2500,
                 classification=False,
                 class_choice=None,
                 split='train',
                 data_augmentation=True):
        self.npoints = npoints
        self.root = root
        self.catfile = os.path.join(self.root, 'synsetoffset2category.txt')
        self.cat = {}
        self.data_augmentation = data_augmentation
        self.classification = classification
        self.seg_classes = {}

        with open(self.catfile, 'r') as f:
            for line in f:
                ls = line.strip().split()
                self.cat[ls[0]] = ls[1]
        # print('cat',self.cat)
        # 提取某个类别
        if not class_choice is None:
            self.cat = {k: v for k, v in self.cat.items() if k in class_choice}
        self.id2cat = {v: k for k, v in self.cat.items()}
        self.meta = {}
        splitfile = os.path.join(self.root, 'train_test_split', 'shuffled_{}_file_list.json'.format(split))
        # from IPython import embed; embed()
        filelist = json.load(open(splitfile, 'r'))
        # print('filelist',filelist)
        for item in self.cat:
            self.meta[item] = []
        for file in filelist:
            _, category, uuid = file.split('/')
            if category in self.cat.values():
                self.meta[self.id2cat[category]].append((os.path.join(self.root, category, 'points', uuid + '.pts'),
                                                         os.path.join(self.root, category, 'points_label',
                                                                      uuid + '.seg')))
        self.datapath = []
        for item in self.cat:
            for fn in self.meta[item]:
                self.datapath.append((item, fn[0], fn[1]))
        self.classes = dict(zip(sorted(self.cat), range(len(self.cat))))
        with open(os.path.join(os.path.dirname(os.path.realpath(__file__)), 'num_seg_classes.txt'), 'r') as f:
            for line in f:
                ls = line.strip().split()
                self.seg_classes[ls[0]] = int(ls[1])
        self.num_seg_classes = self.seg_classes[list(self.cat.keys())[0]]
        print(self.seg_classes, self.num_seg_classes)

    # 重采样
    def __getitem__(self, index):
        fn = self.datapath[index]
        cls = self.classes[self.datapath[index][0]]
        point_set = np.loadtxt(fn[1]).astype(np.float32)
        seg = np.loadtxt(fn[2]).astype(np.int64)
        # print(point_set.shape, seg.shape)
        choice = np.random.choice(len(seg), self.npoints, replace=True)
        # resample
        point_set = point_set[choice, :]
        point_set = point_set - np.expand_dims(np.mean(point_set, axis=0), 0)  # center
        dist = np.max(np.sqrt(np.sum(point_set ** 2, axis=1)), 0)
        point_set = point_set / dist  # scale
        if self.data_augmentation:
            theta = np.random.uniform(0, np.pi * 2)
            rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            point_set[:, [0, 2]] = point_set[:, [0, 2]].dot(rotation_matrix)  # random rotation
            point_set += np.random.normal(0, 0.02, size=point_set.shape)  # random jitter

        seg = seg[choice]
        point_set = torch.from_numpy(point_set)
        seg = torch.from_numpy(seg)
        cls = torch.from_numpy(np.array([cls]).astype(np.int64))

        if self.classification:
            return point_set, cls
        else:
            return point_set, seg

    def __len__(self):
        return len(self.datapath)


# 分类数据
def load_data_cls(partition):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    all_data = []
    all_label = []
    for h5_name in glob.glob(os.path.join(DATA_DIR, 'modelnet40*hdf5_2048', '*%s*.h5' % partition)):
        f = h5py.File(h5_name, 'r+')
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label


def translate_pointcloud(pointcloud):
    xyz1 = np.random.uniform(low=2. / 3., high=3. / 2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])

    translated_pointcloud = np.add(np.multiply(pointcloud, xyz1), xyz2).astype('float32')
    return translated_pointcloud


def jitter_pointcloud(pointcloud, sigma=0.01, clip=0.02):
    N, C = pointcloud.shape
    pointcloud += np.clip(sigma * np.random.randn(N, C), -1 * clip, clip)
    return pointcloud


def rotate_pointcloud(pointcloud):
    theta = np.pi * 2 * np.random.uniform()
    rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pointcloud[:, [0, 2]] = pointcloud[:, [0, 2]].dot(rotation_matrix)  # random rotation (x,z)
    return pointcloud


class ModelNet40(Dataset):
    def __init__(self, num_points, partition='train'):
        self.data, self.label = load_data_cls(partition)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]


class TreeData(Dataset):
    def __init__(self, num_points, path, train=True):
        self.train = train
        self.path = path
        self.num_points = num_points
        if self.train:
            self.data = np.load(self.path + '/train_data.npy')
            self.label = np.load(self.path + '/train_label.npy')
        else:
            self.data = np.load(self.path + '/test_data.npy')
            self.label = np.load(self.path + '/test_label.npy')

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.train:
            # pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        pointcloud = torch.from_numpy(pointcloud).type(torch.FloatTensor)
        label = torch.from_numpy(label).type(torch.LongTensor)

        # pointcloud = pointcloud[:,0:3]
        # pointcloud_xyz = pointcloud[:, 0:3]
        # pointcloud_muti = pointcloud[:,6:8]
        # pointcloud  = torch.cat((pointcloud_xyz,pointcloud_muti),dim=-1)
        # ndvi = torch.div(torch.sub(pointcloud[:, 7], pointcloud[:, 3]),
        #                  torch.add(pointcloud[:, 7], pointcloud[:, 3]) + 1e-5)
        # rendvi = torch.div(torch.sub(pointcloud[:, 7], pointcloud[:, 6]),
        #                    torch.add(pointcloud[:, 7], pointcloud[:, 6]) + 1e-5)
        # redvi = torch.div(torch.sub(pointcloud[:, 6], pointcloud[:, 3]),
        #                   torch.add(pointcloud[:, 6], pointcloud[:, 7]) + 1e-5)
        # mresr = torch.div(torch.sub(pointcloud[:, 7], pointcloud[:, 5]),
        #                   torch.sub(pointcloud[:, 6], pointcloud[:, 5]) + 1e-5)
        # RE = 0.8 * pointcloud[:, 6]
        # G = 0.2 * pointcloud[:, 5]
        # REG = torch.sub(torch.mul(RE, pointcloud[:, 3]), G)
        # mcari = torch.mul(torch.div(pointcloud[:, 7], pointcloud[:, 3] + 1e-5), REG)
        # pointcloud[:, 3] = ndvi.unsqueeze(0)
        # pointcloud[:, 4] = rendvi.unsqueeze(0)
        # pointcloud[:, 5] = redvi.unsqueeze(0)
        # pointcloud[:, 6] = mresr.unsqueeze(0)
        # pointcloud[:, 7] = mcari.unsqueeze(0)
        # pointcloud = torch.cat((pointcloud, ndvi.unsqueeze(-1), rendvi.unsqueeze(-1), redvi.unsqueeze(-1),
        #                             mresr.unsqueeze(-1), mcari.unsqueeze(-1)), dim=-1)
        return pointcloud, label
        # return current_points, current_labels

    def __len__(self):
        return self.data.shape[0]


# 语义分割数据
def _get_data_files(list_filename):
    with open(list_filename) as f:
        return [line.rstrip() for line in f]


def _load_data_file(name):
    f = h5py.File(name)
    data = f["data"][:]
    label = f["label"][:]
    return data, label


def data_augment(data):
    data_xyz = data[:, :3, :]
    data_f = data[:, 3:, :]
    data_xyz = data_xyz.permute(0, 2, 1)
    data_f = data_f.permute(0, 2, 1)
    num_points = data.shape[2]
    f_dim = data.shape[1]
    batch_size = data.shape[0]
    opt = np.random.choice([0, 1, 2, 3])

    if opt == 0:  # 镜像翻转
        data_xyz = torch.stack([data_xyz[:, :, 0], -data_xyz[:, :, 1], data_xyz[:, :, 2]], -1)

    elif opt == 1:  # 随机旋转
        theta = 2 * 3.14592653 * np.random.rand()
        R = np.array([[np.cos(theta), 0, -np.sin(theta)], [0, 1, 0], [np.sin(theta), 0, np.cos(theta)]])
        R = torch.from_numpy(R).type(torch.FloatTensor)

        data_xyz = torch.reshape(data_xyz, [-1, 3])

        data_xyz = torch.matmul(data_xyz, R)

        data_xyz = torch.reshape(data_xyz, [-1, num_points, 3])
    elif opt == 2:  # 高斯噪声/抖动
        data_xyz = jitter_perturbation_point_cloud(data_xyz)
    elif opt == 3:  # 随机缩放
        data_xyz = random_scale(data_xyz)

    # data_aug = torch.hstack([data_xyz, data_f])
    data_aug = torch.cat((data_xyz, data_f), -1)

    data_aug = torch.cat((data.permute(0, 2, 1), data_aug), 0)

    data_aug_t = data_aug
    # data_aug_t = torch.transpose(data_aug, 2, 1)
    # data_aug_t = torch.reshape(data_aug, [-1, 8, num_points])
    # print(data_aug_t.shape)
    # data_aug_t = torch.reshape(data_aug_t, [-1, 8, num_points])
    # print(data_aug_t.shape)
    # data_aug_t = data_aug_t.to('cuda')
    # mlp = nn.Linear(f_dim, 1, bias=False).cuda()
    # att_activation = mlp(data_aug_t)
    # # print(att_activation.shape)
    # att_activation = torch.transpose(att_activation, 2, 1)
    # # print(att_activation.shape)
    # att_scores = torch.nn.Softmax(dim=-1)(att_activation)
    # # print(att_scores.shape)
    # data_aug = torch.multiply(data_aug, att_scores)

    data_aug = data_aug.permute(0, 2, 1)
    return data_aug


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
    )
    jittered_data = torch.add(jittered_data, pc)
    return jittered_data


def random_scale(pc, scale_low=0.8, scale_high=1.25):
    B, N, C = pc.shape
    scale = np.random.uniform(scale_low, scale_high, 1)
    scale = torch.from_numpy(scale).type(
        torch.FloatTensor
    )
    pc = pc * scale
    return pc

'''
class S3DIS(data.Dataset):
    def __init__(self, num_points, train=True, download=False, data_precent=1.0):
        super().__init__()
        self.data_precent = data_precent
        self.folder = "data/indoor3d_sem_seg_hdf5_data"
        self.data_dir = os.path.join(BASE_DIR, self.folder)
        print(self.data_dir)
        self.url = (
            "https://shapenet.cs.stanford.edu/media/indoor3d_sem_seg_hdf5_data.zip"
        )

        if download and not os.path.exists(self.data_dir):
            zipfile = os.path.join(BASE_DIR, os.path.basename(self.url))
            subprocess.check_call(
                shlex.split("curl {} -o {}".format(self.url, zipfile))
            )

            subprocess.check_call(
                shlex.split("unzip {} -d {}".format(zipfile, BASE_DIR))
            )

            subprocess.check_call(shlex.split("rm {}".format(zipfile)))

        self.train, self.num_points = train, num_points

        all_files = _get_data_files(os.path.join(self.data_dir, "all_files.txt"))
        room_filelist = _get_data_files(
            os.path.join(self.data_dir, "room_filelist.txt")
        )

        data_batchlist, label_batchlist = [], []
        for f in all_files:
            data, label = _load_data_file(os.path.join(BASE_DIR, 'data', f))
            data_batchlist.append(data)
            label_batchlist.append(label)

        data_batches = np.concatenate(data_batchlist, 0)
        labels_batches = np.concatenate(label_batchlist, 0)
        # 筛选出文件名中包含“Area_5”的作为测试集
        test_area = "Area_5"
        train_idxs, test_idxs = [], []
        for i, room_name in enumerate(room_filelist):
            if test_area in room_name:
                test_idxs.append(i)
            else:
                train_idxs.append(i)

        if self.train:
            self.points = data_batches[train_idxs, ...]
            self.labels = labels_batches[train_idxs, ...]
        else:
            self.points = data_batches[test_idxs, ...]
            self.labels = labels_batches[test_idxs, ...]

    def __getitem__(self, idx):
        pt_idxs = np.arange(0, self.num_points)
        np.random.shuffle(pt_idxs)

        current_points = torch.from_numpy(self.points[idx, pt_idxs].copy()).type(
            torch.FloatTensor
        )
        current_labels = torch.from_numpy(self.labels[idx, pt_idxs].copy()).type(
            torch.LongTensor
        )
        return current_points, current_labels

    def __len__(self):
        return int(self.points.shape[0] * self.data_precent)

    def set_num_points(self, pts):
        self.num_points = pts

    def randomize(self):
        pass
'''
class S3DIS(data.Dataset):
    def __init__(
        self,
        num_points,
        root="H:/pointcloud/Py-Projects/DGACN/DGCNN/data/s3dis",
        train=True,
        test_area=5,
        data_percent=1.0,
        label_col=-1,
        block_size=1.0,
        sample_rate=20
    ):
        super().__init__()

        self.num_points = num_points
        self.root = root
        self.train = train
        self.test_area = int(test_area)
        self.data_percent = data_percent
        self.label_col = label_col
        self.block_size = block_size
        self.sample_rate = sample_rate

        self.files = []
        area_prefix = f"{self.test_area}_"

        for file_name in os.listdir(self.root):
            if file_name.endswith(".npy"):
                file_path = os.path.join(self.root, file_name)

                # 文件名格式示例：1_office_1.npy, 5_hallway_2.npy
                is_test_area = file_name.startswith(area_prefix)

                if self.train:
                    if not is_test_area:
                        self.files.append(file_path)
                else:
                    if is_test_area:
                        self.files.append(file_path)

        self.files = sorted(self.files)

        if len(self.files) == 0:
            raise RuntimeError(
                f"No npy files found in {self.root} for "
                f"{'training' if self.train else 'testing'} with test_area={self.test_area}. "
                f"Please check whether files start with '{area_prefix}', such as '{area_prefix}office_1.npy'."
            )

        if self.data_percent < 1.0:
            keep_num = max(1, int(len(self.files) * self.data_percent))
            self.files = self.files[:keep_num]

        self.points_list = []
        self.labels_list = []
        self.room_names = []

        for file_path in self.files:
            arr = np.load(file_path)

            if arr.ndim != 2:
                raise ValueError(f"Invalid npy shape in {file_path}: {arr.shape}")

            labels = arr[:, self.label_col].astype(np.int64)
            points = np.delete(arr, self.label_col, axis=1).astype(np.float32)

            # Convert labels from 1–13 to 0–12 if necessary
            if labels.min() == 1 and labels.max() == 13:
                labels = labels - 1

            # Keep only valid S3DIS labels: 0–12
            valid_mask = (labels >= 0) & (labels < 13)

            if np.sum(valid_mask) == 0:
                print(f"Skip file with no valid labels: {file_path}")
                continue

            points = points[valid_mask]
            labels = labels[valid_mask]

            self.points_list.append(points)
            self.labels_list.append(labels)
            room_name = os.path.splitext(os.path.basename(file_path))[0]
            self.room_names.append(room_name)


        print("=" * 60)
        print("S3DIS npy dataset loaded")
        print("Root:", self.root)
        print("Train:", self.train)
        print("Test area:", self.test_area)
        print("Number of rooms:", len(self.files))
        print("Example file:", os.path.basename(self.files[0]))
        print("Example points shape:", self.points_list[0].shape)
        print("Example labels shape:", self.labels_list[0].shape)
        print("=" * 60)

    def __getitem__(self, idx):
        # If sample_rate > 1, multiple blocks are sampled from the same room
        room_idx = idx % len(self.points_list)

        points = self.points_list[room_idx]  # [N, C], e.g., xyzrgb
        labels = self.labels_list[room_idx]  # [N]
        room_name = self.room_names[room_idx]

        num_available = points.shape[0]

        block_size = self.block_size if hasattr(self, "block_size") else 1.0
        max_try = 10
        selected_indices = None

        for _ in range(max_try):
            center_idx = np.random.choice(num_available)
            center = points[center_idx, 0:3]

            block_min_x = center[0] - block_size / 2.0
            block_max_x = center[0] + block_size / 2.0
            block_min_y = center[1] - block_size / 2.0
            block_max_y = center[1] + block_size / 2.0

            block_mask = (
                    (points[:, 0] >= block_min_x) &
                    (points[:, 0] <= block_max_x) &
                    (points[:, 1] >= block_min_y) &
                    (points[:, 1] <= block_max_y)
            )

            block_indices = np.where(block_mask)[0]

            if block_indices.shape[0] > 100:
                selected_indices = block_indices
                break

        if selected_indices is None:
            selected_indices = np.arange(num_available)

        if selected_indices.shape[0] >= self.num_points:
            choice = np.random.choice(selected_indices, self.num_points, replace=False)
        else:
            choice = np.random.choice(selected_indices, self.num_points, replace=True)

        current_points = points[choice].copy()
        current_labels = labels[choice].copy()

        current_points = torch.from_numpy(current_points).float()
        current_labels = torch.from_numpy(current_labels).long()

        return current_points, current_labels, room_name

    def __len__(self):
        return len(self.points_list) * self.sample_rate

    def set_num_points(self, pts):
        self.num_points = pts

    def randomize(self):
        pass


if __name__ == '__main__':
    train = ModelNet40(1024)
    test = ModelNet40(1024, 'test')
    data, label = train[0]
    print(data.shape)
    print(label.shape)

    datapath = 'D:/python baseline/pytorch/dgcnn.pytorch-master/data/shapenetcore_partanno_segmentation_benchmark_v0/'
    # get_segmentation_classes(datapath)
    d = ShapeNetPart(root=datapath, class_choice=['Chair'])
    print('1', len(d))
    ps, seg = d[0]
    print(ps.size(), ps.type(), seg.size(), seg.type())

    train = S3DIS(4096)
    test = S3DIS(4096, False)
    data, seg = train[0]
    print(data.shape)
    print(seg.shape)
