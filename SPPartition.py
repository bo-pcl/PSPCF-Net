import os
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
from collections import Counter
import matplotlib.pyplot as plt


# =========================
# 1. 基本配置
# =========================

# S3DIS npy 文件夹路径
S3DIS_ROOT = r"H:\pointcloud\Py-Projects\DGACN\DGCNN\data\s3dis"

# 选择一个房间文件，例如：
# 5_office_1.npy
# 5_conferenceRoom_1.npy
# 5_hallway_1.npy
ROOM_FILE = "5_office_1.npy"

# 输出文件夹
SAVE_DIR = r"H:\pointcloud\Py-Projects\DGACN\superpoint_visualization"

# 超点数量，房间越大可以适当增大
NUM_SUPERPOINTS = 120

# 为了可视化速度，最多采样多少点
# 如果你的电脑性能好，可以改成 300000 或 500000
MAX_VIS_POINTS = 200000

# 超点图每个节点连接几个邻居
GRAPH_K = 5

# 是否对 xyz 进行归一化后聚类
NORMALIZE_XYZ = True


# =========================
# 2. S3DIS 颜色映射
# =========================

S3DIS_CLASS_NAMES = [
    "ceiling", "floor", "wall", "beam", "column",
    "window", "door", "chair", "table", "bookcase",
    "sofa", "board", "clutter"
]

S3DIS_COLOR_MAP = np.array([
    [0, 255, 255],      # ceiling
    [180, 180, 180],    # floor
    [255, 255, 0],      # wall
    [255, 0, 255],      # beam
    [0, 255, 0],        # column
    [0, 0, 255],        # window
    [255, 128, 0],      # door
    [255, 0, 0],        # chair
    [128, 64, 0],       # table
    [0, 128, 255],      # bookcase
    [160, 0, 255],      # sofa
    [128, 128, 128],    # board
    [120, 120, 120],    # clutter
], dtype=np.uint8)


# =========================
# 3. 工具函数
# =========================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def random_color_map(n_colors, seed=42):
    """
    生成随机颜色，用于不同超点着色。
    """
    rng = np.random.default_rng(seed)
    colors = rng.integers(30, 255, size=(n_colors, 3), dtype=np.uint8)
    return colors


def load_s3dis_npy(file_path, max_points=None):
    """
    读取 S3DIS npy 文件。
    支持格式：
    [N, 6] = xyzrgb
    [N, 7] = xyzrgb + label
    """
    arr = np.load(file_path)

    if arr.ndim != 2:
        raise ValueError(f"Invalid npy shape: {arr.shape}")

    if arr.shape[1] < 3:
        raise ValueError(f"Need at least xyz columns, but got shape: {arr.shape}")

    xyz = arr[:, :3].astype(np.float32)

    rgb = None
    labels = None

    if arr.shape[1] >= 6:
        rgb = arr[:, 3:6].astype(np.float32)

        # 如果 RGB 是 0~1，转成 0~255
        if rgb.max() <= 1.0:
            rgb = rgb * 255.0

        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if arr.shape[1] >= 7:
        labels = arr[:, -1].astype(np.int64)

        # 如果标签是 1~13，转成 0~12
        if labels.min() == 1 and labels.max() == 13:
            labels = labels - 1

        # 非法标签处理为 clutter
        labels[(labels < 0) | (labels > 12)] = 12

    # 可视化采样
    if max_points is not None and xyz.shape[0] > max_points:
        rng = np.random.default_rng(42)
        choice = rng.choice(xyz.shape[0], max_points, replace=False)
        xyz = xyz[choice]
        if rgb is not None:
            rgb = rgb[choice]
        if labels is not None:
            labels = labels[choice]

    return xyz, rgb, labels


def normalize_points(xyz):
    """
    对 xyz 做归一化，避免坐标尺度影响聚类。
    """
    xyz_norm = xyz.copy()
    xyz_norm = xyz_norm - xyz_norm.mean(axis=0, keepdims=True)
    scale = xyz_norm.std(axis=0, keepdims=True) + 1e-6
    xyz_norm = xyz_norm / scale
    return xyz_norm


def generate_demo_superpoints(xyz, n_superpoints=120):
    """
    用 MiniBatchKMeans 生成演示版超点标签。
    注意：这不是严格 VCCS，只用于论文示意图和可视化演示。
    """
    if NORMALIZE_XYZ:
        feat = normalize_points(xyz)
    else:
        feat = xyz

    n_superpoints = min(n_superpoints, xyz.shape[0])

    kmeans = MiniBatchKMeans(
        n_clusters=n_superpoints,
        random_state=42,
        batch_size=4096,
        n_init="auto"
    )

    superpoint_labels = kmeans.fit_predict(feat)
    return superpoint_labels.astype(np.int64)


def assign_superpoint_semantic_labels(superpoint_labels, point_labels):
    """
    根据点标签多数投票，给每个超点分配语义标签。
    """
    unique_sp = np.unique(superpoint_labels)
    sp_semantic_labels = []

    for sp_id in unique_sp:
        cls = point_labels[superpoint_labels == sp_id]
        if len(cls) == 0:
            sp_semantic_labels.append(12)
        else:
            major_cls = Counter(cls.tolist()).most_common(1)[0][0]
            sp_semantic_labels.append(major_cls)

    return np.array(sp_semantic_labels, dtype=np.int64), unique_sp


def compute_superpoint_centroids(xyz, superpoint_labels):
    """
    计算每个超点中心点。
    """
    unique_sp = np.unique(superpoint_labels)
    centroids = []

    for sp_id in unique_sp:
        pts = xyz[superpoint_labels == sp_id]
        centroids.append(pts.mean(axis=0))

    centroids = np.asarray(centroids, dtype=np.float32)
    return centroids, unique_sp


def build_superpoint_graph(centroids, k=5):
    """
    基于超点中心点构建 kNN 超点图。
    """
    M = centroids.shape[0]
    k = min(k, M - 1)

    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(centroids)
    _, indices = nbrs.kneighbors(centroids)

    edges = set()
    for i in range(M):
        for j in indices[i, 1:]:
            a, b = min(i, j), max(i, j)
            edges.add((a, b))

    return sorted(list(edges))


def compute_simple_superpoint_features(xyz, superpoint_labels):
    """
    构造简单超点特征，用于 t-SNE：
    centroid + std + point_count
    """
    unique_sp = np.unique(superpoint_labels)
    features = []

    for sp_id in unique_sp:
        pts = xyz[superpoint_labels == sp_id]
        centroid = pts.mean(axis=0)
        std = pts.std(axis=0)
        count = np.array([len(pts)], dtype=np.float32)
        feat = np.concatenate([centroid, std, count], axis=0)
        features.append(feat)

    return np.asarray(features, dtype=np.float32)


def write_ply_points(file_path, points, colors):
    """
    保存点云 PLY，可用 CloudCompare 打开。
    points: [N, 3]
    colors: [N, 3], uint8
    """
    points = points.astype(np.float32)
    colors = colors.astype(np.uint8)

    with open(file_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")


def write_ply_graph(file_path, points, colors, edges):
    """
    保存包含 edge 的 PLY。
    CloudCompare 一般可以读取顶点；部分版本可显示 edge。
    points: [M, 3]
    colors: [M, 3]
    edges: list of (i, j)
    """
    points = points.astype(np.float32)
    colors = colors.astype(np.uint8)

    with open(file_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write(f"element edge {len(edges)}\n")
        f.write("property int vertex1\n")
        f.write("property int vertex2\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")

        for i, j in edges:
            f.write(f"{i} {j} 180 180 180\n")


def save_tsne_png(sp_features, edges, colors, save_path):
    """
    保存超点特征 t-SNE 图。
    """
    perplexity = min(30, max(5, sp_features.shape[0] // 5))

    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto"
    )

    pts_2d = tsne.fit_transform(sp_features)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    # 画边
    for i, j in edges:
        ax.plot(
            [pts_2d[i, 0], pts_2d[j, 0]],
            [pts_2d[i, 1], pts_2d[j, 1]],
            color="lightgray",
            linewidth=0.5,
            alpha=0.5
        )

    ax.scatter(
        pts_2d[:, 0],
        pts_2d[:, 1],
        c=colors / 255.0,
        s=22,
        edgecolors="k",
        linewidths=0.2
    )

    ax.set_title("t-SNE Visualization of Superpoint Features", fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    return pts_2d


# =========================
# 4. 主程序
# =========================

def main():
    ensure_dir(SAVE_DIR)

    file_path = os.path.join(S3DIS_ROOT, ROOM_FILE)
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    room_name = os.path.splitext(ROOM_FILE)[0]
    room_save_dir = os.path.join(SAVE_DIR, room_name)
    ensure_dir(room_save_dir)

    print("=" * 60)
    print("Loading:", file_path)

    xyz, rgb, labels = load_s3dis_npy(file_path, max_points=MAX_VIS_POINTS)

    print("Loaded points:", xyz.shape)
    if rgb is not None:
        print("RGB available:", rgb.shape)
    if labels is not None:
        print("Labels available:", labels.shape)
        print("Label unique:", np.unique(labels))

    print("=" * 60)
    print("Generating demo superpoints...")

    superpoint_labels = generate_demo_superpoints(
        xyz,
        n_superpoints=NUM_SUPERPOINTS
    )

    unique_sp = np.unique(superpoint_labels)
    print("Number of superpoints:", len(unique_sp))

    # -------------------------
    # 图A：超点划分结果 PLY
    # -------------------------
    sp_colors = random_color_map(len(unique_sp), seed=42)
    sp_id_to_idx = {sp_id: i for i, sp_id in enumerate(unique_sp)}
    point_sp_colors = np.array(
        [sp_colors[sp_id_to_idx[sp_id]] for sp_id in superpoint_labels],
        dtype=np.uint8
    )

    partition_ply = os.path.join(room_save_dir, f"{room_name}_A_superpoint_partition.ply")
    write_ply_points(partition_ply, xyz, point_sp_colors)
    print("Saved:", partition_ply)

    # -------------------------
    # 原始语义标签 PLY，若存在 label
    # -------------------------
    if labels is not None:
        semantic_colors = S3DIS_COLOR_MAP[labels]
        semantic_ply = os.path.join(room_save_dir, f"{room_name}_semantic_label.ply")
        write_ply_points(semantic_ply, xyz, semantic_colors)
        print("Saved:", semantic_ply)

    # -------------------------
    # 图B-1：超点图结构 PLY
    # -------------------------
    centroids, unique_sp = compute_superpoint_centroids(xyz, superpoint_labels)
    edges = build_superpoint_graph(centroids, k=GRAPH_K)

    # 超点中心颜色：如果有语义标签，用语义颜色；否则用随机超点颜色
    if labels is not None:
        sp_semantic_labels, _ = assign_superpoint_semantic_labels(superpoint_labels, labels)
        centroid_colors = S3DIS_COLOR_MAP[sp_semantic_labels]
    else:
        centroid_colors = sp_colors

    centroid_ply = os.path.join(room_save_dir, f"{room_name}_B1_superpoint_centroids.ply")
    write_ply_points(centroid_ply, centroids, centroid_colors)
    print("Saved:", centroid_ply)

    graph_ply = os.path.join(room_save_dir, f"{room_name}_B1_superpoint_graph_edges.ply")
    write_ply_graph(graph_ply, centroids, centroid_colors, edges)
    print("Saved:", graph_ply)

    # -------------------------
    # 图B-2：超点特征 t-SNE
    # -------------------------
    sp_features = compute_simple_superpoint_features(xyz, superpoint_labels)

    tsne_png = os.path.join(room_save_dir, f"{room_name}_B2_superpoint_tsne.png")
    tsne_2d = save_tsne_png(sp_features, edges, centroid_colors, tsne_png)
    print("Saved:", tsne_png)

    # 保存 t-SNE 为 3D 点云，z=0，可用 CloudCompare 打开
    tsne_cloud = np.zeros((tsne_2d.shape[0], 3), dtype=np.float32)
    tsne_cloud[:, 0:2] = tsne_2d.astype(np.float32)
    tsne_cloud[:, 2] = 0.0

    tsne_ply = os.path.join(room_save_dir, f"{room_name}_B2_superpoint_tsne_cloud.ply")
    write_ply_graph(tsne_ply, tsne_cloud, centroid_colors, edges)
    print("Saved:", tsne_ply)

    print("=" * 60)
    print("All visualization files have been saved to:")
    print(room_save_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()