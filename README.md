交通速度数据集处理与邻接矩阵生成：基于 METR-LA、PEMS-BAY、PEMSD7L、PEMSD7M 的完整代码指南
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e50089c4eed8495dad97281b37279319.png)


**交通速度数据集（METR-LA、PEMS-BAY、PEMSD7L、PEMSD7M），含：原始数据，通过滑动窗口划分train、val、test数据代码，根据距离和连接关系生成邻接矩阵代码。
添加了npz_to_csv代码，目的是查看数据**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e4b9594b657f4ae685e2a581ccc81027.png)
# 🚗 交通速度数据集处理与邻接矩阵生成：基于 METR-LA、PEMS-BAY、PEMSD7L、PEMSD7M 的完整代码指南

---

## 📁 数据集结构与文件说明

### 文件目录结构：

```
traffic_speed_dataset/
├── METR-LA/
│   ├── generate_training_data.py
│   └── metr-la.h5
├── PEMS-BAY/
│   ├── generate_training_data.py
│   └── pems-bay.h5
└── utils/
    ├── npz_to_csv.py
    ├── sliding_window_split.py
    └── adjacency_matrix.py
```

---

## 📊 一、原始数据加载与预处理

### 1. `generate_training_data.py` 示例（METR-LA）

```python
import h5py
import numpy as np

def load_traffic_data(file_path):
    with h5py.File(file_path, 'r') as f:
        data = f['data'][:]
        timestamps = f['date'][:]
    return data, timestamps

if __name__ == '__main__':
    file_path = 'metr-la.h5'
    data, timestamps = load_traffic_data(file_path)
    print(f"Data shape: {data.shape}")
    print(f"Timestamps shape: {timestamps.shape}")
```

---

## 🔪 二、滑动窗口划分训练、验证、测试集

### 2. `sliding_window_split.py`

```python
import numpy as np

def sliding_window_split(data, window_size, stride=1, train_ratio=0.6, val_ratio=0.2):
    n_samples = (len(data) - window_size) // stride + 1
    X = []
    y = []

    for i in range(0, n_samples * stride, stride):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])

    X = np.array(X)
    y = np.array(y)

    # 划分训练、验证、测试集
    total_size = len(X)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)

    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:train_size+val_size], y[train_size:train_size+val_size]
    X_test, y_test = X[train_size+val_size:], y[train_size+val_size:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

if __name__ == '__main__':
    data = np.random.rand(1000, 10)  # 示例数据，实际应替换为真实数据
    window_size = 12
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = sliding_window_split(data, window_size)
    print(f"Train set shape: {X_train.shape}, {y_train.shape}")
    print(f"Validation set shape: {X_val.shape}, {y_val.shape}")
    print(f"Test set shape: {X_test.shape}, {y_test.shape}")
```

---

## 🔄 三、根据距离和连接关系生成邻接矩阵

### 3. `adjacency_matrix.py`

```python
import numpy as np
import scipy.sparse as sp

def generate_adjacency_matrix(distance_file, sensor_ids, normalized_k=0.1):
    """
    Generate an adjacency matrix from a list of distances.
    :param distance_file: str, path to the txt file containing sensor distances.
    :param sensor_ids: list, list of sensor IDs.
    :param normalized_k: float, parameter for normalization.
    :return: np.ndarray, adjacency matrix.
    """
    with open(distance_file, 'r') as f:
        lines = f.readlines()
        num_sensors = len(sensor_ids)
        dist_mx = np.zeros((num_sensors, num_sensors), dtype=np.float32)
        dist_mx[:] = np.inf
        for line in lines:
            _, sensor_id, neighbor_sensor_id, distance = line.strip().split(' ')
            if sensor_id not in sensor_ids or neighbor_sensor_id not in sensor_ids:
                continue
            dist_mx[sensor_ids.index(sensor_id)][sensor_ids.index(neighbor_sensor_id)] = float(distance)
            dist_mx[sensor_ids.index(neighbor_sensor_id)][sensor_ids.index(sensor_id)] = float(distance)

    distances = dist_mx[~np.isinf(dist_mx)].flatten()
    std = distances.std()
    adj_mx = np.exp(-np.square(dist_mx / std))
    # Make the adjacent matrix symmetric by taking the max.
    adj_mx = np.maximum.reduce([adj_mx, adj_mx.T])

    # Sets entries that lower than a threshold, i.e., k, to zero for sparsity.
    adj_mx[adj_mx < normalized_k] = 0

    return adj_mx

if __name__ == '__main__':
    distance_file = 'data/sensor_graph/adj_mx.txt'  # 替换为你的距离文件路径
    sensor_ids = ['sensor_1', 'sensor_2', 'sensor_3']  # 替换为你的传感器ID列表
    adj_mx = generate_adjacency_matrix(distance_file, sensor_ids)
    print("Adjacency Matrix:\n", adj_mx)
```

---

## 📝 四、将 `.npz` 文件转换为 `.csv` 文件以便查看

### 4. `npz_to_csv.py`

```python
import numpy as np
import pandas as pd

def npz_to_csv(npz_file, csv_file):
    data = np.load(npz_file)
    df = pd.DataFrame(data=data['arr_0'])
    df.to_csv(csv_file, index=False)

if __name__ == '__main__':
    npz_file = 'data.npz'  # 替换为你的 .npz 文件路径
    csv_file = 'data.csv'  # 输出的 .csv 文件路径
    npz_to_csv(npz_file, csv_file)
    print(f"Converted {npz_file} to {csv_file}")
```

---

### 注意事项：

- 确保所有依赖项已安装：`numpy`, `pandas`, `scipy`, `h5py`。
- 根据实际数据集调整参数，如 `window_size`, `stride`, `normalized_k` 等。
- 对于不同的数据集（如 METR-LA、PEMS-BAY、PEMSD7L、PEMSD7M），可能需要调整部分代码以适应其特定格式和特性。

---

## 📚 六、参考

- [METR-LA 数据集官方文档](https://github.com/liyaguang/DCRNN)
- [PEMS-BAY 数据集官方文档](https://github.com/liyaguang/DCRNN)
- [Scikit-learn 官方文档](https://scikit-learn.org/stable/)
- [NumPy 官方文档](https://numpy.org/doc/stable/)
- [Pandas 官方文档](https://pandas.pydata.org/docs/)

---


