
"""
FWI-GISP

Created on Jan 2025

@author: Dora Liu
"""

import time
import torch
import numpy as np
from torch.utils.data import DataLoader
from Net.FWI_GISP import *
from Net.FWI_GISPseg import *
from param_config import *
from func.data import *
from func.utils import *
from path_config import *
from func.data_reader import *
from Net.FWI_GISP import DSPLoss   # 🔥 这里导入新的损失函数

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# -----------------------------
# GPU设置
# -----------------------------
cuda_available = torch.cuda.is_available()
device = torch.device("cuda" if cuda_available else "cpu")

# -----------------------------
# 网络和优化器
# -----------------------------
net = FWI_GISP()  # 可替换 InversionNet | ABA_Net|
#net = FWI-GISPseg()
net = net.to(device)

optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

# -----------------------------
# 预训练模型加载
# -----------------------------
if ReUse:
    print('***************** Loading pre-training model *****************')
    premodel_file = os.path.join(results_dir, PreModelname)
    net.load_state_dict(torch.load(premodel_file))
    net = net.to(device)
    print('Finish loading:', premodel_file)
# -----------------------------
# 数据加载
# -----------------------------
print('***************** Loading training dataset *****************')
dataset_dir = data_dir

use_mat_data = False

if use_mat_data:
    # 训练集
    trainSet = DatasetSEG(dataset_dir,
                           train_size,
                           1,
                           "train")

    valSet = DatasetSEG(dataset_dir,
                              ValSize,
                              1,
                              "test")
else:
    trainSet = Dataset_openfwi(dataset_dir, train_size, 1, "seismic", "train")
    valSet   = Dataset_openfwi(dataset_dir, ValSize, 1, "seismic", "test")

# train_loader = torch.utils.data.DataLoader(trainSet, batch_size=train_batch_size, shuffle=True)
train_loader = DataLoader(trainSet, batch_size=train_batch_size, shuffle=True)
# val_loader   = torch.utils.data.DataLoader(valSet, batch_size=train_batch_size)
val_loader = DataLoader(valSet, batch_size=train_batch_size, shuffle=True)



# -----------------------------
# 损失函数初始化
# -----------------------------
criterion = DSPLoss(
    #YOUR Setting
).to(device)

# -----------------------------
# 损失列表初始化
# -----------------------------
train_loss_list = np.array([])
val_loss_list = np.array([])
balance_list = np.array([])   # 🔥 记录边界 vs 内部的权重平衡
# -----------------------------
# 训练函数
# -----------------------------
def train(epoch):
    total_loss = 0.0
    net.train()


    for batch_idx, (seismic_datas, vmodels) in enumerate(train_loader):
        batch_start = time.time()

        seismic_datas = seismic_datas[0].to(device)
        vmodels = vmodels[0].to(device)


        optimizer.zero_grad()

        if NoiseFlag:
            # 添加高斯噪声
            noise_mean = 0
            noise_std = 0.15 # 0.01 0.03 0.05 0.1
            noise = torch.normal(mean=noise_mean, std=noise_std, size=seismic_datas.shape).to(device)
            seismic_datas_noisy = seismic_datas + noise  # 先保留原变量
            seismic_datas = seismic_datas_noisy

        label_dsp_dim = vmodels.shape[2:]
        outputs = net(seismic_datas, label_dsp_dim)
        outputs = outputs.to(torch.float32)

        # -----------------------------
        # 损失函数计算 (动态更新)
        # -----------------------------
        criterion.update_epoch(epoch)
        loss, balance, w_map = criterion(outputs, vmodels)

        if np.isnan(loss.item()):
            raise ValueError("loss is nan")

        loss.backward()
        optimizer.step()



        total_loss += loss.item()
        batch_time = time.time() - batch_start
        if batch_idx % 10 == 0:
            print(f"[Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} | Balance(edge={balance:.3f}, inside={1-balance:.3f}) "
                  f"| BatchTime: {batch_time:.3f}s")

    avg_loss = total_loss / len(train_loader)
    return avg_loss, balance

# -----------------------------
# 验证函数
# -----------------------------
def validate(epoch):
    total_loss = 0.0
    net.eval()

    with torch.no_grad():
        for seismic_datas, vmodels in val_loader:
            seismic_datas = seismic_datas[0].to(device)
            vmodels = vmodels[0].to(device)


            label_dsp_dim = vmodels.shape[2:]
            outputs = net(seismic_datas, label_dsp_dim)
            outputs = outputs.to(torch.float32)

            criterion.update_epoch(epoch)
            loss, _ , _ = criterion(outputs, vmodels)

            total_loss += loss.item()

    avg_loss = total_loss / len(val_loader)
    return avg_loss

# -----------------------------
# 训练主循环
# -----------------------------
print(f"Training size: {train_size}, Batch size: {train_batch_size}, Epochs: {thirdstage_epochs}, LR: {learning_rate:.5f}")
start = time.time()

for epoch in range(thirdstage_epochs):
    epoch_start = time.time()

    train_loss, balance = train(epoch)
    val_loss = validate(epoch)

    train_loss_list = np.append(train_loss_list, train_loss)
    val_loss_list = np.append(val_loss_list, val_loss)
    balance_list = np.append(balance_list, balance)

    print(f"Epoch [{epoch+1}/{thirdstage_epochs}], "
          f"Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}, "
          f"Balance(edge={balance:.3f}, inside={1-balance:.3f})")
    print(f"Epoch time: {(time.time() - epoch_start)//60:.0f}m {(time.time() - epoch_start)%60:.0f}s")
    # 保存模型
    if (epoch + 1) % SaveEpoch == 0:
        save_path = os.path.join(results_dir, f"{ModelName}_{dataset_name}_epoch{epoch+1}.pkl")
        torch.save(net.state_dict(), save_path)
        print(f"Model saved: {save_path}")

# -----------------------------
# 训练总耗时
# -----------------------------
total_time = time.time() - start
print(f"Training complete in {total_time//60:.0f}m {total_time%60:.0f}s")

# -----------------------------
# 保存训练和验证损失
# -----------------------------
font2 = {'family': 'Times New Roman', 'weight': 'normal', 'size': 17}
font3 = {'family': 'Times New Roman', 'weight': 'normal', 'size': 21}

save_results()

