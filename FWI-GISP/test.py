# -*- coding: utf-8 -*-
"""
FWI-GISP

Created on Jan 2025

@author: Dora Liu

"""

from func.data import *
from path_config import *
from func.utils import *
from func.data_reader import batch_read_matfile, batch_read_npyfile, single_read_matfile, single_read_npyfile
from Net.FWI_GISP import *
from Net.FWI_GISPseg import *
import matplotlib.pyplot as plt
import time
import lpips
import numpy as np
import torch
import torch.utils.data as data_utils
import glob
import matplotlib
matplotlib.use('TkAgg')


def load_dataset():
    '''
    Load the testing data according to the parameters in "param_config"

    :return:    A triplet: datasets loader, seismic gathers and velocity models
    '''

    print("---------------------------------")
    print("· Loading the datasets...")
    if dataset_name in ['SEGSalt', 'SEGSimulation']:
        data_set, label_sets = batch_read_matfile(data_dir, 1 if dataset_name == 'SEGSalt'
                                                              else 1601, test_size, "test")
    else:
        data_set, label_sets = batch_read_npyfile(data_dir, 1, test_size // 500, "test")
        for i in range(data_set.shape[0]):
            vm = label_sets[0][i][0]
            max_velocity, min_velocity = np.max(vm), np.min(vm)
            label_sets[0][i][0] = (vm - min_velocity) / (max_velocity - min_velocity)

    print("· Number of seismic gathers included in the testing set: {}.".format(test_size))
    print("· Dimensions of seismic data: ({},{},{},{}).".format(test_size, inchannels, data_dim[0], data_dim[1]))
    print("· Dimensions of velocity model: ({},{},{},{}).".format(test_size, classes, model_dim[0], model_dim[1]))
    print("---------------------------------")

    seis_and_vm = data_utils.TensorDataset(torch.from_numpy(data_set).float(),
                                           torch.from_numpy(label_sets[0]).float())
    seis_and_vm_loader = data_utils.DataLoader(seis_and_vm, batch_size=test_batch_size, shuffle=True)

    return seis_and_vm_loader, data_set, label_sets

def determine_network(external_model_src="", model_type="FWI_GISP"):
    '''
    Request a network object and import an external network, or create an initialized network

    :param external_model_src:  External pkl file path
    :param model_type:          The main model used, this model is differentiated based on different papers.
                                The available key model keywords are
                                [DDNet | DDNet70 | InversionNet | FCNVMB | SDNet | SDNet70]
    :return:                    A triplet: model object, GPU environment object and optimizer
    '''

    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    gpus = [0]
    print("CUDA Available:", cuda_available)
    if cuda_available:
        print("Using Device:", device)
        print("GPU Name:", torch.cuda.get_device_name(0))
        print("GPU Memory Allocated:", torch.cuda.memory_allocated(0) / 1024 ** 2, "MB")
        print("GPU Memory Cached:", torch.cuda.memory_reserved(0) / 1024 ** 2, "MB")
    else:
        print("Using CPU")
    # Network initialization
    if model_type == "FWI_GISPseg":
        net_model = SEGGISP(
            in_channels=inchannels,
            n_classes=classes
        )
    elif model_type == "FWI_GISP":
        net_model = FWI_GISP(
            in_channels=inchannels,
            n_classes=classes
        )
        net_model.enable_visualization = False
    elif model_type == "DDNet":
        net_model = DDNetModel(n_classes=classes,
                               in_channels=inchannels,
                               is_deconv=True,
                               is_batchnorm=True)

    elif model_type == "DDNet70":
        net_model = DDNet70Model(n_classes=classes,
                                 in_channels=inchannels,
                                 is_deconv=True,
                                 is_batchnorm=True)
    elif model_type == "SDNet":
        net_model = SDNetModel(n_classes=classes,
                               in_channels=inchannels,
                               is_deconv=True,
                               is_batchnorm=True)
    elif model_type == "SDNet70":
        net_model = SDNet70Model(n_classes=classes,
                                 in_channels=inchannels,
                                 is_deconv=True,
                                 is_batchnorm=True)
    elif model_type == "InversionNet":
        net_model = InversionNet()
    elif model_type in ["ABA", "ABA-FWI", "ABA_FWI"]:
        net_model = ABA_FWI()
    elif model_type == "FCNVMB":
        net_model = FCNVMB(n_classes=classes,
                           in_channels=inchannels,
                           is_deconv=True,
                           is_batchnorm=True)
    else:
        net_model = None
        print(
            'The "model_type" parameter selected in the determine_network(...)'
            ' is the undefined network model keyword! Please check!')
        exit(0)

    # Inherit the previous network structure
    if external_model_src != "":
        net_model = model_reader(net=net_model, device=device, save_src=external_model_src)

    # Allocate GPUs and set optimizers
    if torch.cuda.is_available():
        net_model = torch.nn.DataParallel(net_model.cuda(), device_ids=gpus)

    optimizer = torch.optim.Adam(net_model.parameters(), lr=learning_rate)

    return net_model, device, optimizer
def batch_test(model_path, model_type="FWI_GISP", save_dir="predicted_models"):
    import os
    import numpy as np
    import time
    import lpips
    import torch
    import scipy.io

    # 创建保存目录（如果不存在）
    os.makedirs(save_dir, exist_ok=True)

    loader, seismic_gathers, velocity_models = load_dataset()

    # ⭐ 自动确定样本总数
    num_samples = len(loader.dataset)
    print("Loading test model:{}".format(model_path))
    model_net, device, optimizer = determine_network(model_path, model_type=model_type)

    # 切换为评估模式
    model_net.eval()

    all_predictions = []

    # ⭐ 根据样本总数来初始化数组，而不是 test_size
    mse_record = np.zeros((1, num_samples), dtype=float)
    mae_record = np.zeros((1, num_samples), dtype=float)
    uqi_record = np.zeros((1, num_samples), dtype=float)
    lpips_record = np.zeros((1, num_samples), dtype=float)
    ssim_record = np.zeros((1, num_samples), dtype=float)
    psnr_record = np.zeros((1, num_samples), dtype=float)
    local_mse_record = np.zeros((1, num_samples), dtype=float)
    local_mae_record = np.zeros((1, num_samples), dtype=float)

    counter = 0
    lpips_object = lpips.LPIPS(net='alex', version="0.1")

    cur_node_time = time.time()

    for i, (seis_image, gt_vmodel) in enumerate(loader):


        if torch.cuda.is_available():
            seis_image = seis_image.cuda(non_blocking=True)
            gt_vmodel = gt_vmodel.cuda(non_blocking=True)

        # 预测
        model_net.eval()
        if model_type in ["FWI_GISP"]:
            [outputs, _] = model_net(seis_image, model_dim)
        elif model_type in ["FWI_GISPseg"]:
            outputs= model_net(seis_image, model_dim)

        elif model_type in ["DDNet", "DDNet70"]:
            [outputs, _] = model_net(seis_image, model_dim)
        elif model_type in ["SDNet", "SDNet70"]:
            outputs = model_net(seis_image, model_dim)
        elif model_type == "InversionNet":
            outputs = model_net(seis_image)
        elif model_type == "FCNVMB":
            outputs = model_net(seis_image, model_dim)
        elif model_type in ["ABA", "ABA-FWI", "ABA_FWI"]:
            outputs = model_net(seis_image)
        else:
            print('The "model_type" parameter selected in the batch_test(...) is undefined! Please check!')
            exit(0)

        pd_vmodel = outputs.cpu().detach().numpy()
        pd_vmodel = np.where(pd_vmodel > 0.0, pd_vmodel, 0.0)

        all_predictions.append(pd_vmodel)

        gt_vmodel = gt_vmodel.cpu().detach().numpy()

        batch_size = pd_vmodel.shape[0]

        for k in range(batch_size):
            pd_vmodel_of_k = pd_vmodel[k, 0, :, :]
            gt_vmodel_of_k = gt_vmodel[k, 0, :, :]

            mse_record[0, counter] = run_mse(pd_vmodel_of_k, gt_vmodel_of_k)
            mae_record[0, counter] = run_mae(pd_vmodel_of_k, gt_vmodel_of_k)
            uqi_record[0, counter] = run_uqi(gt_vmodel_of_k, pd_vmodel_of_k)
            lpips_record[0, counter] = run_lpips(gt_vmodel_of_k, pd_vmodel_of_k, lpips_object)
            ssim_record[0, counter] = SSIM(gt_vmodel_of_k, pd_vmodel_of_k)
            psnr_record[0, counter] = PSNR(gt_vmodel_of_k, pd_vmodel_of_k)
            edge = extract_contours(gt_vmodel_of_k)
            print('The %d testing MSE: %.4f\tMAE: %.4f\tUQI: %.4f\tLPIPS: %.4f\tSSIM: %.4f\tPSNR: %.4f\tLocal-MSE: %.4f\tLocal-MAE: %.4f' %
                  (counter, mse_record[0, counter], mae_record[0, counter],
                   uqi_record[0, counter], lpips_record[0, counter],
                   ssim_record[0, counter], psnr_record[0, counter],local_mse_record[0, counter], local_mae_record[0, counter]))

            if counter % 5992 == 0:
                if dataset_name in ['SEGSalt', 'SEGSimulation']:
                    pain_seg_seismic_data(seis_image[k, 14, :, :].cpu().numpy())
                    pain_seg_velocity_model(gt_vmodel_of_k, np.min(gt_vmodel_of_k), np.max(gt_vmodel_of_k))
                    pain_seg_velocity_model(pd_vmodel_of_k, np.min(pd_vmodel_of_k), np.max(pd_vmodel_of_k))
                else:
                    pain_openfwi_seismic_data(seis_image[k, 2, :, :].cpu().numpy())
                    pain_openfwi_velocity_model(gt_vmodel_of_k, np.min(gt_vmodel_of_k), np.max(gt_vmodel_of_k))
                    pain_openfwi_velocity_model(pd_vmodel_of_k, np.min(pd_vmodel_of_k), np.max(pd_vmodel_of_k))

            counter += 1

    time_elapsed = time.time() - cur_node_time

    all_predictions = np.concatenate(all_predictions, axis=0)

    # 保存为 .mat 文件，变量名为 'Prediction'
    save_path = os.path.join(save_dir, "predicted_velocity_models.mat")
    scipy.io.savemat(save_path, {'Prediction': all_predictions})
    print(f"Predicted velocity models saved to: {save_path}")

    print(f"Min value: {np.min(all_predictions)}, Max value: {np.max(all_predictions)}")
    print("The average of MSE: {:.6f}".format(mse_record.mean()))
    print("The average of MAE: {:.6f}".format(mae_record.mean()))
    print("The average of UQI: {:.6f}".format(uqi_record.mean()))
    print("The average of LIPIS: {:.6f}".format(lpips_record.mean()))
    print("The average of SSIM: {:.6f}".format(ssim_record.mean()))
    print("The average of PSNR: {:.6f}".format(psnr_record.mean()))
    print("The average of Local MSE: {:.6f}".format(local_mse_record.mean()))
    print("The average of Local MAE: {:.6f}".format(local_mae_record.mean()))
    print("-----------------")
    print("Time-consuming testing of batch samples: {:.6f}".format(time_elapsed))
    print("Average test-consuming per sample: {:.6f}".format(time_elapsed / test_size))



def single_test(model_path, select_id, train_or_test = "test", model_type = "FWI_GISP"):
    '''
    Batch testing for single seismic data

    :param model_path:              Model path
    :param select_id:               The ID of the selected data. if it is openfwi, here is a pair,
                                    e.g. [11, 100], otherwise it is just a single number, e.g. 56.
    :param train_or_test:           Whether the data set belongs to the training set or the testing set
    :param model_type:              The main model used, this model is differentiated based on different papers.
                                    The available key model keywords are
                                    [DDNet70 | DDNet | InversionNet | FCNVMB| SDNet70 | SDNet]
    :return:
    '''

    print("Loading test model:{}".format(model_path))
    model_net, device, optimizer = determine_network(model_path, model_type=model_type)

    if dataset_name in ['SEGSalt', 'SEGSimulation']:
        seismic_data, velocity_model, _ = single_read_matfile(data_dir, data_dim, model_dim, select_id, train_or_test = train_or_test)
        max_velocity, min_velocity = np.max(velocity_model), np.min(velocity_model)
    else:
        seismic_data, velocity_model, _ = single_read_npyfile(data_dir, select_id, train_or_test = train_or_test)
        max_velocity, min_velocity = np.max(velocity_model), np.min(velocity_model)
        velocity_model = (velocity_model - np.min(velocity_model)) / (np.max(velocity_model) - np.min(velocity_model))

    lpips_object = lpips.LPIPS(net='alex', version="0.1")


    # Convert numpy to tensor and load it to GPU
    seismic_data_tensor = torch.from_numpy(np.array([seismic_data])).float()
    if torch.cuda.is_available():
        seismic_data_tensor = seismic_data_tensor.cuda(non_blocking=True)

    # Prediction
    model_net.eval()
    cur_node_time = time.time()
    if model_type in ["DDNet", "DDNet70"]:
        [predicted_vmod_tensor, _] = model_net(seismic_data_tensor, model_dim)
    elif model_type in ["SDNet", "SDNet70"]:
        predicted_vmod_tensor = model_net(seismic_data_tensor, model_dim)
    elif model_type == "InversionNet":
        predicted_vmod_tensor = model_net(seismic_data_tensor)
    elif model_type == "FCNVMB":
        predicted_vmod_tensor = model_net(seismic_data_tensor, model_dim)
    elif model_type in ["ABA", "ABA-FWI", "ABA_FWI"]:
        predicted_vmod_tensor = model_net(seismic_data_tensor)
    elif model_type in ["FWI_GISP"]:
        predicted_vmod_tensor = model_net(seismic_data_tensor, model_dim)  # DeepLab只返回一个输出
    else:
        print('The "model_type" parameter selected in the single_test(...) '
              'is the undefined network model keyword! Please check!')
        exit(0)
    time_elapsed = time.time() - cur_node_time

    predicted_vmod = predicted_vmod_tensor.cpu().detach().numpy()[0][0]     # (1, 1, X, X)
    predicted_vmod = np.where(predicted_vmod > 0.0, predicted_vmod, 0.0)    # Delete bad points

    # -----------------------------
    # 保存预测速度模型和Ground Truth
    # -----------------------------
    test_result_dir = './VelocitySEGSalt/'
    os.makedirs(test_result_dir, exist_ok=True)

    # 保存预测结果
    np.save(os.path.join(test_result_dir, f'{model_type}_pred_{select_id}.npy'), predicted_vmod)
    # 保存Ground Truth
    if dataset_name in ['SEGSalt', 'SEGSimulation']:
        np.save(os.path.join(test_result_dir, f'GT_{select_id}.npy'), velocity_model)
    else:
        np.save(os.path.join(test_result_dir, f'GT_{select_id}.npy'),
                min_velocity + velocity_model * (max_velocity - min_velocity))




    mse   = run_mse(predicted_vmod, velocity_model)
    mae   = run_mae(predicted_vmod, velocity_model)
    uqi   = run_uqi(velocity_model, predicted_vmod)
    lpi = run_lpips(velocity_model, predicted_vmod, lpips_object)
    psnr = PSNR(velocity_model, predicted_vmod)
    ssim = SSIM(velocity_model, predicted_vmod)

    print('MSE: %.6f\nMAE: %.6f\nUQI: %.6f\nLPIPS: %.6f\nSSIM: %.6f\nPSNR: %.6f' % (mse, mae, uqi, lpi, ssim, psnr))
    print("-----------------")
    print("Time-consuming testing of a sample: {:.6f}".format(time_elapsed))

    # Show
    if dataset_name in ['SEGSalt', 'SEGSimulation']:
        pain_seg_seismic_data(seismic_data[15])
        pain_seg_velocity_model(velocity_model, min_velocity, max_velocity)
        pain_seg_velocity_model(predicted_vmod, min_velocity, max_velocity)

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.title("GT Velocity Contours")


        plt.subplot(1, 2, 2)
        plt.title("Predicted Velocity Contours")
        plt.show()

    else:
        pain_openfwi_seismic_data(seismic_data[3])
        minV = np.min(min_velocity + velocity_model * (max_velocity - min_velocity))
        maxV = np.max(min_velocity + velocity_model * (max_velocity - min_velocity))
        pain_openfwi_velocity_model(min_velocity + velocity_model * (max_velocity - min_velocity), minV, maxV)
        pain_openfwi_velocity_model(min_velocity + predicted_vmod * (max_velocity - min_velocity), minV, maxV)











if __name__ == "__main__":
    batch_of_single =1
    # |DDNet|DDNet70|InversionNet|FCNVMB|SDNet|SDNet70|FWI_GISP|ABA_FWI
    model_type = ("FWI_GISP")

    if batch_of_single == 1:
        # Batch test #
        batch_test("", model_type=model_type)

    else:
        # Single test #
        if dataset_name in ["SEGSalt", "SEGSimulation"]:
            # 1~10      :SEGSalt
            # 1601~1700 :SEGSimulation
            select_id = 7
        else:
            # [1~2, 0~499]
            select_id = [1,166]
        single_test("", select_id=select_id, model_type=model_type)

