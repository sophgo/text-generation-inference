import torch
import os
import copy
import numpy as np
import torch.nn.functional as F

tpu_pth = '/workspace/dumped_tensors/0/tpu/'
gpu_pth = '/workspace/dumped_tensors/0/gpu/'

def split_files_by_stage():
    tpu_files = os.listdir(tpu_pth)
    tpu_files.sort(key=lambda x: int(x.split('_')[0]))
    gpu_files = os.listdir(gpu_pth)
    gpu_files.sort(key=lambda x: int(x.split('_')[0]))
    tpu_staged_files = []
    gpu_staged_files = []
    file_list = []
    for item in tpu_files:
        file_list.append(item)
        if item.endswith('FlashLlamaModel_output.pth'):
            tpu_staged_files.append(copy.deepcopy(file_list))
            file_list.clear()
    tpu_staged_files.append(copy.deepcopy(file_list))
    file_list.clear()
    for item in gpu_files:
        file_list.append(item)
        if item.endswith('FlashLlamaModel_output.pth'):
            gpu_staged_files.append(copy.deepcopy(file_list))
            file_list.clear()
    gpu_staged_files.append(copy.deepcopy(file_list))
    return tpu_staged_files, gpu_staged_files

def get_all_files():
    tpu_files = os.listdir(tpu_pth)
    tpu_files.sort(key=lambda x: int(x.split('_')[0]))
    gpu_files = os.listdir(gpu_pth)
    gpu_files.sort(key=lambda x: int(x.split('_')[0]))
    return tpu_files, gpu_files

def get_stage_files(stage):
    tpu_files, gpu_files = split_files_by_stage()
    return tpu_files[stage], gpu_files[stage]

def print_files(num):
    tpu_files = os.listdir(tpu_pth)
    tpu_files.sort(key=lambda x: int(x.split('_')[0]))
    gpu_files = os.listdir(gpu_pth)
    gpu_files.sort(key=lambda x: int(x.split('_')[0]))
    print(f'=========== total: {len(tpu_files)} ==============')
    print(tpu_files[:num])
    print(f'=========== total: {len(gpu_files)} ==============')
    print(gpu_files[:num])

def compare_tensor(tpu_name, gpu_name, idx):
    tpu_data = torch.load(os.path.join(tpu_pth, tpu_name), map_location='cpu')
    gpu_data = torch.load(os.path.join(gpu_pth, gpu_name), map_location='cpu')
    print(f'-- tpu_data_num: {len(tpu_data)}, gpu_data_num: {len(gpu_data)} --')
    tpu_data = tpu_data[idx]
    gpu_data = gpu_data[idx]
    print(f'==== tpu_data: {tpu_data.shape}')
    print(tpu_data)
    print(f'\n==== gpu_data: {gpu_data.shape}')
    print(gpu_data)
    print(f'\n==== diff ====')
    print(abs(gpu_data-tpu_data))

def compare_all(tpu_name, gpu_name):
    tpu_data = torch.load(os.path.join(tpu_pth, tpu_name), map_location='cpu')
    gpu_data = torch.load(os.path.join(gpu_pth, gpu_name), map_location='cpu')
    print(f'------------------------------ tpu_data_num: {len(tpu_data)}, gpu_data_num: {len(gpu_data)} --')
    for idx in range(len(tpu_data)):
        _tpu_data = tpu_data[idx]
        _gpu_data = gpu_data[idx]
        print(f'======== idx: {idx} =========')
        if isinstance(_tpu_data, torch.Tensor) and isinstance(_gpu_data, torch.Tensor):
            print(f'== tpu_data: {_tpu_data.shape}, gpu_data: {_gpu_data.shape} ==')
            print(_tpu_data)
            print(_gpu_data)
            if _tpu_data.shape != _gpu_data.shape:
                continue
            print(f'==== diff ====')
            print(abs(_gpu_data-_tpu_data))
            print(f'==== cos sim ====')
            print(F.cosine_similarity(_gpu_data.to(torch.float).flatten(), _tpu_data.to(torch.float).flatten(), dim=0))

# tpu_fs, gpu_fs = split_files_by_stage()
# print(tpu_fs)
# print(gpu_fs)


# tpu_files, gpu_files = get_all_files()
# print(f'=========== files list ============')
# print(tpu_files)
# print(gpu_files)

# torch.set_printoptions(sci_mode=False, precision=8)

tpu_file = '73_2_0_FlashLlamaModel_output.pth'
gpu_file = '63_2_0_FlashLlamaModel_output.pth'
# compare_tensor(tpu_file, gpu_file, 3)
compare_all(tpu_file, gpu_file)
