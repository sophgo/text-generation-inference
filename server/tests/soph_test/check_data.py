import torch
import os
import copy
import numpy as np
import torch.nn.functional as F

tpu_pth = '/data/dumped_tensors/0/tpu-master/'
gpu_pth = '/data/dumped_tensors/0/tpu/'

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
    data_num = 1 if isinstance(tpu_data, torch.Tensor) else len(tpu_data)
    for idx in range(data_num):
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


tpu_files, gpu_files = get_all_files()
# print(f'=========== files list ============')
# print(tpu_files)
# print(gpu_files)
# with open('tmp.txt', 'w') as f:
#     f.write(str(tpu_files))
#     f.write(str(gpu_files))
# exit(0)

torch.set_printoptions(sci_mode=False, precision=4)

# tpu_file = '252_9_0_FlashLlamaLayer_output.pth'
# gpu_file = '214_0_0_FlashLlamaLayer_output.pth'

tpu_sel = list(filter(lambda x: 'FlashLlamaAttention_input' in x, tpu_files))
gpu_sel = list(filter(lambda x: 'FlashLlamaAttention_input' in x, gpu_files))

tpu_file = tpu_sel[2]
gpu_file = gpu_sel[2]
print(f'{tpu_file=}, {gpu_file=}')

# compare_tensor(tpu_file, gpu_file, 3)
# compare_all(tpu_file, gpu_file)

tpu_data = torch.load(os.path.join(tpu_pth, tpu_file), map_location='cpu')
gpu_data = torch.load(os.path.join(gpu_pth, gpu_file), map_location='cpu')
def print_data(data):
    data = [data] if isinstance(data, torch.Tensor) else data
    for idx, item in enumerate(data):
        if item is None:
            print(f'{idx}: {None}')
        elif isinstance(item, tuple):
            print(f'{idx}: {[t.shape for t in item]}')
        elif isinstance(item, torch.Tensor):
            if item.numel() < 20:
                print(f'{idx}: {item}')
            else:
                print(f'{idx}: {item.shape}')
        else:
            print(f'{idx}: {item}')

print_data(tpu_data)
print('='*50)
print_data(gpu_data)
print('-'*50)
tpu_sel_data = tpu_data[1]#[0][:8,0,0,:10]
gpu_sel_data = gpu_data[1]#[0][:8,0,0,:10]
print(tpu_sel_data)
print(gpu_sel_data)
print(F.cosine_similarity(tpu_sel_data.to(torch.float).flatten(), gpu_sel_data.to(torch.float).flatten(), dim=0))

