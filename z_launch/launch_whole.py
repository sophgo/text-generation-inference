import paramiko
import subprocess
import os
import threading

import argparse
from dataclasses import asdict

from z_launch.utils import (
    sync_folder,
    gen_cmd,
    execute_local_command,
    execute_remote_command,
)
from z_launch.cfg import (
    MASTER,
    SERVER1,
    SERVER2,
    SERVER4,
    MASTER_PORT,
    WORLD_SIZE,
    WORKSPACE,
    RANK_SERVER_MAP,
)
from z_launch.data_struct import Device, GpuEnvs, TpuEnvs


parser = argparse.ArgumentParser(description="Scripts to auto lauch TGI.")
parser.add_argument("--device", choices=["GPU", "TPU"], default='TPU', help="device to run TGI.")
parser.add_argument("--gencmd", action="store_false", help="Gen command but not run")
args = parser.parse_args()


def sync_project_all():
    sync_folder(
        os.path.join(MASTER.home_path, WORKSPACE), SERVER1, SERVER1.home_path
    )
    sync_folder(
        os.path.join(MASTER.home_path, WORKSPACE), SERVER2, SERVER2.home_path
    )
    sync_folder(
        os.path.join(MASTER.home_path, WORKSPACE), SERVER4, SERVER4.home_path
    )


def start_all(command, extr_cfg: dict, device: Device, dry=False):
    rank_threads = [0] * WORLD_SIZE
    for i in range(WORLD_SIZE):
        if device == Device.GPU:
            envs = GpuEnvs(
                RANK=i,
                WORLD_SIZE=WORLD_SIZE,
                MASTER_ADDR=MASTER.ip,
                MASTER_PORT=MASTER_PORT,
                LOCAL_RANK=i % 2,
                NCCL_SOCKET_IFNAME=RANK_SERVER_MAP[i].ifname,
            )
        elif device == Device.TPU:
            envs = TpuEnvs(
                RANK=i,
                WORLD_SIZE=WORLD_SIZE,
                MASTER_ADDR='\''+MASTER.ip+'\'',
                MASTER_PORT=MASTER_PORT,
                SOPHON_SOCKET_IFNAME=RANK_SERVER_MAP[i].ifname,
                CMODEL_DIST_ADDRS=",".join([MASTER.ip, SERVER1.ip, SERVER2.ip, SERVER4.ip]),
            )
        else:
            assert 0
        wrappered_cmd = gen_cmd(
            command=command, envs=envs, extr_cfg=extr_cfg, with_log=i != 0
        )
        print(f'{wrappered_cmd}')
        if i < 2:
            rank_threads[i] = threading.Thread(
                target=execute_local_command,
                args=(wrappered_cmd,),
            )
        else:
            rank_threads[i] = threading.Thread(
                target=execute_remote_command, args=(wrappered_cmd, RANK_SERVER_MAP[i])
            )
    if dry:
        return
    for i in range(WORLD_SIZE):
        rank_threads[i].start()
    for i in range(WORLD_SIZE):
        rank_threads[i].join()

def start_single(command, extr_cfg: dict, device: Device, local=False, dry=False):
    rank_thread = None
    for i in range(1):
        if device == Device.GPU:
            envs = GpuEnvs(
                RANK=i,
                WORLD_SIZE=WORLD_SIZE,
                MASTER_ADDR=MASTER.ip,
                MASTER_PORT=MASTER_PORT,
                LOCAL_RANK=i % 2,
                NCCL_SOCKET_IFNAME=RANK_SERVER_MAP[i].ifname,
            )
        elif device == Device.TPU:
            envs = TpuEnvs(
                RANK=i,
                WORLD_SIZE=WORLD_SIZE,
                MASTER_ADDR='\''+MASTER.ip+'\'',
                MASTER_PORT=MASTER_PORT,
                SOPHON_SOCKET_IFNAME=RANK_SERVER_MAP[i].ifname,
                CMODEL_DIST_ADDRS=",".join([MASTER.ip, SERVER1.ip, SERVER2.ip, SERVER4.ip]),
            )
        else:
            assert 0
        wrappered_cmd = gen_cmd(
            command=command, envs=envs, extr_cfg=extr_cfg, with_log=i != 0
        )
        print(wrappered_cmd)
        if local:
            rank_thread = threading.Thread(
                target=execute_local_command,
                args=(wrappered_cmd,),
            )
        else:
            rank_thread = threading.Thread(
                target=execute_remote_command, args=(wrappered_cmd, RANK_SERVER_MAP[i])
            )
    if dry:
        return
    return rank_thread

def gen_test_scripts(test_case:str, device:Device):
    env_cmd = f'source server/soph_envsetup.sh'
    test_cmd = f'python3 server/tests/soph_test/{test_case}'
    command = test_cmd
    if device == Device.TPU:
        command = ' && '.join([env_cmd, command])
    return command


extr_cfg = {
    "DECODE_TOKEN_LEN": 10,
    "DEVICE": "GPU",
    # "DEBUG_MODE": "ON",
    "TENSOR_DUMP": "ON",
    # "TENSOR_DUMP_PATH": "/data/tensor_dump",
    # "FORBID_CMD_EXECUTE": '1',
    # "FILE_DUMP_CMD": 'ins',
    # "CUDA_LAUNCH_BLOCKING": '1'
}

device = getattr(Device, args.device, None)

# MASTER_CMD = f'''\
# CUDA_VISIBLE_DEVICES=0 text-generation-launcher --model-id /data/Llama-2-70b-chat-hf
# '''


# TEST_CASE = 'test_whole_parallel.py'
# SLAVE_CMD = gen_test_scripts(TEST_CASE, device)

# def run_whole():
#     threads = [0] * 8
#     master_t = start_single(MASTER_CMD, extr_cfg, device, local=True, dry=True)
#     threads.append(master_t)
#     for i in range(7):
#         threads.append(start_single(SLAVE_CMD, extr_cfg, device, local=False, dry=True))

cmd = f'python3 server/tests/soph_test/test_whole_parallel.py'

sync_project_all()
start_all(command=cmd, extr_cfg=extr_cfg, device=device, dry=False)
