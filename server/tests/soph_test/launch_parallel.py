import subprocess
import os
import threading

import argparse
from dataclasses import asdict

import copy
import multiprocessing


config = {
    # "TENSOR_DUMP": "ON",
    # "TENSOR_DUMP_PATH": "/data/tensor_dump",
    "DECODE_TOKEN_LEN": 10,
    # 'DEBUG_MODE':'ON',
    # 'DEBUG_HIDDEN_LAYERS': 1,
    'MASTER_ADDR':'0.0.0.0',
    'MASTER_PORT':6000,
    'RANK':0,
    'WORLD_SIZE':2,
    'OMPI_COMM_WORLD_RANK': 0,
    'OMPI_COMM_WORLD_SIZE': 2,
    # 'CUDA_VISIBLE_DEVICES': 0,
}

def gen_cmd(command, extr_cfg:dict={}, rank=0, with_log=False):
    extr_cmb = ' '.join([f'{k}={v} ' for k,v in extr_cfg.items()])
    log_postfix = f'>run_70b_local_{rank}.log 2>&1'
    wrapered_cmd = ' '.join([extr_cmb, command])
    if with_log:
        wrapered_cmd = ' '.join([wrapered_cmd, log_postfix])
    return wrapered_cmd


def execute_local_command(cmd):
    try:
        output = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, universal_newlines=True)
        print(f'Command {cmd} executed successfully:\n{output}')
    except subprocess.CalledProcessError as e:
        print(f'An error occurred while trying to execute command {cmd}:\n{e.output}')

# cmd = '''\
# source server/soph_envsetup.sh
# text-generation-launcher --model-id \'/data/Llama-2-70b-chat-hf\' --sharded true --num-shard 8 --master-addr \'0.0.0.0\' --master-port 6000
# '''

cmd = '''\
python3 -u tests/soph_test/test_whole_parallel.py'''

# cmd = '''\
# python3 -u tests/soph_test/test_all_reduce.py'''

threads = []
for i in range(2):
    cfg_tmp = copy.deepcopy(config)
    cfg_tmp['RANK'] = i
    cfg_tmp['OMPI_COMM_WORLD_RANK'] = i
    # cfg_tmp['CUDA_VISIBLE_DEVICES'] = i // 4
    wrappered_cmd = gen_cmd(cmd, cfg_tmp, i, True)
    print(wrappered_cmd)
    threads.append(
         multiprocessing.Process(
            target=execute_local_command,
            args=(wrappered_cmd,),
        )
    )
    threads[i].start()

for i in range(1):
    threads[i].join()
