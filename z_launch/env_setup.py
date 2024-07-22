import paramiko
import time
import select
import subprocess
import threading

from .cfg import HostConfig, MASTER, SERVER1, SERVER2, SERVER4, CONTAINER_NAME, WORKSPACE
from .utils import sync_folder, execute_remote_command, execute_local_command
from .tools import do_all_server, do_all_slaver

SERVER_WIN_MAP = {}

def sync_workspace(server:HostConfig):
    sync_folder(f'/mnt/nvme0/shute/{WORKSPACE}/', server, f'{server.home_path}/{WORKSPACE}')

def reset_workspace(server:HostConfig):
    command = f'''\
        mkdir -p {WORKSPACE}
        rm -rfv {WORKSPACE}/*
'''
    command = f'bash -c \'{command}\' >> run.log 2>&1'
    execute_remote_command(command=command, server=server)

def init_docker(server:HostConfig):
    command = f'''\
        docker ps -aq -f name=^{CONTAINER_NAME}$ | xargs -r -I {{}} sh -c \'docker stop {{}} && docker rm {{}}\';
        docker run -itd --name {CONTAINER_NAME} --entrypoint bash --gpus all --privileged --network=host\
            -v {server.home_path}/{WORKSPACE}/text-generation-inference/third-party/:/usr/src/third-party/ \
            -v {server.home_path}/{WORKSPACE}/text-generation-inference/server/:/usr/src/server/ \
            -v {server.home_path}/{WORKSPACE}/text-generation-inference/proto/:/usr/src/proto/ \
            -v {server.model_path}:/data/ \
            -v {server.home_path}/{WORKSPACE}/vol/:/vol/ \
            ghcr.io/huggingface/text-generation-inference:1.4;
        docker exec {CONTAINER_NAME} bash -c \'cd server && make install\';
        docker exec {CONTAINER_NAME} bash -c \'cd third-party && tar -xzvf torch-tpu*.tar.gz && pip install --force-reinstall dist/torch_tpu*.whl\';
        docker exec {CONTAINER_NAME} bash -c \'cd third-party && pip install --force-reinstall dist/sccl*.whl\';
        docker exec {CONTAINER_NAME} bash -c \'cd third-party && apt install ./tpuv7-runtime*.deb\'
'''
    command = f'{{{command}}} 2>&1 | tee -a run.log'
    execute_remote_command(command=command, server=server)


do_all_server(init_docker)

# init_docker(SERVER2)

# do_all_slaver(reset_workspace)
# do_all_slaver(sync_workspace)
