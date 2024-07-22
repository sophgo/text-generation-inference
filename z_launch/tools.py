import paramiko
import subprocess
import os
import threading
import argparse

from .data_struct import HostConfig
from .utils import execute_remote_command, sync_folder
from .cfg import MASTER, SERVER1, SERVER2, SERVER4, WORKSPACE

parser = argparse.ArgumentParser(description="Scripts to auto lauch TGI.")
parser.add_argument("--okrel", action="store_true", help="one-key release")
parser.add_argument("--sync", action="store_true", help="sync workspace to all slave")
parser.add_argument("--chown", action="store_true", help="chown folder to user")
args = parser.parse_args()


def sync_project_all():
    sync_folder(os.path.join(MASTER.home_path, WORKSPACE), SERVER1, SERVER1.home_path)
    sync_folder(os.path.join(MASTER.home_path, WORKSPACE), SERVER2, SERVER2.home_path)
    sync_folder(os.path.join(MASTER.home_path, WORKSPACE), SERVER4, SERVER4.home_path)


def release_port(server: HostConfig):
    command = f"echo {server.password} | sudo -S kill -9 $(echo {server.password} | sudo -S ss -tulnp | grep ':6000' | awk '{{print $NF}}' | grep -oP '(?<=pid=)\d+')"
    execute_remote_command(command, server)


def get_top_process_info(server: HostConfig):
    print(f"================== server: {server.ip} =================")
    command = f"top -b -n 1 | sed -n '8,13p'"
    execute_remote_command(command, server)


def release_gpu(server: HostConfig):
    command = f"echo {server.password} | sudo -S kill -9 $(nvidia-smi | grep 'python' | awk '{{ print $5 }}')"
    execute_remote_command(command, server)


def kill_python3(server: HostConfig):
    command = f"echo {server.password} | sudo -S kill -9 $(ps -eo pid,%cpu,cmd | awk '$2 > 80 && /python3/ {{print $1}}')"
    execute_remote_command(command, server)


def release_cmodel_port(server: HostConfig):
    command = f"echo {server.password} | sudo -S kill -9 $(echo {server.password} | sudo -S lsof -t -i :46660-46667)"
    execute_remote_command(command, server)


def check_cmodel_port(server: HostConfig):
    command = f"echo {server.password} | sudo -S lsof -i :46660-46667"
    execute_remote_command(command, server)


def get_eth_name(server: HostConfig):
    command = f'ifconfig | grep -B 1 172.28 | head -n 1 | cut -d ":" -f1'
    execute_remote_command(command=command, server=server)

def chown(server: HostConfig):
    command = f'echo {server.password} | sudo -S chown -R shute {WORKSPACE}'
    execute_remote_command(command=command, server=server)

def do_all(func):
    func(MASTER)
    func(SERVER1)
    func(SERVER2)
    func(SERVER4)


def do_all_server(func):
    t = [None] * 4
    t[0] = threading.Thread(target=func, args=(MASTER,))
    t[1] = threading.Thread(target=func, args=(SERVER1,))
    t[2] = threading.Thread(target=func, args=(SERVER2,))
    t[3] = threading.Thread(target=func, args=(SERVER4,))
    for i in range(4):
        t[i].start()
    for i in range(4):
        t[i].join()


def do_all_slaver(func):
    t = [None] * 3
    t[0] = threading.Thread(target=func, args=(SERVER1,))
    t[1] = threading.Thread(target=func, args=(SERVER2,))
    t[2] = threading.Thread(target=func, args=(SERVER4,))
    for i in range(3):
        t[i].start()
    for i in range(3):
        t[i].join()


if args.okrel:
    do_all(release_gpu)
    do_all(kill_python3)
    do_all(release_cmodel_port)
    release_port(MASTER)
    do_all(check_cmodel_port)
if args.sync:
    sync_project_all()
if args.chown:
    do_all(chown)
