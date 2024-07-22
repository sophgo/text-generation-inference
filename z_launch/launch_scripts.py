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
    CONTAINER_NAME,
)
from z_launch.tools import do_all_server
from z_launch.data_struct import Device, GpuEnvs, TpuEnvs


def sync_project_all():
    sync_folder(os.path.join(MASTER.home_path, WORKSPACE), SERVER1, SERVER1.home_path)
    sync_folder(os.path.join(MASTER.home_path, WORKSPACE), SERVER2, SERVER2.home_path)
    sync_folder(os.path.join(MASTER.home_path, WORKSPACE), SERVER4, SERVER4.home_path)


def run_cmd(func):
    def wrapper(server):
        cmd = func()
        command = f"{cmd} 2>&1 | tee -a run.log"
        execute_remote_command(command=command, server=server)
        print(command)
        print(server)

    return wrapper


def docker_run(func):
    def wrapper():
        cmd = func()
        command = f"docker exec {CONTAINER_NAME} bash -c '{cmd}'"
        return command

    return wrapper


@run_cmd
@docker_run
def install_sccl():
    cmd = f"""\
pip install --force-reinstall ./third-party/sccl*.whl \
"""
    return cmd


sync_project_all()
do_all_server(install_sccl)
