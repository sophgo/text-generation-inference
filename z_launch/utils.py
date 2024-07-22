import paramiko
import subprocess
import os
import threading
import time
import select

from .data_struct import HostConfig, Envs

from .cfg import CONTAINER_NAME

def gen_cmd(command, envs:Envs, extr_cfg:dict={}, with_log=False):
    docker_prefix = f'docker exec '
    envs_cmb = ' '.join([f'-e {k}={v}' for k,v in envs.__dict__.items()])
    extr_cmb = ' '.join([f'-e {k}={v}' for k,v in extr_cfg.items()])
    container = f'{CONTAINER_NAME}'
    bash_wraper = f'bash -c \'{command}\''
    log_postfix = f'2>&1 | tee -a run.log'
    wrapered_cmd = ' '.join([docker_prefix, envs_cmb, extr_cmb, container, bash_wraper])
    if with_log:
        wrapered_cmd = ' '.join([wrapered_cmd, log_postfix])
    return wrapered_cmd

def execute_remote_command(command, server:HostConfig):
    print(f'Send to {server.ip}: command: \n{command}')
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        ssh.connect(hostname=server.ip, username=server.user_name, password=server.password)
        stdin, stdout, stderr = ssh.exec_command(command)
        while True:
            readable, writable, exceptional = select.select([stdout.channel, stderr.channel], [], [], 0.0)
            if stdout.channel in readable:
                line = stdout.readline()
                if not line:
                    break
                print(line.strip())
            if stderr.channel in readable:
                line = stderr.readline()
                if line:
                    print(line.strip())
    except Exception as e:
        print(f"{e}")
    finally:
        ssh.close()

def execute_local_command(command):
    print(f'command: {command}')
    with open('run_local.log', 'w') as log_f:
        process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                print(output.strip())
                log_f.write(output)
        rc = process.poll()
        return_code = process.wait()

def get_ifname(server:HostConfig):
    command = 'ip addr | grep \'inet 172.28\' | awk \'/inet/ {print $NF}\''
    execute_remote_command(server, command)

def sync_folder(src_path, dest_server:HostConfig, dest_path=''):
    scp_command = f"sshpass -p {dest_server.password} rsync -a {src_path} {dest_server.user_name}@{dest_server.ip}:{dest_path}"
    print(scp_command)
    completed_process = subprocess.run([scp_command], capture_output=True, text=True, shell=True)
    print(completed_process.stdout)
    if completed_process.returncode != 0:
        print(f'Error: {completed_process.stderr}')

