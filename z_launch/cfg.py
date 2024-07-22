from .data_struct import HostConfig

PROJECT_NAME = "sophon-tgi"

WORKSPACE = "tgi_70b"
CONTAINER_NAME = "ttt_tgi_70b"

MASTER_PORT = 6000
WORLD_SIZE = 8

MASTER = HostConfig(
    user_name="xxx",
    password="xxx",
    ip="172.28.143.9",
    ifname="eth1",
    home_path="/mnt/nvme0/xxx/",
    model_path="/mnt/nvme0/share/models/"
)

SERVER1 = HostConfig(
    user_name="xxx",
    password="xxx",
    ip="172.28.143.14",
    ifname="eno1",
    home_path="/mnt/new_disk/xxx/",
    model_path="/mnt/new_disk/share/models/"
)

SERVER2 = HostConfig(
    user_name="xxx",
    password="xxx",
    ip="172.28.143.8",
    ifname="eth1",
    home_path="/home/xxx/",
    model_path="/mnt/nvme0/share/models/"
)

SERVER4 = HostConfig(
    user_name="xxx",
    password="xxx",
    ip="172.28.143.36",
    ifname="enp6s0",
    home_path="/mnt/nvme0/xxx/",
    model_path="/mnt/nvme0/share/models/"
)

RANK_SERVER_MAP = [
    MASTER,
    MASTER,
    SERVER1,
    SERVER1,
    SERVER2,
    SERVER2,
    SERVER4,
    SERVER4
]