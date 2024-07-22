from enum import Enum
from dataclasses import dataclass, field


@dataclass
class HostConfig():
    user_name: str
    password: str
    ip: str
    ifname: str
    home_path: str
    model_path: str
    def __hash__(self) -> int:
        return hash((self.ip, self.user_name, self.home_path))

@dataclass
class Envs():
    RANK: int
    WORLD_SIZE: int
    MASTER_ADDR: str
    MASTER_PORT: int

@dataclass
class GpuEnvs(Envs):
    LOCAL_RANK: int
    NCCL_SOCKET_IFNAME: str
    TORCH_NCCL_AVOID_RECORD_STREAMS: int = field(default=1)
    def __post_init__(self):
        self.LOCAL_RANK = self.RANK % 2

@dataclass
class TpuEnvs(Envs):
    SOPHON_SOCKET_IFNAME: str
    CMODEL_DIST_ADDRS: str
    OMPI_COMM_WORLD_RANK: int = field(default=0)
    OMPI_COMM_WORLD_SIZE: int = field(default=0)
    OMPI_MCA_btl_tcp_if_include: str = field(default='')
    def __post_init__(self):
        self.OMPI_COMM_WORLD_RANK = self.RANK
        self.OMPI_COMM_WORLD_SIZE = self.WORLD_SIZE
        self.OMPI_MCA_btl_tcp_if_include = self.SOPHON_SOCKET_IFNAME

class Device(Enum):
    TPU = 0
    GPU = 1