"""SCProtoNet: Spatial and Channel Reconstruction Prototype Network (IJCNN 2025)."""

from scprotonet.config import SCProtoNetConfig
from scprotonet.models.scprotonet import SCProtoNet

__version__ = "1.0.0"
__all__ = ["SCProtoNet", "SCProtoNetConfig", "__version__"]
