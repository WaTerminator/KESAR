"""Configure deterministic numerical execution and local CPU parallelism."""

import cv2
import torch


def configure_runtime() -> None:
    """Make the process's CPU and CUDA policy explicit before model execution."""
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
