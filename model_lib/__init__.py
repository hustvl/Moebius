# Moebius student
from .nets.unet_lambda_prune_lite import UNet2DLambdaDWConvMixFFNConditionModel_prune_down_mid_up_block_8x8
from .nets.unet_lambda_dwconv_blocks import *  # block factories for student

# PixelHacker teacher, used for training only. It needs flash-linear-attention (Triton), which inference does not.
try:
    from .nets.unet_gla import UNet2DGLAConditionModel
except ModuleNotFoundError as error:
    if error.name not in ("fla", "triton"):
        raise
