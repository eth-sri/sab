"""Add watermark_distillation/src to sys.path and re-export the classes used across
code_backdoor scripts.

Import this module before any `from distillation.*` import:

    from .wm_import import KGWWatermark, SWEETWatermark, WatermarkConfig
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_wm_src = os.path.normpath(os.path.join(_here, "../../watermark_distillation/src"))
if _wm_src not in sys.path:
    sys.path.insert(0, _wm_src)

from distillation.config import DistillationConfig, WatermarkConfig  # noqa: E402
from distillation.nl_watermark import NLWatermark  # noqa: E402
from distillation.stone_watermark import STONEWatermark  # noqa: E402
from distillation.sweet_watermark import SWEETWatermark  # noqa: E402
from distillation.watermark import KGWWatermark  # noqa: E402

__all__ = ["KGWWatermark", "NLWatermark", "STONEWatermark", "SWEETWatermark", "WatermarkConfig", "DistillationConfig"]
