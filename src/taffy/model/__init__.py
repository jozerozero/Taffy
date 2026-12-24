"""Private. Users should not import from this subpackage.

``Taffy`` is wrapped by :class:`taffy.TaffyClassifier` and :class:`taffy.TaffyRegressor`.
``InferenceConfig`` is re-exported at :class:`taffy.InferenceConfig`.
"""

from .network import Taffy
from .inference_config import InferenceConfig
