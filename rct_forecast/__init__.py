"""
RCT Revenue Forecasting Package — Forecasting subset
"""
from pkgutil import extend_path
__path__ = extend_path(__path__, __name__)

__version__ = "0.1.0"

from .config.config_manager import ConfigManager

try:
    from .forecasting.time_series_forecaster import TimeSeriesForecaster
    FORECASTING_AVAILABLE = True
except ImportError:
    TimeSeriesForecaster = None
    FORECASTING_AVAILABLE = False

try:
    from .forecasting.daily_allocator import DailyAllocator, DailyAllocationConfig
    DAILY_ALLOCATOR_AVAILABLE = True
except ImportError:
    DailyAllocator = None
    DailyAllocationConfig = None
    DAILY_ALLOCATOR_AVAILABLE = False

__all__ = ["ConfigManager"]
if FORECASTING_AVAILABLE:
    __all__ += ["TimeSeriesForecaster"]
if DAILY_ALLOCATOR_AVAILABLE:
    __all__ += ["DailyAllocator", "DailyAllocationConfig"]
