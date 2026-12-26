"""Desktop observation and input execution runtimes."""

from .base import DesktopRuntime, WindowInfo
from .desktop import LocalDesktopRuntime, doctor_checks, register_macos_main_loop
from .macos_ax import (
    AttrResult,
    AXActivationResult,
    ElementAttrResult,
    NormalizedBox,
    activate_macos_ax_at_point,
    extract_macos_ax_tree,
    macos_ax_is_trusted,
    normalize_ax_rect,
    parse_macos_window_identity,
    warm_macos_ax_for_pid,
)
from .macos_hotkey import (
    PRIMARY_MODIFIER_MASKS,
    SINGLE_MODIFIER_KEYS,
    SINGLE_MODIFIER_SPECS,
    WIN32_MODIFIER_VK_SPECS,
    WIN32_SINGLE_MODIFIER_KEYS,
    MacOSModifierHotkeyMonitor,
    SingleModifierTapDetector,
    Win32SingleModifierAdapter,
)
from .virtual import VirtualButton, VirtualDesktopRuntime
from .win32_uia import (
    Win32UIAActivationResult,
    activate_win32_uia_at_point,
    win32_uia_is_available,
)

__all__ = [
    "PRIMARY_MODIFIER_MASKS",
    "SINGLE_MODIFIER_KEYS",
    "SINGLE_MODIFIER_SPECS",
    "WIN32_MODIFIER_VK_SPECS",
    "WIN32_SINGLE_MODIFIER_KEYS",
    "AXActivationResult",
    "AttrResult",
    "DesktopRuntime",
    "ElementAttrResult",
    "LocalDesktopRuntime",
    "MacOSModifierHotkeyMonitor",
    "NormalizedBox",
    "SingleModifierTapDetector",
    "VirtualButton",
    "VirtualDesktopRuntime",
    "Win32SingleModifierAdapter",
    "Win32UIAActivationResult",
    "WindowInfo",
    "activate_macos_ax_at_point",
    "activate_win32_uia_at_point",
    "doctor_checks",
    "extract_macos_ax_tree",
    "macos_ax_is_trusted",
    "normalize_ax_rect",
    "parse_macos_window_identity",
    "register_macos_main_loop",
    "warm_macos_ax_for_pid",
    "win32_uia_is_available",
]
