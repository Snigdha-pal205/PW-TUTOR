"""Read the local planner credential or the existing macOS Keychain entry."""

import ctypes
from pathlib import Path
import sys

SERVICE = b"AI Tutor NVIDIA API"
ACCOUNT = b"nvidia"


def read_key():
    config = Path(__file__).resolve().parent / ".env"
    try:
        for line in config.read_text().splitlines():
            name, separator, value = line.strip().partition("=")
            if separator and name.strip() == "NVIDIA_API_KEY":
                key = value.strip().strip("\"'").strip()
                if key:
                    return key
    except OSError:
        pass
    if sys.platform != "darwin":
        return ""
    security = ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
    length = ctypes.c_uint32()
    data = ctypes.c_void_p()
    status = security.SecKeychainFindGenericPassword(
        None, len(SERVICE), SERVICE, len(ACCOUNT), ACCOUNT,
        ctypes.byref(length), ctypes.byref(data), None,
    )
    if status != 0:
        return ""
    try:
        return ctypes.string_at(data, length.value).decode("ascii")
    finally:
        security.SecKeychainItemFreeContent(None, data)
