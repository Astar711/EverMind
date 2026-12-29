"""Limited local and explicitly approved remote integer calculations."""

from .remote import run_remote
from .runtime import run_local

__all__ = ["run_local", "run_remote"]
