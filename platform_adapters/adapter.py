import sys

if sys.platform == "win32":
    from .windows_adapter import open_application
else:
    def open_application(app_name: str) -> str:
        return f"Opening applications is not yet supported on {sys.platform}"
