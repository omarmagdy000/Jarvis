from platform_adapters.adapter import open_application as plat_open_app
import datetime

def get_current_datetime() -> str:
    """Returns the current date and time."""
    now = datetime.datetime.now()
    return now.strftime("%A, %B %d, %Y at %I:%M %p")

def open_application(app_name: str) -> str:
    """Opens a system application by its name (e.g. 'notepad', 'calculator', 'chrome')."""
    print(f"🔧 Tool Execution: Opening {app_name}...")
    return plat_open_app(app_name)
