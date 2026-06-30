import os
import time

def open_application(app_name: str) -> str:
    """Opens a Windows application by name (e.g. notepad, calc, spotify)."""
    try:
        # The most robust way to open any Windows app (including Windows Store apps)
        # is to simulate pressing the Windows key, typing the name, and pressing Enter.
        import pyautogui
        
        pyautogui.press('win')
        time.sleep(0.5)  # Wait for start menu to open
        pyautogui.write(app_name, interval=0.02)
        time.sleep(0.8)  # Wait for Windows search to find the top result
        pyautogui.press('enter')
        
        return f"Successfully searched and opened {app_name} via Windows Start Menu."
    except ImportError:
        # Fallback to the basic command if pyautogui isn't installed yet
        os.system(f'start "" "{app_name}"')
        return f"Attempted to open {app_name} via fallback method."
    except Exception as e:
        return f"Failed to open {app_name}: {e}"
