import urllib.parse
from core.browser_session import browser_session

def open_url(url: str) -> str:
    """Opens a specific URL in the automation web browser."""
    if not url.startswith("http"):
        url = "https://" + url
    print(f"🔧 Tool Execution: Opening URL {url}...")
    try:
        page = browser_session.get_page()
        page.goto(url)
        return f"Opened {url} in the browser. You may want to call analyze_webpage() now to see what you can interact with."
    except Exception as e:
        return f"Error opening URL: {e}"

def web_search(query: str) -> str:
    """Performs a web search in the automation browser."""
    print(f"🔧 Tool Execution: Searching web for '{query}'...")
    try:
        url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
        page = browser_session.get_page()
        page.goto(url)
        return f"Opened Google search for '{query}'. You may want to call analyze_webpage() now to click on the results."
    except Exception as e:
        return f"Error searching: {e}"
