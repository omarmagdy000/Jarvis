import urllib.parse
from core.browser_session import browser_session

def read_website(url: str) -> str:
    """Visits a webpage, reads its text content, and returns it. Use this to read articles, Wikipedia, or documentation."""
    if not url.startswith("http"):
        url = "https://" + url
        
    print(f"🔧 Tool Execution: Using Playwright to read {url}...")
    try:
        page = browser_session.get_page()
        page.goto(url, timeout=15000)
        page.wait_for_timeout(1000) 
        text_content = page.evaluate('document.body.innerText')
        if len(text_content) > 15000:
            text_content = text_content[:15000] + "\n...[Content Truncated]..."
        return text_content
    except Exception as e:
        return f"Failed to read website: {e}"

def headless_web_search(query: str) -> str:
    """Searches the web silently and returns the text of the search results page."""
    print(f"🔧 Tool Execution: Using Playwright to search for '{query}'...")
    encoded_query = urllib.parse.quote(query)
    url = f"https://html.duckduckgo.com/html/?q={encoded_query}"
    return read_website(url)

def analyze_webpage() -> str:
    """Injects a script to assign a number to every clickable element and returns a list of them. Use this to find out what to click next."""
    print("🔧 Tool Execution: Analyzing webpage for interactable elements...")
    try:
        page = browser_session.get_page()
        
        js_code = """
        () => {
            // Remove old badges if they exist
            document.querySelectorAll('.jarvis-badge').forEach(e => e.remove());
            
            let counter = 1;
            const elements = [];
            const interactables = document.querySelectorAll('a, button, input, textarea, select, [role="button"], [role="link"]');
            
            interactables.forEach(el => {
                const rect = el.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0 && window.getComputedStyle(el).visibility !== 'hidden') {
                    let text = el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || el.title || '';
                    text = text.trim().substring(0, 50).replace(/\\n/g, ' ');
                    
                    // Filter out elements with no visible text/label to keep the context window short!
                    if (text) {
                        const badge = document.createElement('div');
                        badge.textContent = counter;
                        badge.className = 'jarvis-badge';
                        badge.style.position = 'absolute';
                        badge.style.left = (rect.left + window.scrollX) + 'px';
                        badge.style.top = (rect.top + window.scrollY) + 'px';
                        badge.style.backgroundColor = 'red';
                        badge.style.color = 'white';
                        badge.style.fontSize = '12px';
                        badge.style.fontWeight = 'bold';
                        badge.style.padding = '2px 4px';
                        badge.style.zIndex = 10000;
                        badge.style.pointerEvents = 'none';
                        document.body.appendChild(badge);
                        
                        el.setAttribute('jarvis-id', counter);
                        elements.push({id: counter, tag: el.tagName, text: text});
                        counter++;
                    }
                }
            });
            return elements;
        }
        """
        elements = page.evaluate(js_code)
        
        if not elements:
            return "No clickable elements found on this page."
            
        result = "Clickable Elements:\n"
        for el in elements:
            result += f"ID: {el['id']} | Type: {el['tag']} | Text: '{el['text']}'\n"
        return result
    except Exception as e:
        return f"Failed to analyze webpage: {e}"

def click_element(element_id: int) -> str:
    """Clicks an element on the webpage based on its ID (found via analyze_webpage)."""
    print(f"🔧 Tool Execution: Clicking element {element_id}...")
    try:
        page = browser_session.get_page()
        page.click(f"[jarvis-id='{element_id}']", timeout=5000)
        page.wait_for_timeout(1000)
        return f"Successfully clicked element {element_id}. The page may have changed."
    except Exception as e:
        return f"Failed to click element: {e}"

def type_into_element(element_id: int, text: str, press_enter: bool = False) -> str:
    """Types text into an input element based on its ID (found via analyze_webpage). Set press_enter=True to submit forms."""
    print(f"🔧 Tool Execution: Typing into element {element_id}...")
    try:
        page = browser_session.get_page()
        selector = f"[jarvis-id='{element_id}']"
        page.fill(selector, text, timeout=5000)
        if press_enter:
            page.press(selector, 'Enter')
            page.wait_for_timeout(1000)
        return f"Successfully typed '{text}' into element {element_id}."
    except Exception as e:
        return f"Failed to type text: {e}"

def close_browser() -> str:
    """Closes the current automation browser window."""
    print("🔧 Tool Execution: Closing browser...")
    try:
        browser_session.close()
        return "Browser closed successfully."
    except Exception as e:
        return f"Error closing browser: {e}"
