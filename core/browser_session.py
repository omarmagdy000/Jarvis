from playwright.sync_api import sync_playwright

class BrowserSessionManager:
    def __init__(self):
        self.playwright_context = None
        self.browser = None
        self.page = None

    def get_page(self):
        """Lazily initializes the browser and returns the active page."""
        if self.page is None:
            print("\n🌐 [BrowserSession] Starting new persistent browser session...")
            self.playwright_context = sync_playwright().start()
            # Launch with headless=False so the user can watch the automation happen!
            self.browser = self.playwright_context.chromium.launch(headless=False)
            self.page = self.browser.new_page()
        return self.page

    def close(self):
        """Forcefully closes the browser and frees memory."""
        if self.page is not None:
            print("\n🌐 [BrowserSession] Cleaning up persistent browser session.")
            self.page.close()
            self.page = None
        if self.browser is not None:
            self.browser.close()
            self.browser = None
        if self.playwright_context is not None:
            self.playwright_context.stop()
            self.playwright_context = None

# Singleton instance for the tools to import
browser_session = BrowserSessionManager()
