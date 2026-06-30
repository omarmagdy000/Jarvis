import ollama
from google import genai
# pyrefly: ignore [missing-import]
from google.genai import types
# pyrefly: ignore [missing-import]
from google.genai.errors import APIError

from tools.system_tools import get_current_datetime, open_application
from tools.web_tools import open_url, web_search
from tools.browser_tools import read_website, headless_web_search, analyze_webpage, click_element, type_into_element, close_browser
from core.memory import save_fact, get_all_facts

# Settings
USE_GEMINI_API = False  
GEMINI_MODEL_NAME = "gemini-2.5-flash"
OLLAMA_MODEL_NAME = "llama3.2"  # Swapped to Llama 3.2 3B for best offline experience

BASE_SYSTEM_PROMPT = (
    "You are Jarvis, a helpful voice assistant. Keep answers short and "
    "conversational, since they will be spoken out loud. Do not use asterisks, emojis, "
    "or markdown formatting. If you don't "
    "have real, current information about something (like local "
    "businesses, prices, or news), say so honestly instead of guessing."
)

def get_system_prompt():
    """Dynamically builds the system prompt by appending the user's persistent facts."""
    prompt = BASE_SYSTEM_PROMPT
    facts = get_all_facts()
    if facts:
        prompt += "\n\nCRITICAL CONTEXT ABOUT THE USER:\n"
        for key, value in facts.items():
            prompt += f"- {key}: {value}\n"
        prompt += "Always use this context to personalize your answers without explicitly pointing out that you are doing so."
    return prompt

# Map for easy calling
TOOLS_MAP = {
    "get_current_datetime": get_current_datetime,
    "open_application": open_application,
    "open_url": open_url,
    "web_search": web_search,
    "read_website": read_website,
    "headless_web_search": headless_web_search,
    "analyze_webpage": analyze_webpage,
    "click_element": click_element,
    "type_into_element": type_into_element,
    "close_browser": close_browser,
    "save_fact": save_fact
}
AVAILABLE_TOOLS = list(TOOLS_MAP.values())

# Manually define Ollama tools schema since Ollama requires it in OpenAI format
OLLAMA_TOOLS = [
    {"type": "function", "function": {"name": "get_current_datetime", "description": "Returns the current date and time.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "open_application", "description": "Opens a system application by name.", "parameters": {"type": "object", "properties": {"app_name": {"type": "string"}}, "required": ["app_name"]}}},
    {"type": "function", "function": {"name": "open_url", "description": "Opens a specific URL in the default web browser.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "web_search", "description": "Performs a basic web search in the browser.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "read_website", "description": "Visits a webpage, reads its text content, and returns it.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "headless_web_search", "description": "Searches the web silently and returns the text of the results page.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "analyze_webpage", "description": "Injects a script to assign a number to every clickable element and returns a list of them.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "click_element", "description": "Clicks an element on the webpage based on its ID.", "parameters": {"type": "object", "properties": {"element_id": {"type": "integer"}}, "required": ["element_id"]}}},
    {"type": "function", "function": {"name": "type_into_element", "description": "Types text into an element based on its ID.", "parameters": {"type": "object", "properties": {"element_id": {"type": "integer"}, "text": {"type": "string"}, "press_enter": {"type": "boolean"}}, "required": ["element_id", "text"]}}},
    {"type": "function", "function": {"name": "close_browser", "description": "Closes the current browser window.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "save_fact", "description": "Saves a permanent fact or preference about the user to memory.", "parameters": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}}}
]

def get_active_model_name():
    return GEMINI_MODEL_NAME if USE_GEMINI_API else OLLAMA_MODEL_NAME

def safe_execute_tool(func_name, func_args, whisper_model, device_index):
    """Executes a tool, but inserts a voice-confirmation safety gate for dangerous tools."""
    DANGEROUS_TOOLS = ["click_element", "type_into_element"]
    
    if func_name in DANGEROUS_TOOLS:
        prompt = f"Action requires authorization. Say yes to proceed."
        print(f"\n🛑 SAFETY GATE: {prompt}")
        from core.tts import speak
        from core.audio import record_until_silence
        from core.stt import transcribe
        
        speak(prompt)
        audio = record_until_silence(device_index)
        response_text = transcribe(whisper_model, audio).lower()
        
        print(f"📝 You answered: \"{response_text}\"")
        if any(word in response_text for word in ["yes", "proceed", "do it", "ok", "sure", "go ahead"]):
            print("✅ Permission granted.")
        else:
            print("❌ Permission denied.")
            return "User denied permission to execute this tool. Acknowledge this and ask what they want to do instead."
            
    # Execute normally if safe or permitted
    if func_name in TOOLS_MAP:
        try:
            return TOOLS_MAP[func_name](**func_args)
        except Exception as e:
            return f"Error executing tool: {e}"
    else:
        return f"Error: Tool {func_name} not found."

def ask_gemini(conversation_history, whisper_model, device_index):
    full_response = ""
    client = genai.Client()
    gemini_history = []
    
    for msg in conversation_history:
        role = "user" if msg["role"] == "user" else "model"
        gemini_history.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        
    response = client.models.generate_content_stream(
        model=GEMINI_MODEL_NAME,
        contents=gemini_history,
        config=types.GenerateContentConfig(system_instruction=get_system_prompt(), tools=AVAILABLE_TOOLS)
    )
    
    tool_calls = []
    for chunk in response:
        if chunk.function_calls:
            tool_calls.extend(chunk.function_calls)
        if chunk.text:
            print(chunk.text, end="", flush=True)
            full_response += chunk.text
            
    if tool_calls:
        model_parts, user_parts = [], []
        for tc in tool_calls:
            print(f"\n[🔧 Jarvis is using tool: {tc.name}({tc.args})]")
            result = safe_execute_tool(tc.name, tc.args, whisper_model, device_index)
            model_parts.append(types.Part.from_function_call(name=tc.name, args=tc.args))
            user_parts.append(types.Part.from_function_response(name=tc.name, response={"result": str(result)}))
        
        gemini_history.extend([types.Content(role="model", parts=model_parts), types.Content(role="user", parts=user_parts)])
        
        print("🧠 Jarvis: ", end="", flush=True)
        response2 = client.models.generate_content_stream(
            model=GEMINI_MODEL_NAME, contents=gemini_history,
            config=types.GenerateContentConfig(system_instruction=get_system_prompt(), tools=AVAILABLE_TOOLS)
        )
        for chunk in response2:
            if chunk.text:
                print(chunk.text, end="", flush=True)
                full_response += chunk.text
                
    return full_response

def ask_ollama(conversation_history, whisper_model, device_index):
    full_response = ""
    messages = [{"role": "system", "content": get_system_prompt()}] + conversation_history
    
    # Run without streaming first to properly catch complete tool calls
    response = ollama.chat(model=OLLAMA_MODEL_NAME, messages=messages, tools=OLLAMA_TOOLS, stream=False)
    message = response.get('message', {})
    
    if message.get('tool_calls'):
        messages.append(message)
        for tool_call in message['tool_calls']:
            func_name = tool_call['function']['name']
            func_args = tool_call['function']['arguments']
            print(f"\n[🔧 Jarvis is using tool (Local): {func_name}({func_args})]")
            
            result = safe_execute_tool(func_name, func_args, whisper_model, device_index)
            messages.append({"role": "tool", "content": str(result), "name": func_name})
            
        print("🧠 Jarvis: ", end="", flush=True)
        final_stream = ollama.chat(model=OLLAMA_MODEL_NAME, messages=messages, stream=True)
        for chunk in final_stream:
            content = chunk.get('message', {}).get('content', '')
            print(content, end="", flush=True)
            full_response += content
    else:
        # No tools used, print the pre-generated text
        content = message.get('content', '')
        print(content, end="", flush=True)
        full_response += content
        
    return full_response

def ask_brain(conversation_history, whisper_model, device_index):
    global USE_GEMINI_API
    print("\n🧠 Jarvis: ", end="", flush=True)
    if USE_GEMINI_API:
        try:
            return ask_gemini(conversation_history, whisper_model, device_index)
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "quota" in error_msg or "exhausted" in error_msg:
                print("\n[⚠️ Gemini rate limit hit! Permanently switching to Llama 3.2 for the rest of this session...]\n🧠 Jarvis: ", end="", flush=True)
                USE_GEMINI_API = False
                return ask_ollama(conversation_history, whisper_model, device_index)
            else:
                raise e
    else:
        return ask_ollama(conversation_history, whisper_model, device_index)
