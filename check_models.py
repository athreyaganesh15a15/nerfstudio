import os
from google import genai

# Setup your Key
api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    api_key = "YOUR_API_KEY_HERE" 

print("--- Connecting to Google AI ---")
client = genai.Client(api_key=api_key)

print("--- Listing Available Models ---")
try:
    # List all models
    for m in client.models.list():
        # We only care about models that can GENERATE content
        if "generateContent" in m.supported_actions:
            print(f"ID: {m.name}")
            print(f"    - Display Name: {m.display_name}")
            print(f"    - Capabilities: {m.supported_actions}")
            print("-" * 30)
            
except Exception as e:
    print(f"Error listing models: {e}")