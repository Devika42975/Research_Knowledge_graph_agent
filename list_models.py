from google import genai
from config.config import settings

client = genai.Client(api_key=settings.GEMINI_API_KEY)

print("Checking available Gemini models...\n")

for model in client.models.list():
    actions = getattr(model, "supported_actions", [])

    if "generateContent" in actions:
        print(model.name)