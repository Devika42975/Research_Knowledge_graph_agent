import time
from google import genai
from config.config import settings

client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)

def test_gemini():

    print("Connecting to Gemini...")

    for attempt in range(1, 5):

        try:
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents="Explain research knowledge graphs in three sentences."
            )

            print("\nConnection successful!")
            print(response.text)
            return

        except Exception as error:

            print(f"\nAttempt {attempt} failed: {error}")

            if "503" in str(error) and attempt < 4:
                wait = 2 ** attempt
                print(f"Retrying in {wait} seconds...")
                time.sleep(wait)
            else:
                print("Unable to connect. Try again later.")
                return


if __name__ == "__main__":
    test_gemini()