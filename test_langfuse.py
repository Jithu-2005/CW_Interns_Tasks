
# Load project environment variables first
from app.config import get_settings

# Initialize Langfuse after loading .env
from langfuse import get_client

settings = get_settings()

print("Public key configured:", bool(settings and __import__("os").getenv("LANGFUSE_PUBLIC_KEY")))

try:
    langfuse = get_client()

    if langfuse.auth_check():
        print("Langfuse authentication successful!")
    else:
        print("Langfuse authentication failed.")

except Exception as e:
    print(f"Langfuse connection error: {e}")
