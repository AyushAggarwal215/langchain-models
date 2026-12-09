from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash", max_output_tokens=256)

result = model.invoke("Write a short poem about the beauty of nature.")

print(result.content)