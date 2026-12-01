from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import cohere
import os

load_dotenv()

endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
api_key = os.environ["AZURE_OPENAI_API_KEY"]
deployment = os.environ["AZURE_OPENAI_DEPLOYMENT"]

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    base_url=deployment,
    api_key=api_key,
    temperature=0,
)

co = cohere.ClientV2()