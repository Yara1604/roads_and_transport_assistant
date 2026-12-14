from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
import cohere
import os
import truststore

load_dotenv()
truststore.inject_into_ssl()

# Foundry project endpoint, e.g.
#   https://<resource>.services.ai.azure.com/api/projects/<project>
#   (or https://<resource>.openai.azure.com/openai/v1)
project_endpoint = os.environ["FOUNDRY_PROJECT_ENDPOINT"].rstrip("/")
model_name = os.environ["MODEL_DEPLOYMENT_NAME"]

# Models deployed in a Foundry project are served by the parent resource's
# OpenAI-compatible v1 endpoint: https://<resource>.services.ai.azure.com/openai/v1
# Accepts either the project endpoint or the resource's /openai/v1 URL.
resource_endpoint = project_endpoint.split("/api/projects")[0].split("/openai")[0]
openai_base_url = f"{resource_endpoint}/openai/v1"

# Keyless auth via Entra ID (az login locally, managed identity when deployed).
# The provider fetches and refreshes bearer tokens automatically.
token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://cognitiveservices.azure.com/.default",
)

llm = ChatOpenAI(
    model=model_name,
    base_url=openai_base_url,
    api_key=token_provider,
    temperature=0,
)

co = cohere.ClientV2()
