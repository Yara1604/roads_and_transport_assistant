from typing import Annotated, Literal

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator

from app.config import DEFAULT_SOURCE_DIR, DEFAULT_PROCESSED_DIR

MetadataFilters = dict[str, str | int | float | bool] | None

# --- API RELATED ---
class IngestRequest(BaseModel):
    source_folder: str = str(DEFAULT_SOURCE_DIR)
    processed_folder: str = str(DEFAULT_PROCESSED_DIR)
    max_tokens: int = Field(default=512, ge=1)

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["lexical", "semantic", "hybrid"] = "hybrid"
    filters: MetadataFilters = None
    top_k: int = Field(default=5, ge=1, le=20)


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    mode: Literal["lexical", "semantic", "hybrid"] = "hybrid"
    filters: MetadataFilters = None
    top_k: int = Field(default=5, ge=1, le=20)


class ResumeRequest(BaseModel):
    thread_id: str
    clarification: str = Field(min_length=1)


class DocumentExcerptToolInput(BaseModel):
    locator: str = Field(
        min_length=1,
        description="Use chunk:<exact_chunk_id>, copied from an evidence Locator.",
    )


# --- GRAPH RELATED ---
class GraphState(BaseModel):
    user_query: str
    resolved_query: str | None = None
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)


    classification: Literal["clear", "requires_clarification", "out_of_scope"] | None = None
    clarification_questions_asked: int = 0
    clarification_question: str | None = None

    search_mode: Literal["lexical", "semantic", "hybrid"] = "hybrid"
    filters: MetadataFilters = None
    candidate_k: int = 10 # Before reranking
    top_k_reranked: int = 5        # After reranking

    lexical_results: list[Document] = Field(default_factory=list)
    semantic_results: list[Document] = Field(default_factory=list)
    initial_results: list[Document] = Field(default_factory=list)
    reranked_results: list[Document] = Field(default_factory=list)

    answer: str | None = None



# --- LLM RESPONSE RELATED ---
class RerankedItem(BaseModel):
    chunk_id: str
    relevance_score: float = Field(ge=0, le=10)


class RerankResult(BaseModel):
    results: list[RerankedItem]

class ClassificationResult(BaseModel):
    classification: Literal["clear", "requires_clarification", "out_of_scope"] = "clear"
    clarification_question: str | None = None
