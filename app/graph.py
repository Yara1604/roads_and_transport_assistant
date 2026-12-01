import logging

from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.types import interrupt

from app.config import MAX_CLARIFICATION_QUESTIONS
from app.schemas import GraphState, ClassificationResult, DocumentExcerptToolInput
from app.retrieval import (
    create_bm25_retriever,
        lexical_search,
    semantic_search,
    rrf,
    rerank_documents,
)
from app.models import llm
from app.prompts import classification_prompt, answer_prompt

logger = logging.getLogger(__name__)

def create_graph(langchain_docs, vector_store, checkpointer=None):
    bm25_retriever = create_bm25_retriever(documents=langchain_docs, k=10)
    documents_by_id = {}
    documents_by_chunk_id = {}
    for document in langchain_docs:
        document_id = str(document.metadata.get("document_id", ""))
        documents_by_id.setdefault(document_id, []).append(document)
        chunk_id = str(document.metadata.get("chunk_id", ""))
        documents_by_chunk_id[chunk_id] = document

    @tool(args_schema=DocumentExcerptToolInput)
    def get_document_excerpt(locator: str) -> str:
        """Return an indexed excerpt using chunk:<chunk_id>."""

        if not locator.startswith("chunk:"):
            return "Invalid locator. Use chunk:<chunk_id>."

        chunk_id = locator.removeprefix("chunk:")
        document = documents_by_chunk_id.get(chunk_id)

        if document is None:
            return "No indexed excerpt matches that locator."

        metadata = document.metadata

        return (
            f"Document: {metadata.get('filename', 'Unknown title')}\n"
            f"Document ID: {metadata.get('document_id', 'Unknown')}\n"
            f"Chunk ID: {metadata.get('chunk_id', 'Unknown chunk')}\n"
            f"Page: {metadata.get('page', 'Not available')}\n"
            f"Headings: {metadata.get('headings') or 'Not available'}\n"
            f"Excerpt:\n{document.page_content[:3000]}"
    )

    answer_agent = create_agent(
        model=llm,
        tools=[get_document_excerpt],
        name="legislation_answer_agent",
        system_prompt=answer_prompt
    )

    def classify_query(state:GraphState):
        logger.info("In graph: classifying query")
        conversation_context = "\n".join(
        f"{'User' if isinstance(message, HumanMessage) else 'Assistant'}: {message.content}"
        for message in state.messages[-6:]
        if isinstance(message, (HumanMessage, AIMessage))
    )
        
        if not conversation_context:
            conversation_context = "No previous conversation."

        query_to_classify = state.resolved_query or state.user_query

        classifier_llm = llm.with_structured_output(ClassificationResult)

        result = (classification_prompt | classifier_llm).invoke(
            {
                "user_query": query_to_classify,
                "conversation_context": conversation_context
            }
        )
        question = None
        
        if result.classification == "requires_clarification":
            question = (result.clarification_question or "").strip()
            if not question:
                logger.warning(
                    "Classifier requested clarification without a question"
                )
                question = (
                    "Which specific Dubai Roads and Transport law, requirement, "
                    "or service are you asking about?"
                )


        return {"classification": result.classification,
        "clarification_question": question
        if result.classification == "requires_clarification"
        else None}

    def route_after_classification(state: GraphState):
        if state.classification == "out_of_scope":
            return "reject_query"

        if state.classification == "requires_clarification":
            if (
                state.clarification_questions_asked
                >= MAX_CLARIFICATION_QUESTIONS
            ):
                return "clarification_limit_reached"

            return "clarify_query"

        if state.classification == "clear":
            if state.search_mode == "hybrid":
                return ["lexical_retrieval", "semantic_retrieval"]
            return f"{state.search_mode}_retrieval"



    
    def clarify_query(state:GraphState):
        logger.info("Chat graph: waiting for clarification reply")
        clarification_reply = interrupt(state.clarification_question)

        resolved_query = llm.invoke(
            f"""
            Rewrite the query using the clarification provided.

            Query:
            {state.resolved_query}

            User clarification:
            {clarification_reply}

            Return only one self-contained query.
            Preserve the user's meaning and do not add any information
            the user did not provide.
            """
            )

        return {
                    "messages": [
                        AIMessage(content=state.clarification_question),
                        HumanMessage(content=clarification_reply),
                    ],
                    "clarification_questions_asked": (
                        state.clarification_questions_asked + 1
                    ),
                    "resolved_query": resolved_query.content.strip(),
                }

    def reject_query(state:GraphState):
        answer = "This topic is out of scope."

        return {
            "answer": answer,
            "messages": [
                AIMessage(content=answer)
            ],
        }

    def route_search_mode(state:GraphState):
        if state.search_mode == "lexical":
            return "lexical_retrieval"

        if state.search_mode == "semantic":
            return "semantic_retrieval"

        return "hybrid"

    def clarification_limit_reached(state:GraphState):
        answer = "You have reached the maximum number of clarifications allowed."

        return {
            "answer": answer,
            "messages": [
                AIMessage(content=answer)
            ],
        }

    def lexical_retrieval(state:GraphState):
        if state.search_mode == "semantic":
            return {"lexical_results": []}
        logger.info("Chat graph: starting lexical retrieval")
        results = lexical_search(
            query=state.resolved_query,
            bm25_retriever=bm25_retriever,
            k=state.candidate_k,
            filters=state.filters,
        )
        logger.info("Chat graph: lexical retrieval finished (%s chunks)", len(results))
        
        return {"lexical_results": results}

    def semantic_retrieval(state:GraphState):
        if state.search_mode == "lexical":
            return {"semantic_results": []}
        logger.info("Chat graph: starting semantic retrieval")
        results = semantic_search(
            query=state.resolved_query,
            vector_store=vector_store,
            k=state.candidate_k,
            filters=state.filters,
        )
        logger.info("Chat graph: semantic retrieval finished (%s chunks)", len(results))
        return {"semantic_results": results}

    def prepare_candidates(state: GraphState):
        if state.search_mode == "lexical":
            return {
                "initial_results": state.lexical_results
            }

        if state.search_mode == "semantic":
            return {
                "initial_results": state.semantic_results
            }

        if state.search_mode == "hybrid":
            fused_docs, _ = rrf(
                state.lexical_results,
                state.semantic_results,
                rrf_k=60,
            )

            return {
                "initial_results": fused_docs
            }

        raise ValueError(
            f"Unsupported search mode: {state.search_mode}"
        )

    def fusion_node(state: GraphState):
        fused_docs, _ = rrf(
            state.lexical_results,
            state.semantic_results,
            rrf_k=60,
        )

        return {
            "initial_results": fused_docs
        }

    def rerank_node(state: GraphState):
        if not state.initial_results:
            return {"reranked_results": []}

        reranked_docs, _ = rerank_documents(
            query=state.resolved_query,
            documents=state.initial_results[:15],
            top_k=state.top_k_reranked,
        )

        return {
            "reranked_results": reranked_docs
        }


    def answer_node(state: GraphState):
        logger.info(
        "Chat graph: generating answer from %s reranked document(s)",
        len(state.reranked_results),
    )
        query = state.resolved_query or state.user_query
        if not state.reranked_results:
            answer = (
                "I could not find sufficient evidence in the selected Roads and Transport legislation corpus to answer that question."
            )

            return {
                "answer": answer,
                "messages": [AIMessage(content=answer)],
            }

        evidence = format_evidence(state.reranked_results)

        request = f"""
    User question:
    {query}

    Retrieved evidence:
    {evidence}

    Answer the user using only this evidence.

    Call get_document_excerpt only if additional text is genuinely necessary.
    Only call the tool with a chunk locator shown in the retrieved evidence.
    
    If the available evidence, including any tool excerpts, does not sufficiently
    support an answer, state that the corpus does not provide sufficient evidence.
    """

        result = answer_agent.invoke(
            {
                "messages": [
                    HumanMessage(content=request),
                ]
            }
        )

        final_message = result["messages"][-1]
        answer = final_message.content

        return {
            "answer": answer,
            "messages": [
                AIMessage(content=answer),
            ],
        }

    def format_evidence(documents: list[Document]) -> str:
        blocks = []

        for rank, document in enumerate(documents, start=1):
            metadata = document.metadata

            chunk_id = metadata.get("chunk_id")

            blocks.append(
                "\n".join([
                    f"[Evidence {rank}]",
                    f"Document: {metadata.get('filename', 'Unknown title')}",
                    f"Document ID: {metadata.get('document_id', 'Not available')}",
                    f"Page: {metadata.get('page', 'Not available')}",
                    f"Headings: {metadata.get('headings') or 'Not available'}",
                    f"Locator: chunk:{chunk_id}",
                    "Text:",
                    document.page_content,
                ])
            )

        return "\n\n---\n\n".join(blocks)

    # GRAPH BUILDING

    builder = StateGraph(GraphState)

    builder.add_node("classify_query", classify_query)
    builder.add_node("clarify_query", clarify_query)
    builder.add_node("reject_query", reject_query)
    builder.add_node(
        "clarification_limit_reached",
        clarification_limit_reached,
    )

    builder.add_node("lexical_retrieval", lexical_retrieval)
    builder.add_node("semantic_retrieval", semantic_retrieval)
    builder.add_node("prepare_candidates", prepare_candidates)

    builder.add_node("rerank", rerank_node)
    builder.add_node("answer", answer_node)

    # Start
    builder.add_edge(START, "classify_query")
    builder.add_conditional_edges("classify_query", route_after_classification)
    builder.add_edge("lexical_retrieval", "prepare_candidates")
    builder.add_edge("semantic_retrieval", "prepare_candidates")
    builder.add_edge("clarify_query", "classify_query")
    builder.add_edge("reject_query", END)
    builder.add_edge("clarification_limit_reached", END)
    builder.add_edge(
        ["lexical_retrieval", "semantic_retrieval"],
        "prepare_candidates"
    )
    builder.add_edge("prepare_candidates", "rerank")
    builder.add_edge("rerank", "answer")
    builder.add_edge("answer", END)


    # Compile
    return builder.compile(
        checkpointer=checkpointer,
    )

