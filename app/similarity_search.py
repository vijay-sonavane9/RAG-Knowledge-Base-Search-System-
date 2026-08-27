from database.vector_store import VectorStore
from services.synthesizer import Synthesizer

# Initialize VectorStore
vec = VectorStore()


def ask(question: str, limit: int = 3, category_filter: str = None, mode: str = "hybrid"):
    """Run a full RAG query: retrieve relevant chunks, then synthesize an answer.

    Args:
        mode: "hybrid" (vector + keyword via RRF, default), "vector", or "keyword".
    """
    if mode == "hybrid":
        results = vec.hybrid_search(question, limit=limit, category_filter=category_filter)
    elif mode == "keyword":
        results = vec.keyword_search(question, limit=limit, category_filter=category_filter)
    else:
        results = vec.search(question, limit=limit, category_filter=category_filter)

    response = Synthesizer.generate_response(question=question, context=results)

    print(f"\nQ: {question}")
    print(f"A: {response.answer}")
    print("\nThought process:")
    for thought in response.thought_process:
        print(f"- {thought}")
    print(f"\nEnough context: {response.enough_context}")
    return results, response


# --------------------------------------------------------------
# Relevant question
# --------------------------------------------------------------
ask("What are your shipping options?")

# --------------------------------------------------------------
# Irrelevant question (should say it doesn't have enough context)
# --------------------------------------------------------------
ask("What is the weather in Tokyo?")

# --------------------------------------------------------------
# Metadata filtering (only search within the "Shipping" category)
# --------------------------------------------------------------
ask("What are your shipping options?", category_filter="Shipping")
