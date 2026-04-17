from manager import MemoryManager
import numpy as np
import time
import json
import re
import sys
import io
from google import genai

# Fix Windows Unicode issue
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# -------------------------
# Gemini client setup
# -------------------------
API_KEY = ""
client = genai.Client(api_key=API_KEY)

# -------------------------
# LLM (used for memory extraction inside MemoryManager)
# -------------------------
def local_llm(prompt: str) -> str:
    try:
        response = client.models.generate_content(
            model="gemma-3-4b-it",
            contents=prompt
        )

        result = response.text.strip()
        print("\n--- RAW MODEL OUTPUT ---\n", result)

        # Extract JSON safely
        match = re.search(r'\{[\s\S]*?\}', result)
        if match:
            json_str = match.group(0)
            try:
                json.loads(json_str)
                return json_str
            except:
                pass

    except Exception as e:
        print("Gemini error:", e)

    return '{"facts": [], "tasks": [], "constraints": []}'


# -------------------------
# Dummy embedding (temporary)
# -------------------------
def dummy_embed(text: str):
    return np.array([len(text), sum(ord(c) for c in text) % 1000], dtype=float)


# -------------------------
# Initialize Memory System
# -------------------------
manager = MemoryManager(local_llm, dummy_embed)


# -------------------------
# FINAL ANSWER GENERATION (RAG)
# -------------------------
def generate_answer(query: str, context: dict) -> str:
    formatted_context = ""

    for k, v in context.items():
        if v:
            formatted_context += f"\n{k.upper()}:\n{v}\n"

    print("formatted_context")
    print(formatted_context)

    prompt = f"""
You are a helpful AI assistant.

Use the context below to answer the user.

If context is insufficient, answer using general knowledge but mention limitation.

---

CONTEXT:
{formatted_context}

---

USER QUERY:
{query}

---

Give a clear, structured response:
"""

    try:
        response = client.models.generate_content(
            model="gemma-3-4b-it",
            contents=prompt
        )

        return response.text.strip()

    except Exception as e:
        return f"Error generating response: {e}"


# -------------------------
# CHATBOT LOOP
# -------------------------
print("\n==============================")
print("     MEMORY CHATBOT STARTED   ")
print("Type 'exit' to stop")
print("==============================\n")

while True:
    user_input = input("User: ").strip()

    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye")
        break

    # 1. Store + extract memory
    manager.process_input(user_input)

    memory = manager.store.get_all()

    print(memory) 

    # 2. Retrieve relevant memory
    context = manager.get_context(user_input)
    print("context:", context)
    for key, value in context.items():
        print(f"\n{key.upper()}:")
        print(value)

    # 3. Generate response using RAG
    answer = generate_answer(user_input, context)

    # 4. Output
    print("\nBot:", answer)
    print("\n" + "-" * 50)