
from ollama import chat

MODEL = "llama3.2"

messages = [
    {
        "role": "system",
        "content": "You are a friendly AI assistant. Explain everything in simple English with examples."
    }
]

print("Welcome to My AI Chatbot!")
print("Powered by Ollama")
print("Type exit to stop.")

while True:
    user_message = input("\nYou: ").strip()

    if user_message.lower() == "exit":
        print("AI: Goodbye!")
        break

    if not user_message:
        continue

    messages.append({
        "role": "user",
        "content": user_message
    })

    try:
        response = chat(
            model=MODEL,
            messages=messages
        )

        bot_reply = response.message.content

        print("\nAI:", bot_reply)

        messages.append({
            "role": "assistant",
            "content": bot_reply
        })

    except Exception as error:
        print("Error:", error)
        messages.pop()
