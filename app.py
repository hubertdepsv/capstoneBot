import os
from openai.types.responses import tool
import tiktoken
import requests
import json

import gradio as gr
from openai import OpenAI
from dotenv import load_dotenv
from bs4 import BeautifulSoup

from search import search_similar_chunks

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=API_KEY)
MODEL = 'gpt-4o-mini'

# =====================================
# Tools
# =====================================

tools = [
    {
        "type": "function",
        "name": "fetch_page_text",
        "description": "fetch a webpage's content",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Webpage url"}
            },
            "required": ["url"],
        }
    }
]


def fetch_page_text(url: str, timeout: int = 10) -> str:
    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # without non-content tags
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # truncate just in case
    return soup.get_text(separator=" ", strip=True)[:5000]

function_map = {
    "fetch_page_text": fetch_page_text
}

# =====================================
# Conversation logic
# =====================================

class Message:
    def __init__(self, role, content):
        self.role = role
        self.content = content

    def to_dict(self):
        return { "role": self.role, "content": self.content }

class ChatHistory:
    def __init__(self):
        self.messages = []

    def add(self, message):
        self.messages.append(message)

    def to_list(self):
        return [msg.to_dict() for msg in self.messages]

    def clear(self):
        self.messages = []


class TokenManager:
    def __init__(self, model, max_tokens):
        self.encoding = tiktoken.encoding_for_model(model)
        self.max_tokens = max_tokens
        self.tokens_used = 0

    def exceeds_limit(self):
        return self.tokens_used >= self.max_tokens

    def add_tokens(self, messages):
        num_tokens = 0
        tokens_per_message = 3
        tokens_per_name = 1

        for message in messages:
            num_tokens += tokens_per_message
            for key, value in message.items():
                num_tokens += len(self.encoding.encode(value))
                if key == "name":
                    num_tokens += tokens_per_name

        num_tokens += 3
        self.tokens_used = num_tokens

    def reset(self):
        self.tokens_used = 0


class ChatManager:
    def __init__(self, model, api_key, max_tokens, system_prompt, tools):
        self.model = model
        self.client = OpenAI(api_key=api_key)
        self.token_manager = TokenManager(model, max_tokens)
        self.system_prompt = system_prompt
        # """You are a helpful assistant that helps Launch School Capstone student learn."""
        self.tools = tools
        self.history = ChatHistory()
        self.history.add(Message("developer", self.system_prompt))

    def get_response(self, context):
        augmented_input = self.history.to_list()
        if context:
            augmented_input += [{"role": "user", "content": f"Relevant context:\n{context}"}]
        response = self.client.responses.create(
            model=self.model,
            input=augmented_input,
            tools=self.tools
        )
        return response

    def run(self):

        print("Welcome to CapstoneBot! Please use 'exit' or 'quit to end a conversation' ")
        while True:
            user_query = input("Q: ")
            if user_query in ['exit', 'quit']:
                # TODO: save chat history across conversations?
                print("Closing conversation")
                break

            if not user_query:
                print("If you want to exit, please type 'exit' or 'quit'.")
                break

            # this function returns something that I can directly send to the LLM
            augmented_prompt = query_format_chunks(user_query)
            # format result as context

            # keep RAG context out of history
            self.history.add(Message("user", user_query))
            self.token_manager.add_tokens(self.history.to_list())

            if self.token_manager.exceeds_limit():
                print("Conversation limit reached. Summarizing conversation and restarting.")
                response = self.client.responses.create(
                    model=self.model,
                    input=[
                        {"role": "user",
                        "content": f"""Please summarize the following conversation
                                    in less than 1000 tokens: {self.history.to_list()}"""}
                    ]
                )

                self.history.clear()
                self.token_manager.reset()
                self.history.add(Message("developer", self.system_prompt))
                self.history.add(Message("assistant", response.output_text))
            else:
                response = self.get_response(augmented_prompt)

                function_calls = [item for item in response.output if item.type == "function_call"]
                if function_calls:
                    tool_response = function_calls[0]
                    args = json.loads(tool_response.arguments)
                    result = function_map[tool_response.name](args["url"])

                    message = self.history.to_list()
                    message += [{"role": "user", "content": f"Relevant context:\n{augmented_prompt}"}]
                    message += response.output
                    message.append({
                        "type": "function_call_output",
                        "call_id": tool_response.call_id,
                        "output": json.dumps({"result": result})
                    })
                    response = self.client.responses.create(
                        model=self.model,
                        input=message,
                        tools=self.tools
                    )

                print("A: ", response.output_text)
                self.history.add(Message("assistant", response.output_text))


def query_format_chunks(query):
    if not query.strip():
        return "Please enter a search query."

    results = search_similar_chunks(query, top_k=5)

    # Prepare the results for the LLM
    results_text = ""
    for i, result in enumerate(results, 1):
        results_text += f"{i}. {result['section_title']}: {result['content']}\n"

    # Create prompt for the LLM
    prompt = f"""
    A user searched for: "{query}"

    Here are the most relevant chunks from the Launch School Capstone material:

    {results_text}

    Please provide a helpful, conversational response that incorporates the relevant URLs within the conversation. You should:
    1. Acknowledge their search query
    2. Identify chapters that are relevant and point them to them, suggesting what they'll find in these chapters
    3. Encourage them to explore the provided URLs

    Keep the response friendly and informative, around 2-3 sentences.
    """
    return prompt




# Create the Gradio interface
# with gr.Blocks(title="Capstone Assistant") as demo:
#     gr.Markdown("# Capstone Assistant")
#     gr.Markdown("Search for relevant Capstone material using natural language queries.")

#     with gr.Row():
#         with gr.Column():
#             query_input = gr.Textbox(
#                 label="Search Query",
#                 placeholder="Enter your search query here...",
#                 lines=2
#             )
#             search_button = gr.Button("Search", variant="primary")

#         with gr.Column():
#             results_output = gr.Markdown(label="Results")

#     # Connect the search function
#     search_button.click(
#         fn=search_chunks,
#         inputs=[query_input],
#         outputs=results_output
#     )

#     # Allow Enter key to trigger search
#     query_input.submit(
#         fn=search_chunks,
#         inputs=[query_input],
#         outputs=results_output
#     )

if __name__ == "__main__":
    system_prompt = """You are a helpful assistant that helps Launch School Capstone student learn."""
    chat = ChatManager(MODEL, API_KEY, 10000, system_prompt, tools)
    chat.run()
