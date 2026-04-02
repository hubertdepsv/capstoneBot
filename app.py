import os
import tiktoken
import requests
import json
import logging

import gradio as gr
from openai import OpenAI
from dotenv import load_dotenv
from bs4 import BeautifulSoup

from search import search_similar_chunks

# =====================================
# Logging
# =====================================

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),            # terminal
        logging.FileHandler("capstone.log") # persistent file
    ]
)

logger = logging.getLogger(__name__)

# =====================================
# Configuration
# =====================================

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=API_KEY)
MODEL = 'gpt-4o-mini'
# The following are hardcoded in the code:
# - top K
# - limit of 1,000 tokens for summarized queries
# - limit of 5,000 objects in web page results
# - the conversation limit is 10,000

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
    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        logger.error(f"Failed to fetch {url}: {e}")
        return "Could not fetch the page."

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
        logger.info(f"Token count updated: {self.tokens_used}/{self.max_tokens}")

    def reset(self):
        self.tokens_used = 0


class ChatManager:
    def __init__(self, model, api_key, max_tokens, system_prompt, tools):
        self.model = model
        self.client = OpenAI(api_key=api_key)
        self.token_manager = TokenManager(model, max_tokens)
        self.system_prompt = system_prompt
        self.tools = tools
        self.history = ChatHistory()
        self.history.add(Message("developer", self.system_prompt))

    def get_response(self, context):
        augmented_input = self.history.to_list()
        if context:
            augmented_input += [{"role": "user", "content": f"Relevant context:\n{context}"}]
            logger.debug(f"Augmented input with RAG context ({len(context)} chars)")
        else:
            logger.debug("No RAG context provided")

        logger.info(f"Sending {len(augmented_input)} messages to {self.model}")

        response = self.client.responses.create(
            model=self.model,
            input=augmented_input,
            tools=self.tools
        )
        logger.debug(f"Response received: {response.output_text[:100]}...")
        return response

    def respond(self, user_query):
        if not user_query.strip():
            return "Please enter a question"

        augmented_prompt = query_format_chunks(user_query)
        self.history.add(Message("user", user_query))
        self.token_manager.add_tokens(self.history.to_list())

        if self.token_manager.exceeds_limit():
            logger.info(f"Conversation limit reached")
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

            self.history.add(Message("user", user_query))
            response = self.get_response(augmented_prompt)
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
            logger.info(f"Function call: {tool_response.name}({args})")
            response = self.client.responses.create(
                model=self.model,
                input=message,
                tools=self.tools
            )

        assistant_text = response.output_text
        self.history.add(Message("assistant", assistant_text))
        return assistant_text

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
                continue

            answer = self.respond(user_query)
            print("A: ", answer)


def query_format_chunks(query):
    if not query.strip():
        return "Please enter a search query."

    results = search_similar_chunks(query, top_k=5)

    # Prepare the results for the LLM
    results_text = ""
    for i, result in enumerate(results, 1):
        results_text += f"{i}. {result['section_title']}: {result['content']}\n"

    logger.debug(f"{len(results)} chunks retrieved: {[r['section_title'] for r in results]}")
    # Create prompt for the LLM
    prompt = f"""
    A user searched for: "{query}"

    Here are the most relevant chunks from the Launch School Capstone material:

    {results_text}

    Please provide a helpful, conversational response using the additional content you received!

    Keep the response friendly and informative, around 2-3 sentences.
    """
    return prompt

# =====================================
# Gradio UI
# =====================================

SYSTEM_PROMPT = "You are a helpful assistant that helps Launch School Capstone students learn."

chat_manager = ChatManager(MODEL, API_KEY, 10000, SYSTEM_PROMPT, tools)

def gradio_reset():
    chat_manager.reset()
    # Empty chatbot, empty textbox
    return [], ""

with gr.Blocks(title="CapstoneBot") as demo:
    gr.Markdown("# CapstoneBot")
    gr.Markdown("Ask questions about your Launch School Capstone study materials.")

    chatbot = gr.Chatbot(height=500)
    msg = gr.Textbox(placeholder="Ask a question", show_label=False)
    with gr.Row():
        send_btn = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("New conversation")

    def user_submit(user_message, history):
        if not user_message.strip():
            return history, ""

        history = history + [{"role": "user", "content": user_message}]
        bot_reply = chat_manager.respond(user_message)
        history = history + [{"role": "assistant", "content": bot_reply}]
        return history, ""

    msg.submit(user_submit, [msg, chatbot], [chatbot, msg])
    send_btn.click(user_submit, [msg, chatbot], [chatbot, msg])
    clear_btn.click(gradio_reset, outputs=[chatbot, msg])


if __name__ == "__main__":
    demo.launch()
