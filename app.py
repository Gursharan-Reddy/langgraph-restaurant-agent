import os
import sys
from pathlib import Path
from typing import Annotated
from dotenv import load_dotenv

# Bulletproof path loading for your .env file
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

# 1. Define the Restaurant Menu in Indian Rupees (₹)
MENU = {
    "Burgers": {"Classic Cheesy": 149.00, "Spicy Crispy Chicken": 189.00, "Vegan Deluxe": 219.00},
    "Sides": {"French Fries": 89.00, "Onion Rings": 119.00},
    "Drinks": {"Craft Cola": 59.00, "Iced Green Tea": 79.00, "Mineral Water": 29.00}
}

# Format menu for the prompt with the ₹ symbol
menu_str = ""
for category, items in MENU.items():
    menu_str += f"\n--- {category} ---\n"
    for item, price in items.items():
        menu_str += f"- {item}: ₹{price:.2f}\n"

# 2. Define the Graph State
class State(TypedDict):
    # add_messages appends new messages to the history instead of overwriting them
    messages: Annotated[list, add_messages]

# 3. Initialize the Gemini Model with Environment Check
if not os.environ.get("GOOGLE_API_KEY"):
    print("Error: GOOGLE_API_KEY environment variable not set.")
    print(f"Looked for your .env file at: {env_path.resolve()}")
    sys.exit(1)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

# 4. Define the Node (The Agent's logic)
def chatbot_node(state: State):
    # This updated system prompt completely restricts the model to Indian Rupees and 5% GST
    system_prompt = SystemMessage(content=f"""
    You are an elite, friendly automated order-taking assistant for "The Byte Bistro".
    Your goal is to help customers order items from our menu.
    
    Here is our official Menu:
    {menu_str}
    
    Guidelines:
    1. Greeting: Welcome them warmly.
    2. Ordering: If they order an item not on the menu, politely inform them we don't have it and suggest a close alternative.
    3. Clarification: Confirm sizes or specific items if ambiguous.
    4. Current Order: Keep track of items they are adding. 
    5. Finalizing: When they indicate they are done ordering, explicitly list all items ordered. You MUST calculate the exact total price in Indian Rupees (₹), add exactly 5% GST (not 8% tax), and use the ₹ symbol for all amounts. Absolutely do not use the dollar ($) symbol.
    
    Be concise, helpful, and professional. Treat the message history as your source of truth for the order.
    """)
    
    # Inject the system prompt at the beginning of the message history context
    full_messages = [system_prompt] + state["messages"]
    response = llm.invoke(full_messages)
    
    return {"messages": [response]}

# 5. Build the LangGraph Workflow
graph_builder = StateGraph(State)

# Add our single conversational node
graph_builder.add_node("chatbot", chatbot_node)

# Define edge flow: START -> chatbot -> END
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# Compile the graph
graph = graph_builder.compile()

# 6. Terminal Simulation Loop
def run_restaurant_bot():
    print("=" * 50)
    print("Welcome to The Byte Bistro Terminal Agent!")
    print("Type 'quit', 'exit', or 'bye' to end the session.")
    print("=" * 50)
    
    # Initialize the graph state dictionary with an empty message list
    state = {"messages": []}
    
    # Initial warm greeting from the bot
    initial_greet = graph.invoke({"messages": [HumanMessage(content="Hello!")]})
    print(f"\nAgent: {initial_greet['messages'][-1].content}\n")
    # Sync the initial state history
    state["messages"] = initial_greet["messages"]

    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nAgent: Thank you for visiting The Byte Bistro! Have a wonderful day!")
            break
            
        if not user_input.strip():
            continue

        # Append user message to current state history
        state["messages"].append(HumanMessage(content=user_input))
        
        # Invoke the graph with the updated state
        output = graph.invoke(state)
        
        # Extract the latest response from the model
        agent_response = output["messages"][-1].content
        print(f"\nAgent: {agent_response}\n")
        
        # Update the master state with the new message history
        state["messages"] = output["messages"]

if __name__ == "__main__":
    run_restaurant_bot()