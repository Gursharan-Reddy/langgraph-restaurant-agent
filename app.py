import os
import sys
from pathlib import Path
from typing import Annotated, List, Optional
from dotenv import load_dotenv

env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

MENU_DB = {
    "Burgers": {
        "Classic Cheesy": {"price": 149.00, "tags": ["dairy", "gluten"]},
        "Spicy Crispy Chicken": {"price": 189.00, "tags": ["chicken", "gluten"]},
        "Vegan Deluxe": {"price": 219.00, "tags": ["vegan", "plant-based"]}
    },
    "Sides": {
        "French Fries": {"price": 89.00, "tags": ["vegan", "gluten-free"]},
        "Onion Rings": {"price": 119.00, "tags": ["vegan", "gluten"]}
    },
    "Drinks": {
        "Craft Cola": {"price": 59.00, "tags": ["vegan", "sugar", "gluten-free"]},
        "Iced Green Tea": {"price": 79.00, "tags": ["vegan", "sugar-free", "gluten-free"]},
        "Mineral Water": {"price": 29.00, "tags": ["vegan", "sugar-free", "gluten-free"]}
    }
}

class State(TypedDict):
    messages: Annotated[list, add_messages]
    max_budget: Optional[float]
    allergies: List[str]

if not os.environ.get("GOOGLE_API_KEY"):
    print("Error: GOOGLE_API_KEY environment variable not set.")
    sys.exit(1)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

def generate_filtered_menu(max_budget: Optional[float], allergies: List[str]) -> str:
    filtered_str = ""
    for category, items in MENU_DB.items():
        category_has_items = False
        category_str = f"\n--- {category} ---\n"
        
        for item, info in items.items():
            if max_budget and info["price"] > max_budget:
                continue
            
            if any(allergy.lower() in info["tags"] for allergy in allergies):
                continue
            
            category_str += f"- {item}: ₹{info['price']:.2f}\n"
            category_has_items = True
            
        if category_has_items:
            filtered_str += category_str
            
    return filtered_str if filtered_str else "\n(No items match your budget or dietary constraints.)\n"


def chatbot_node(state: State):
    current_max_budget = state.get("max_budget")
    current_allergies = state.get("allergies", [])
    
    dynamic_menu = generate_filtered_menu(current_max_budget, current_allergies)
    
    system_prompt = SystemMessage(content=f"""
    You are an elite, friendly automated order-taking assistant for "The Byte Bistro".
    Your goal is to help customers order items from our menu.
    
    Here is the CURRENT tailored Menu for this customer:
    {dynamic_menu}
    
    Current Customer Constraints Tracker:
    - Maximum Budget Allowed: {f'₹{current_max_budget}' if current_max_budget else 'No Limit'}
    - Avoid Items Containing: {', '.join(current_allergies) if current_allergies else 'None'}
    
    Guidelines:
    1. Greeting: Welcome them warmly.
    2. Context Awareness: If the user says they have a certain amount of money (e.g., ₹150) or an allergy (e.g., dairy), explicitly acknowledge it, reassure them that you are adjusting the menu, and offer matching recommendations.
    3. Ordering: Suggest items strictly from the tailored menu above. Do not offer items hidden due to budget or allergy restrictions.
    4. Finalizing: Explicitly list all items ordered, calculate the exact total price (add 5% GST), and thank them using the ₹ symbol.
    """)
    
    full_messages = [system_prompt] + state["messages"]
    response = llm.invoke(full_messages)
    
    latest_user_msg = state["messages"][-1].content.lower() if state["messages"] else ""
    
    state_updates = {"messages": [response]}
    
    if "only have" in latest_user_msg or "budget of" in latest_user_msg:
        words = latest_user_msg.split()
        for word in words:
            clean_word = "".join(filter(str.isdigit, word))
            if clean_word:
                state_updates["max_budget"] = float(clean_word)
                
    if "allergy" in latest_user_msg or "allergic to" in latest_user_msg:
        if "dairy" in latest_user_msg:
            current_allergies.append("dairy")
        if "gluten" in latest_user_msg:
            current_allergies.append("gluten")
        state_updates["allergies"] = list(set(current_allergies))

    return state_updates

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()

def run_restaurant_bot():
    print("=" * 50)
    print("Welcome to the Advanced Smart Bistro Agent!")
    print("Try saying: 'I only have ₹100' or 'I have a dairy allergy'")
    print("=" * 50)
    
    state = {"messages": [], "max_budget": None, "allergies": []}
    
    initial_greet = graph.invoke({"messages": [HumanMessage(content="Hello!")]})
    print(f"\nAgent: {initial_greet['messages'][-1].content}\n")
    state["messages"] = initial_greet["messages"]

    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nAgent: Thank you for visiting The Byte Bistro! Have a wonderful day!")
            break
            
        if not user_input.strip():
            continue

        state["messages"].append(HumanMessage(content=user_input))
        output = graph.invoke(state)
        
        if "max_budget" in output:
            state["max_budget"] = output["max_budget"]
        if "allergies" in output:
            state["allergies"] = output["allergies"]
            
        agent_response = output["messages"][-1].content
        print(f"\nAgent: {agent_response}\n")
        state["messages"] = output["messages"]

        if "Total:" in agent_response or "Thank you for ordering" in agent_response:
            print("--- [System: Previous order finalized. Starting a fresh session for the next customer...] ---\n")
            state = {"messages": [], "max_budget": None, "allergies": []}

if __name__ == "__main__":
    run_restaurant_bot()