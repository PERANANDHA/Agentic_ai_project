import os
import random
from typing import List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

# 🔑 Add Your Google API Key
os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY_HERE"


# 🔹 Tool 1: View Menu
@tool
def view_menu(query: str) -> str:
    """Show restaurant menu"""
    return """
🍽️ Menu:
1. Veg Biryani - ₹150
2. Chicken Biryani - ₹220
3. Paneer Butter Masala - ₹180
4. Butter Naan - ₹40
5. Masala Dosa - ₹80
6. Cold Coffee - ₹60
"""


# 🔹 Tool 2: Place Order (Multiple Items Supported)
@tool
def place_order(items: List[str]) -> str:
    """Place food order for one or multiple items"""
    order_id = random.randint(1000, 9999)
    ordered_items = ", ".join(items)

    return f"""
✅ Order placed successfully!
🍴 Items Ordered: {ordered_items}
🧾 Order ID: {order_id}

Thank you for ordering!
"""


# 🔹 Tool 3: Track Order
@tool
def track_order(order_id: str) -> str:
    """Track order by ID"""
    status = random.choice([
        "Preparing 🍳",
        "Out for Delivery 🚴",
        "Delivered ✅"
    ])

    return f"📦 Order {order_id} status: {status}"


# 🔹 Tool 4: Restaurant Timings
@tool
def restaurant_timings(query: str) -> str:
    """Show restaurant opening time"""
    return "🕒 Restaurant is open daily from 10 AM to 10 PM"


# 🔹 Load Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)


# 🔹 Bind Tools
llm_with_tools = llm.bind_tools([
    view_menu,
    place_order,
    track_order,
    restaurant_timings
])


# 🔹 Chat Function
def restaurant_chat(user_input: str):
    response = llm_with_tools.invoke(user_input)

    if response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        tool_dict = {
            "view_menu": view_menu,
            "place_order": place_order,
            "track_order": track_order,
            "restaurant_timings": restaurant_timings
        }

        result = tool_dict[tool_name].invoke(tool_args)
        return result

    else:
        return response.content


# 🔹 Single Input (Best for Google Colab)
print("🍴 AI Restaurant Assistant")
print("---------------------------")

user_input = input("You: ")
response = restaurant_chat(user_input)

print("Bot:", response)
