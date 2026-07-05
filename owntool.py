from langchain.tools import tool
@tool
def get_greeting(name=str)->str:
    """Generate a greeting message for a user"""
    return f" hello{name} how may you assist you today"

result=get_greeting.invoke({"name":"Tanzila"})
print(result)