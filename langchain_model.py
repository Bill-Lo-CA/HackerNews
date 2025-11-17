"""
LangChain-based Hacker News Agent
Demonstrates how LangChain automates the function calling loop
"""

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama
from langchain_ollama import ChatOllama
import requests
from typing import List, Dict

# ============================================================================
# STEP 1: Define tools using LangChain's @tool decorator
# ============================================================================

@tool
def get_top_stories(limit: int = 10) -> List[int]:
    """
    Fetches the top story IDs from Hacker News.

    Args:
        limit: Number of top stories to fetch (default: 10, max: 500)

    Returns:
        List of story IDs
    """
    response = requests.get("https://hacker-news.firebaseio.com/v0/topstories.json")
    response.raise_for_status()
    return response.json()[:limit]

@tool
def get_story_details(story_id: int) -> Dict:
    """
    Fetches details for a specific Hacker News story by ID.

    Args:
        story_id: The Hacker News story ID

    Returns:
        Dictionary containing story details (title, url, score, author, etc.)
    """
    response = requests.get(f"https://hacker-news.firebaseio.com/v0/item/{story_id}.json")
    response.raise_for_status()
    story = response.json()

    # Return only relevant fields to reduce token usage
    return {
        "id": story.get("id"), # The item's unique id.
        "deleted": story.get("deleted"), # true if the item is deleted.
        "type": story.get("type"), # The type of item. One of "job", "story", "comment", "poll", or "pollopt".
        "by": story.get("by"), # The username of the item's author.
        "time": story.get("time"), # Creation date of the item, in Unix Time.
        "text": story.get("text"), # The comment, story or poll text. HTML.
        "dead": story.get("dead"), # true if the item is dead.
        "parent": story.get("parent"), # The comment's parent: either another comment or the relevant story.
        "poll": story.get("poll"), # The pollopt's associated poll.
        "kids": story.get("kids"), # The ids of the item's comments, in ranked display order.
        "url": story.get("url"), # The URL of the story.
        "score": story.get("score"), # The story's score, or the votes for a pollopt.
        "title": story.get("title"), # The title of the story, poll or job. HTML.
        "parts": story.get("parts"), # A list of related pollopts, in display order.
        "descendants": story.get("descendants", 0) # In the case of stories or polls, the total comment count.
    }

@tool
def search_stories(query: str, limit: int = 5) -> List[Dict]:
    """
    Searches recent top stories for a specific keyword.

    Args:
        query: Search term to look for in story titles
        limit: Maximum number of matching stories to return

    Returns:
        List of matching stories with their details
    """
    # Get recent top stories
    story_ids = get_top_stories.invoke({"limit": 100})

    matching_stories = []
    for story_id in story_ids:
        if len(matching_stories) >= limit:
            break

        story = get_story_details.invoke({"story_id": story_id})
        if story.get("title") and query.lower() in story["title"].lower():
            matching_stories.append(story)

    return matching_stories

# ============================================================================
# STEP 2: Create LangChain Agent - THIS IS WHERE THE MAGIC HAPPENS
# ============================================================================

def create_hn_agent():
    """
    Creates a LangChain agent that can automatically use HN tools.

    LangChain handles:
    - Function calling loop (call LLM → execute tool → call LLM → repeat)
    - Parsing function call requests from LLM
    - Error handling and retries
    - Conversation history management
    - Result formatting
    """

    # Initialize your Qwen 2.5 model
    # Option 1: Using Ollama (easiest for local Qwen)
    llm = ChatOllama(
        model="qwen2.5:7B",
        temperature=0
    )

    # Define the prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that provides summaries of Hacker News content.

When asked about Hacker News stories:
1. Use get_top_stories to fetch story IDs
2. Use get_story_details to get information about specific stories
3. Use search_stories to find stories matching specific topics

Always provide concise, informative summaries."""),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")  # LangChain uses this for tool results
    ])

    # Bundle the tools
    tools = [get_top_stories, get_story_details, search_stories]

    # Create the agent
    agent = create_tool_calling_agent(llm, tools, prompt)

    # Create the executor (this runs the agent loop)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,  # Set to True to see the loop in action
        max_iterations=10,  # Prevent infinite loops
        handle_parsing_errors=True  # Gracefully handle errors
    )

    return agent_executor

# ============================================================================
# STEP 3: Use the agent - Simple one-liner!
# ============================================================================

def main():
    """
    Demonstrates how simple it is to use the agent.
    Compare this to the manual loop in the previous example!
    """

    # Create the agent
    agent = create_hn_agent()

    # Example queries
    queries = [
        "What are the top 3 stories on Hacker News right now?",
        "Summarize the top 5 stories about AI or machine learning",
        "Find stories about Python and tell me which one has the most comments"
    ]

    for query in queries:
        print(f"\n{'='*70}")
        print(f"Query: {query}")
        print('='*70)

        # THIS IS ALL YOU NEED! LangChain handles the entire loop
        result = agent.invoke({"input": query})

        print(f"\nFinal Answer:\n{result['output']}")

# ============================================================================
# COMPARISON: Manual vs LangChain
# ============================================================================

def comparison_example():
    """
    Shows what LangChain does behind the scenes
    """

    print("""
    MANUAL APPROACH (Without LangChain):
    =====================================
    1. messages = [{"role": "user", "content": query}]
    2. response = llm(messages, tools=tools)
    3. while response has tool_calls:
    4.     for each tool_call:
    5.         result = execute_tool(tool_call)
    6.         messages.append(tool_result)
    7.     response = llm(messages, tools=tools)
    8. return response.content

    You write: ~50-100 lines of code
    You handle: Parsing, errors, loops, history, formatting

    LANGCHAIN APPROACH:
    ===================
    agent = create_hn_agent()
    result = agent.invoke({"input": query})

    You write: 2 lines of code
    LangChain handles: Everything above automatically!
    """)

if __name__ == "__main__":
    print("LangChain HN Agent Example")
    print("=" * 70)

    # Uncomment to run (requires Ollama with qwen2.5 installed)
    main()

    # Show comparison
    # comparison_example()

    # print("\nTo run this example:")
    # print("1. Install: pip install langchain langchain-community langchain-ollama requests")
    # print("2. Start Ollama: ollama serve")
    # print("3. Pull Qwen: ollama pull qwen2.5")
    # print("4. Run: python script.py")
