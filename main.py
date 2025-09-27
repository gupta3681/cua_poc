"""
Main application file for LangGraph application.
Demonstrates basic usage and provides entry points for the application.
"""

import asyncio
from typing import Dict, Any, Optional
from services.graph_service import GraphService
from services.node_service import NodeService
from llms import get_default_llm


class LangGraphApp:
    """Main application class for LangGraph workflows."""
    
    def __init__(self):
        self.graph_service = GraphService()
        self.node_service = NodeService()
    
    def run_simple_chat(self, user_input: str, thread_id: str = "default") -> str:
        """
        Run a simple chat conversation.
        
        Args:
            user_input: User's message
            thread_id: Conversation thread ID
            
        Returns:
            AI response as string
        """
        result = self.graph_service.run_conversation(user_input, thread_id)
        
        # Extract the last AI message
        messages = result.get("messages", [])
        if messages:
            last_message = messages[-1]
            return last_message.content
        
        return "No response generated."
    
    def create_custom_workflow(self):
        """Example of creating a custom workflow."""
        # Create custom nodes
        chat_node = self.node_service.create_chat_node(
            system_prompt="You are a helpful assistant that provides concise answers."
        )
        
        classifier_node = self.node_service.create_classifier_node(
            categories=["question", "request", "greeting", "other"]
        )
        
        reasoning_node = self.node_service.create_reasoning_node()
        
        # Define the workflow
        nodes = {
            "classify": classifier_node,
            "reason": reasoning_node,
            "respond": chat_node
        }
        
        edges = [
            ("classify", "reason"),
            ("reason", "respond"),
            ("respond", "END")
        ]
        
        # Create and return the custom graph
        return self.graph_service.create_custom_graph(nodes, edges)
    
    def run_classification_workflow(self, user_input: str) -> Dict[str, Any]:
        """
        Run a workflow that classifies input and responds accordingly.
        
        Args:
            user_input: User's input to classify and respond to
            
        Returns:
            Complete workflow result
        """
        custom_graph = self.create_custom_workflow()
        
        initial_state = {
            "messages": [{"role": "user", "content": user_input}],
            "context": {},
            "current_step": "start"
        }
        
        config = {"configurable": {"thread_id": "classification_workflow"}}
        result = custom_graph.invoke(initial_state, config=config)
        
        return result


def main():
    """Main function demonstrating the application usage."""
    print("🚀 Starting LangGraph Application...")
    
    # Initialize the application
    app = LangGraphApp()
    
    # Example 1: Simple chat
    print("\n📝 Example 1: Simple Chat")
    response = app.run_simple_chat("Hello! Can you help me understand what LangGraph is?")
    print(f"AI: {response}")
    
    # Example 2: Classification workflow
    print("\n🔍 Example 2: Classification Workflow")
    result = app.run_classification_workflow("What's the weather like today?")
    print(f"Classification: {result.get('classification', 'Unknown')}")
    
    # Interactive mode
    print("\n💬 Interactive Mode (type 'quit' to exit)")
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if user_input:
            try:
                response = app.run_simple_chat(user_input)
                print(f"AI: {response}")
            except Exception as e:
                print(f"❌ Error: {e}")


async def async_main():
    """Async version of main function for advanced use cases."""
    print("🚀 Starting Async LangGraph Application...")
    
    app = LangGraphApp()
    
    # Example of running multiple conversations concurrently
    tasks = [
        app.run_simple_chat("What is AI?", "thread_1"),
        app.run_simple_chat("Explain machine learning", "thread_2"),
        app.run_simple_chat("What is LangGraph?", "thread_3")
    ]
    
    # Note: For actual async support, you'd need to implement async versions
    # of the graph execution methods
    responses = await asyncio.gather(*[asyncio.create_task(asyncio.to_thread(lambda: task)) for task in tasks])
    
    for i, response in enumerate(responses, 1):
        print(f"Response {i}: {response}")


if __name__ == "__main__":
    # Check if we have the required environment variables
    import os
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY environment variable is required")
        print("Please set your OpenAI API key in the .env file")
        exit(1)
    
    # Run the main application
    main()
    
    # Uncomment to run async version
    # asyncio.run(async_main())
