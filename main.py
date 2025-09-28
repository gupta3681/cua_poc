"""
Main application for the LangGraph Computer Use workflow.
This demonstrates the agent-computer interaction for web automation tasks.
"""

import os
import asyncio
from typing import List, Optional
from langchain_core.messages import HumanMessage
from services.graph_service import ComputerUseGraph
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure LangSmith tracing
if os.getenv("LANGCHAIN_TRACING_V2") == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    if os.getenv("LANGCHAIN_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
    if os.getenv("LANGCHAIN_PROJECT"):
        os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")
    print("🔍 LangSmith tracing enabled")


async def run_computer_use_task(task: str, use_browserbase: bool = True) -> None:
    """
    Run a computer use task using the LangGraph workflow.
    
    Args:
        task: Description of the task to complete
        use_browserbase: Whether to use Browserbase (True) or local Playwright (False)
    """
    print(f"🚀 Starting computer use task: {task}")
    print(f"📱 Using {'Browserbase' if use_browserbase else 'Local Playwright'}")
    print("-" * 60)
    
    # Initialize the graph
    graph = ComputerUseGraph(use_browserbase=use_browserbase)
    
    try:
        # Run the workflow with LangSmith tracing
        from langsmith import traceable
        
        @traceable(name="computer_use_task", project_name=os.getenv("LANGCHAIN_PROJECT", "computer-use-agent"))
        async def traced_workflow():
            return await graph.run(task)
        
        final_state = await traced_workflow()
        
        print("\n✅ Task completed!")
        print(f"📊 Total actions taken: {len(final_state.get('action_history', []))}")
        print(f"🌐 Final URL: {final_state.get('current_url', 'Unknown')}")
        
        # Print action history
        action_history = final_state.get('action_history', [])
        if action_history:
            print("\n📝 Action History:")
            for i, action in enumerate(action_history[-10:], 1):  # Show last 10 actions
                action_info = action.get('action', {})
                reasoning = action.get('reasoning', 'No reasoning')
                action_type = action_info.get('type', 'Unknown') if isinstance(action_info, dict) else str(action_info)
                print(f"  {i}. {action_type} - {reasoning}")
        
        return final_state
        
    except Exception as e:
        print(f"❌ Error during task execution: {e}")
        return None
    finally:
        # Clean up resources
        await graph.cleanup()


async def interactive_mode():
    """Run the application in interactive mode."""
    print("🤖 LangGraph Computer Use - Interactive Mode")
    print("=" * 50)
    
    # Check for required environment variables
    required_vars = ["OPENAI_API_KEY"]
    if not all(os.getenv(var) for var in required_vars):
        print("❌ Missing required environment variables:")
        for var in required_vars:
            if not os.getenv(var):
                print(f"  - {var}")
        print("\nPlease set these in your .env file")
        return
    
    # Check for Browserbase configuration
    use_browserbase = bool(os.getenv("BROWSERBASE_API_KEY") and os.getenv("BROWSERBASE_PROJECT_ID"))
    
    if use_browserbase:
        print("✅ Browserbase configuration found")
    else:
        print("⚠️  Browserbase not configured - would use local Playwright (not implemented)")
        print("   Set BROWSERBASE_API_KEY and BROWSERBASE_PROJECT_ID in .env to use Browserbase")
        return
    
    while True:
        print("\n" + "=" * 50)
        print("Enter a task for the computer to perform (or 'quit' to exit):")
        print("Examples:")
        print("  - 'Check the latest OpenAI news on bing.com'")
        print("  - 'Search for Python tutorials on Google'")
        print("  - 'Navigate to GitHub and find trending repositories'")
        
        task = input("\n📝 Task: ").strip()
        
        if task.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not task:
            print("⚠️  Please enter a valid task")
            continue
        
        try:
            await run_computer_use_task(task, use_browserbase)
        except KeyboardInterrupt:
            print("\n⏹️  Task interrupted by user")
        except Exception as e:
            print(f"❌ Unexpected error: {e}")


async def run_example_tasks():
    """Run some example tasks to demonstrate the workflow."""
    print("🎯 Running Example Tasks")
    print("=" * 30)
    
    example_tasks = [
        "Check the latest OpenAI news on bing.com"
    ]
    
    for i, task in enumerate(example_tasks, 1):
        print(f"\n📋 Example {i}: {task}")
        try:
            await run_computer_use_task(task)
        except Exception as e:
            print(f"❌ Example {i} failed: {e}")
        
        if i < len(example_tasks):
            input("\nPress Enter to continue to next example...")


async def main():
    """Main application entry point."""
    print("🚀 LangGraph Computer Use Application")
    print("=" * 40)
    
    while True:
        print("\nChoose an option:")
        print("1. Interactive Mode - Enter custom tasks")
        print("2. Run Example Tasks")
        print("3. Quit")
        
        choice = input("\n👉 Enter your choice (1-3): ").strip()
        
        if choice == "1":
            await interactive_mode()
        elif choice == "2":
            await run_example_tasks()
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("⚠️  Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    asyncio.run(main())