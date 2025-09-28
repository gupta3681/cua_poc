"""
LangGraph service for managing the computer use workflow.
This module defines the graph structure and state management for the agent-computer interaction.
Uses OpenAI's computer-use-preview model for proper computer use integration.
"""

from typing import TypedDict, List, Dict, Any, Optional
import asyncio
import time
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import json
import base64
from langchain_openai import ChatOpenAI
from browserbase_client import BrowserbaseBrowser
import os
from dotenv import load_dotenv
load_dotenv()

class GraphState(TypedDict):
    """State for the computer use workflow."""
    messages: List[BaseMessage]
    current_screenshot: Optional[str]
    current_url: Optional[str]
    task: str
    action_history: List[Dict[str, Any]]
    next_action: Optional[Dict[str, Any]]
    computer_output: Optional[Dict[str, Any]]
    should_continue: bool
    openai_response: Optional[Dict[str, Any]]


class ComputerUseGraph:
    """LangGraph workflow for computer use with agent and computer nodes."""
    
    def __init__(self, use_browserbase: bool = True):
        """Initialize the computer use graph."""
        self.use_browserbase = use_browserbase
        self.computer = None
        self.executor = None
        
        # Initialize LangChain OpenAI client for automatic tracing
        self.openai_client = ChatOpenAI(
            model="gpt-4o",
            temperature=0.1,
            max_tokens=200
        )
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("agent", self.agent_node)
        workflow.add_node("computer", self.computer_node)
        
        # Set entry point
        workflow.set_entry_point("agent")
        
        # Add edges
        workflow.add_conditional_edges(
            "agent",
            self.should_continue_to_computer,
            {
                "computer": "computer",
                "end": END
            }
        )
        
        workflow.add_edge("computer", "agent")
        
        return workflow.compile()
    
    async def agent_node(self, state: GraphState) -> GraphState:
        """
        Agent node that uses OpenAI's computer-use-preview model to analyze and decide actions.
        """
        current_screenshot = state.get("current_screenshot")
        task = state["task"]
        action_history = state.get("action_history", [])
        
        # Prepare input for OpenAI computer use API with enhanced instructions
        enhanced_task = f"""You are an AI assistant that can control a web browser to complete tasks. 

        Task: {task}

        Instructions:
        - Analyze the current screenshot carefully to understand the page state
        - Check the current URL and page content before deciding actions
        - Avoid repeating the same action if it was just performed
        - Take logical, step-by-step actions to complete the task
        - Use click, type, scroll, and navigation actions as needed
        - Be precise with coordinates when clicking
        - If you're already on the target page, proceed with the next logical step
        - When the task is fully completed, return {{"type": "complete"}}
        - If you encounter a CAPTCHA, analyze it carefully and attempt to solve it
        - For image CAPTCHAs, describe what you see and click the correct elements
        - For text CAPTCHAs, read the distorted text and type the solution
        - Complete the task efficiently and accurately

        Current URL: {state.get('current_url', 'Unknown')}
        Recent Actions: {[a.get('action', {}).get('type', 'unknown') for a in action_history[-3:]] if action_history else 'None'}
        """
        
        input_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": enhanced_task
                    }
                ]
            }
        ]
        
        # Add screenshot if available
        if current_screenshot:
            input_messages[0]["content"].append({
                "type": "input_image",
                "image_url": f"data:image/png;base64,{current_screenshot}"
            })
        
        try:
            # Get actual screen dimensions
            if self.computer:
                width, height = self.computer.get_dimensions()
            else:
                width, height = 1024, 768  # fallback
            
            # Build messages for GPT-4o with vision
            messages = [
                {
                    "role": "system",
                    "content": f"""You are a computer use agent that analyzes screenshots and decides what action to take next.

COORDINATE GUIDELINES:
- The screenshot shows a {width}x{height} browser window
- Be very precise with coordinates - examine element positions carefully
- For buttons/links: aim for the center of the clickable area
- For form fields: click in the middle of the input box
- If unsure about exact position, prefer slightly towards the center of elements

AVAILABLE ACTIONS:
- screenshot: Take a screenshot to see current state
- click: Click at coordinates {{"type": "click", "x": 123, "y": 456}}
- type: Type text {{"type": "type", "text": "hello world"}}
- scroll: Scroll the page {{"type": "scroll", "x": 500, "y": 300, "scroll_x": 0, "scroll_y": -100}}
- goto: Navigate to URL {{"type": "goto", "url": "https://example.com"}}
- wait: Wait briefly {{"type": "wait"}}
- complete: Task is finished {{"type": "complete"}}

CAPTCHA HANDLING:
- If you see a CAPTCHA challenge, analyze it carefully
- For image CAPTCHAs: Identify objects/patterns and click correct tiles
- For text CAPTCHAs: Read distorted text and type the solution
- For reCAPTCHA: Click the checkbox or solve the challenge
- Take your time to solve CAPTCHAs accurately

RESPONSE FORMAT:
You must respond with ONLY a valid JSON object containing the action. No other text.
Example: {{"type": "click", "x": 300, "y": 200}}

Analyze the screenshot carefully, identify element positions precisely, then return the next action as JSON."""
                },
                {
                    "role": "user", 
                    "content": [
                        {
                            "type": "text",
                            "text": f"Current task: {enhanced_task}\n\nWhat action should I take next? Respond with only JSON."
                        }
                    ]
                }
            ]
            
            # Add screenshot if available
            if current_screenshot:
                messages[1]["content"].append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{current_screenshot}"
                    }
                })
            
            # Use LangChain client for automatic tracing
            response = await self.openai_client.ainvoke(messages)
            
            # Parse JSON response from GPT-4o
            response_content = response.content.strip()
            new_messages = state["messages"] + [AIMessage(content=response_content)]
            
            # Parse JSON action from response
            next_action = self._parse_json_action(response_content)
            
            # Update action history
            action_record = {
                "reasoning": response_content,
                "action": next_action,
                "timestamp": time.time()
            }
            new_action_history = action_history + [action_record]
            
            return {
                **state,
                "messages": new_messages,
                "next_action": next_action,
                "action_history": new_action_history,
                "openai_response": {"content": response_content},
                "should_continue": next_action is not None
            }
            
        except Exception as e:
            print(f"Error in agent node: {e}")
            # Fallback to screenshot if there's an error
            fallback_action = {"type": "screenshot"}
            return {
                **state,
                "next_action": fallback_action,
                "should_continue": True,
                "computer_output": {"error": str(e)}
            }
    
    def _parse_json_action(self, response_content: str) -> Dict[str, Any]:
        """
        Parse JSON action from GPT-4o response.
        """
        import json
        import re
        
        try:
            # Try to parse the entire response as JSON
            action = json.loads(response_content)
            if isinstance(action, dict) and "type" in action:
                return action
        except json.JSONDecodeError:
            pass
        
        # Try to find JSON object in the response
        json_match = re.search(r'\{[^}]*"type"[^}]*\}', response_content)
        if json_match:
            try:
                action = json.loads(json_match.group())
                return action
            except json.JSONDecodeError:
                pass
        
        # Fallback: parse from text patterns
        response_lower = response_content.lower()
        
        if "click" in response_lower:
            coord_match = re.search(r'(\d+)[,\s]+(\d+)', response_content)
            if coord_match:
                x, y = int(coord_match.group(1)), int(coord_match.group(2))
                # Get actual dimensions for validation
                if hasattr(self, 'computer') and self.computer:
                    width, height = self.computer.get_dimensions()
                else:
                    width, height = 1024, 768
                # Validate coordinates are within browser bounds
                x = max(10, min(x, width - 10))   # Keep within width with margin
                y = max(10, min(y, height - 10))  # Keep within height with margin
                return {"type": "click", "x": x, "y": y}
            # Use center of screen as fallback
            if hasattr(self, 'computer') and self.computer:
                width, height = self.computer.get_dimensions()
                return {"type": "click", "x": width // 2, "y": height // 2}
            return {"type": "click", "x": 500, "y": 300}
        
        elif "type" in response_lower and ("text" in response_lower or "enter" in response_lower):
            text_match = re.search(r'"([^"]+)"', response_content)
            if text_match:
                return {"type": "type", "text": text_match.group(1)}
            return {"type": "type", "text": ""}
        
        elif "scroll" in response_lower:
            # Use center of screen for scroll position
            if hasattr(self, 'computer') and self.computer:
                width, height = self.computer.get_dimensions()
                return {"type": "scroll", "x": width // 2, "y": height // 2, "scroll_x": 0, "scroll_y": -100}
            return {"type": "scroll", "x": 500, "y": 300, "scroll_x": 0, "scroll_y": -100}
        
        elif "goto" in response_lower or "navigate" in response_lower:
            url_match = re.search(r'https?://[^\s]+', response_content)
            if url_match:
                return {"type": "goto", "url": url_match.group()}
            return {"type": "goto", "url": "https://www.google.com"}
        
        elif "wait" in response_lower:
            return {"type": "wait"}
        
        elif "complete" in response_lower or "done" in response_lower:
            return {"type": "complete"}
        
        # Default fallback
        return {"type": "screenshot"}
    
    async def computer_node(self, state: GraphState) -> GraphState:
        """
        Computer node that executes OpenAI computer use actions.
        """
        next_action = state.get("next_action")
        
        if not next_action:
            return state
        
        # Initialize computer if not already done
        if self.computer is None:
            if self.use_browserbase:
                self.computer = BrowserbaseBrowser()
            else:
                raise NotImplementedError("Local Playwright computer not implemented yet")
            
            # Enter the computer context and wait for browser to be ready
            await self.computer.__aenter__()
            
            # Wait for browser to be fully loaded before proceeding
            print("⏳ Waiting for browser to be ready...")
            await asyncio.sleep(3)  # Give browser time to initialize
            
            # Take an initial screenshot to verify browser is ready
            try:
                await self.computer.screenshot()
                print("✅ Browser is ready")
            except Exception as e:
                print(f"⚠️ Browser may not be fully ready: {e}")
                await asyncio.sleep(2)  # Additional wait if needed
        
        result = {}
        
        try:
            # Handle OpenAI computer use action format
            await self._handle_computer_action(next_action, result, state)
                
        except Exception as e:
            result = {"success": False, "error": str(e)}
            print(f"Error in computer node: {e}")
        
        # Update current URL if available
        try:
            if hasattr(self.computer, 'get_current_url'):
                state["current_url"] = self.computer.get_current_url()
        except:
            pass
        
        # Add result message
        result_message = AIMessage(content=f"Computer action result: {json.dumps(result, indent=2)}")
        
        return {
            **state,
            "messages": state["messages"] + [result_message],
            "computer_output": result
        }
    
    async def _handle_computer_action(self, action: Dict[str, Any], result: Dict[str, Any], state: GraphState) -> None:
        """
        Handle OpenAI computer use action format.
        """
        action_type = action.get("type") if isinstance(action, dict) else getattr(action, 'type', None)
        
        if not action_type:
            result.update({"success": False, "error": "No action type specified"})
            return
        
        try:
            match action_type:
                case "click":
                    x = getattr(action, 'x', action.get('x', 0))
                    y = getattr(action, 'y', action.get('y', 0))
                    button = getattr(action, 'button', action.get('button', 'left'))
                    print(f"Action: click at ({x}, {y}) with button '{button}'")
                    
                    if button not in ["left", "right"]:
                        button = "left"
                    await self.computer.click(x, y, button)
                    # Wait for click to take effect
                    await asyncio.sleep(1)
                    # Take screenshot after click to see result
                    screenshot = await self.computer.screenshot()
                    state["current_screenshot"] = screenshot
                    result.update({"success": True, "action": f"Clicked at ({x}, {y})", "screenshot": screenshot})

                case "scroll":
                    x = getattr(action, 'x', action.get('x', 0))
                    y = getattr(action, 'y', action.get('y', 0))
                    scroll_x = getattr(action, 'scroll_x', action.get('scroll_x', 0))
                    scroll_y = getattr(action, 'scroll_y', action.get('scroll_y', -100))
                    print(f"Action: scroll at ({x}, {y}) with offsets (scroll_x={scroll_x}, scroll_y={scroll_y})")
                    
                    await self.computer.scroll(x, y, scroll_x, scroll_y)
                    result.update({"success": True, "action": f"Scrolled by ({scroll_x}, {scroll_y})"})

                case "keypress":
                    keys = getattr(action, 'keys', action.get('keys', []))
                    for k in keys:
                        print(f"Action: keypress '{k}'")
                        if k.lower() == "enter":
                            await self.computer.keypress(["Enter"])
                        elif k.lower() == "space":
                            await self.computer.keypress([" "])
                        else:
                            await self.computer.keypress([k])
                    result.update({"success": True, "action": f"Pressed keys: {keys}"})
                
                case "type":
                    text = getattr(action, 'text', action.get('text', ''))
                    print(f"Action: type text: {text}")
                    await self.computer.type(text)
                    # Wait for typing to complete
                    await asyncio.sleep(0.5)
                    # Take screenshot after typing to see result
                    screenshot = await self.computer.screenshot()
                    state["current_screenshot"] = screenshot
                    result.update({"success": True, "action": f"Typed: {text}", "screenshot": screenshot})
                
                case "wait":
                    print(f"Action: wait")
                    await self.computer.wait(2000)
                    result.update({"success": True, "action": "Waited 2 seconds"})

                case "screenshot":
                    print(f"Action: screenshot")
                    screenshot = await self.computer.screenshot()
                    state["current_screenshot"] = screenshot
                    result.update({"screenshot": screenshot, "success": True, "action": "Screenshot taken"})
                
                case "navigate" | "goto":
                    url = getattr(action, 'url', action.get('url', ''))
                    print(f"Action: navigate to {url}")
                    await self.computer.goto(url)
                    # Wait for page to load
                    await asyncio.sleep(2)
                    # Take screenshot after navigation to update state
                    screenshot = await self.computer.screenshot()
                    state["current_screenshot"] = screenshot
                    state["current_url"] = url
                    result.update({"success": True, "action": f"Navigated to {url}", "screenshot": screenshot})

                case "complete":
                    print(f"Action: task completed")
                    result.update({"success": True, "action": "Task completed", "completed": True})
                    # Mark task as completed in state
                    state["should_continue"] = False
                
                case _:
                    print(f"Unrecognized action: {action}")
                    result.update({"success": False, "error": f"Unknown action type: {action_type}"})

        except Exception as e:
            print(f"Error handling action {action}: {e}")
            result.update({"success": False, "error": str(e)})
    
    def should_continue_to_computer(self, state: GraphState) -> str:
        """Decide whether to continue to computer node or end."""
        next_action = state.get("next_action")
        
        # Check if task is completed
        if not state.get("should_continue", True):
            print("Task completed, ending workflow")
            return "end"
        
        # Check if completion action was requested
        if next_action and next_action.get("type") == "complete":
            print("Completion requested, ending workflow")
            return "end"
        
        if not next_action:
            return "end"
        
        # Check if we've reached max iterations (safety check)
        action_history = state.get("action_history", [])
        if len(action_history) > 20:  # Max 20 actions per task
            print("Max iterations reached, ending workflow")
            return "end"
        
        return "computer"
    
    async def run(self, task: str, initial_messages: List[BaseMessage] = None) -> Dict[str, Any]:
        """
        Run the computer use workflow asynchronously.
        
        Args:
            task: The task to complete
            initial_messages: Optional initial messages
            
        Returns:
            Final state of the workflow
        """
        initial_state = GraphState(
            messages=initial_messages or [],
            current_screenshot=None,
            current_url=None,
            task=task,
            action_history=[],
            next_action=None,
            computer_output=None,
            should_continue=True,
            openai_response=None
        )
        
        try:
            # Take initial screenshot
            if self.computer is None:
                if self.use_browserbase:
                    self.computer = BrowserbaseBrowser()
                    await self.computer.__aenter__()
                    
                    # Wait for browser to be ready
                    print("⏳ Initializing browser session...")
                    await asyncio.sleep(3)
                    
                    # Take initial screenshot
                    initial_screenshot = await self.computer.screenshot()
                    initial_state["current_screenshot"] = initial_screenshot
                    initial_state["current_url"] = self.computer.get_current_url()
                    print("✅ Browser session ready")
            
            final_state = await self.graph.ainvoke(initial_state)
            return final_state
        finally:
            # Clean up computer resources
            if self.computer:
                try:
                    await self.computer.__aexit__(None, None, None)
                except:
                    pass
                self.computer = None
    
    async def cleanup(self):
        """Clean up resources."""
        if self.computer:
            try:
                await self.computer.__aexit__(None, None, None)
            except:
                pass
            self.computer = None
