"""
Graph service for managing LangGraph workflows and execution.
"""

from typing import Dict, Any, List, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from ..llms import get_default_llm, get_reasoning_llm


class GraphState:
    """State management for the graph workflow."""
    
    def __init__(self):
        self.messages: List[BaseMessage] = []
        self.context: Dict[str, Any] = {}
        self.current_step: str = ""
        self.metadata: Dict[str, Any] = {}


class GraphService:
    """Service for creating and managing LangGraph workflows."""
    
    def __init__(self):
        self.checkpointer = MemorySaver()
        self.graph = None
        self._build_default_graph()
    
    def _build_default_graph(self):
        """Build a default conversation graph."""
        workflow = StateGraph(dict)
        
        # Add nodes
        workflow.add_node("process_input", self._process_input_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("validate_output", self._validate_output_node)
        
        # Add edges
        workflow.set_entry_point("process_input")
        workflow.add_edge("process_input", "generate_response")
        workflow.add_edge("generate_response", "validate_output")
        workflow.add_edge("validate_output", END)
        
        # Compile the graph
        self.graph = workflow.compile(checkpointer=self.checkpointer)
    
    def _process_input_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Process and validate input."""
        messages = state.get("messages", [])
        
        # Add processing logic here
        state["current_step"] = "input_processed"
        state["context"] = state.get("context", {})
        
        return state
    
    def _generate_response_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate AI response using LLM."""
        messages = state.get("messages", [])
        llm = get_default_llm()
        
        if messages:
            # Generate response
            response = llm.invoke(messages)
            messages.append(response)
            state["messages"] = messages
        
        state["current_step"] = "response_generated"
        return state
    
    def _validate_output_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and post-process the output."""
        state["current_step"] = "output_validated"
        return state
    
    def run_conversation(
        self, 
        user_input: str, 
        thread_id: str = "default",
        config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """
        Run a conversation through the graph.
        
        Args:
            user_input: User's input message
            thread_id: Conversation thread identifier
            config: Optional configuration for the run
            
        Returns:
            Final state after graph execution
        """
        if not config:
            config = {"configurable": {"thread_id": thread_id}}
        
        # Prepare initial state
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "context": {},
            "current_step": "start",
            "metadata": {"thread_id": thread_id}
        }
        
        # Run the graph
        result = self.graph.invoke(initial_state, config=config)
        return result
    
    def get_conversation_history(self, thread_id: str) -> List[BaseMessage]:
        """Get conversation history for a thread."""
        # Implementation would depend on your checkpointer setup
        # This is a placeholder
        return []
    
    def create_custom_graph(self, nodes: Dict[str, callable], edges: List[tuple]) -> StateGraph:
        """
        Create a custom graph with specified nodes and edges.
        
        Args:
            nodes: Dictionary of node_name -> function mappings
            edges: List of (from_node, to_node) tuples
            
        Returns:
            Compiled StateGraph
        """
        workflow = StateGraph(dict)
        
        # Add nodes
        for node_name, node_func in nodes.items():
            workflow.add_node(node_name, node_func)
        
        # Add edges
        for from_node, to_node in edges:
            if to_node == "END":
                workflow.add_edge(from_node, END)
            else:
                workflow.add_edge(from_node, to_node)
        
        # Set entry point (first node)
        if nodes:
            first_node = list(nodes.keys())[0]
            workflow.set_entry_point(first_node)
        
        return workflow.compile(checkpointer=self.checkpointer)
