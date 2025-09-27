# LangGraph Application

A starter LangGraph application with OpenAI integration for building conversational AI workflows.

## Features

- 🤖 **OpenAI Integration**: Pre-configured LLM management with multiple model types
- 🔄 **LangGraph Workflows**: Flexible graph-based conversation flows
- 🛠️ **Service Architecture**: Modular design with services for graphs and nodes
- 📝 **Multiple Node Types**: Chat, reasoning, creative, classification, and validation nodes
- 💾 **State Management**: Built-in conversation state and memory management
- 🔧 **Customizable**: Easy to extend with custom nodes and workflows

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment

Copy the example environment file and add your OpenAI API key:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Run the Application

```bash
python main.py
```

## Project Structure

```
├── main.py                 # Main application entry point
├── llms.py                 # LLM initialization and management
├── services/               # Service layer
│   ├── __init__.py
│   ├── graph_service.py    # Graph workflow management
│   └── node_service.py     # Individual node creation and management
├── requirements.txt        # Python dependencies
├── .env.example           # Environment variables template
└── README.md              # This file
```

## Usage Examples

### Simple Chat

```python
from main import LangGraphApp

app = LangGraphApp()
response = app.run_simple_chat("Hello! How are you?")
print(response)
```

### Custom Workflow

```python
# Create custom nodes
chat_node = app.node_service.create_chat_node(
    system_prompt="You are a helpful coding assistant."
)

classifier_node = app.node_service.create_classifier_node(
    categories=["bug", "feature", "question"]
)

# Build custom graph
nodes = {"classify": classifier_node, "respond": chat_node}
edges = [("classify", "respond"), ("respond", "END")]
custom_graph = app.graph_service.create_custom_graph(nodes, edges)
```

## Available Node Types

- **Chat Node**: Basic conversational AI
- **Reasoning Node**: Step-by-step logical reasoning
- **Creative Node**: Creative content generation
- **Classifier Node**: Input classification
- **Summarizer Node**: Content summarization
- **Validator Node**: Response validation
- **Custom Node**: User-defined functionality

## LLM Types

The application provides different LLM configurations:

- `get_default_llm()`: Balanced model for general use
- `get_reasoning_llm()`: Optimized for logical reasoning
- `get_creative_llm()`: High creativity for content generation
- `get_fast_llm()`: Quick responses for simple tasks

## Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `OPENAI_ORG_ID`: OpenAI organization ID (optional)

### Model Configuration

Edit `llms.py` to customize model parameters:

```python
def get_chat_model(
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: Optional[int] = None
) -> ChatOpenAI:
```

## Extending the Application

### Adding Custom Nodes

```python
def my_custom_node(state: Dict[str, Any]) -> Dict[str, Any]:
    # Your custom logic here
    return state

# Register the node
app.node_service.node_registry["my_custom"] = my_custom_node
```

### Creating Complex Workflows

```python
# Define your workflow
nodes = {
    "input_processor": input_node,
    "analyzer": analysis_node,
    "generator": generation_node,
    "validator": validation_node
}

edges = [
    ("input_processor", "analyzer"),
    ("analyzer", "generator"),
    ("generator", "validator"),
    ("validator", "END")
]

workflow_graph = app.graph_service.create_custom_graph(nodes, edges)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.
