# LangGraph Computer Use Application

A LangGraph application with OpenAI integration for computer use and web automation tasks using agent-computer interaction.

## Features

- 🤖 **OpenAI Integration**: Pre-configured LLM management with multiple model types
- 🔄 **LangGraph Workflows**: Agent-computer interaction workflow
- 🌐 **Browser Automation**: Browserbase and Playwright integration for web automation
- 🧠 **Intelligent Agent**: AI agent that analyzes screenshots and decides actions
- 💻 **Computer Control**: Automated clicking, typing, scrolling, and navigation
- 📸 **Screenshot Analysis**: Visual understanding of web pages
- 🛠️ **Service Architecture**: Modular design with clean separation of concerns

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:
```
OPENAI_API_KEY=your_openai_api_key_here
BROWSERBASE_API_KEY=your_browserbase_api_key_here
BROWSERBASE_PROJECT_ID=your_browserbase_project_id_here
```

**Note**: You can get Browserbase API credentials at [browserbase.com](https://browserbase.com)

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
│   └── graph_service.py    # Computer use workflow management
├── browserbase.py          # Browserbase browser implementation
├── base_playwright.py      # Base Playwright computer implementation
├── utils.py                # Utility functions
├── requirements.txt        # Python dependencies
├── .env.example           # Environment variables template
└── README.md              # This file
```

## How It Works

The application uses a **two-node LangGraph workflow**:

### 1. Agent Node
- Analyzes screenshots and current state
- Decides what action to take next
- Uses OpenAI's vision capabilities to understand web pages
- Returns structured action commands

### 2. Computer Node
- Executes actions decided by the agent
- Controls browser through Browserbase/Playwright
- Takes screenshots and captures page state
- Sends results back to the agent

## Usage Examples

### Basic Task Execution

```python
from services.graph_service import ComputerUseGraph

# Initialize the workflow
graph = ComputerUseGraph(use_browserbase=True)

# Run a task
result = graph.run("Navigate to google.com and search for 'LangGraph tutorial'")
```

### Interactive Mode

Run the application and choose interactive mode to enter custom tasks:

```bash
python main.py
# Choose option 1 for interactive mode
# Enter tasks like:
# - "Take a screenshot of google.com"
# - "Search for Python tutorials on Google"
# - "Navigate to GitHub and find trending repositories"
```

## Available Actions

The agent can perform these browser actions:

- **screenshot**: Capture current page state
- **click**: Click at specific coordinates
- **type**: Type text into active elements
- **scroll**: Scroll the page
- **goto**: Navigate to a URL
- **back**: Go back in browser history
- **wait**: Wait for specified time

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
