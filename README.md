<p align="center">
  <img src="assets/app_icon.png" alt="Brain Chat" width="128">
</p>

# Brain Chat

A canvas-based AI chat application with a mindmap-style UI, branching conversations, and multi-AI support. It is intended for mindmapping, idea generation and validation, roleplaying, language training, and similar creative uses.

> **Disclaimer:** This project is 100% vibe coded - I take no responsibility for the architecture. The UI is very basic (clunky, ugly, and buggy in places) - improvements to both design and implementation are welcome!

## Screenshots

<p align="center">
  <img src="assets/screenshots/screenshot_1.png" alt="Empty canvas" width="45%">
  <img src="assets/screenshots/screenshot_2.png" alt="Conversation" width="45%">
</p>
<p align="center">
  <img src="assets/screenshots/screenshot_3.png" alt="Branching conversation" width="45%">
  <img src="assets/screenshots/screenshot_4.png" alt="Multi-user session" width="45%">
</p>
<p align="center">
  <img src="assets/screenshots/screenshot_5.png" alt="Collaborative chat" width="45%">
</p>

## Features

- **Canvas Mindmap UI**: Pan, zoom, and drag conversation nodes on an infinite canvas
- **Multi-AI Support**: Connect to Ollama (local) and Claude API models simultaneously
- **Branching Conversations**: Fork conversations at any point to explore different paths
- **AI Personas**: Customize AI behavior with persistent personas that extend the system prompt
- **Briefs**: One-off instructions for specific AI responses
- **Auto-Respond**: Enable AI-to-AI conversations with automatic response triggers
- **Multi-User Networking**: Connect multiple clients via TCP server for collaborative conversations
- **Artifacts Panel**: Save and organize code snippets and other artifacts per conversation
- **Markdown Rendering**: Full markdown support in messages with syntax highlighting

## Requirements

- Rust 2024 edition
- [Ollama](https://ollama.ai/) (optional, for local AI models)
- Claude API key (optional, for Claude models)

## Installation

```bash
# Clone the repository
git clone https://github.com/Endboss-Entertainment/brain_chat.git
cd brain_chat

# Build the project
cargo build --release

# Run
cargo run --release
```

## Command Line Arguments

```
brain_chat [OPTIONS]

Options:
  -c, --conversation <PATH>  Load conversation from a JSON transcript file
  -l, --latest               Load the most recent conversation
      --server <ADDR>        Run as a message routing server (e.g., 0.0.0.0:9999)
      --as <NAME>            Override username (useful for testing multi-user locally)
  -h, --help                 Print help
```

## Configuration

Create a `config.toml` file in the project directory:

```toml
# Default AI model to use
model = "llama3.2:latest"

# Folder for saving conversations
conversations_folder = "./conversations"

# Auto-save on exit
auto_save_on_exit = true

# Path to app icon
app_icon = "./assets/app_icon.png"

# Font size for the UI
font_size = 18.0

# Claude API key (optional)
# claude_api_key = "sk-ant-..."

# Your display name for multi-user sessions
# username = "your_name"
```

## Usage

### Basic Chat

1. Start the application: `cargo run`
2. Type a message in the input area
3. Press `Cmd/Ctrl + Enter` to send
4. Click on any node to set it as the conversation target

### Keyboard Shortcuts

- `Cmd/Ctrl + Enter`: Send message
- `Scroll`: Zoom in/out
- `Click + Drag`: Pan the canvas
- `Shift + Click` on node: Add as reference
- `F12`: Take screenshot (saved to conversation folder)

### Adding AI Participants

Click the `+` button in the toolbar to add AI models to the conversation. Each AI can have:
- A **persona** (persistent behavior/role)
- **Auto-respond** enabled for autonomous conversations

### Branching

Click the fork button on any node to create a new conversation branch from that point.

### Multi-User Mode

**Start a server:**
```bash
cargo run -- --server 0.0.0.0:9999
```

**Connect clients:**
Use the Connect button in the UI to join a server.

## Architecture

Built with:
- [Bevy](https://bevyengine.org/) - Game engine for the application framework
- [egui](https://github.com/emilk/egui) - Immediate mode GUI
- [Tokio](https://tokio.rs/) - Async runtime for AI API calls and networking
- [reqwest](https://docs.rs/reqwest/) - HTTP client for API calls

## License

MIT License - see [LICENSE](LICENSE) for details.
