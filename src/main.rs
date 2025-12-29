use std::{fs, sync::Arc, sync::atomic::{AtomicBool, Ordering}, path::PathBuf, collections::HashSet};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex as TokioMutex;
use bevy::{
    app::{App, AppExit, Last, Startup, Update},
    ecs::system::NonSendMarker,
    input::{keyboard::{KeyCode, KeyboardInput}, ButtonInput, ButtonState},
    prelude::*,
    tasks::futures_lite::StreamExt,
    window::{Window, WindowPlugin},
    winit::WINIT_WINDOWS,
};
use bevy_egui::{
    egui::{self, FontData, FontDefinitions, FontFamily, FontId, TextStyle},
    EguiContexts, EguiPlugin, EguiPrimaryContextPass,
};
use chrono::Utc;
use clap::Parser;
use egui_commonmark::{CommonMarkCache, CommonMarkViewer};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::runtime::Runtime;

// TODO Readme: 100% vibe coded -> I have to deny responsibility for architecture etc. Intended for mindmapping, idea generation and validation, roleplaying, language training, etc. UI is very basic (clunky and ugly, in places even buggy) -> improvements welcome (design and implementation).
// TODO Server: List available rooms to select when connecting
// TODO Server: Room secrets

// TODO Artifacts panel needs close button. Line length should not limit minimum width.
// TODO Scrolling within bubbles: Nodes with long text should only grow to a maximum size (80 lines, for example), then it should scroll the text when the user uses the mouse wheel or arrow keys while hovering over the selected(!) bubble. If the user selects a bubble and presses Enter, the bubble should change to text mode and allow selection and scrolling.
// TODO Zoom should respect drawing area (no overlap with menu bar and artifacts area. Especially the input node is not behaving correctly, not only when it comes to respecting the drawing area.
// TODO Delete branches
// TODO Buttons currently show a "?", for example delete should have "X"
// TODO Delete should only delete the selected node, the children should be connected to the deleted node's parent. To delete the whole "branch", Command+Click the delete button.
// TODO Refactor -> break up the huge functions into smaller functions that separate UI from behavior; split into separate files; remove duplications; remove unused functions etc.; rename functions, fields, structures; should we use a different data structure for the tree, like a DAG?
// TODO Cleanup: Add documentation. ...

// TODO Start Ollama if it is not running yet
// TODO If the configured AI model is not available, ask if it should be pulled from Ollama
// TODO Add AI selection option "From Library" -> opens list of available models from Ollama's library, can be filtered by name/date/etc., user can select one or more for download
// TODO Add Mistral, ChatGPT, Gemini

// TODO Use Bevy UI instead of egui
// TODO Copy node text to clipboard button
// TODO Show minimap of the whole conversation tree
// TODO Show sidebar with hints for branches (like "breakpoints" for branches, bubble for system message etc.), Scrolling over sidebar shows branches' and nodes' content in "tooltip" window
// TODO Animate branch selection change (fade/slide of small bubbles).
// TODO Change branch connector color based on author or message type.
// TODO Show tooltips with the first line of the sibling branch when hovering a small branch selector bubble.

// TODO Determine if a model sends the "thinking process", if so highlight thinking by changing background color or put an outline on the bubble
// TODO Make "think" sections distinguishable from the actual responses (darker background). Make it configurable (hide_think_sections, darken_think_sections in configuration)
// TODO Don't allow sending message while the AI is thinking/responding?

// TODO App icon (dock icon for Mac)
// TODO Configure font families
// TODO Markdown in Edit widget

// TODO Load transcript (-> show list of conversations). Folders for projects/topics (-> summarize each conversation in topic as basis for new conversations in that topic)
// TODO Multiple conversations (unrelated, or in projects, or multiple projects) in single window, can be moved to separate windows
// TODO Only send the last X messages if history is too large for model (cut first messages, summarize the first messages (ask another model instance to summarize), remove things that have been changed later)
// TODO Options for "thinking"/"web search"/MCP etc.
// TODO !commands -> !quit, !stop (stop request), !save, !load, !set_model, !summarize (show summary in separate window, copy to clipboard and save buttons), !search, !agent (side project -> create compiler agent that let's the AI test code it has generated), !learn (read all files in folder -> codebase, topic, research) ...

// TODO Support file input (read file, add file info and content to message, summarize large files)
// TODO Support image recognition (image file input, show image in separate window and thumbnail/small version in chat)
// TODO Support image generation (show output in separate window and thumbnail in chat)
// TODO Support 3D model generation (show output in separate window and thumbnail in chat)
// TODO Support Makers: game generation, 3D model generation, sound generation, music generation, electronics (schematics, PCB layouts), product design (casing/hulls, textures/etchings, materials), ...

/// Global flag set by Ctrl+C handler
static CTRL_C_PRESSED: AtomicBool = AtomicBool::new(false);

/// Command line arguments for the application
#[derive(Parser, Debug)]
#[command(name = "brain_chat")]
#[command(about = "A chat application with AI conversation support")]
#[command(version)]
struct Args {
    /// Load conversation from a JSON transcript file
    #[arg(short = 'c', long = "conversation", value_name = "PATH")]
    conversation_file: Option<PathBuf>,

    /// Load the latest conversation from the transcripts folder
    #[arg(short = 'l', long = "latest")]
    load_latest: bool,

    /// Run as a message routing server (e.g., --server 0.0.0.0:9999)
    #[arg(long = "server", value_name = "ADDR")]
    server_addr: Option<String>,
}

/// Available Ollama models
#[derive(Debug, Clone, Deserialize, Serialize, Resource)]
struct AvailableModels {
    models: Vec<String>,
    current_model: String,
}

impl Default for AvailableModels {
    fn default() -> Self {
        Self {
            models: vec!["qwen3-coder:latest".to_string()],
            current_model: "qwen3-coder:latest".to_string(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, Resource)]
struct Config {
    model: String,
    /// Folder where conversations are stored (each conversation gets its own subfolder)
    #[serde(alias = "transcript_folder")] // Backward compat with old config files
    conversations_folder: PathBuf,
    auto_save_on_exit: bool,
    app_icon: String,
    font_size: f32,
    #[serde(default)]
    claude_api_key: Option<String>,
    /// Username for chat (used in conversation history and when connecting to servers)
    #[serde(default = "default_username")]
    username: String,
    // Note: artifacts_folder is deprecated - artifacts are now stored in conversation subfolders
    #[serde(default, skip_serializing)]
    artifacts_folder: Option<PathBuf>,
}

fn default_username() -> String {
    whoami::username()
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "qwen3-coder:latest".into(),
            conversations_folder: "./conversations".into(),
            auto_save_on_exit: false,
            app_icon: "./app_icon.png".into(),
            font_size: 14.0,
            claude_api_key: None,
            username: default_username(),
            artifacts_folder: None,
        }
    }
}

#[derive(Resource)]
pub struct TokioRuntime(pub Runtime);

// ============================================================================
// Network Types (for remote human participants)
// ============================================================================

/// Globally unique node identifier for network sync
#[derive(Debug, Clone, Serialize, Deserialize, Hash, Eq, PartialEq)]
struct GlobalNodeId {
    /// Who created this node (participant ID)
    author: String,
    /// UUID generated when node is created
    uuid: String,
}

impl GlobalNodeId {
    fn new(author: &str) -> Self {
        Self {
            author: author.to_string(),
            uuid: uuid::Uuid::new_v4().to_string(),
        }
    }
}

/// Network protocol messages (JSON over TCP, newline-delimited)
#[derive(Debug, Clone, Serialize, Deserialize)]
enum NetworkMessage {
    /// Client announces itself when connecting
    Join { user_id: String, display_name: String, ai_models: Vec<String> },
    /// Server broadcasts when someone joins
    UserJoined { user_id: String, display_name: String, ai_models: Vec<String> },
    /// Server broadcasts when someone leaves
    UserLeft { user_id: String, display_name: String, ai_models: Vec<String> },
    /// Server sends list of current users to new client
    UserList { users: Vec<(String, String)> }, // (user_id, display_name)
    /// Client announces they added an AI participant
    ParticipantAdded { user_id: String, display_name: String, ai_model: String },
    /// Client announces all its participants (sent in response to UserJoined/UserList)
    MyParticipants { user_id: String, display_name: String, ai_models: Vec<String> },
    /// Client announces they are leaving (sent before disconnect)
    Leaving { user_id: String, display_name: String, ai_models: Vec<String> },
    /// Chat message from any participant
    Chat {
        /// Unique ID for this message (so we can reference it)
        node_id: GlobalNodeId,
        /// Who sent this message (user_id or "ai_model")
        from_user: String,
        /// Display name of the sender
        display_name: String,
        /// Message content
        content: String,
        /// Parent node (what this is replying to)
        parent: Option<GlobalNodeId>,
        /// Other nodes this references (for mind-mapping)
        references: Vec<GlobalNodeId>,
    },
    /// Ping/pong for keepalive
    Ping,
    Pong,
}

// ============================================================================
// Network Server Implementation
// ============================================================================

/// Client connection state for the server (minimal - just routing)
struct ClientConn {
    display_name: String,
    tx: tokio::sync::mpsc::UnboundedSender<String>,
}

type ClientMap = Arc<TokioMutex<std::collections::HashMap<String, ClientConn>>>;

/// Run the message routing server
async fn run_server(addr: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let listener = TcpListener::bind(addr).await?;
    println!("Server listening on {}", addr);
    println!("Press Ctrl-C to stop the server");

    let clients: ClientMap = Arc::new(TokioMutex::new(std::collections::HashMap::new()));

    loop {
        tokio::select! {
            result = listener.accept() => {
                match result {
                    Ok((socket, peer_addr)) => {
                        println!("New connection from {}", peer_addr);
                        let clients = clients.clone();
                        tokio::spawn(handle_client(socket, clients));
                    }
                    Err(e) => {
                        eprintln!("Accept error: {}", e);
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                println!("\nShutting down server...");
                break;
            }
        }
    }

    // Drop the listener explicitly to release the socket
    drop(listener);
    println!("Server stopped.");
    Ok(())
}

/// Handle a single client connection
async fn handle_client(socket: TcpStream, clients: ClientMap) {
    let (reader, mut writer) = socket.into_split();
    let mut lines = BufReader::new(reader).lines();

    // Read the first line - should be a Join message
    let first_line = match lines.next_line().await {
        Ok(Some(line)) => line,
        Ok(None) => {
            eprintln!("Client disconnected before sending Join");
            return;
        }
        Err(e) => {
            eprintln!("Error reading from client: {}", e);
            return;
        }
    };

    let join_msg: NetworkMessage = match serde_json::from_str(&first_line) {
        Ok(msg) => msg,
        Err(e) => {
            eprintln!("Invalid JSON from client: {}", e);
            return;
        }
    };

    let (user_id, display_name, ai_models) = match join_msg {
        NetworkMessage::Join { user_id, display_name, ai_models } => (user_id, display_name, ai_models),
        _ => {
            eprintln!("First message must be Join, got: {:?}", join_msg);
            return;
        }
    };

    println!("User {} ({}) joined", display_name, user_id);

    // Create channel for sending messages to this client
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    // Send current user list to the new client (just who's connected)
    {
        let clients_guard = clients.lock().await;
        let users: Vec<(String, String)> = clients_guard
            .iter()
            .map(|(id, conn)| (id.clone(), conn.display_name.clone()))
            .collect();
        let user_list = NetworkMessage::UserList { users };
        let user_list_json = serde_json::to_string(&user_list).unwrap() + "\n";
        if let Err(e) = writer.write_all(user_list_json.as_bytes()).await {
            eprintln!("Failed to send user list: {}", e);
            return;
        }
    }

    // Broadcast UserJoined to all other clients
    {
        let clients_guard = clients.lock().await;
        let joined_msg = NetworkMessage::UserJoined {
            user_id: user_id.clone(),
            display_name: display_name.clone(),
            ai_models: ai_models.clone(),
        };
        let joined_json = serde_json::to_string(&joined_msg).unwrap() + "\n";
        for (other_id, other_conn) in clients_guard.iter() {
            if other_id != &user_id {
                let _ = other_conn.tx.send(joined_json.clone());
            }
        }
    }

    // Add this client to the map
    {
        let mut clients_guard = clients.lock().await;
        clients_guard.insert(
            user_id.clone(),
            ClientConn {
                display_name: display_name.clone(),
                tx,
            },
        );
    }

    // Spawn a task to write messages from rx to the socket
    let write_task = {
        tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if writer.write_all(msg.as_bytes()).await.is_err() {
                    break;
                }
            }
        })
    };

    // Track AI models sent in Leaving message (if client disconnects gracefully)
    let mut leaving_ai_models: Option<Vec<String>> = None;

    // Read messages from client and broadcast to others
    loop {
        let line = match lines.next_line().await {
            Ok(Some(line)) => line,
            Ok(None) => break, // Client disconnected
            Err(_) => break,
        };

        let msg: NetworkMessage = match serde_json::from_str(&line) {
            Ok(msg) => msg,
            Err(_) => continue, // Skip invalid messages
        };

        // Handle Leaving - store AI models for the UserLeft broadcast
        if let NetworkMessage::Leaving { ai_models, .. } = &msg {
            leaving_ai_models = Some(ai_models.clone());
            // Don't broadcast Leaving, we'll send UserLeft when connection closes
            continue;
        }

        // Broadcast to all other clients (ParticipantAdded, Chat, etc.)
        let broadcast_json = serde_json::to_string(&msg).unwrap() + "\n";
        let clients_guard = clients.lock().await;
        for (other_id, other_conn) in clients_guard.iter() {
            if other_id != &user_id {
                let _ = other_conn.tx.send(broadcast_json.clone());
            }
        }
    }

    // Client disconnected - clean up
    println!("User {} ({}) disconnected", display_name, user_id);

    // Use AI models from Leaving message, or empty if connection dropped unexpectedly
    let current_ai_models = leaving_ai_models.unwrap_or_default();

    // Remove from client map
    {
        let mut clients_guard = clients.lock().await;
        clients_guard.remove(&user_id);
    }

    // Broadcast UserLeft to remaining clients
    {
        let clients_guard = clients.lock().await;
        let left_msg = NetworkMessage::UserLeft {
            user_id: user_id.clone(),
            display_name: display_name.clone(),
            ai_models: current_ai_models,
        };
        let left_json = serde_json::to_string(&left_msg).unwrap() + "\n";
        for (_, other_conn) in clients_guard.iter() {
            let _ = other_conn.tx.send(left_json.clone());
        }
    }

    write_task.abort();
}

// ============================================================================
// Network Client State
// ============================================================================

/// Network connection state for the client
#[derive(Resource, Default)]
struct NetworkState {
    /// Connected server address
    connected_to: Option<String>,
    /// Our user_id on the network
    local_user_id: String,
    /// Our display name on the network
    local_display_name: String,
    /// Remote users currently connected (user_id -> display_name)
    remote_users: std::collections::HashMap<String, String>,
    /// AI models per remote user (user_id -> vec of model names)
    remote_user_ai_models: std::collections::HashMap<String, Vec<String>>,
    /// Currently online remote users (subset of all remote participants in conversation)
    online_users: HashSet<String>,
    /// Map global node IDs to local node IDs (for incoming messages)
    global_to_local: std::collections::HashMap<GlobalNodeId, usize>,
    /// Map local node IDs to global node IDs (for outgoing messages)
    local_to_global: std::collections::HashMap<usize, GlobalNodeId>,
}

/// Channel for network messages
#[derive(Resource)]
struct NetworkChannel {
    /// Incoming messages from server
    incoming_rx: tokio::sync::mpsc::UnboundedReceiver<NetworkMessage>,
    /// Outgoing messages to server
    outgoing_tx: tokio::sync::mpsc::UnboundedSender<NetworkMessage>,
}

/// Result type for connection attempts
type ConnectionResult = Result<
    (tokio::sync::mpsc::UnboundedReceiver<NetworkMessage>, tokio::sync::mpsc::UnboundedSender<NetworkMessage>, String, String),
    String
>;

/// Pending connection attempt
#[derive(Resource)]
struct PendingConnection {
    /// Receiver for connection result
    receiver: tokio::sync::oneshot::Receiver<ConnectionResult>,
    /// Server address we're connecting to
    server_addr: String,
}

/// Connect to a chat server and return channels for communication
async fn connect_to_server(
    addr: &str,
    user_id: &str,
    display_name: &str,
    ai_models: Vec<String>,
) -> Result<
    (
        tokio::sync::mpsc::UnboundedReceiver<NetworkMessage>,
        tokio::sync::mpsc::UnboundedSender<NetworkMessage>,
    ),
    Box<dyn std::error::Error + Send + Sync>,
> {
    let socket = TcpStream::connect(addr).await?;
    let (reader, mut writer) = socket.into_split();

    // Send Join message
    let join_msg = NetworkMessage::Join {
        user_id: user_id.to_string(),
        display_name: display_name.to_string(),
        ai_models,
    };
    let join_json = serde_json::to_string(&join_msg)? + "\n";
    writer.write_all(join_json.as_bytes()).await?;

    // Create channels for incoming and outgoing messages
    let (incoming_tx, incoming_rx) = tokio::sync::mpsc::unbounded_channel::<NetworkMessage>();
    let (outgoing_tx, mut outgoing_rx) = tokio::sync::mpsc::unbounded_channel::<NetworkMessage>();

    // Spawn read task: parse JSON lines from socket, send to incoming channel
    tokio::spawn(async move {
        let mut lines = BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if let Ok(msg) = serde_json::from_str::<NetworkMessage>(&line) {
                if incoming_tx.send(msg).is_err() {
                    break; // Channel closed
                }
            }
        }
    });

    // Spawn write task: receive from outgoing channel, write to socket
    tokio::spawn(async move {
        while let Some(msg) = outgoing_rx.recv().await {
            if let Ok(json) = serde_json::to_string(&msg) {
                let line = json + "\n";
                if writer.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
            }
        }
    });

    Ok((incoming_rx, outgoing_tx))
}

// ============================================================================
// AI Streaming Types
// ============================================================================

/// A message tagged with its target AI node for routing in multi-stream scenarios
struct StreamMessage {
    target_ai_node: usize,
    content: ChatMessage,
}

/// Tracks an active streaming request
struct ActiveStream {
    origin_node: usize,
    task_handle: tokio::task::AbortHandle,
}

#[derive(Resource)]
struct ReplyChannel {
    sender: tokio::sync::mpsc::UnboundedSender<StreamMessage>,
    receiver: tokio::sync::mpsc::UnboundedReceiver<StreamMessage>,
    /// Active streams keyed by AI node ID
    active_streams: std::collections::HashMap<usize, ActiveStream>,
    /// Parent node IDs that have already claimed a first responder (for multi-AI responses)
    first_responder_claimed: std::collections::HashSet<usize>,
}

/// A node in the conversation tree
#[derive(Debug, Clone, Deserialize, Serialize)]
struct ConversationNode {
    /// Unique identifier for this node
    id: usize,
    /// The message at this node
    message: ChatMessage,
    /// IDs of child nodes (branches from this point)
    children: Vec<usize>,
    /// ID of parent node (None for root)
    parent: Option<usize>,
    /// User-customized position (overrides layout algorithm)
    #[serde(default)]
    position_override: Option<(f32, f32)>,
    /// List of artifact filenames extracted from this node's message
    #[serde(default)]
    artifacts: Vec<String>,
    /// Branch this node belongs to
    #[serde(default)]
    branch: Option<BranchId>,
    /// References to other nodes (for mind-mapping connections)
    #[serde(default)]
    references: Vec<usize>,
    /// One-off brief that was given for this AI response (if any)
    #[serde(default)]
    brief: Option<String>,
    /// Global ID for network sync (generated on creation)
    #[serde(default)]
    global_id: Option<GlobalNodeId>,
}

/// The conversation tree structure
#[derive(Debug, Clone, Deserialize, Serialize, Resource)]
struct ConversationTree {
    /// All nodes indexed by ID
    nodes: std::collections::HashMap<usize, ConversationNode>,
    /// ID of the root node
    root: Option<usize>,
    /// ID of the currently active node (the leaf we're working from)
    #[serde(alias = "current")] // Backward compat: load older transcripts that used the name `current`
    ai_response_target: Option<usize>,
    /// Next available node ID
    next_id: usize,
    /// The exact path (root -> ... -> leaf) that the UI renders and persists
    #[serde(default)]
    view_path: Vec<usize>,
    /// The scroll anchor (centered node) for recreating the exact viewport
    #[serde(default)]
    view_position: Option<usize>,
    /// Unique identifier for this conversation (used for artifact folder naming)
    #[serde(default)]
    conversation_id: Option<String>,
    /// Registry of all participants in this conversation
    #[serde(default)]
    participants: std::collections::HashMap<ParticipantId, Participant>,
    /// Conversation lanes (one per participant tracking their position)
    #[serde(default)]
    lanes: Vec<ConversationLane>,
    /// Currently active lane index
    #[serde(default)]
    active_lane: Option<usize>,
    /// Conversation branches (topics/threads)
    #[serde(default)]
    branches: std::collections::HashMap<BranchId, Branch>,
    /// Next branch ID to assign
    #[serde(default)]
    next_branch_id: BranchId,
    /// Currently active branch
    #[serde(default)]
    active_branch: Option<BranchId>,
}

impl ConversationTree {
    fn new() -> Self {
        // Generate a unique conversation ID using timestamp
        let conversation_id = Utc::now().format("%Y-%m-%d_%H-%M-%S").to_string();

        // Initialize with local user participant and lane
        let local_user = Participant::local_user();
        let mut participants = std::collections::HashMap::new();
        participants.insert(local_user.id.clone(), local_user.clone());
        let lanes = vec![ConversationLane::new(local_user.id)];

        // Initialize with a default "main" branch
        let mut branches = std::collections::HashMap::new();
        let main_branch = Branch::new(0);
        branches.insert(0, main_branch);

        Self {
            nodes: std::collections::HashMap::new(),
            root: None,
            ai_response_target: None,
            next_id: 0,
            view_path: Vec::new(),
            view_position: None,
            conversation_id: Some(conversation_id),
            participants,
            lanes,
            active_lane: Some(0),
            branches,
            next_branch_id: 1,
            active_branch: Some(0),
        }
    }

    /// Ensure internal pointers and view path are consistent after (de)serialization or changes.
    /// Rules:
    /// - If `root` exists and `view_path` is empty or invalid, rebuild it from root by repeatedly choosing the FIRST child until a leaf.
    /// - Set `view_position` to the tail of `view_path` when missing.
    /// - If `ai_response_target` is None but there is a root, set it to the leaf from root.
    fn ensure_valid_targets(&mut self) {
        // Rebuild/validate view_path
        if let Some(root_id) = self.root {
            let mut valid;
            if self.view_path.is_empty() {
                valid = false;
            } else {
                // Validate that view_path is a valid parent->child chain starting at root
                let mut iter = self.view_path.iter();
                valid = match iter.next() {
                    Some(&first) if Some(first) == Some(root_id) => true,
                    _ => false,
                };
                if valid {
                    let mut prev = root_id;
                    for &id in iter {
                        let Some(prev_node) = self.nodes.get(&prev) else { valid = false; break; };
                        if !prev_node.children.contains(&id) { valid = false; break; }
                        prev = id;
                    }
                }
            }
            if !valid {
                // Rebuild by walking first children from root to leaf
                self.view_path.clear();
                let mut current = root_id;
                loop {
                    self.view_path.push(current);
                    let next = if let Some(node) = self.nodes.get(&current) { node.children.first().copied() } else { None };
                    if let Some(n) = next { current = n; } else { break; }
                }
            }
            // Ensure view_position points to the last rendered id
            if self.view_position.is_none() {
                self.view_position = self.view_path.last().copied();
            }
        } else {
            // No root => clear view_path and view_position
            self.view_path.clear();
            self.view_position = None;
        }

        // Ensure insertion target exists
        if self.ai_response_target.is_none() {
            if let Some(root_id) = self.root {
                let leaf = self.find_leaf_from(root_id);
                self.ai_response_target = Some(leaf);
            }
        }
    }

    /// Repair internal pointers and view_path after deleting a set of nodes.
    /// - Removes any deleted ids from view_path.
    /// - If view_path becomes empty but root exists, rebuild by walking FIRST child to leaf.
    /// - Sets view_position to the tail of view_path (or None if empty tree).
    /// - If ai_response_target was deleted or is invalid, set to `fallback_parent` if provided and valid,
    ///   else to view_path tail if any, else None.
    /// - Auto-extends view_path by FIRST child repeatedly (to honor auto-expansion rule).
    fn repair_after_deletions(&mut self, deleted: &HashSet<usize>, fallback_parent: Option<usize>) {
        // Remove deleted ids from view_path
        self.view_path.retain(|id| !deleted.contains(id) && self.nodes.contains_key(id));

        // If view_path is empty but we still have a root, rebuild from root via FIRST child walk
        if self.view_path.is_empty() {
            if let Some(root_id) = self.root {
                if self.nodes.contains_key(&root_id) {
                    let mut current = root_id;
                    loop {
                        self.view_path.push(current);
                        let next = if let Some(node) = self.nodes.get(&current) { node.children.first().copied() } else { None };
                        if let Some(n) = next { current = n; } else { break; }
                    }
                }
            }
        }

        // Ensure view_position points to the tail of view_path
        self.view_position = self.view_path.last().copied();

        // Fix ai_response_target if it was deleted or now invalid
        let target_invalid = match self.ai_response_target {
            Some(id) => !self.nodes.contains_key(&id) || deleted.contains(&id),
            None => true,
        };
        if target_invalid {
            // Prefer fallback_parent if valid
            if let Some(pid) = fallback_parent {
                if self.nodes.contains_key(&pid) {
                    self.ai_response_target = Some(pid);
                } else {
                    // Fall back to tail of view_path
                    self.ai_response_target = self.view_path.last().copied();
                }
            } else {
                // Fall back to tail of view_path
                self.ai_response_target = self.view_path.last().copied();
            }
        }

        // Auto-extend view_path by first children repeatedly (honor auto-expansion)
        loop {
            let next = self.view_path.last().and_then(|last| self.nodes.get(last)).and_then(|n| n.children.first().copied());
            if let Some(child) = next { self.view_path.push(child); } else { break; }
        }
    }

    /// Add a new message as a child of the provided parent node (or as root if None)
    /// Does NOT modify `ai_response_target` or `view_position`.
    fn add_message(&mut self, parent: Option<usize>, message: ChatMessage) -> usize {
        self.add_child_to(parent, message)
    }

    /// Add a new message with references to other nodes
    fn add_message_with_refs(&mut self, parent: Option<usize>, message: ChatMessage, references: Vec<usize>) -> usize {
        let new_id = self.add_child_to(parent, message);
        if let Some(node) = self.nodes.get_mut(&new_id) {
            node.references = references;
        }
        new_id
    }

    /// Add a new message as a child of the given parent. If parent is None, this becomes root.
    /// Does NOT modify `current` or `view_position`.
    fn add_child_to(&mut self, parent: Option<usize>, message: ChatMessage) -> usize {
        let new_id = self.next_id;
        self.next_id += 1;

        let node = ConversationNode {
            id: new_id,
            message,
            children: Vec::new(),
            parent,
            position_override: None,
            artifacts: Vec::new(),
            branch: self.active_branch,
            references: Vec::new(),
            brief: None,
            global_id: None,
        };

        self.nodes.insert(new_id, node);

        if let Some(parent_id) = parent {
            if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                parent_node.children.push(new_id);
            }
        } else {
            // This is the root node
            self.root = Some(new_id);
        }

        new_id
    }

    /// Explicitly set the current insertion point for
    /// the next request (user input) and its AI responses
    fn set_ai_response_target(&mut self, node: Option<usize>) {
        self.ai_response_target = node;
    }

    /// Explicitly set the current view position
    fn set_view(&mut self, node: Option<usize>) {
        self.view_position = node;
    }

    /// Get the path of node IDs from root to target
    fn get_path_ids_to(&self, target: Option<usize>) -> Vec<usize> {
        let mut path = Vec::new();
        let mut current = target;
        while let Some(node_id) = current {
            if let Some(node) = self.nodes.get(&node_id) {
                path.push(node_id);
                current = node.parent;
            } else {
                break;
            }
        }
        path.reverse();
        path
    }

    /// Returns true if `ancestor` is on the path to `node` (including equality)
    fn is_ancestor_of(&self, ancestor: usize, node: usize) -> bool {
        let mut current = Some(node);
        while let Some(id) = current {
            if id == ancestor { return true; }
            current = self.nodes.get(&id).and_then(|n| n.parent);
        }
        false
    }

    /// Get the path from root to a specific node
    fn get_path_to(&self, target: Option<usize>) -> Vec<ChatMessage> {
        let mut path = Vec::new();
        let mut current = target;

        // Build path backwards from target to root
        while let Some(node_id) = current {
            if let Some(node) = self.nodes.get(&node_id) {
                path.push(node.message.clone());
                current = node.parent;
            } else {
                break;
            }
        }

        path.reverse();
        path
    }

    /// Get the path from root to current node
    fn get_current_path(&self) -> Vec<ChatMessage> {
        self.get_path_to(self.ai_response_target)
    }

    /// Get the messages along the currently viewed path (root -> ... -> tail)
    fn get_view_path(&self) -> Vec<ChatMessage> {
        let mut msgs = Vec::new();
        for id in &self.view_path {
            if let Some(node) = self.nodes.get(id) {
                msgs.push(node.message.clone());
            } else {
                break;
            }
        }
        msgs
    }

    /// Find the leaf node (end) of a branch starting from a given node
    /// If there are multiple children, prefer the first one
    fn find_leaf_from(&self, start_node: usize) -> usize {
        let mut current = start_node;

        loop {
            if let Some(node) = self.nodes.get(&current) {
                if node.children.is_empty() {
                    // This is a leaf node
                    return current;
                }
                // Continue down the first child
                current = node.children[0];
            } else {
                // Node not found, return what we have
                return current;
            }
        }
    }

    /// Move view position to parent node (up the tree)
    fn move_view_to_parent(&mut self) -> bool {
        if let Some(view_id) = self.view_position {
            if let Some(node) = self.nodes.get(&view_id) {
                if let Some(parent_id) = node.parent {
                    self.view_position = Some(parent_id);
                    return true;
                }
            }
        }
        false
    }

    /// Move view position to a child node (down the tree)
    fn move_view_to_child(&mut self, child_index: usize) -> bool {
        if let Some(view_id) = self.view_position {
            if let Some(node) = self.nodes.get(&view_id) {
                if child_index < node.children.len() {
                    let child_id = node.children[child_index];
                    let leaf = self.find_leaf_from(child_id);
                    self.view_position = Some(leaf);
                    return true;
                }
            }
        }
        false
    }

    /// Check if we can move view up
    fn can_view_move_up(&self) -> bool {
        if let Some(view_id) = self.view_position {
            if let Some(node) = self.nodes.get(&view_id) {
                return node.parent.is_some();
            }
        }
        false
    }

    /// Get the number of children at view position
    fn view_children_count(&self) -> usize {
        if let Some(view_id) = self.view_position {
            if let Some(node) = self.nodes.get(&view_id) {
                return node.children.len();
            }
        }
        0
    }

    /// Get view position's sibling information (for branch navigation)
    fn get_view_sibling_info(&self) -> Option<(usize, usize)> {
        if let Some(view_id) = self.view_position {
            if let Some(node) = self.nodes.get(&view_id) {
                if let Some(parent_id) = node.parent {
                    if let Some(parent) = self.nodes.get(&parent_id) {
                        for (index, &child_id) in parent.children.iter().enumerate() {
                            if child_id == view_id {
                                return Some((index, parent.children.len()));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Move view position to the previous sibling (same level, different branch)
    fn move_view_to_previous_sibling(&mut self) -> bool {
        if let Some((current_index, _total)) = self.get_view_sibling_info() {
            if current_index > 0 {
                if let Some(view_id) = self.view_position {
                    if let Some(node) = self.nodes.get(&view_id) {
                        if let Some(parent_id) = node.parent {
                            if let Some(parent) = self.nodes.get(&parent_id) {
                                self.view_position = Some(parent.children[current_index - 1]);
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Move view position to the next sibling (same level, different branch)
    fn move_view_to_next_sibling(&mut self) -> bool {
        if let Some((current_index, total)) = self.get_view_sibling_info() {
            if current_index < total - 1 {
                if let Some(view_id) = self.view_position {
                    if let Some(node) = self.nodes.get(&view_id) {
                        if let Some(parent_id) = node.parent {
                            if let Some(parent) = self.nodes.get(&parent_id) {
                                self.view_position = Some(parent.children[current_index + 1]);
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Convert from old linear history format
    fn from_history(history: &[ChatMessage]) -> Self {
        let mut tree = Self::new();
        let mut last_id: Option<usize> = None;
        for msg in history {
            let new_id = tree.add_child_to(last_id, msg.clone());
            last_id = Some(new_id);
        }
        tree.ai_response_target = last_id;
        tree.view_position = last_id;
        tree
    }

    // === Participant Management ===

    fn get_participant(&self, id: &ParticipantId) -> Option<&Participant> {
        self.participants.get(id)
    }

    fn get_participant_mut(&mut self, id: &ParticipantId) -> Option<&mut Participant> {
        self.participants.get_mut(id)
    }

    fn ensure_participant(&mut self, participant: Participant) {
        if !self.participants.contains_key(&participant.id) {
            self.participants.insert(participant.id.clone(), participant);
        }
    }

    fn ensure_local_user(&mut self) {
        self.ensure_participant(Participant::local_user());
    }

    fn ensure_ai_participant(&mut self, model: &str) {
        self.ensure_participant(Participant::ai(model));
    }

    fn get_author_display_name(&self, author: &Author) -> String {
        match author {
            Author::User => self.get_participant(&Participant::LOCAL_USER_ID.to_string())
                .map(|p| p.display_name.clone())
                .unwrap_or_else(|| "You".to_string()),
            Author::RemoteUser(name) => name.clone(),
            Author::Ai(model) => self.get_participant(&Participant::ai_id(model))
                .map(|p| p.display_name.clone())
                .unwrap_or_else(|| model.clone()),
            Author::System => "System".to_string(),
        }
    }

    // === Lane Management ===

    fn set_active_lane(&mut self, index: usize) -> bool {
        if index < self.lanes.len() {
            self.active_lane = Some(index);
            true
        } else {
            false
        }
    }

    fn update_active_lane_head(&mut self, head_node: Option<usize>) {
        if let Some(idx) = self.active_lane {
            if let Some(lane) = self.lanes.get_mut(idx) {
                lane.head_node = head_node;
            }
        }
    }

    // === Branch Management ===

    fn get_branch(&self, id: BranchId) -> Option<&Branch> {
        self.branches.get(&id)
    }

    fn get_branch_mut(&mut self, id: BranchId) -> Option<&mut Branch> {
        self.branches.get_mut(&id)
    }

    fn set_active_branch(&mut self, id: BranchId) -> bool {
        if self.branches.contains_key(&id) {
            self.active_branch = Some(id);
            true
        } else {
            false
        }
    }

    /// Create a new branch forking from the given node
    fn fork_branch(&mut self, fork_node: usize, name: Option<String>) -> BranchId {
        let new_id = self.next_branch_id;
        self.next_branch_id += 1;

        // Get the parent branch from the fork node
        let parent_branch = self.nodes.get(&fork_node)
            .and_then(|n| n.branch)
            .unwrap_or(0);

        // Copy participants from parent branch
        let participants = self.branches.get(&parent_branch)
            .map(|b| b.participants.clone())
            .unwrap_or_else(|| vec![Participant::LOCAL_USER_ID.to_string()]);

        let mut branch = Branch::fork_from(new_id, parent_branch, fork_node, participants);
        branch.name = name;
        self.branches.insert(new_id, branch);
        new_id
    }

    /// Get the name/label for a branch (uses name if set, otherwise "Branch N")
    fn get_branch_label(&self, id: BranchId) -> String {
        self.branches.get(&id)
            .and_then(|b| b.name.clone())
            .unwrap_or_else(|| {
                if id == 0 { "Main".to_string() } else { format!("Branch {}", id) }
            })
    }
}

/// One line of the conversation.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct ChatMessage {
    author: Author,
    body: String,
}

impl ChatMessage {
    fn new_ai(body: String, model: String) -> Self {
        Self { author: Author::Ai(model), body }
    }

    fn new_user(body: String) -> Self {
        Self { author: Author::User, body }
    }

    fn new_system(body: String) -> Self {
        Self { author: Author::System, body }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "PascalCase")]
enum Author {
    Ai(String),          // The String is the model name
    User,                // Local user
    RemoteUser(String),  // Remote user (display name)
    System,
}

// Custom deserializer to handle old format (plain "Ai") and new format (Ai with model)
impl<'de> Deserialize<'de> for Author {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::{self, MapAccess, Visitor};
        use std::fmt;

        struct AuthorVisitor;

        impl<'de> Visitor<'de> for AuthorVisitor {
            type Value = Author;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("Author enum (Ai/User/System)")
            }

            fn visit_str<E>(self, value: &str) -> Result<Author, E>
            where
                E: de::Error,
            {
                // Old format: plain string "Ai", "User", "System"
                match value {
                    "Ai" => Ok(Author::Ai("unknown".to_string())),
                    "User" => Ok(Author::User),
                    "System" => Ok(Author::System),
                    _ => Err(de::Error::unknown_variant(value, &["Ai", "User", "RemoteUser", "System"])),
                }
            }

            fn visit_map<M>(self, mut map: M) -> Result<Author, M::Error>
            where
                M: MapAccess<'de>,
            {
                // New format: {"Ai": "model-name"} or {"User": null} or {"RemoteUser": "name"} etc.
                let key: String = map.next_key()?.ok_or_else(|| de::Error::custom("empty map"))?;

                match key.as_str() {
                    "Ai" => {
                        let model: String = map.next_value()?;
                        Ok(Author::Ai(model))
                    }
                    "User" => {
                        let _: Option<()> = map.next_value()?;
                        Ok(Author::User)
                    }
                    "RemoteUser" => {
                        let name: String = map.next_value()?;
                        Ok(Author::RemoteUser(name))
                    }
                    "System" => {
                        let _: Option<()> = map.next_value()?;
                        Ok(Author::System)
                    }
                    _ => Err(de::Error::unknown_variant(&key, &["Ai", "User", "RemoteUser", "System"])),
                }
            }
        }

        deserializer.deserialize_any(AuthorVisitor)
    }
}

/// Unique identifier for a participant in the conversation
type ParticipantId = String;

/// Type of participant
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum ParticipantKind {
    LocalUser,
    AI {
        model: String,
        #[serde(default)]
        persona: Option<String>,
        #[serde(default)]
        auto_respond: bool,
    },
    RemoteUser {
        /// Server address this user is connected through
        server: String,
    },
}

/// A participant in the conversation (user, AI model, or remote user)
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Participant {
    id: ParticipantId,
    display_name: String,
    kind: ParticipantKind,
    color: [u8; 3], // RGB for UI distinction
}

impl Participant {
    const LOCAL_USER_ID: &'static str = "local_user";

    fn local_user() -> Self {
        Self {
            id: Self::LOCAL_USER_ID.to_string(),
            display_name: "You".to_string(),
            kind: ParticipantKind::LocalUser,
            color: [180, 140, 80], // Warm brown
        }
    }

    fn ai(model: &str) -> Self {
        Self::ai_with_persona(model, None)
    }

    fn ai_with_persona(model: &str, persona: Option<String>) -> Self {
        Self {
            id: Self::ai_id(model),
            display_name: model.to_string(),
            kind: ParticipantKind::AI { model: model.to_string(), persona, auto_respond: false },
            color: [80, 130, 180], // Blue
        }
    }

    fn ai_id(model: &str) -> ParticipantId {
        format!("ai_{}", model.replace([':', '.', '/'], "_"))
    }

    /// Get the persona for an AI participant, if any
    fn get_persona(&self) -> Option<&str> {
        match &self.kind {
            ParticipantKind::AI { persona, .. } => persona.as_deref(),
            _ => None,
        }
    }

    /// Set the persona for an AI participant
    fn set_persona(&mut self, new_persona: Option<String>) {
        if let ParticipantKind::AI { persona, .. } = &mut self.kind {
            *persona = new_persona;
        }
    }

    /// Get auto-respond setting for an AI participant
    fn get_auto_respond(&self) -> bool {
        match &self.kind {
            ParticipantKind::AI { auto_respond, .. } => *auto_respond,
            _ => false,
        }
    }

    /// Set auto-respond setting for an AI participant
    fn set_auto_respond(&mut self, value: bool) {
        if let ParticipantKind::AI { auto_respond, .. } = &mut self.kind {
            *auto_respond = value;
        }
    }

    /// Create a remote user participant
    fn remote_user(user_id: &str, display_name: &str, server: &str) -> Self {
        Self {
            id: format!("remote_{}", user_id),
            display_name: display_name.to_string(),
            kind: ParticipantKind::RemoteUser { server: server.to_string() },
            color: [100, 180, 100], // Green for remote users
        }
    }

    /// Generate a remote user ID from user_id
    fn remote_user_id(user_id: &str) -> ParticipantId {
        format!("remote_{}", user_id)
    }
}

/// A conversation lane tracks a participant's position in the tree
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ConversationLane {
    participant_id: ParticipantId,
    head_node: Option<usize>,
}

impl ConversationLane {
    fn new(participant_id: ParticipantId) -> Self {
        Self { participant_id, head_node: None }
    }
}

/// Unique identifier for a branch
type BranchId = usize;

/// A branch represents a conversation thread/topic
/// Within a branch, multiple participants can converse together
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Branch {
    id: BranchId,
    /// Parent branch this was forked from (None for root branch)
    parent_branch: Option<BranchId>,
    /// Node where this branch forked from parent
    fork_node: Option<usize>,
    /// Participants active in this branch
    participants: Vec<ParticipantId>,
    /// Optional name/topic for this branch
    #[serde(default)]
    name: Option<String>,
}

impl Branch {
    fn new(id: BranchId) -> Self {
        Self {
            id,
            parent_branch: None,
            fork_node: None,
            participants: vec![Participant::LOCAL_USER_ID.to_string()],
            name: None,
        }
    }

    fn fork_from(id: BranchId, parent: BranchId, fork_node: usize, participants: Vec<ParticipantId>) -> Self {
        Self {
            id,
            parent_branch: Some(parent),
            fork_node: Some(fork_node),
            participants,
            name: None,
        }
    }

    fn add_participant(&mut self, participant_id: ParticipantId) {
        if !self.participants.contains(&participant_id) {
            self.participants.push(participant_id);
        }
    }
}

/// Chat state – shared between UI and the async task
#[derive(Resource, Clone)]
struct ChatState {
    /// Conversation tree structure
    tree: ConversationTree,
    /// The text the user is currently typing.
    input: String,
    /// Caret position for the text‑edit widget.
    caret: usize,
    /// Height of the input area (user-resizable)
    input_area_height: f32,
    /// Selected branch index when navigating
    selected_branch: usize,
    /// Node we want to scroll to (runtime only)
    #[allow(dead_code)]
    pending_scroll_to: Option<usize>,
    /// Selected participant for input (None = user, Some(model) = AI participant)
    input_participant: Option<String>,
    /// Pending references to add to next message (shift+click nodes)
    pending_references: Vec<usize>,
    /// Currently editing persona for this participant (None = not editing)
    editing_persona: Option<ParticipantId>,
    /// Temp buffer for persona text while editing
    persona_edit_buffer: String,
    /// Model pending add (waiting for persona input via shift+click)
    pending_ai_add: Option<String>,
    /// Auto-respond setting for pending AI add
    pending_ai_auto_respond: bool,
    /// Currently editing brief (one-off instruction)
    editing_brief: bool,
    /// Which participant we're editing the brief for
    editing_brief_for: Option<ParticipantId>,
    /// Temp buffer for brief text while editing
    brief_edit_buffer: String,
    /// Pending briefs to send with next message (keyed by AI participant ID)
    pending_briefs: std::collections::HashMap<ParticipantId, String>,
    /// Show connect dialog
    show_connect_dialog: bool,
    /// Server address input buffer for connect dialog
    connect_addr_buffer: String,
    /// Display name input buffer for connect dialog (prefilled from config)
    connect_name_buffer: String,
    /// Pending connection request (addr, display_name, user_id)
    pending_connect: Option<(String, String, String)>,
    /// Connection status message
    connect_status: Option<String>,
    /// Pending disconnect request (will send Leaving message and disconnect)
    pending_disconnect: bool,
    /// Pending auto-response triggers: (parent_node_id, model_name, branch_id)
    pending_auto_responses: Vec<(usize, String, usize)>,
}

impl ChatState {
    fn push_message(&mut self, msg: ChatMessage) {
        // Default to inserting under the current AI response target
        let parent = self.tree.ai_response_target;
        self.tree.add_message(parent, msg);
        self.selected_branch = 0;
    }

    fn push_system(&mut self, text: impl Into<String>) {
        // Append System messages to the currently viewed branch's leaf.
        // If the tree is empty, create a root System node.
        let parent = self.tree.view_path.last().copied();
        let new_id = self.tree.add_message(parent, ChatMessage::new_system(text.into()));

        // Update the authoritative render path to the new node and advance selection/view
        self.tree.view_path = self.tree.get_path_ids_to(Some(new_id));
        self.tree.set_ai_response_target(Some(new_id));
        self.tree.set_view(Some(new_id));
        self.pending_scroll_to = Some(new_id);
        self.selected_branch = 0;
    }

    /// Stop a streaming request and clean up the AI node
    /// If ai_node_id is provided, removes that specific node; otherwise uses ai_response_target
    fn stop_stream(&mut self, ai_node_id: Option<usize>) -> bool {
        use std::collections::HashSet;
        let mut deleted: HashSet<usize> = HashSet::new();
        let mut fallback_parent: Option<usize> = None;

        // Use provided ai_node_id or fall back to ai_response_target
        let target_id = ai_node_id.or(self.tree.ai_response_target);

        // Remove the AI node if it's an AI message
        if let Some(current_id) = target_id {
            if let Some(node) = self.tree.nodes.get(&current_id) {
                if matches!(node.message.author, Author::Ai(_)) {
                    fallback_parent = node.parent;
                    if let Some(parent) = fallback_parent {
                        if let Some(parent_node) = self.tree.nodes.get_mut(&parent) {
                            parent_node.children.retain(|&id| id != current_id);
                        }
                    } else {
                        // If AI node is root (unlikely), clear root later via repair
                    }
                    self.tree.nodes.remove(&current_id);
                    deleted.insert(current_id);
                }
            }
        }

        // If the parent of the deleted AI node is a User node, remove it and move text back to input
        if let Some(user_node_id) = fallback_parent {
            if let Some(node) = self.tree.nodes.get(&user_node_id) {
                if node.message.author == Author::User {
                    // Move message text back to input buffer
                    self.input = node.message.body.clone();
                    self.caret = self.input.len();

                    let user_parent = node.parent;
                    if let Some(parent) = user_parent {
                        if let Some(parent_node) = self.tree.nodes.get_mut(&parent) {
                            parent_node.children.retain(|&id| id != user_node_id);
                        }
                    } else {
                        // Deleting root user => clear root in repair
                        self.tree.root = None;
                    }
                    fallback_parent = user_parent;
                    self.tree.nodes.remove(&user_node_id);
                    deleted.insert(user_node_id);
                }
            }
        }

        if !deleted.is_empty() {
            self.tree.repair_after_deletions(&deleted, fallback_parent);
            return true;
        }

        false
    }
}

impl Default for ChatState {
    fn default() -> Self {
        Self {
            tree: ConversationTree::new(),
            input: String::new(),
            caret: 0,
            input_area_height: 120.0,
            selected_branch: 0,
            pending_scroll_to: None,
            input_participant: None,
            pending_references: Vec::new(),
            editing_persona: None,
            persona_edit_buffer: String::new(),
            pending_ai_add: None,
            pending_ai_auto_respond: false,
            editing_brief: false,
            editing_brief_for: None,
            brief_edit_buffer: String::new(),
            pending_briefs: std::collections::HashMap::new(),
            show_connect_dialog: false,
            connect_addr_buffer: "127.0.0.1:9999".to_string(),
            connect_name_buffer: String::new(), // Will be prefilled when dialog opens
            pending_connect: None,
            connect_status: None,
            pending_disconnect: false,
            pending_auto_responses: Vec::new(),
        }
    }
}

#[derive(Resource, Default)]
struct EguiStyleReady;

/// Canvas layout constants
const NODE_WIDTH: f32 = 300.0;
const NODE_HEIGHT: f32 = 80.0;
const HORIZONTAL_GAP: f32 = 150.0;  // Gap between sibling nodes/branches
const VERTICAL_GAP: f32 = 60.0;
#[allow(dead_code)]
const BRANCH_GAP: f32 = 300.0; // Unused - kept for reference

/// Calculate actual height of a node (in world coordinates, not scaled by zoom)
/// Selected nodes expand to show full text content
fn calculate_node_height(node: &ConversationNode, is_selected: bool) -> f32 {
    if is_selected {
        // Estimate height based on text length and expanded width
        // This should approximate the actual galley-based calculation in draw_node
        let expanded_width = NODE_WIDTH * 1.5;
        let text_width = expanded_width - 16.0; // padding
        // Use a larger char width estimate (egui proportional fonts are ~0.5 of font size on average)
        let font_size = 13.0;
        let avg_char_width = font_size * 0.5;
        let chars_per_line = (text_width / avg_char_width).max(1.0) as usize;
        // Count actual lines from newlines, plus wrapped lines
        let newline_count = node.message.body.matches('\n').count();
        let char_count = node.message.body.len();
        let wrapped_lines = (char_count / chars_per_line).max(1);
        let total_lines = wrapped_lines + newline_count;
        // Line height is approximately 1.2x font size in egui
        let text_height = total_lines as f32 * font_size * 1.2;
        let header_height = 30.0;
        let padding = 16.0;
        let min_height = NODE_HEIGHT;
        (header_height + text_height + padding).max(min_height)
    } else {
        NODE_HEIGHT
    }
}

/// Canvas state for mindmap rendering
#[derive(Resource)]
struct CanvasState {
    /// Computed positions for all nodes (world coordinates)
    node_positions: std::collections::HashMap<usize, egui::Pos2>,
    /// Computed heights for all nodes (world coordinates, not scaled by zoom)
    node_heights: std::collections::HashMap<usize, f32>,
    /// Current pan offset (world origin in screen coords)
    pan_offset: egui::Vec2,
    /// Current zoom level (1.0 = 100%)
    zoom: f32,
    /// Whether layout needs recomputation
    layout_dirty: bool,
    /// Node currently being dragged (if any)
    dragging_node: Option<usize>,
    /// Whether initial centering has been done
    needs_initial_center: bool,
    /// Position for the input bubble (computed during layout)
    input_position: Option<egui::Pos2>,
    /// Which node the input is attached to
    input_parent_id: Option<usize>,
    /// User-dragged position override for input bubble
    input_position_override: Option<egui::Pos2>,
    /// Whether input node is being dragged
    dragging_input: bool,
    /// Whether the artifacts panel is open
    artifacts_panel_open: bool,
    /// Currently viewing artifact (filename, content)
    viewing_artifact: Option<(String, String)>,
}

impl Default for CanvasState {
    fn default() -> Self {
        Self {
            node_positions: std::collections::HashMap::new(),
            node_heights: std::collections::HashMap::new(),
            pan_offset: egui::Vec2::ZERO,
            zoom: 1.0,
            layout_dirty: true,
            dragging_node: None,
            needs_initial_center: true,
            input_position: None,
            input_parent_id: None,
            input_position_override: None,
            dragging_input: false,
            artifacts_panel_open: false,
            viewing_artifact: None,
        }
    }
}

impl CanvasState {
    /// Convert world coordinates to screen coordinates
    fn world_to_screen(&self, world_pos: egui::Pos2) -> egui::Pos2 {
        egui::Pos2::new(
            world_pos.x * self.zoom + self.pan_offset.x,
            world_pos.y * self.zoom + self.pan_offset.y,
        )
    }

    /// Convert screen coordinates to world coordinates
    fn screen_to_world(&self, screen_pos: egui::Pos2) -> egui::Pos2 {
        egui::Pos2::new(
            (screen_pos.x - self.pan_offset.x) / self.zoom,
            (screen_pos.y - self.pan_offset.y) / self.zoom,
        )
    }

    /// Apply zoom centered on a screen position
    fn zoom_at(&mut self, screen_pos: egui::Pos2, zoom_delta: f32) {
        let world_before = self.screen_to_world(screen_pos);
        self.zoom = (self.zoom * zoom_delta).clamp(0.25, 4.0);
        let world_after = self.screen_to_world(screen_pos);

        // Adjust pan to keep the zoom point stable
        self.pan_offset.x += (world_after.x - world_before.x) * self.zoom;
        self.pan_offset.y += (world_after.y - world_before.y) * self.zoom;
    }

    /// Center the view on a specific world position
    fn center_on(&mut self, world_pos: egui::Pos2, screen_center: egui::Pos2) {
        self.pan_offset = screen_center.to_vec2() - world_pos.to_vec2() * self.zoom;
    }
}

/// Compute subtree widths for layout algorithm
fn compute_subtree_widths(
    tree: &ConversationTree,
    node_id: usize,
    widths: &mut std::collections::HashMap<usize, f32>,
) -> f32 {
    let node = match tree.nodes.get(&node_id) {
        Some(n) => n,
        None => return NODE_WIDTH,
    };

    if node.children.is_empty() {
        let width = NODE_WIDTH;
        widths.insert(node_id, width);
        return width;
    }

    let children_total: f32 = node.children.iter()
        .map(|&cid| compute_subtree_widths(tree, cid, widths))
        .sum();

    let total_width = children_total + HORIZONTAL_GAP * (node.children.len().saturating_sub(1)) as f32;
    let width = total_width.max(NODE_WIDTH);
    widths.insert(node_id, width);
    width
}

/// Assign positions to nodes in a top-down tree layout
fn assign_positions(
    tree: &ConversationTree,
    node_id: usize,
    center_x: f32,
    y: f32,
    widths: &std::collections::HashMap<usize, f32>,
    canvas: &mut CanvasState,
) {
    let node = match tree.nodes.get(&node_id) {
        Some(n) => n,
        None => return,
    };

    // Check for user override
    let pos = if let Some((ox, oy)) = node.position_override {
        egui::Pos2::new(ox, oy)
    } else {
        egui::Pos2::new(center_x, y)
    };

    canvas.node_positions.insert(node_id, pos);

    // Position children
    if !node.children.is_empty() {
        let children_total: f32 = node.children.iter()
            .map(|&cid| widths.get(&cid).copied().unwrap_or(NODE_WIDTH))
            .sum();
        let gaps = HORIZONTAL_GAP * (node.children.len().saturating_sub(1)) as f32;
        let total_width = children_total + gaps;

        let mut current_x = center_x - total_width / 2.0;
        let child_y = y + NODE_HEIGHT + VERTICAL_GAP;

        for &child_id in &node.children {
            let child_width = widths.get(&child_id).copied().unwrap_or(NODE_WIDTH);
            let child_center_x = current_x + child_width / 2.0;
            assign_positions(tree, child_id, child_center_x, child_y, widths, canvas);
            current_x += child_width + HORIZONTAL_GAP;
        }
    }
}

/// Compute layout for the entire tree, including input node position
fn compute_tree_layout(tree: &ConversationTree, canvas: &mut CanvasState, selected_id: Option<usize>) {
    canvas.node_positions.clear();
    canvas.input_position = None;
    canvas.input_parent_id = None;

    if let Some(root_id) = tree.root {
        // First pass: assign initial positions (children spread with basic gap)
        assign_initial_positions(tree, root_id, 0.0, 0.0, canvas, selected_id);

        // Second pass: fix overlaps by computing actual subtree extents and shifting
        fix_subtree_overlaps(tree, root_id, canvas);

        // Third pass: position input bubble
        if let Some(sel_id) = selected_id {
            position_input_bubble(tree, sel_id, canvas, selected_id);
        }
    }

    canvas.layout_dirty = false;
}

/// Assign initial positions - each node centered, children spread with basic gap
/// Ignores position_override during layout calculation to ensure proper spacing
fn assign_initial_positions(
    tree: &ConversationTree,
    node_id: usize,
    center_x: f32,
    y: f32,
    canvas: &mut CanvasState,
    selected_id: Option<usize>,
) {
    let node = match tree.nodes.get(&node_id) {
        Some(n) => n,
        None => return,
    };

    // Always use calculated position for layout (ignore position_override)
    let pos = egui::Pos2::new(center_x, y);
    canvas.node_positions.insert(node_id, pos);

    if node.children.is_empty() {
        return;
    }

    let is_selected = selected_id == Some(node_id);
    let parent_height = calculate_node_height(node, is_selected);
    let child_y = y + parent_height + VERTICAL_GAP;

    // Initially spread children evenly with basic gap
    let num_children = node.children.len();
    let total_width = (num_children as f32) * NODE_WIDTH + ((num_children - 1) as f32) * HORIZONTAL_GAP;
    let mut current_x = center_x - total_width / 2.0;

    for &child_id in &node.children {
        let child_center_x = current_x + NODE_WIDTH / 2.0;
        assign_initial_positions(tree, child_id, child_center_x, child_y, canvas, selected_id);
        current_x += NODE_WIDTH + HORIZONTAL_GAP;
    }
}

/// Get the horizontal extent (min_x, max_x) of an entire subtree
fn get_subtree_extent(tree: &ConversationTree, node_id: usize, canvas: &CanvasState) -> Option<(f32, f32)> {
    let pos = canvas.node_positions.get(&node_id)?;
    let mut min_x = pos.x - NODE_WIDTH / 2.0;
    let mut max_x = pos.x + NODE_WIDTH / 2.0;

    if let Some(node) = tree.nodes.get(&node_id) {
        for &child_id in &node.children {
            if let Some((child_min, child_max)) = get_subtree_extent(tree, child_id, canvas) {
                min_x = min_x.min(child_min);
                max_x = max_x.max(child_max);
            }
        }
    }

    Some((min_x, max_x))
}

/// Shift an entire subtree horizontally
fn shift_subtree(tree: &ConversationTree, node_id: usize, dx: f32, canvas: &mut CanvasState) {
    if let Some(pos) = canvas.node_positions.get_mut(&node_id) {
        pos.x += dx;
    }
    if let Some(node) = tree.nodes.get(&node_id) {
        for &child_id in &node.children {
            shift_subtree(tree, child_id, dx, canvas);
        }
    }
}

/// Fix overlapping subtrees by shifting them apart
fn fix_subtree_overlaps(tree: &ConversationTree, node_id: usize, canvas: &mut CanvasState) {
    let node = match tree.nodes.get(&node_id) {
        Some(n) => n,
        None => return,
    };

    // First, recursively fix children's subtrees (bottom-up)
    for &child_id in &node.children {
        fix_subtree_overlaps(tree, child_id, canvas);
    }

    if node.children.len() < 2 {
        return;
    }

    // Check adjacent children and push apart if their subtrees overlap
    for i in 0..node.children.len() - 1 {
        let left_child = node.children[i];
        let right_child = node.children[i + 1];

        if let (Some((_, left_max)), Some((right_min, _))) =
            (get_subtree_extent(tree, left_child, canvas),
             get_subtree_extent(tree, right_child, canvas))
        {
            let overlap = left_max + HORIZONTAL_GAP - right_min;
            if overlap > 0.0 {
                // Shift right child and all subsequent siblings
                for j in (i + 1)..node.children.len() {
                    shift_subtree(tree, node.children[j], overlap, canvas);
                }
            }
        }
    }

    // Re-center children under parent
    if let Some(parent_pos) = canvas.node_positions.get(&node_id).copied() {
        let first_child = node.children[0];
        let last_child = *node.children.last().unwrap();

        if let (Some((left_min, _)), Some((_, right_max))) =
            (get_subtree_extent(tree, first_child, canvas),
             get_subtree_extent(tree, last_child, canvas))
        {
            let children_center = (left_min + right_max) / 2.0;
            let offset = parent_pos.x - children_center;

            if offset.abs() > 0.01 {
                for &child_id in &node.children {
                    shift_subtree(tree, child_id, offset, canvas);
                }
            }
        }
    }
}

/// Position the input bubble after the selected node's children
fn position_input_bubble(tree: &ConversationTree, selected_id: usize, canvas: &mut CanvasState, _selected_id_opt: Option<usize>) {
    let node = match tree.nodes.get(&selected_id) {
        Some(n) => n,
        None => return,
    };

    let parent_pos = match canvas.node_positions.get(&selected_id) {
        Some(p) => *p,
        None => return,
    };

    let parent_height = calculate_node_height(node, true);
    let child_y = parent_pos.y + parent_height + VERTICAL_GAP;

    if node.children.is_empty() {
        // No children - input goes directly below
        canvas.input_position = Some(egui::Pos2::new(parent_pos.x, child_y));
    } else {
        // Input goes to the right of the last child's subtree
        let last_child = *node.children.last().unwrap();
        if let Some((_, right_max)) = get_subtree_extent(tree, last_child, canvas) {
            let input_x = right_max + HORIZONTAL_GAP + NODE_WIDTH / 2.0;
            canvas.input_position = Some(egui::Pos2::new(input_x, child_y));
        }
    }

    canvas.input_parent_id = Some(selected_id);
}

/// Compute actual node heights using galley layout (must be called with UI context)
fn compute_node_heights(
    ui: &egui::Ui,
    tree: &ConversationTree,
    canvas: &mut CanvasState,
    selected_id: Option<usize>,
) {
    canvas.node_heights.clear();

    for (&node_id, _) in &canvas.node_positions {
        if let Some(node) = tree.nodes.get(&node_id) {
            let is_selected = selected_id == Some(node_id);
            let height = if is_selected {
                // Use galley to get actual text height
                let expanded_width = NODE_WIDTH * 1.5;
                let available_width = expanded_width - 16.0;
                let font_id = egui::FontId::proportional(13.0);
                let galley = ui.painter().layout(
                    node.message.body.clone(),
                    font_id,
                    egui::Color32::WHITE,
                    available_width,
                );
                let text_height = galley.rect.height();
                let header_height = 30.0;
                let padding = 16.0;
                (header_height + text_height + padding).max(NODE_HEIGHT)
            } else {
                NODE_HEIGHT
            };
            canvas.node_heights.insert(node_id, height);
        }
    }
}

/// Get cached node height or calculate estimate as fallback
fn get_node_height(canvas: &CanvasState, node: &ConversationNode, node_id: usize, is_selected: bool) -> f32 {
    canvas.node_heights.get(&node_id).copied().unwrap_or_else(|| {
        if is_selected {
            calculate_node_height(node, true)
        } else {
            NODE_HEIGHT
        }
    })
}

/// Recalculate input position using accurate cached heights
/// (layout uses estimates, this recalculates with actual galley-based heights)
fn correct_input_position(canvas: &mut CanvasState, selected_id: Option<usize>) {
    if let (Some(mut pos), Some(parent_id)) = (canvas.input_position, canvas.input_parent_id) {
        // Only correct if parent is the selected node
        if selected_id != Some(parent_id) {
            return;
        }
        // Recalculate input y using parent position and accurate cached height
        if let Some(&parent_pos) = canvas.node_positions.get(&parent_id) {
            if let Some(&actual_height) = canvas.node_heights.get(&parent_id) {
                // Input y = parent y + parent height + gap (same formula as layout, but with accurate height)
                pos.y = parent_pos.y + actual_height + VERTICAL_GAP;
                canvas.input_position = Some(pos);
            }
        }
    }
}

/// Compute subtree widths, accounting for input node as virtual child of selected
fn compute_subtree_widths_with_input(
    tree: &ConversationTree,
    node_id: usize,
    widths: &mut std::collections::HashMap<usize, f32>,
    selected_id: Option<usize>,
    input_is_new_branch: bool,
) -> f32 {
    let node = match tree.nodes.get(&node_id) {
        Some(n) => n,
        None => return NODE_WIDTH,
    };

    let is_selected = selected_id == Some(node_id);
    let num_children = node.children.len() + if is_selected { 1 } else { 0 }; // +1 for input

    if num_children == 0 {
        let width = NODE_WIDTH;
        widths.insert(node_id, width);
        return width;
    }

    let mut children_total: f32 = node.children.iter()
        .map(|&cid| compute_subtree_widths_with_input(tree, cid, widths, selected_id, input_is_new_branch))
        .sum();

    // Add width for input node if this is the selected node
    if is_selected {
        children_total += NODE_WIDTH;
    }

    // Count branch boundaries between children (where consecutive children are in different branches)
    let branch_boundaries = count_branch_boundaries(tree, &node.children);

    let mut gaps = HORIZONTAL_GAP * (num_children.saturating_sub(1)) as f32;
    // Add extra gap at each branch boundary
    gaps += BRANCH_GAP * branch_boundaries as f32;
    // Add extra gap before input if it's for a new branch (always offset, even for first fork)
    if is_selected && input_is_new_branch {
        gaps += BRANCH_GAP;
    }

    let total_width = children_total + gaps;
    let width = total_width.max(NODE_WIDTH);
    widths.insert(node_id, width);
    width
}

/// Count the number of branch boundaries between consecutive children
/// Looks at the full subtree of each child to detect if different branches are used
fn count_branch_boundaries(tree: &ConversationTree, children: &[usize]) -> usize {
    if children.len() < 2 {
        return 0;
    }

    let mut boundaries = 0;
    let mut prev_branches: std::collections::HashSet<usize> = std::collections::HashSet::new();

    for &child_id in children {
        // Get all branches used in this child's subtree
        let mut child_branches = std::collections::HashSet::new();
        collect_subtree_branches(tree, child_id, &mut child_branches);

        // Check if this subtree uses any different branches than the previous subtree
        if !prev_branches.is_empty() && !child_branches.is_empty() {
            // If the branch sets are disjoint (no overlap), it's a boundary
            let has_overlap = prev_branches.intersection(&child_branches).next().is_some();
            if !has_overlap {
                boundaries += 1;
            }
        }

        prev_branches = child_branches;
    }

    boundaries
}

/// Collect all branch IDs used in a subtree (recursively)
fn collect_subtree_branches(tree: &ConversationTree, node_id: usize, branches: &mut std::collections::HashSet<usize>) {
    if let Some(node) = tree.nodes.get(&node_id) {
        if let Some(branch) = node.branch {
            branches.insert(branch);
        }
        for &child_id in &node.children {
            collect_subtree_branches(tree, child_id, branches);
        }
    }
}

/// Assign positions including input node
fn assign_positions_with_input(
    tree: &ConversationTree,
    node_id: usize,
    center_x: f32,
    y: f32,
    widths: &std::collections::HashMap<usize, f32>,
    canvas: &mut CanvasState,
    selected_id: Option<usize>,
    input_is_new_branch: bool,
) {
    let node = match tree.nodes.get(&node_id) {
        Some(n) => n,
        None => return,
    };

    // Check for user override
    let pos = if let Some((ox, oy)) = node.position_override {
        egui::Pos2::new(ox, oy)
    } else {
        egui::Pos2::new(center_x, y)
    };

    canvas.node_positions.insert(node_id, pos);

    let is_selected = selected_id == Some(node_id);
    let num_children = node.children.len() + if is_selected { 1 } else { 0 };

    // Position children (and input node if selected)
    if num_children > 0 {
        let mut child_widths: Vec<f32> = node.children.iter()
            .map(|&cid| widths.get(&cid).copied().unwrap_or(NODE_WIDTH))
            .collect();

        // Add input node width if selected
        if is_selected {
            child_widths.push(NODE_WIDTH);
        }

        // Count branch boundaries for total width calculation
        let branch_boundaries = count_branch_boundaries(tree, &node.children);

        let children_total: f32 = child_widths.iter().sum();
        let mut gaps = HORIZONTAL_GAP * (num_children.saturating_sub(1)) as f32;
        // Add extra gap at each branch boundary
        gaps += BRANCH_GAP * branch_boundaries as f32;
        // Add extra gap before input if it's for a new branch (always offset, even for first fork)
        if is_selected && input_is_new_branch {
            gaps += BRANCH_GAP;
        }
        let total_width = children_total + gaps;

        let mut current_x = center_x - total_width / 2.0;
        // Use calculated height for selected nodes (they expand to show full content)
        let parent_height = calculate_node_height(node, is_selected);
        let child_y = y + parent_height + VERTICAL_GAP;

        // Track previous child's subtree branches to detect boundaries
        let mut prev_branches: std::collections::HashSet<usize> = std::collections::HashSet::new();

        // Position real children
        for (i, &child_id) in node.children.iter().enumerate() {
            // Get all branches in this child's subtree
            let mut child_branches = std::collections::HashSet::new();
            collect_subtree_branches(tree, child_id, &mut child_branches);

            // Check if this subtree uses different branches than previous (disjoint sets)
            if !prev_branches.is_empty() && !child_branches.is_empty() {
                let has_overlap = prev_branches.intersection(&child_branches).next().is_some();
                if !has_overlap {
                    // Add extra gap at branch boundary
                    current_x += BRANCH_GAP;
                }
            }

            prev_branches = child_branches;

            let child_width = child_widths[i];
            let child_center_x = current_x + child_width / 2.0;
            assign_positions_with_input(tree, child_id, child_center_x, child_y, widths, canvas, selected_id, input_is_new_branch);
            current_x += child_width + HORIZONTAL_GAP;
        }

        // Position input node if this is selected
        if is_selected {
            // Add extra branch gap before input if it's a new branch (always offset)
            if input_is_new_branch {
                current_x += BRANCH_GAP;
            }
            let input_width = *child_widths.last().unwrap();
            let input_center_x = current_x + input_width / 2.0;
            canvas.input_position = Some(egui::Pos2::new(input_center_x, child_y));
            canvas.input_parent_id = Some(node_id);
        }
    }
}

/// Draw connection lines between parent and child nodes
fn draw_connections(
    painter: &egui::Painter,
    tree: &ConversationTree,
    canvas: &CanvasState,
    selected_id: Option<usize>,
) {
    for (&node_id, &world_pos) in &canvas.node_positions {
        if let Some(node) = tree.nodes.get(&node_id) {
            let screen_pos = canvas.world_to_screen(world_pos);
            let is_selected = selected_id == Some(node_id);
            // Use cached height from compute_node_heights (or fallback to estimate)
            let parent_height = get_node_height(canvas, node, node_id, is_selected) * canvas.zoom;
            // For selected nodes, the position is at the top-center, not center
            let parent_bottom = if is_selected {
                egui::Pos2::new(
                    screen_pos.x,
                    screen_pos.y - NODE_HEIGHT * canvas.zoom / 2.0 + parent_height,
                )
            } else {
                egui::Pos2::new(
                    screen_pos.x,
                    screen_pos.y + parent_height / 2.0,
                )
            };

            for &child_id in &node.children {
                if let Some(&child_world_pos) = canvas.node_positions.get(&child_id) {
                    let child_screen_pos = canvas.world_to_screen(child_world_pos);
                    let child_top = egui::Pos2::new(
                        child_screen_pos.x,
                        child_screen_pos.y - NODE_HEIGHT * canvas.zoom / 2.0,
                    );

                    // Check if this is a branch fork connection
                    // Treat None as branch 0 (the default/root branch)
                    let is_branch_fork = if let Some(child_node) = tree.nodes.get(&child_id) {
                        let parent_branch = node.branch.unwrap_or(0);
                        let child_branch = child_node.branch.unwrap_or(0);
                        parent_branch != child_branch
                    } else {
                        false
                    };

                    // Branch fork connections are thicker and colored differently
                    let (stroke_width, stroke_color) = if is_branch_fork {
                        (3.5 * canvas.zoom, egui::Color32::from_rgb(120, 180, 100)) // Green, thicker
                    } else {
                        (2.0 * canvas.zoom, egui::Color32::from_gray(100)) // Default gray
                    };

                    // Draw curved bezier line
                    let control_y = (parent_bottom.y + child_top.y) / 2.0;
                    let control1 = egui::Pos2::new(parent_bottom.x, control_y);
                    let control2 = egui::Pos2::new(child_top.x, control_y);

                    painter.add(egui::Shape::CubicBezier(egui::epaint::CubicBezierShape {
                        points: [parent_bottom, control1, control2, child_top],
                        closed: false,
                        fill: egui::Color32::TRANSPARENT,
                        stroke: egui::Stroke::new(stroke_width, stroke_color).into(),
                    }));
                }
            }

            // Draw reference connections (dashed, different color)
            for &ref_id in &node.references {
                if let Some(&ref_world_pos) = canvas.node_positions.get(&ref_id) {
                    let ref_screen_pos = canvas.world_to_screen(ref_world_pos);

                    // Draw dashed line from this node to the referenced node
                    let from_pos = screen_pos;
                    let to_pos = ref_screen_pos;

                    // Draw as dashed line segments
                    let ref_color = egui::Color32::from_rgb(180, 120, 80); // Orange-ish for references
                    let dash_length = 8.0 * canvas.zoom;
                    let gap_length = 4.0 * canvas.zoom;

                    let direction = to_pos - from_pos;
                    let total_length = direction.length();
                    if total_length > 0.0 {
                        let unit = direction / total_length;
                        let mut current = 0.0;
                        let mut drawing = true;

                        while current < total_length {
                            let segment_length = if drawing { dash_length } else { gap_length };
                            let next = (current + segment_length).min(total_length);

                            if drawing {
                                let start = from_pos + unit * current;
                                let end = from_pos + unit * next;
                                painter.line_segment([start, end], egui::Stroke::new(1.5 * canvas.zoom, ref_color));
                            }

                            current = next;
                            drawing = !drawing;
                        }

                        // Draw small arrow at the end pointing to referenced node
                        let arrow_size = 6.0 * canvas.zoom;
                        let arrow_angle: f32 = 0.4; // radians
                        let cos_a = arrow_angle.cos();
                        let sin_a = arrow_angle.sin();
                        let arrow_dir = -unit;
                        let arrow_left = egui::vec2(
                            arrow_dir.x * cos_a - arrow_dir.y * sin_a,
                            arrow_dir.x * sin_a + arrow_dir.y * cos_a,
                        ) * arrow_size;
                        let arrow_right = egui::vec2(
                            arrow_dir.x * cos_a + arrow_dir.y * sin_a,
                            -arrow_dir.x * sin_a + arrow_dir.y * cos_a,
                        ) * arrow_size;

                        painter.line_segment([to_pos, to_pos + arrow_left], egui::Stroke::new(1.5 * canvas.zoom, ref_color));
                        painter.line_segment([to_pos, to_pos + arrow_right], egui::Stroke::new(1.5 * canvas.zoom, ref_color));
                    }
                }
            }
        }
    }
}

/// Truncate text to a maximum number of characters
fn truncate_text(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        text.to_string()
    } else {
        format!("{}...", &text.chars().take(max_chars).collect::<String>())
    }
}

/// Convert language identifier to file extension
fn language_to_extension(lang: &str) -> &'static str {
    match lang.to_lowercase().as_str() {
        "rust" | "rs" => "rs",
        "python" | "py" => "py",
        "javascript" | "js" => "js",
        "typescript" | "ts" => "ts",
        "java" => "java",
        "c" => "c",
        "cpp" | "c++" | "cxx" | "cc" => "cpp",
        "h" | "header" => "h",
        "hpp" => "hpp",
        "csharp" | "cs" | "c#" => "cs",
        "go" | "golang" => "go",
        "ruby" | "rb" => "rb",
        "shell" | "bash" | "sh" | "zsh" => "sh",
        "sql" => "sql",
        "html" => "html",
        "css" => "css",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "toml" => "toml",
        "markdown" | "md" => "md",
        "xml" => "xml",
        "swift" => "swift",
        "kotlin" | "kt" => "kt",
        "scala" => "scala",
        "php" => "php",
        "perl" | "pl" => "pl",
        "lua" => "lua",
        "r" => "r",
        "julia" | "jl" => "jl",
        "haskell" | "hs" => "hs",
        "elixir" | "ex" => "ex",
        "erlang" | "erl" => "erl",
        "clojure" | "clj" => "clj",
        "dockerfile" => "dockerfile",
        "makefile" | "make" => "makefile",
        _ => "txt",
    }
}

/// Code block extracted from AI response
#[derive(Debug, Clone)]
struct CodeBlock {
    language: String,
    content: String,
}

/// Extract fenced code blocks from text
/// Returns: Vec of (language, content)
fn extract_code_blocks(text: &str) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    let mut in_block = false;
    let mut current_lang = String::new();
    let mut current_content = String::new();

    for line in text.lines() {
        if !in_block && line.starts_with("```") {
            // Start of code block
            in_block = true;
            current_lang = line.trim_start_matches('`').trim().to_string();
            current_content.clear();
        } else if in_block && line.starts_with("```") {
            // End of code block
            in_block = false;
            if !current_content.is_empty() {
                blocks.push(CodeBlock {
                    language: current_lang.clone(),
                    content: current_content.trim_end().to_string(),
                });
            }
        } else if in_block {
            // Inside code block
            if !current_content.is_empty() {
                current_content.push('\n');
            }
            current_content.push_str(line);
        }
    }

    blocks
}

/// Generate a unique filename for an artifact
fn generate_artifact_filename(
    language: &str,
    existing_files: &HashSet<String>,
) -> String {
    let ext = language_to_extension(language);
    let base_name = if language.is_empty() { "code" } else { "code" };

    // Try simple names first
    let simple_name = format!("{}.{}", base_name, ext);
    if !existing_files.contains(&simple_name) {
        return simple_name;
    }

    // Add numbers until we find an unused name
    let mut counter = 1;
    loop {
        let name = format!("{}_{}.{}", base_name, counter, ext);
        if !existing_files.contains(&name) {
            return name;
        }
        counter += 1;
        if counter > 1000 {
            // Safety limit
            return format!("{}_{}.{}", base_name, Utc::now().timestamp(), ext);
        }
    }
}

/// Get the artifacts subfolder for a conversation
fn get_artifacts_subfolder(
    conversations_folder: &PathBuf,
    conversation_id: &str,
) -> PathBuf {
    conversations_folder.join(conversation_id).join("artifacts")
}

/// Save an artifact to disk
fn save_artifact(
    folder: &std::path::Path,
    filename: &str,
    content: &str,
) -> Result<PathBuf, String> {
    fs::create_dir_all(folder)
        .map_err(|e| format!("Failed to create artifacts folder: {}", e))?;

    let file_path = folder.join(filename);
    fs::write(&file_path, content)
        .map_err(|e| format!("Failed to write artifact '{}': {}", filename, e))?;

    Ok(file_path)
}

/// Extract and save all code blocks from a message as artifacts
fn extract_and_save_artifacts(
    text: &str,
    conversations_folder: &PathBuf,
    conversation_id: &str,
) -> Vec<String> {
    let blocks = extract_code_blocks(text);
    if blocks.is_empty() {
        return Vec::new();
    }

    let folder = get_artifacts_subfolder(conversations_folder, conversation_id);

    // Get existing files in the folder
    let existing_files: HashSet<String> = fs::read_dir(&folder)
        .ok()
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().into_string().ok())
                .collect()
        })
        .unwrap_or_default();

    let mut saved_files = Vec::new();
    let mut all_existing = existing_files;

    for block in blocks {
        let filename = generate_artifact_filename(&block.language, &all_existing);

        match save_artifact(&folder, &filename, &block.content) {
            Ok(path) => {
                println!("📄 Saved artifact: {:?}", path);
                saved_files.push(filename.clone());
                all_existing.insert(filename);
            }
            Err(e) => {
                eprintln!("⚠️ Failed to save artifact: {}", e);
            }
        }
    }

    saved_files
}

/// Get node style based on author and selection state
fn get_node_style(node: &ConversationNode, tree: &ConversationTree, is_selected: bool) -> (egui::Color32, egui::Stroke) {
    let bg_color = match &node.message.author {
        Author::Ai(model) => {
            let participant_id = Participant::ai_id(model);
            tree.get_participant(&participant_id)
                .map(|p| egui::Color32::from_rgb(
                    (p.color[0] as f32 * 0.4) as u8,
                    (p.color[1] as f32 * 0.4) as u8,
                    (p.color[2] as f32 * 0.5) as u8,
                ))
                .unwrap_or_else(|| egui::Color32::from_rgb(35, 45, 55))
        }
        Author::User => {
            tree.get_participant(&Participant::LOCAL_USER_ID.to_string())
                .map(|p| egui::Color32::from_rgb(
                    (p.color[0] as f32 * 0.3) as u8,
                    (p.color[1] as f32 * 0.3) as u8,
                    (p.color[2] as f32 * 0.35) as u8,
                ))
                .unwrap_or_else(|| egui::Color32::from_rgb(55, 45, 30))
        }
        Author::RemoteUser(_) => {
            // Green-ish for remote users
            egui::Color32::from_rgb(30, 50, 40)
        }
        Author::System => egui::Color32::from_rgb(40, 40, 50),
    };

    let stroke = if is_selected {
        egui::Stroke::new(3.0, egui::Color32::from_rgb(100, 200, 100))
    } else {
        match &node.message.author {
            // Local user gets a distinct warm border to be easily recognizable
            Author::User => egui::Stroke::new(2.0, egui::Color32::from_rgb(180, 140, 80)),
            _ => egui::Stroke::new(1.0, egui::Color32::from_gray(60)),
        }
    };

    (bg_color, stroke)
}

/// Draw a single node on the canvas
fn draw_node(
    ui: &mut egui::Ui,
    node_id: usize,
    world_pos: egui::Pos2,
    canvas: &CanvasState,
    tree: &ConversationTree,
    is_selected: bool,
    is_streaming: bool,
    node_clicked: &mut Option<usize>,
    node_to_delete: &mut Option<usize>,
    node_dragged: &mut Option<(usize, egui::Vec2)>,
    node_to_stop: &mut Option<usize>,
    node_to_branch: &mut Option<usize>,
    node_shift_clicked: &mut Option<usize>,
    author_label_clicked: &mut Option<String>, // Returns model name when AI author label clicked (persona)
    brief_button_clicked: &mut Option<String>, // Returns model name when AI brief button clicked
    auto_respond_toggled: &mut Option<String>, // Returns model name when AI auto-respond button clicked
    local_username: &str, // Username for local user display
) {
    let Some(node) = tree.nodes.get(&node_id) else { return };
    let painter = ui.painter();

    let screen_pos = canvas.world_to_screen(world_pos);
    let scaled_width = if is_selected { NODE_WIDTH * 1.5 } else { NODE_WIDTH } * canvas.zoom;

    // Use cached height from compute_node_heights (scales by zoom)
    let cached_height = get_node_height(canvas, node, node_id, is_selected);
    let scaled_height = cached_height * canvas.zoom;

    // For selected nodes, create galley for rendering (height already determined by cache)
    let text_galley = if is_selected {
        let available_width = scaled_width - 16.0 * canvas.zoom;
        let font_id = egui::FontId::proportional(13.0 * canvas.zoom);
        Some(ui.painter().layout(
            node.message.body.clone(),
            font_id,
            egui::Color32::WHITE,
            available_width,
        ))
    } else {
        None
    };

    // For selected nodes, anchor at top-center instead of center
    let node_rect = if is_selected {
        egui::Rect::from_min_size(
            egui::Pos2::new(screen_pos.x - scaled_width / 2.0, screen_pos.y - NODE_HEIGHT * canvas.zoom / 2.0),
            egui::Vec2::new(scaled_width, scaled_height),
        )
    } else {
        egui::Rect::from_center_size(
            screen_pos,
            egui::Vec2::new(scaled_width, scaled_height),
        )
    };

    // Skip if not visible
    let clip_rect = ui.clip_rect();
    if !node_rect.intersects(clip_rect) {
        return;
    }

    let (bg_color, stroke) = get_node_style(node, tree, is_selected);

    // Draw node background with rounded corners
    let rounding = 6.0 * canvas.zoom;
    painter.add(egui::Shape::Rect(egui::epaint::RectShape::new(
        node_rect,
        egui::CornerRadius::same(rounding as u8),
        bg_color,
        stroke,
        egui::epaint::StrokeKind::Outside,
    )));

    // Draw author label (clickable for AI nodes to edit persona)
    let (author_label, is_ai_node) = match &node.message.author {
        Author::User => (local_username.to_string(), false),
        Author::RemoteUser(name) => (name.clone(), false),
        Author::Ai(model) => (model.clone(), true),
        Author::System => ("System".to_string(), false),
    };
    let label_pos = egui::Pos2::new(
        node_rect.left() + 8.0 * canvas.zoom,
        node_rect.top() + 6.0 * canvas.zoom,
    );

    // Calculate approximate label width for button positioning
    let font_size = 10.0 * canvas.zoom;
    let label_width = author_label.len() as f32 * font_size * 0.6;

    // Track AI button positions for later interaction (after main node interaction)
    let button_size = font_size * 1.2;
    let mut persona_rect: Option<egui::Rect> = None;
    let mut brief_btn_rect: Option<egui::Rect> = None;
    let mut auto_respond_rect: Option<egui::Rect> = None;
    let mut indicator_rect: Option<egui::Rect> = None;

    // Get participant's auto_respond state for icon selection
    let participant_auto_respond = if let Author::Ai(model) = &node.message.author {
        let pid = Participant::ai_id(model);
        tree.get_participant(&pid)
            .map(|p| p.get_auto_respond())
            .unwrap_or(false)
    } else {
        false
    };

    // Draw author label and button icons for AI nodes (interactions registered later)
    if is_ai_node {
        // Draw author label (just text)
        painter.text(
            label_pos,
            egui::Align2::LEFT_TOP,
            &author_label,
            egui::FontId::proportional(font_size),
            egui::Color32::from_gray(150),
        );

        // Position for buttons after label
        let mut button_x = label_pos.x + label_width + 4.0 * canvas.zoom;

        // 📝 Persona button position
        let persona_pos = egui::Pos2::new(button_x, label_pos.y);
        persona_rect = Some(egui::Rect::from_min_size(
            persona_pos,
            egui::Vec2::new(button_size, button_size),
        ));
        painter.text(
            persona_pos,
            egui::Align2::LEFT_TOP,
            "📝",
            egui::FontId::proportional(font_size * 0.9),
            egui::Color32::from_gray(160),
        );
        button_x += button_size + 2.0 * canvas.zoom;

        // 💬 Brief button position
        let brief_btn_pos = egui::Pos2::new(button_x, label_pos.y);
        brief_btn_rect = Some(egui::Rect::from_min_size(
            brief_btn_pos,
            egui::Vec2::new(button_size, button_size),
        ));
        painter.text(
            brief_btn_pos,
            egui::Align2::LEFT_TOP,
            "💬",
            egui::FontId::proportional(font_size * 0.9),
            egui::Color32::from_gray(160),
        );
        button_x += button_size + 2.0 * canvas.zoom;

        // 🔄/⏸ Auto-respond toggle button
        let auto_respond_pos = egui::Pos2::new(button_x, label_pos.y);
        auto_respond_rect = Some(egui::Rect::from_min_size(
            auto_respond_pos,
            egui::Vec2::new(button_size, button_size),
        ));
        let auto_icon = if participant_auto_respond { "🔄" } else { "⏸" };
        let auto_color = if participant_auto_respond {
            egui::Color32::from_rgb(100, 200, 100) // Green when active
        } else {
            egui::Color32::from_gray(160)
        };
        painter.text(
            auto_respond_pos,
            egui::Align2::LEFT_TOP,
            auto_icon,
            egui::FontId::proportional(font_size * 0.9),
            auto_color,
        );
        button_x += button_size + 2.0 * canvas.zoom;

        // 📋 Brief indicator (if this node was created with a brief)
        if node.brief.is_some() {
            let indicator_pos = egui::Pos2::new(button_x, label_pos.y);
            indicator_rect = Some(egui::Rect::from_min_size(
                indicator_pos,
                egui::Vec2::new(button_size, button_size),
            ));
            painter.text(
                indicator_pos,
                egui::Align2::LEFT_TOP,
                "📋",
                egui::FontId::proportional(font_size * 0.9),
                egui::Color32::from_gray(180),
            );
        }
    } else {
        // Non-AI nodes: just draw the label
        painter.text(
            label_pos,
            egui::Align2::LEFT_TOP,
            &author_label,
            egui::FontId::proportional(font_size),
            egui::Color32::from_gray(150),
        );
    }

    // Draw text content
    let text_pos = egui::Pos2::new(
        node_rect.left() + 8.0 * canvas.zoom,
        node_rect.top() + 22.0 * canvas.zoom,
    );

    if let Some(galley) = text_galley {
        // For selected nodes, use the pre-computed galley (node sized to fit)
        painter.galley(text_pos, galley, egui::Color32::WHITE);
    } else {
        // For non-selected nodes, show truncated preview
        let preview = truncate_text(&node.message.body, 80);
        painter.text(
            text_pos,
            egui::Align2::LEFT_TOP,
            &preview,
            egui::FontId::proportional(12.0 * canvas.zoom),
            egui::Color32::WHITE,
        );
    }

    // Handle interactions
    let response = ui.interact(
        node_rect,
        ui.id().with("node").with(node_id),
        egui::Sense::click_and_drag(),
    );

    // Button positions (for excluding from main node click)
    let delete_button_pos = egui::Pos2::new(
        node_rect.max.x - 14.0 * canvas.zoom,
        node_rect.min.y + 14.0 * canvas.zoom,
    );
    let branch_button_pos = egui::Pos2::new(
        node_rect.min.x + 14.0 * canvas.zoom,
        node_rect.min.y + 14.0 * canvas.zoom,
    );
    let button_radius = 10.0 * canvas.zoom;

    // Check if click is on a button (to avoid triggering node selection)
    let click_pos = ui.input(|i| i.pointer.interact_pos());
    let click_on_button = click_pos.map(|pos| {
        pos.distance(delete_button_pos) <= button_radius ||
        pos.distance(branch_button_pos) <= button_radius ||
        persona_rect.map(|r| r.contains(pos)).unwrap_or(false) ||
        brief_btn_rect.map(|r| r.contains(pos)).unwrap_or(false) ||
        auto_respond_rect.map(|r| r.contains(pos)).unwrap_or(false)
    }).unwrap_or(false);

    // Check for any click (primary or with modifiers), but not on buttons
    let dominated_click = response.clicked_by(egui::PointerButton::Primary) && !click_on_button;
    let shift_held = ui.input(|i| i.modifiers.shift);

    if dominated_click {
        if shift_held {
            *node_shift_clicked = Some(node_id);
        } else {
            *node_clicked = Some(node_id);
        }
    }

    // Also check for secondary click (right-click or ctrl+click on macOS) as alternative for reference
    if response.secondary_clicked() && !click_on_button {
        *node_shift_clicked = Some(node_id);
    }

    if response.dragged() {
        *node_dragged = Some((node_id, response.drag_delta()));
    }

    // Draw delete and branch buttons on hover or when selected
    // Use latest_pos which works during both hover and click
    let mouse_pos = ui.input(|i| i.pointer.latest_pos());
    let mouse_in_node = mouse_pos.map(|p| node_rect.contains(p)).unwrap_or(false);
    if mouse_in_node || is_selected {
        let delete_button_pos = egui::Pos2::new(
            node_rect.max.x - 14.0 * canvas.zoom,
            node_rect.min.y + 14.0 * canvas.zoom,
        );
        let delete_button_rect = egui::Rect::from_center_size(
            delete_button_pos,
            egui::Vec2::splat(20.0 * canvas.zoom),
        );

        let delete_response = ui.interact(
            delete_button_rect,
            ui.id().with("delete").with(node_id),
            egui::Sense::click(),
        );

        let button_color = if delete_response.hovered() {
            egui::Color32::from_rgb(240, 100, 100)
        } else {
            egui::Color32::from_rgba_premultiplied(200, 80, 80, 180)
        };

        painter.circle_filled(delete_button_pos, 10.0 * canvas.zoom, button_color);
        painter.text(
            delete_button_pos,
            egui::Align2::CENTER_CENTER,
            "✕",
            egui::FontId::proportional(12.0 * canvas.zoom),
            egui::Color32::WHITE,
        );

        if delete_response.clicked() {
            *node_to_delete = Some(node_id);
        }

        // Draw branch '+' button on the left side
        let branch_button_pos = egui::Pos2::new(
            node_rect.min.x + 14.0 * canvas.zoom,
            node_rect.min.y + 14.0 * canvas.zoom,
        );
        let branch_button_rect = egui::Rect::from_center_size(
            branch_button_pos,
            egui::Vec2::splat(20.0 * canvas.zoom),
        );

        let branch_response = ui.interact(
            branch_button_rect,
            ui.id().with("branch").with(node_id),
            egui::Sense::click(),
        );

        let button_color = if branch_response.hovered() {
            egui::Color32::from_rgb(100, 180, 100)
        } else {
            egui::Color32::from_rgba_premultiplied(80, 140, 80, 180)
        };

        painter.circle_filled(branch_button_pos, 10.0 * canvas.zoom, button_color);
        painter.text(
            branch_button_pos,
            egui::Align2::CENTER_CENTER,
            "+",
            egui::FontId::proportional(14.0 * canvas.zoom),
            egui::Color32::WHITE,
        );

        // Check for click on branch button - use direct position check as backup
        let clicked_on_branch = branch_response.clicked() ||
            (ui.input(|i| i.pointer.primary_clicked()) &&
             ui.input(|i| i.pointer.interact_pos())
                .map(|p| p.distance(branch_button_pos) <= button_radius)
                .unwrap_or(false));

        if clicked_on_branch {
            *node_to_branch = Some(node_id);
        }
    }

    // Draw Stop button for streaming nodes
    if is_streaming {
        let stop_button_pos = egui::Pos2::new(
            node_rect.center().x,
            node_rect.max.y - 16.0 * canvas.zoom,
        );
        let stop_button_rect = egui::Rect::from_center_size(
            stop_button_pos,
            egui::Vec2::new(50.0 * canvas.zoom, 22.0 * canvas.zoom),
        );

        let stop_response = ui.interact(
            stop_button_rect,
            ui.id().with("stop").with(node_id),
            egui::Sense::click(),
        );

        let button_color = if stop_response.hovered() {
            egui::Color32::from_rgb(255, 120, 80)
        } else {
            egui::Color32::from_rgb(220, 100, 60)
        };

        painter.add(egui::Shape::Rect(egui::epaint::RectShape::new(
            stop_button_rect,
            egui::CornerRadius::same(4),
            button_color,
            egui::Stroke::NONE,
            egui::epaint::StrokeKind::Outside,
        )));
        painter.text(
            stop_button_pos,
            egui::Align2::CENTER_CENTER,
            "Stop",
            egui::FontId::proportional(11.0 * canvas.zoom),
            egui::Color32::WHITE,
        );

        if stop_response.clicked() {
            *node_to_stop = Some(node_id);
        }
    }

    // AI node buttons - registered AFTER main node interaction so they take priority
    if let Some(rect) = persona_rect {
        let persona_response = ui.interact(
            rect,
            ui.id().with("persona_btn").with(node_id),
            egui::Sense::click(),
        );
        if persona_response.clicked() {
            if let Author::Ai(model) = &node.message.author {
                *author_label_clicked = Some(model.clone());
            }
        }
        persona_response.on_hover_text("Edit persona");
    }

    if let Some(rect) = brief_btn_rect {
        let brief_response = ui.interact(
            rect,
            ui.id().with("brief_btn").with(node_id),
            egui::Sense::click(),
        );
        if brief_response.clicked() {
            if let Author::Ai(model) = &node.message.author {
                *brief_button_clicked = Some(model.clone());
            }
        }
        brief_response.on_hover_text("Add briefing for next response");
    }

    if let Some(rect) = auto_respond_rect {
        let auto_response = ui.interact(
            rect,
            ui.id().with("auto_respond_btn").with(node_id),
            egui::Sense::click(),
        );
        if auto_response.clicked() {
            if let Author::Ai(model) = &node.message.author {
                *auto_respond_toggled = Some(model.clone());
            }
        }
        let hover_text = if participant_auto_respond {
            "Disable auto-respond"
        } else {
            "Enable auto-respond"
        };
        auto_response.on_hover_text(hover_text);
    }

    if let Some(rect) = indicator_rect {
        let indicator_response = ui.interact(
            rect,
            ui.id().with("brief_indicator").with(node_id),
            egui::Sense::hover(),
        );
        if let Some(brief_text) = &node.brief {
            indicator_response.on_hover_text(format!("Brief: {}", brief_text));
        }
    }
}

/// Draw the input bubble at the pre-computed position (or override if dragged)
/// Returns drag delta if being dragged
fn draw_input_bubble(
    ui: &mut egui::Ui,
    canvas: &CanvasState,
    parent_expanded_height: f32,
    input: &mut String,
    send_requested: &mut bool,
    available_models: &[String],
    selected_participant: &mut Option<String>,
    is_new_branch: bool,
    // Persona editing state
    tree: &ConversationTree,
    editing_persona: &mut Option<ParticipantId>,
    persona_buffer: &mut String,
) -> Option<egui::Vec2> {
    let painter = ui.painter();

    // Use override position if set, otherwise use computed position
    let base_input_pos = canvas.input_position?;
    let input_world_pos = canvas.input_position_override.unwrap_or(base_input_pos);
    let parent_id = canvas.input_parent_id?;
    let parent_world_pos = *canvas.node_positions.get(&parent_id)?;

    let screen_pos = canvas.world_to_screen(input_world_pos);

    let input_width = NODE_WIDTH * canvas.zoom;
    // Increased height to accommodate participant dropdown
    let input_height = 90.0 * canvas.zoom;

    let input_rect = egui::Rect::from_center_size(
        screen_pos,
        egui::Vec2::new(input_width, input_height),
    );

    // Draw connection line from parent to input (curved bezier like other connections)
    let parent_screen = canvas.world_to_screen(parent_world_pos);
    // The parent is the selected node, so it's expanded - use pre-calculated height
    let parent_height = parent_expanded_height * canvas.zoom;
    // Selected nodes are anchored at top-center, not center
    let parent_bottom = egui::Pos2::new(
        parent_screen.x,
        parent_screen.y - NODE_HEIGHT * canvas.zoom / 2.0 + parent_height,
    );
    let input_top = egui::Pos2::new(
        screen_pos.x,
        screen_pos.y - input_height / 2.0,
    );

    let control_y = (parent_bottom.y + input_top.y) / 2.0;
    let control1 = egui::Pos2::new(parent_bottom.x, control_y);
    let control2 = egui::Pos2::new(input_top.x, control_y);

    // Border/connection color changes based on context
    let is_ai_participant = selected_participant.is_some();
    let (connection_color, connection_width) = if is_new_branch {
        // Green and thicker for new branch - matches branch fork styling
        (egui::Color32::from_rgb(120, 180, 100), 3.5 * canvas.zoom)
    } else if is_ai_participant {
        (egui::Color32::from_rgb(220, 130, 50), 2.0 * canvas.zoom) // Orange for AI participant
    } else {
        (egui::Color32::from_rgb(80, 120, 180), 2.0 * canvas.zoom) // Blue for user
    };

    // Border color for the input box (doesn't change for new branch)
    let border_color = if is_ai_participant {
        egui::Color32::from_rgb(220, 130, 50) // Orange for AI participant
    } else if is_new_branch {
        egui::Color32::from_rgb(120, 180, 100) // Green for new branch
    } else {
        egui::Color32::from_rgb(80, 120, 180) // Blue for user
    };

    painter.add(egui::Shape::CubicBezier(egui::epaint::CubicBezierShape {
        points: [parent_bottom, control1, control2, input_top],
        closed: false,
        fill: egui::Color32::TRANSPARENT,
        stroke: egui::Stroke::new(connection_width, connection_color).into(),
    }));

    // Draw input bubble background
    let rounding = 6.0 * canvas.zoom;
    painter.add(egui::Shape::Rect(egui::epaint::RectShape::new(
        input_rect,
        egui::CornerRadius::same(rounding as u8),
        egui::Color32::from_rgb(45, 45, 55),
        egui::Stroke::new(2.0, border_color),
        egui::epaint::StrokeKind::Outside,
    )));

    // Handle drag interaction on the bubble frame (not the text area)
    let drag_response = ui.interact(
        input_rect,
        ui.id().with("input_drag"),
        egui::Sense::click_and_drag(),
    );

    let drag_delta = if drag_response.dragged() {
        Some(drag_response.drag_delta())
    } else {
        None
    };

    // Embed participant selector and text edit using Area
    egui::Area::new(ui.id().with("input_bubble"))
        .fixed_pos(egui::Pos2::new(input_rect.left() + 8.0, input_rect.top() + 6.0))
        .show(ui.ctx(), |ui| {
            ui.set_max_width(input_width - 16.0);

            // Participant selector dropdown
            let current_label = selected_participant.as_deref().unwrap_or("You");
            egui::ComboBox::from_id_salt("participant_selector")
                .selected_text(current_label)
                .width(input_width - 20.0)
                .show_ui(ui, |ui| {
                    // "You" option (user)
                    if ui.selectable_label(selected_participant.is_none(), "You").clicked() {
                        *selected_participant = None;
                    }
                    ui.separator();
                    // AI models
                    for model in available_models {
                        let is_selected = selected_participant.as_ref() == Some(model);
                        if ui.selectable_label(is_selected, model).clicked() {
                            *selected_participant = Some(model.clone());
                        }
                    }
                });

            // Show Persona button when an AI is selected (briefing is typed directly in input)
            if is_ai_participant {
                ui.horizontal(|ui| {
                    if ui.small_button("📝 Persona").clicked() {
                        // Open persona editor for the selected AI
                        if let Some(model) = selected_participant.as_ref() {
                            let participant_id = Participant::ai_id(model);
                            // Load current persona into buffer
                            if let Some(participant) = tree.get_participant(&participant_id) {
                                *persona_buffer = participant.get_persona().unwrap_or("").to_string();
                            }
                            *editing_persona = Some(participant_id);
                        }
                    }
                });
            }

            ui.add_space(4.0);

            // Text input with context-aware hint
            let hint_text = if is_ai_participant {
                "Empty=continue, or type a briefing..."
            } else {
                "Type... (Cmd+Enter to send)"
            };

            let response = egui::TextEdit::multiline(input)
                .desired_width(input_width - 16.0)
                .desired_rows(2)
                .hint_text(hint_text)
                .show(ui);

            // Check for Cmd/Ctrl+Enter
            if response.response.has_focus() {
                let modifiers = ui.input(|i| i.modifiers);
                if ui.input(|i| i.key_pressed(egui::Key::Enter)) && (modifiers.command || modifiers.ctrl) {
                    *send_requested = true;
                }
            }
        });

    drag_delta
}

/// Draw input for a new chat (no existing tree)
fn draw_new_chat_input(
    ui: &mut egui::Ui,
    canvas_rect: egui::Rect,
    input: &mut String,
    send_requested: &mut bool,
) {
    let painter = ui.painter();

    // Center the input in the canvas
    let input_width = NODE_WIDTH;
    let input_height = 80.0;

    let screen_pos = egui::Pos2::new(
        canvas_rect.center().x,
        canvas_rect.center().y,
    );

    let input_rect = egui::Rect::from_center_size(
        screen_pos,
        egui::Vec2::new(input_width, input_height),
    );

    // Draw input bubble background
    painter.add(egui::Shape::Rect(egui::epaint::RectShape::new(
        input_rect,
        egui::CornerRadius::same(6),
        egui::Color32::from_rgb(45, 45, 55),
        egui::Stroke::new(2.0, egui::Color32::from_rgb(80, 120, 180)),
        egui::epaint::StrokeKind::Outside,
    )));

    // Draw prompt text above
    painter.text(
        egui::Pos2::new(screen_pos.x, input_rect.top() - 20.0),
        egui::Align2::CENTER_CENTER,
        "Start a new conversation",
        egui::FontId::proportional(14.0),
        egui::Color32::from_gray(180),
    );

    // Embed text edit using Area
    egui::Area::new(ui.id().with("new_chat_input"))
        .fixed_pos(egui::Pos2::new(input_rect.left() + 8.0, input_rect.top() + 8.0))
        .show(ui.ctx(), |ui| {
            ui.set_max_width(input_width - 16.0);
            let response = egui::TextEdit::multiline(input)
                .desired_width(input_width - 16.0)
                .desired_rows(3)
                .hint_text("Type your first message... (Cmd+Enter to send)")
                .show(ui);

            // Check for Cmd/Ctrl+Enter
            if response.response.has_focus() {
                let modifiers = ui.input(|i| i.modifiers);
                if ui.input(|i| i.key_pressed(egui::Key::Enter)) && (modifiers.command || modifiers.ctrl) {
                    *send_requested = true;
                }
            }
        });
}

/// Main canvas-based mindmap UI
fn canvas_mindmap_ui(
    mut egui_ctx: EguiContexts,
    mut chat: ResMut<ChatState>,
    mut canvas: ResMut<CanvasState>,
    config: Res<Config>,
    mut available_models: ResMut<AvailableModels>,
    mut keyboard_events: MessageReader<KeyboardInput>,
    keys: Res<ButtonInput<KeyCode>>,
    runtime: Res<TokioRuntime>,
    mut channel: ResMut<ReplyChannel>,
    mut network_state: ResMut<NetworkState>,
    network_channel: Option<ResMut<NetworkChannel>>,
) {
    let nav = read_nav_intent(&mut keyboard_events, &keys);

    let ctx = match egui_ctx.ctx_mut() {
        Ok(c) => c,
        Err(_) => return,
    };

    // Request continuous repaint when there's activity
    if !channel.active_streams.is_empty() || canvas.layout_dirty || !chat.pending_auto_responses.is_empty() {
        ctx.request_repaint();
    }

    // Determine which node should have the input (not a streaming node)
    let input_target = chat.tree.ai_response_target.filter(|&id| {
        // Don't show input on nodes that are currently receiving a stream
        !channel.active_streams.contains_key(&id)
    });

    // Recompute layout if dirty or if input target changed
    if canvas.layout_dirty || canvas.input_parent_id != input_target {
        compute_tree_layout(&chat.tree, &mut canvas, input_target);
    }

    let mut send_requested = nav.send_requested;

    // Artifacts side panel (shown when toggled)
    if canvas.artifacts_panel_open {
        egui::SidePanel::right("artifacts_panel")
            .min_width(300.0)
            .max_width(500.0)
            .show(ctx, |ui| {
                ui.heading("Artifacts");
                ui.separator();

                // Show conversation folder
                if let Some(conv_id) = &chat.tree.conversation_id {
                    let folder_path = get_artifacts_subfolder(&config.conversations_folder, conv_id);
                    ui.horizontal(|ui| {
                        ui.label("Folder:");
                        if ui.link(folder_path.display().to_string()).clicked() {
                            // Open folder in system file explorer
                            #[cfg(target_os = "macos")]
                            let _ = std::process::Command::new("open").arg(&folder_path).spawn();
                            #[cfg(target_os = "windows")]
                            let _ = std::process::Command::new("explorer").arg(&folder_path).spawn();
                            #[cfg(target_os = "linux")]
                            let _ = std::process::Command::new("xdg-open").arg(&folder_path).spawn();
                        }
                    });
                    ui.separator();
                }

                // Collect all artifacts from all nodes
                let mut all_artifacts: Vec<(usize, String)> = Vec::new();
                for (node_id, node) in &chat.tree.nodes {
                    for artifact in &node.artifacts {
                        all_artifacts.push((*node_id, artifact.clone()));
                    }
                }

                if all_artifacts.is_empty() {
                    ui.label("No artifacts yet.");
                    ui.label("Code blocks from AI responses will appear here.");
                } else {
                    // Show artifact list
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        for (node_id, filename) in &all_artifacts {
                            ui.horizontal(|ui| {
                                // File type indicator based on extension
                                let icon = if filename.ends_with(".rs") { "📄 rs" }
                                    else if filename.ends_with(".py") { "📄 py" }
                                    else if filename.ends_with(".js") { "📄 js" }
                                    else if filename.ends_with(".ts") { "📄 ts" }
                                    else if filename.ends_with(".c") { "📄 c" }
                                    else if filename.ends_with(".cpp") || filename.ends_with(".cc") || filename.ends_with(".cxx") { "📄 cpp" }
                                    else if filename.ends_with(".h") || filename.ends_with(".hpp") { "📄 h" }
                                    else if filename.ends_with(".cs") { "📄 cs" }
                                    else if filename.ends_with(".html") { "📄 html" }
                                    else if filename.ends_with(".css") { "📄 css" }
                                    else if filename.ends_with(".json") { "📄 json" }
                                    else if filename.ends_with(".yaml") || filename.ends_with(".yml") { "📄 yaml" }
                                    else if filename.ends_with(".toml") { "📄 toml" }
                                    else if filename.ends_with(".sh") { "📄 sh" }
                                    else if filename.ends_with(".md") { "📄 md" }
                                    else { "📄" };

                                ui.label(icon);

                                if ui.link(filename).clicked() {
                                    // Load artifact content for viewing
                                    if let Some(conv_id) = &chat.tree.conversation_id {
                                        let file_path = get_artifacts_subfolder(&config.conversations_folder, conv_id).join(filename);
                                        if let Ok(content) = fs::read_to_string(&file_path) {
                                            canvas.viewing_artifact = Some((filename.clone(), content));
                                        }
                                    }
                                }

                                ui.label(format!("(node {})", node_id));
                            });
                        }
                    });
                }

                // Show artifact content viewer if an artifact is selected
                let mut close_viewer = false;
                if let Some((filename, content)) = canvas.viewing_artifact.clone() {
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.heading(&filename);
                        if ui.button("✕").clicked() {
                            close_viewer = true;
                        }
                    });
                    ui.separator();

                    egui::ScrollArea::vertical()
                        .max_height(300.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut content.as_str())
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .interactive(false)
                            );
                        });
                }
                if close_viewer {
                    canvas.viewing_artifact = None;
                }
            });
    }

    egui::CentralPanel::default().show(ctx, |ui| {
        // Top bar with controls
        ui.horizontal(|ui| {
            egui::ComboBox::from_label("")
                .selected_text(&available_models.current_model)
                .show_ui(ui, |ui| {
                    for model in &available_models.models.clone() {
                        ui.selectable_value(&mut available_models.current_model, model.clone(), model);
                    }
                });

            // Show Stop button if any streams are active; stop all streams when clicked
            if !channel.active_streams.is_empty() && ui.button("⏹ Stop All").clicked() {
                // Abort all active streams
                for (ai_node_id, stream) in channel.active_streams.drain() {
                    stream.task_handle.abort();
                    chat.stop_stream(Some(ai_node_id));
                }
            }

            if ui.button("💾 Save").clicked() {
                match save_conversation(&chat.tree, &config.conversations_folder) {
                    Ok((json_path, md_path)) => {
                        println!("Saved to:\n  JSON: {:?}\n  Markdown: {:?}", json_path, md_path);
                    }
                    Err(e) => {
                        eprintln!("Failed to save: {}", e);
                    }
                }
            }

            ui.label(format!("Zoom: {:.0}%", canvas.zoom * 100.0));

            if ui.button("🔄 Reset").clicked() {
                canvas.zoom = 1.0;
                canvas.needs_initial_center = true; // Will center after canvas_rect is computed
            }

            // Artifacts panel toggle
            let button_text = if canvas.artifacts_panel_open { "📁 Hide" } else { "📁 Artifacts" };
            if ui.button(button_text).clicked() {
                canvas.artifacts_panel_open = !canvas.artifacts_panel_open;
                if !canvas.artifacts_panel_open {
                    canvas.viewing_artifact = None;
                }
            }

            ui.separator();

            // Network connection status / connect button
            if let Some(server) = &network_state.connected_to {
                // Show connected status
                ui.colored_label(egui::Color32::from_rgb(100, 200, 100), format!("🟢 {}", server));
                // Disconnect button
                if ui.button("🔌 Disconnect").clicked() {
                    chat.pending_disconnect = true;
                }
            } else {
                if ui.button("🔗 Connect").clicked() {
                    // Prefill name buffer with config username
                    if chat.connect_name_buffer.is_empty() {
                        chat.connect_name_buffer = config.username.clone();
                    }
                    chat.show_connect_dialog = true;
                }
            }
        });

        // Branch tabs UI
        ui.horizontal(|ui| {
            ui.label("Branches:");

            let mut branch_to_activate: Option<BranchId> = None;

            // Collect branch IDs and sort them
            let mut branch_ids: Vec<_> = chat.tree.branches.keys().cloned().collect();
            branch_ids.sort();

            for branch_id in branch_ids {
                let is_active = chat.tree.active_branch == Some(branch_id);
                let branch_label = chat.tree.get_branch_label(branch_id);

                let button = if is_active {
                    egui::Button::new(egui::RichText::new(&branch_label).strong())
                        .fill(egui::Color32::from_rgb(80, 120, 80))
                        .stroke(egui::Stroke::new(2.0, egui::Color32::from_rgb(120, 180, 120)))
                } else {
                    egui::Button::new(&branch_label)
                        .fill(egui::Color32::from_rgb(50, 60, 50))
                };

                if ui.add(button).clicked() && !is_active {
                    branch_to_activate = Some(branch_id);
                }
            }

            // Add fork button to create new branch from current node
            if ui.button("🔀").on_hover_text("Fork new branch from current node").clicked() {
                if let Some(current_node) = chat.tree.ai_response_target.or(chat.tree.view_path.last().copied()) {
                    let new_branch_id = chat.tree.fork_branch(current_node, None);
                    chat.tree.set_active_branch(new_branch_id);
                    // Set selection to the fork node and recompute layout
                    chat.tree.ai_response_target = Some(current_node);
                    chat.tree.view_position = Some(current_node);
                    canvas.input_position_override = None;
                    compute_tree_layout(&chat.tree, &mut canvas, Some(current_node));
                    ui.ctx().request_repaint();
                }
            }

            if let Some(id) = branch_to_activate {
                chat.tree.set_active_branch(id);
                // Optionally navigate to the branch's fork point
                if let Some(branch) = chat.tree.get_branch(id) {
                    if let Some(fork_node) = branch.fork_node {
                        chat.tree.view_path = chat.tree.get_path_ids_to(Some(fork_node));
                        chat.tree.view_position = Some(fork_node);
                        canvas.needs_initial_center = true;
                    }
                }
            }
        });

        // Participants UI for active branch
        let mut participant_to_remove: Option<ParticipantId> = None;
        let mut model_to_add: Option<String> = None;
        let is_online = network_channel.is_some();

        ui.horizontal(|ui| {
            ui.label("Participants:");

            // Collect local AI participants from branch
            let mut local_ai_models: Vec<(ParticipantId, String, String, bool, [u8; 3])> = Vec::new(); // (id, display_name, persona, auto_respond, color)

            if let Some(branch_id) = chat.tree.active_branch {
                if let Some(branch) = chat.tree.get_branch(branch_id) {
                    for participant_id in &branch.participants {
                        if let Some(participant) = chat.tree.get_participant(participant_id) {
                            if let ParticipantKind::AI { .. } = &participant.kind {
                                local_ai_models.push((
                                    participant_id.clone(),
                                    participant.display_name.clone(),
                                    participant.get_persona().unwrap_or("").to_string(),
                                    participant.get_auto_respond(),
                                    participant.color,
                                ));
                            }
                        }
                    }
                }
            }

            // Track auto-respond changes to apply after the loop
            let mut auto_respond_changes: Vec<(ParticipantId, bool)> = Vec::new();

            // Display local AI models as individual chips with full controls
            for (pid, display_name, current_persona, current_auto_respond, color) in &local_ai_models {
                let chip_color = egui::Color32::from_rgb(color[0], color[1], color[2]);
                let pid_clone = pid.clone();
                let pid_clone2 = pid.clone();
                let pid_clone3 = pid.clone();
                let pid_clone4 = pid.clone();
                let current_persona_clone = current_persona.clone();

                egui::Frame::new()
                    .fill(chip_color)
                    .inner_margin(egui::vec2(4.0, 2.0))
                    .corner_radius(4.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            // Auto-respond checkbox
                            let mut auto_respond = *current_auto_respond;
                            if ui.checkbox(&mut auto_respond, "")
                                .on_hover_text("Auto-respond to messages")
                                .changed()
                            {
                                auto_respond_changes.push((pid_clone4.clone(), auto_respond));
                            }

                            // Model name label
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(display_name)
                                        .small()
                                        .color(egui::Color32::WHITE)
                                )
                                .wrap_mode(egui::TextWrapMode::Extend)
                            );

                            // Persona button
                            if ui.small_button("📝")
                                .on_hover_text("Edit persona")
                                .clicked()
                            {
                                chat.persona_edit_buffer = current_persona_clone.clone();
                                chat.editing_persona = Some(pid_clone.clone());
                            }

                            // Brief button
                            if ui.small_button("💬")
                                .on_hover_text("Add briefing for next response")
                                .clicked()
                            {
                                // Load existing brief into buffer if any
                                if let Some(existing_brief) = chat.pending_briefs.get(&pid_clone2) {
                                    chat.brief_edit_buffer = existing_brief.clone();
                                } else {
                                    chat.brief_edit_buffer.clear();
                                }
                                chat.editing_brief = true;
                                chat.editing_brief_for = Some(pid_clone2.clone());
                            }

                            // Remove button
                            if ui.small_button("×")
                                .on_hover_text("Remove from branch")
                                .clicked()
                            {
                                participant_to_remove = Some(pid_clone3.clone());
                            }
                        });
                    });
                ui.add_space(4.0);
            }

            // Apply auto-respond changes after the loop
            for (pid, new_value) in auto_respond_changes {
                if let Some(participant) = chat.tree.get_participant_mut(&pid) {
                    participant.set_auto_respond(new_value);
                }
            }

            // Show auto-add indicator when offline with no AI participants
            if local_ai_models.is_empty() && !is_online {
                let auto_model = &available_models.current_model;
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("🤖 {} (auto)", auto_model))
                            .small()
                            .italics()
                            .color(egui::Color32::GRAY)
                    )
                ).on_hover_text("This AI will respond automatically when you send a message");
            }

            // Display remote users with their AI models in a dropdown
            for (user_id, display_name) in network_state.remote_users.clone() {
                if !network_state.online_users.contains(&user_id) {
                    continue; // Skip offline users
                }

                let ai_models = network_state.remote_user_ai_models
                    .get(&user_id)
                    .cloned()
                    .unwrap_or_default();

                let chip_color = egui::Color32::from_rgb(100, 180, 100); // Green for remote users

                if ai_models.is_empty() {
                    // No AI models - just show the user name
                    egui::Frame::new()
                        .fill(chip_color)
                        .inner_margin(egui::vec2(4.0, 2.0))
                        .corner_radius(4.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&display_name)
                                        .small()
                                        .color(egui::Color32::WHITE)
                                )
                                .wrap_mode(egui::TextWrapMode::Extend)
                            );
                        })
                        .response
                        .on_hover_text(format!("Remote user: {}", display_name));
                } else {
                    // Has AI models - show dropdown
                    let label = format!("{} ({})", display_name, ai_models.len());
                    egui::ComboBox::from_id_salt(format!("remote_user_{}", user_id))
                        .selected_text(egui::RichText::new(label).small().color(chip_color))
                        .show_ui(ui, |ui| {
                            ui.set_min_width(150.0);
                            ui.label(format!("{}'s AI models:", display_name));
                            ui.separator();
                            for model in &ai_models {
                                ui.label(format!("🤖 {}", model));
                            }
                        });
                }
                ui.add_space(4.0);
            }

            // Add AI participant dropdown
            egui::ComboBox::from_id_salt("add_participant")
                .selected_text("+")
                .width(40.0)
                .show_ui(ui, |ui| {
                    ui.set_min_width(200.0);
                    // Get current branch participants to filter out already added models
                    let current_participants: std::collections::HashSet<String> =
                        if let Some(branch_id) = chat.tree.active_branch {
                            chat.tree.get_branch(branch_id)
                                .map(|b| b.participants.iter().cloned().collect())
                                .unwrap_or_default()
                        } else {
                            std::collections::HashSet::new()
                        };

                    // Check for shift key to open persona popup
                    let shift_held = ui.input(|i| i.modifiers.shift);

                    for model in &available_models.models {
                        let ai_id = Participant::ai_id(model);
                        if !current_participants.contains(&ai_id) {
                            let label = if shift_held {
                                format!("{} (+ persona)", model)
                            } else {
                                model.clone()
                            };
                            if ui.selectable_label(false, label).clicked() {
                                if shift_held {
                                    // Shift+click: show persona popup first
                                    chat.pending_ai_add = Some(model.clone());
                                    chat.persona_edit_buffer.clear();
                                } else {
                                    // Normal click: add immediately with default persona
                                    model_to_add = Some(model.clone());
                                }
                            }
                        }
                    }
                });
        });

        // Apply participant changes
        if let Some(pid) = participant_to_remove {
            if let Some(branch_id) = chat.tree.active_branch {
                if let Some(branch) = chat.tree.get_branch_mut(branch_id) {
                    branch.participants.retain(|p| p != &pid);
                }
            }
        }

        if let Some(model) = model_to_add {
            let ai_id = Participant::ai_id(&model);
            chat.tree.ensure_participant(Participant::ai(&model));
            if let Some(branch_id) = chat.tree.active_branch {
                if let Some(branch) = chat.tree.get_branch_mut(branch_id) {
                    if !branch.participants.contains(&ai_id) {
                        branch.participants.push(ai_id);
                    }
                }
            }

            // Announce to network if connected
            if let Some(ref net_channel) = network_channel {
                let _ = net_channel.outgoing_tx.send(NetworkMessage::ParticipantAdded {
                    user_id: network_state.local_user_id.clone(),
                    display_name: network_state.local_display_name.clone(),
                    ai_model: model,
                });
            }
        }

        ui.separator();

        // Canvas area
        let canvas_rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(canvas_rect, egui::Sense::click_and_drag());

        // Do initial centering on selected node when we have screen size and positions
        // (must be after top bar so canvas_rect is correct)
        // Also wait for canvas_rect to have valid dimensions (not the default huge size on first frame)
        if canvas.needs_initial_center {
            let canvas_size_valid = canvas_rect.width() < 2000.0 && canvas_rect.height() < 2000.0;
            if !canvas.node_positions.is_empty() && canvas_size_valid {
                let target_id = chat.tree.ai_response_target.or(chat.tree.root);
                if let Some(id) = target_id {
                    if let Some(&pos) = canvas.node_positions.get(&id) {
                        // Get node height to center on the middle of the node
                        let node_height = chat.tree.nodes.get(&id)
                            .map(|n| calculate_node_height(n, chat.tree.ai_response_target == Some(id)))
                            .unwrap_or(NODE_HEIGHT);

                        // Center on middle of node, not top
                        let center_pos = egui::Pos2::new(pos.x, pos.y + node_height / 2.0);

                        // If node is very tall, zoom out to fit it
                        let available_height = canvas_rect.height() * 0.8; // Leave some margin
                        if node_height > available_height {
                            canvas.zoom = available_height / node_height;
                        }

                        canvas.center_on(center_pos, canvas_rect.center());
                    }
                }
                canvas.needs_initial_center = false;
            }
            // If positions empty or canvas not ready, keep needs_initial_center true for next frame
        }

        // Handle pan (drag on empty space, not on nodes or input)
        if response.dragged() && canvas.dragging_node.is_none() && !canvas.dragging_input {
            canvas.pan_offset += response.drag_delta();
        }

        // Handle zoom (scroll wheel)
        let scroll_delta = ui.input(|i| i.raw_scroll_delta.y);
        if scroll_delta != 0.0 {
            let zoom_factor = 1.0 + scroll_delta * 0.002;
            if let Some(pointer_pos) = ui.input(|i| i.pointer.hover_pos()) {
                canvas.zoom_at(pointer_pos, zoom_factor);
            }
        }

        // Draw all nodes and collect interactions
        let mut node_clicked: Option<usize> = None;
        let mut node_to_delete: Option<usize> = None;
        let mut node_dragged: Option<(usize, egui::Vec2)> = None;

        // Collect positions to iterate (avoid borrow issues)
        let positions: Vec<(usize, egui::Pos2)> = canvas.node_positions.iter()
            .map(|(&id, &pos)| (id, pos))
            .collect();

        // Compute actual node heights using galleys (single source of truth)
        compute_node_heights(ui, &chat.tree, &mut canvas, chat.tree.ai_response_target);

        // Correct input position based on accurate heights (layout used estimates)
        correct_input_position(&mut canvas, chat.tree.ai_response_target);

        // Draw connections first (behind nodes)
        {
            let painter = ui.painter();
            draw_connections(painter, &chat.tree, &canvas, chat.tree.ai_response_target);

            // Draw pending reference connectors (from input bubble to referenced nodes)
            if !chat.pending_references.is_empty() {
                let input_world_pos = canvas.input_position_override
                    .or(canvas.input_position)
                    .unwrap_or(egui::Pos2::ZERO);
                let from_screen = canvas.world_to_screen(input_world_pos);

                let ref_color = egui::Color32::from_rgb(180, 120, 80);
                let dash_length = 8.0 * canvas.zoom;
                let gap_length = 4.0 * canvas.zoom;

                for &ref_id in &chat.pending_references {
                    if let Some(&ref_world_pos) = canvas.node_positions.get(&ref_id) {
                        let to_screen = canvas.world_to_screen(ref_world_pos);

                        // Draw dashed line
                        let direction = to_screen - from_screen;
                        let total_length = direction.length();
                        if total_length > 0.0 {
                            let unit = direction / total_length;
                            let mut current = 0.0;
                            let mut drawing = true;

                            while current < total_length {
                                let segment_length = if drawing { dash_length } else { gap_length };
                                let next = (current + segment_length).min(total_length);

                                if drawing {
                                    let start = from_screen + unit * current;
                                    let end = from_screen + unit * next;
                                    painter.line_segment([start, end], egui::Stroke::new(2.0 * canvas.zoom, ref_color));
                                }

                                current = next;
                                drawing = !drawing;
                            }

                            // Draw arrow at the referenced node end
                            let arrow_size = 8.0 * canvas.zoom;
                            let arrow_angle: f32 = 0.4;
                            let cos_a = arrow_angle.cos();
                            let sin_a = arrow_angle.sin();
                            let arrow_dir = -unit;
                            let arrow_left = egui::vec2(
                                arrow_dir.x * cos_a - arrow_dir.y * sin_a,
                                arrow_dir.x * sin_a + arrow_dir.y * cos_a,
                            ) * arrow_size;
                            let arrow_right = egui::vec2(
                                arrow_dir.x * cos_a + arrow_dir.y * sin_a,
                                -arrow_dir.x * sin_a + arrow_dir.y * cos_a,
                            ) * arrow_size;

                            painter.line_segment([to_screen, to_screen + arrow_left], egui::Stroke::new(2.0 * canvas.zoom, ref_color));
                            painter.line_segment([to_screen, to_screen + arrow_right], egui::Stroke::new(2.0 * canvas.zoom, ref_color));
                        }
                    }
                }
            }
        }

        // Draw nodes and handle interactions
        let mut node_to_stop: Option<usize> = None;
        let mut node_to_branch: Option<usize> = None;
        let mut node_shift_clicked: Option<usize> = None;
        let mut author_label_clicked: Option<String> = None;
        let mut brief_button_clicked: Option<String> = None;
        let mut auto_respond_toggled: Option<String> = None;
        for (node_id, world_pos) in &positions {
            let is_selected = chat.tree.ai_response_target == Some(*node_id);
            let is_streaming = channel.active_streams.contains_key(node_id);
            draw_node(
                ui,
                *node_id,
                *world_pos,
                &canvas,
                &chat.tree,
                is_selected,
                is_streaming,
                &mut node_clicked,
                &mut node_to_delete,
                &mut node_dragged,
                &mut node_to_stop,
                &mut node_to_branch,
                &mut node_shift_clicked,
                &mut author_label_clicked,
                &mut brief_button_clicked,
                &mut auto_respond_toggled,
                // Use connected display name if online, otherwise config username
                if network_state.connected_to.is_some() { &network_state.local_display_name } else { &config.username },
            );
        }

        // Handle author label click - open persona editor for AI participant
        if let Some(model) = author_label_clicked {
            let participant_id = Participant::ai_id(&model);
            // Load current persona into buffer
            if let Some(participant) = chat.tree.get_participant(&participant_id) {
                chat.persona_edit_buffer = participant.get_persona().unwrap_or("").to_string();
            }
            chat.editing_persona = Some(participant_id);
        }

        // Handle brief button click - open brief editor for AI participant
        if let Some(model) = brief_button_clicked {
            let participant_id = Participant::ai_id(&model);
            // Load existing pending brief if any
            if let Some(existing_brief) = chat.pending_briefs.get(&participant_id) {
                chat.brief_edit_buffer = existing_brief.clone();
            } else {
                chat.brief_edit_buffer.clear();
            }
            chat.editing_brief = true;
            chat.editing_brief_for = Some(participant_id);
        }

        // Handle auto-respond toggle from AI bubble button
        if let Some(model) = auto_respond_toggled {
            let participant_id = Participant::ai_id(&model);
            if let Some(participant) = chat.tree.get_participant_mut(&participant_id) {
                let current = participant.get_auto_respond();
                participant.set_auto_respond(!current);
            }
        }

        // Handle stop request for a specific streaming node
        if let Some(ai_node_id) = node_to_stop {
            if let Some(stream) = channel.active_streams.remove(&ai_node_id) {
                stream.task_handle.abort();
                chat.stop_stream(Some(ai_node_id));
            }
            canvas.layout_dirty = true;
        }

        // Handle node click - set as selection (triggers layout recompute for input placement)
        if let Some(clicked_id) = node_clicked {
            chat.tree.ai_response_target = Some(clicked_id);
            chat.tree.view_position = Some(clicked_id);
            chat.tree.view_path = chat.tree.get_path_ids_to(Some(clicked_id));
            // Clear input position override when selection changes
            canvas.input_position_override = None;
            // Recompute layout immediately to show input in correct position
            // Don't show input on nodes that are currently streaming
            let new_input_target = Some(clicked_id).filter(|&id| {
                !channel.active_streams.contains_key(&id)
            });
            compute_tree_layout(&chat.tree, &mut canvas, new_input_target);
            ui.ctx().request_repaint();
        }

        // Handle branch creation request
        if let Some(fork_node_id) = node_to_branch {
            let new_branch_id = chat.tree.fork_branch(fork_node_id, None);
            chat.tree.set_active_branch(new_branch_id);
            // Set selection to the fork node so user can start typing in new branch
            chat.tree.ai_response_target = Some(fork_node_id);
            chat.tree.view_position = Some(fork_node_id);
            canvas.input_position_override = None;
            compute_tree_layout(&chat.tree, &mut canvas, Some(fork_node_id));
            ui.ctx().request_repaint();
        }

        // Handle shift+click for toggling reference
        if let Some(ref_node_id) = node_shift_clicked {
            // Toggle: remove if present, add if not
            if let Some(pos) = chat.pending_references.iter().position(|&id| id == ref_node_id) {
                chat.pending_references.remove(pos);
            } else {
                chat.pending_references.push(ref_node_id);
            }
            ui.ctx().request_repaint();
        }

        // Draw input bubble if layout computed a position for it
        // Or show a centered input if there's no tree yet (new chat)
        let mut input_drag_delta: Option<egui::Vec2> = None;
        if canvas.input_position.is_some() {
            // Use cached height from compute_node_heights (parent is always selected)
            let parent_height = canvas.input_parent_id
                .and_then(|id| canvas.node_heights.get(&id).copied())
                .unwrap_or(NODE_HEIGHT);

            // Check if this input is for a new branch (visual feedback for "+" button)
            let is_new_branch = if let (Some(parent_id), Some(active_branch)) = (canvas.input_parent_id, chat.tree.active_branch) {
                if let Some(node) = chat.tree.nodes.get(&parent_id) {
                    // New branch if the parent node is in a different branch than active
                    let node_branch = node.branch.unwrap_or(0);
                    node_branch != active_branch
                } else {
                    false
                }
            } else {
                false
            };

            // Destructure to allow borrowing multiple fields mutably
            let ChatState {
                input,
                input_participant,
                pending_references,
                editing_persona,
                persona_edit_buffer,
                tree,
                ..
            } = &mut *chat;
            input_drag_delta = draw_input_bubble(
                ui,
                &canvas,
                parent_height,
                input,
                &mut send_requested,
                &available_models.models,
                input_participant,
                is_new_branch,
                tree,
                editing_persona,
                persona_edit_buffer,
            );

            // Draw pending references indicator
            if !pending_references.is_empty() {
                let input_world_pos = canvas.input_position_override
                    .or(canvas.input_position)
                    .unwrap_or(egui::Pos2::ZERO);
                let input_screen_pos = canvas.world_to_screen(input_world_pos);
                let indicator_pos = egui::Pos2::new(
                    input_screen_pos.x - 120.0 * canvas.zoom,
                    input_screen_pos.y - 20.0 * canvas.zoom,
                );

                let painter = ui.painter();
                let ref_count = pending_references.len();
                let text = format!("📎 {} ref{}", ref_count, if ref_count > 1 { "s" } else { "" });

                // Draw background pill
                let text_galley = painter.layout_no_wrap(
                    text.clone(),
                    egui::FontId::proportional(11.0 * canvas.zoom),
                    egui::Color32::WHITE,
                );
                let pill_rect = egui::Rect::from_center_size(
                    indicator_pos,
                    text_galley.size() + egui::vec2(12.0 * canvas.zoom, 6.0 * canvas.zoom),
                );
                painter.rect_filled(pill_rect, 8.0, egui::Color32::from_rgb(180, 120, 80));
                painter.text(
                    indicator_pos,
                    egui::Align2::CENTER_CENTER,
                    &text,
                    egui::FontId::proportional(11.0 * canvas.zoom),
                    egui::Color32::WHITE,
                );

                // Make it clickable to clear references
                let response = ui.interact(
                    pill_rect,
                    ui.id().with("pending_refs"),
                    egui::Sense::click(),
                );
                if response.clicked() {
                    pending_references.clear();
                }
                if response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
            }
        } else if chat.tree.root.is_none() {
            // New chat - show centered input bubble
            draw_new_chat_input(
                ui,
                canvas_rect,
                &mut chat.input,
                &mut send_requested,
            );
        }

        // Handle input bubble drag
        if let Some(delta) = input_drag_delta {
            canvas.dragging_input = true;
            let world_delta = egui::Vec2::new(
                delta.x / canvas.zoom,
                delta.y / canvas.zoom,
            );

            // Get current position (override or computed)
            let current_pos = canvas.input_position_override
                .or(canvas.input_position)
                .unwrap_or(egui::Pos2::ZERO);

            canvas.input_position_override = Some(current_pos + world_delta);
        } else {
            canvas.dragging_input = false;
        }

        // Handle node drag
        if let Some((dragged_id, delta)) = node_dragged {
            canvas.dragging_node = Some(dragged_id);
            let world_delta = egui::Vec2::new(
                delta.x / canvas.zoom,
                delta.y / canvas.zoom,
            );

            if let Some(pos) = canvas.node_positions.get_mut(&dragged_id) {
                *pos = *pos + world_delta;

                // Store the override in the tree
                if let Some(node) = chat.tree.nodes.get_mut(&dragged_id) {
                    node.position_override = Some((pos.x, pos.y));
                }
            }
        } else {
            canvas.dragging_node = None;
        }

        // Handle node deletion
        if let Some(delete_id) = node_to_delete {
            // Create backup before deleting
            let _ = save_conversation(&chat.tree, &config.conversations_folder);

            if let Some(node) = chat.tree.nodes.get(&delete_id) {
                if let Some(parent_id) = node.parent {
                    // Remove from parent's children
                    if let Some(parent_node) = chat.tree.nodes.get_mut(&parent_id) {
                        parent_node.children.retain(|&id| id != delete_id);
                    }

                    // Collect descendants to delete
                    fn collect_descendants(tree: &ConversationTree, node_id: usize, descendants: &mut Vec<usize>) {
                        descendants.push(node_id);
                        if let Some(node) = tree.nodes.get(&node_id) {
                            for &child_id in &node.children {
                                collect_descendants(tree, child_id, descendants);
                            }
                        }
                    }

                    let mut to_remove = Vec::new();
                    collect_descendants(&chat.tree, delete_id, &mut to_remove);

                    let deleted_set: HashSet<usize> = to_remove.iter().copied().collect();

                    for id in &to_remove {
                        chat.tree.nodes.remove(id);
                        canvas.node_positions.remove(id);
                    }

                    chat.tree.repair_after_deletions(&deleted_set, Some(parent_id));
                    canvas.layout_dirty = true;
                } else {
                    // Deleting root - clear everything
                    chat.tree.nodes.clear();
                    chat.tree.root = None;
                    chat.tree.ai_response_target = None;
                    chat.tree.view_position = None;
                    chat.tree.view_path.clear();
                    canvas.node_positions.clear();
                }
            }
        }

        // Handle keyboard navigation
        if nav.up {
            if let Some(current) = chat.tree.ai_response_target {
                if let Some(node) = chat.tree.nodes.get(&current) {
                    if let Some(parent_id) = node.parent {
                        chat.tree.ai_response_target = Some(parent_id);
                        // Center on new selection
                        if let Some(&pos) = canvas.node_positions.get(&parent_id) {
                            canvas.center_on(pos, canvas_rect.center());
                        }
                    }
                }
            }
        }

        if nav.down {
            if let Some(current) = chat.tree.ai_response_target {
                if let Some(node) = chat.tree.nodes.get(&current) {
                    if let Some(&first_child) = node.children.first() {
                        chat.tree.ai_response_target = Some(first_child);
                        if let Some(&pos) = canvas.node_positions.get(&first_child) {
                            canvas.center_on(pos, canvas_rect.center());
                        }
                    }
                }
            }
        }

        // Handle send - allow multiple concurrent requests in different branches
        if send_requested {
            let user_msg = chat.input.trim().to_owned();

            // Check if an AI participant is selected
            if let Some(ref ai_participant) = chat.input_participant {
                // AI participant mode: the user's text is a hidden instruction
                let ai_model = ai_participant.clone();
                let parent_node = chat.tree.ai_response_target;

                // Create AI "thinking" node directly (no user node)
                let ai_node_id = chat.tree.add_message(parent_node, ChatMessage::new_ai("...thinking...".to_string(), ai_model.clone()));

                // Add AI participant to active branch
                let ai_participant_id = Participant::ai_id(&ai_model);
                if let Some(branch_id) = chat.tree.active_branch {
                    if let Some(branch) = chat.tree.get_branch_mut(branch_id) {
                        if !branch.participants.contains(&ai_participant_id) {
                            branch.participants.push(ai_participant_id.clone());
                        }
                    }
                }
                chat.tree.ensure_participant(Participant::ai(&ai_model));

                chat.tree.view_path = chat.tree.get_path_ids_to(Some(ai_node_id));
                chat.tree.set_view(Some(ai_node_id));
                chat.tree.set_ai_response_target(Some(ai_node_id));

                // Recompute layout to include new node and center on AI node
                compute_tree_layout(&chat.tree, &mut canvas, None);
                if let Some(&ai_pos) = canvas.node_positions.get(&ai_node_id) {
                    let bottom_center = egui::Pos2::new(canvas_rect.center().x, canvas_rect.max.y - 150.0);
                    canvas.center_on(ai_pos, bottom_center);
                }

                // Build history for the AI
                let history = chat.tree.get_path_to(parent_node);

                // Spawn async task
                let rt = Res::<'_, TokioRuntime>::clone(&runtime);
                let reply_sender = channel.sender.clone();
                let model = ai_model.clone();
                let claude_api_key = config.claude_api_key.clone();
                let local_username = config.username.clone();

                // Build participants info for multi-participant context
                let participants_info: Option<String> = if chat.tree.participants.len() > 1 {
                    let names: Vec<String> = chat.tree.participants.values()
                        .map(|p| format!("- {}", p.display_name))
                        .collect();
                    Some(names.join("\n"))
                } else {
                    None
                };

                // Look up persona from AI participant
                let ai_participant_id = Participant::ai_id(&ai_model);
                let persona: Option<String> = chat.tree.get_participant(&ai_participant_id)
                    .and_then(|p| p.get_persona().map(|s| s.to_string()));

                // Use input text as briefing (one-off instruction for this response)
                let brief: Option<String> = if user_msg.is_empty() {
                    None
                } else {
                    Some(user_msg.clone())
                };

                // Store brief in the AI node
                if brief.is_some() {
                    if let Some(ai_node) = chat.tree.nodes.get_mut(&ai_node_id) {
                        ai_node.brief = brief.clone();
                    }
                }

                let task = rt.0.spawn(async move {
                    let result = if is_claude_model(&model) {
                        if let Some(api_key) = claude_api_key {
                            send_to_claude(&history, &model, &api_key, ai_node_id, &reply_sender, persona.as_deref(), brief.as_deref(), &local_username, participants_info.as_deref()).await
                        } else {
                            Err("Claude API key not configured".into())
                        }
                    } else {
                        send_to_ollama(&history, &model, ai_node_id, &reply_sender, persona.as_deref(), brief.as_deref(), &local_username, participants_info.as_deref()).await
                    };

                    if let Err(e) = result {
                        let _ = reply_sender.send(StreamMessage {
                            target_ai_node: ai_node_id,
                            content: ChatMessage::new_system(format!("Request error: {}", e)),
                        });
                    }
                });

                // Track this stream
                channel.active_streams.insert(ai_node_id, ActiveStream {
                    origin_node: parent_node.unwrap_or(ai_node_id),
                    task_handle: task.abort_handle(),
                });
                chat.input.clear();
                chat.input_participant = None; // Reset to user mode after send
            } else if !user_msg.is_empty() {
                // Normal user mode
                let parent_for_user = chat.tree.ai_response_target;
                // Take pending references and clear them
                let refs = std::mem::take(&mut chat.pending_references);
                let user_node_id = chat.tree.add_message_with_refs(parent_for_user, ChatMessage::new_user(user_msg.clone()), refs);

                // Broadcast to network if connected
                if let Some(ref net_channel) = network_channel {
                    let global_id = GlobalNodeId::new("local_user");

                    // Get parent's global ID if it exists
                    let parent_global = parent_for_user.and_then(|pid| network_state.local_to_global.get(&pid).cloned());

                    // Store the global ID mapping
                    network_state.global_to_local.insert(global_id.clone(), user_node_id);
                    network_state.local_to_global.insert(user_node_id, global_id.clone());

                    // Update the node with its global ID
                    if let Some(node) = chat.tree.nodes.get_mut(&user_node_id) {
                        node.global_id = Some(global_id.clone());
                    }

                    // Get references as global IDs
                    let ref_globals: Vec<GlobalNodeId> = chat.tree.nodes.get(&user_node_id)
                        .map(|n| n.references.iter()
                            .filter_map(|&r| network_state.local_to_global.get(&r).cloned())
                            .collect())
                        .unwrap_or_default();

                    // Send the message
                    let _ = net_channel.outgoing_tx.send(NetworkMessage::Chat {
                        node_id: global_id,
                        from_user: network_state.local_user_id.clone(),
                        display_name: network_state.local_display_name.clone(),
                        content: user_msg.clone(),
                        parent: parent_global,
                        references: ref_globals,
                    });
                }

                // Get all AI participants from current branch
                let ai_models: Vec<String> = if let Some(branch_id) = chat.tree.active_branch {
                    chat.tree.get_branch(branch_id)
                        .map(|b| b.participants.iter()
                            .filter_map(|pid| {
                                chat.tree.get_participant(pid)
                                    .and_then(|p| match &p.kind {
                                        ParticipantKind::AI { model, .. } => Some(model.clone()),
                                        _ => None,
                                    })
                            })
                            .collect())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };

                // If no AI participants in branch, use the currently selected model
                // BUT only if we're NOT connected to an online chat (don't auto-add AI when chatting with humans)
                let is_online = network_channel.is_some();
                let ai_models = if ai_models.is_empty() && !is_online {
                    vec![available_models.current_model.clone()]
                } else {
                    ai_models
                };

                // Build history once (with references inlined)
                let mut history = chat.tree.get_path_to(Some(user_node_id));

                // If user node has references, inline them into the user's message
                if let Some(user_node) = chat.tree.nodes.get(&user_node_id) {
                    if !user_node.references.is_empty() {
                        // Remove the last message (user's message) to modify it
                        if let Some(mut user_message) = history.pop() {
                            // Build reference context to prepend
                            let mut ref_context = String::new();
                            for &ref_id in &user_node.references {
                                if let Some(ref_node) = chat.tree.nodes.get(&ref_id) {
                                    let author_name = match &ref_node.message.author {
                                        Author::User => "User",
                                        Author::RemoteUser(name) => name.as_str(),
                                        Author::Ai(m) => m.as_str(),
                                        Author::System => "System",
                                    };
                                    ref_context.push_str(&format!(
                                        "[Referring to earlier message from {}:]\n{}\n\n",
                                        author_name, ref_node.message.body
                                    ));
                                }
                            }

                            // Prepend references to user's message body
                            user_message.body = format!("{}{}", ref_context, user_message.body);
                            history.push(user_message);
                        }
                    }
                }

                let rt = Res::<'_, TokioRuntime>::clone(&runtime);
                let claude_api_key = config.claude_api_key.clone();
                let local_username = config.username.clone();

                // Build participants info for multi-participant context
                let participants_info: Option<String> = if chat.tree.participants.len() > 1 {
                    let names: Vec<String> = chat.tree.participants.values()
                        .map(|p| format!("- {}", p.display_name))
                        .collect();
                    Some(names.join("\n"))
                } else {
                    None
                };

                // Track first AI node for initial view positioning
                let mut first_ai_node_id: Option<usize> = None;

                // Create response nodes and spawn streams for all AI participants
                for model in ai_models {
                    // Create AI "thinking" node (all as children of user message = siblings)
                    let ai_node_id = chat.tree.add_message(Some(user_node_id), ChatMessage::new_ai("...thinking...".to_string(), model.clone()));

                    // Ensure AI participant is registered
                    let ai_participant_id = Participant::ai_id(&model);
                    if let Some(branch_id) = chat.tree.active_branch {
                        if let Some(branch) = chat.tree.get_branch_mut(branch_id) {
                            if !branch.participants.contains(&ai_participant_id) {
                                branch.participants.push(ai_participant_id.clone());
                            }
                        }
                    }
                    chat.tree.ensure_participant(Participant::ai(&model));

                    if first_ai_node_id.is_none() {
                        first_ai_node_id = Some(ai_node_id);
                    }

                    // Spawn async task for this AI
                    let reply_sender = channel.sender.clone();
                    let model_clone = model.clone();
                    let history_clone = history.clone();
                    let api_key_clone = claude_api_key.clone();
                    let username_clone = local_username.clone();
                    let participants_clone = participants_info.clone();

                    // Look up persona from AI participant
                    let persona: Option<String> = chat.tree.get_participant(&ai_participant_id)
                        .and_then(|p| p.get_persona().map(|s| s.to_string()));

                    // Get and consume pending brief for this AI
                    let brief: Option<String> = chat.pending_briefs.remove(&ai_participant_id);

                    // Store brief in the AI node if there was one
                    if brief.is_some() {
                        if let Some(ai_node) = chat.tree.nodes.get_mut(&ai_node_id) {
                            ai_node.brief = brief.clone();
                        }
                    }

                    let task = rt.0.spawn(async move {
                        let result = if is_claude_model(&model_clone) {
                            if let Some(api_key) = api_key_clone {
                                send_to_claude(&history_clone, &model_clone, &api_key, ai_node_id, &reply_sender, persona.as_deref(), brief.as_deref(), &username_clone, participants_clone.as_deref()).await
                            } else {
                                Err("Claude API key not configured".into())
                            }
                        } else {
                            send_to_ollama(&history_clone, &model_clone, ai_node_id, &reply_sender, persona.as_deref(), brief.as_deref(), &username_clone, participants_clone.as_deref()).await
                        };

                        if let Err(e) = result {
                            let _ = reply_sender.send(StreamMessage {
                                target_ai_node: ai_node_id,
                                content: ChatMessage::new_system(format!("Request error: {}", e)),
                            });
                        }
                    });

                    // Track this stream
                    channel.active_streams.insert(ai_node_id, ActiveStream {
                        origin_node: user_node_id,
                        task_handle: task.abort_handle(),
                    });
                }

                // Set view and input to first AI node initially
                // (will be updated to whichever AI completes first in apply_ai_replies)
                if let Some(ai_id) = first_ai_node_id {
                    chat.tree.view_path = chat.tree.get_path_ids_to(Some(ai_id));
                    chat.tree.set_view(Some(ai_id));
                    chat.tree.set_ai_response_target(Some(ai_id));
                }

                // Recompute layout to include new nodes
                compute_tree_layout(&chat.tree, &mut canvas, first_ai_node_id);
                if let Some(&user_pos) = canvas.node_positions.get(&user_node_id) {
                    // Center with user node visible
                    let bottom_center = egui::Pos2::new(canvas_rect.center().x, canvas_rect.max.y - 150.0);
                    canvas.center_on(user_pos, bottom_center);
                }

                chat.input.clear();
            }
        }

        // Process pending auto-responses
        let pending_responses: Vec<(usize, String, usize)> = chat.pending_auto_responses.drain(..).collect();
        for (parent_node_id, model, _branch_id) in pending_responses {
            // Skip if this model already has an active stream for this parent
            let already_streaming = channel.active_streams.values()
                .any(|s| s.origin_node == parent_node_id);
            if already_streaming {
                continue;
            }

            // Create AI "thinking" node
            let ai_node_id = chat.tree.add_message(
                Some(parent_node_id),
                ChatMessage::new_ai("...thinking...".to_string(), model.clone())
            );

            // Update view to follow the auto-responding AI
            chat.tree.view_path = chat.tree.get_path_ids_to(Some(ai_node_id));
            chat.tree.set_view(Some(ai_node_id));
            chat.tree.set_ai_response_target(Some(ai_node_id));

            // Build history for the AI
            let history = chat.tree.get_path_to(Some(parent_node_id));

            // Get persona from participant
            let ai_participant_id = Participant::ai_id(&model);
            let persona: Option<String> = chat.tree.get_participant(&ai_participant_id)
                .and_then(|p| p.get_persona().map(|s| s.to_string()));

            // Get pending brief (consume it)
            let brief: Option<String> = chat.pending_briefs.remove(&ai_participant_id);

            // Store brief in the AI node if there was one
            if brief.is_some() {
                if let Some(ai_node) = chat.tree.nodes.get_mut(&ai_node_id) {
                    ai_node.brief = brief.clone();
                }
            }

            // Build participants info for multi-participant conversations
            let participants_info: Option<String> = if chat.tree.participants.len() > 1 {
                let names: Vec<String> = chat.tree.participants.values()
                    .map(|p| format!("- {}", p.display_name))
                    .collect();
                Some(names.join("\n"))
            } else {
                None
            };

            // Clone values for async task
            let reply_sender = channel.sender.clone();
            let model_clone = model.clone();
            let history_clone = history;
            let api_key_clone = config.claude_api_key.clone();
            let username_clone = config.username.clone();
            let participants_clone = participants_info;

            // Spawn async task
            let task = runtime.0.spawn(async move {
                let result = if is_claude_model(&model_clone) {
                    if let Some(api_key) = api_key_clone {
                        send_to_claude(&history_clone, &model_clone, &api_key, ai_node_id, &reply_sender, persona.as_deref(), brief.as_deref(), &username_clone, participants_clone.as_deref()).await
                    } else {
                        Err("Claude API key not configured".into())
                    }
                } else {
                    send_to_ollama(&history_clone, &model_clone, ai_node_id, &reply_sender, persona.as_deref(), brief.as_deref(), &username_clone, participants_clone.as_deref()).await
                };

                if let Err(e) = result {
                    let _ = reply_sender.send(StreamMessage {
                        target_ai_node: ai_node_id,
                        content: ChatMessage::new_system(format!("Request error: {}", e)),
                    });
                }
            });

            // Track this stream
            channel.active_streams.insert(ai_node_id, ActiveStream {
                origin_node: parent_node_id,
                task_handle: task.abort_handle(),
            });

            // Recompute layout
            compute_tree_layout(&chat.tree, &mut canvas, Some(ai_node_id));
        }
    });

    // Persona/Brief Editor Popup
    render_editor_popup(ctx, &mut chat);

    // Connect Dialog
    render_connect_dialog(ctx, &mut chat);
}

/// Render the connect to server dialog
fn render_connect_dialog(ctx: &egui::Context, chat: &mut ChatState) {
    if !chat.show_connect_dialog {
        return;
    }

    egui::Window::new("Connect to Server")
        .collapsible(false)
        .resizable(false)
        .default_size([350.0, 150.0])
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.label("Server address:");
                    ui.text_edit_singleline(&mut chat.connect_addr_buffer);
                });

                ui.horizontal(|ui| {
                    ui.label("Your name:");
                    ui.text_edit_singleline(&mut chat.connect_name_buffer);
                });

                ui.add_space(8.0);

                // Show connection status if any
                if let Some(status) = &chat.connect_status {
                    ui.colored_label(egui::Color32::YELLOW, status);
                    ui.add_space(4.0);
                }

                ui.horizontal(|ui| {
                    let is_connecting = chat.pending_connect.is_some();
                    ui.add_enabled_ui(!is_connecting, |ui| {
                        if ui.button("🔗 Connect").clicked() {
                            let addr = chat.connect_addr_buffer.clone();
                            let display_name = chat.connect_name_buffer.clone();
                            let user_id = uuid::Uuid::new_v4().to_string();

                            chat.pending_connect = Some((addr, display_name, user_id));
                            chat.connect_status = Some("Connecting...".to_string());
                        }
                    });
                    if ui.button("✕ Cancel").clicked() {
                        chat.show_connect_dialog = false;
                        chat.connect_status = None;
                        chat.pending_connect = None;
                    }
                });
            });
        });
}

/// Render the persona or brief editor popup if active
fn render_editor_popup(ctx: &egui::Context, chat: &mut ChatState) {
    // Determine what we're editing
    let (is_open, title, placeholder) = if chat.editing_persona.is_some() {
        (true, "Edit Persona", "Describe the AI's role, personality, or behavior...")
    } else if chat.editing_brief {
        (true, "Add Brief", "Give specific instructions for this response...")
    } else if chat.pending_ai_add.is_some() {
        (true, "Set Persona for New AI", "Describe the AI's role (or leave empty for default)...")
    } else {
        (false, "", "")
    };

    if !is_open {
        return;
    }

    egui::Window::new(title)
        .collapsible(false)
        .resizable(true)
        .default_size([400.0, 200.0])
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                // Get the appropriate buffer
                let buffer = if chat.editing_persona.is_some() || chat.pending_ai_add.is_some() {
                    &mut chat.persona_edit_buffer
                } else {
                    &mut chat.brief_edit_buffer
                };

                // Text area
                ui.add(
                    egui::TextEdit::multiline(buffer)
                        .hint_text(placeholder)
                        .desired_rows(6)
                        .desired_width(f32::INFINITY)
                );

                // Auto-respond checkbox (only when adding new AI)
                if chat.pending_ai_add.is_some() {
                    ui.add_space(4.0);
                    ui.checkbox(&mut chat.pending_ai_auto_respond, "Auto-respond to messages");
                }

                ui.add_space(8.0);

                // Buttons
                ui.horizontal(|ui| {
                    if ui.button("💾 Save").clicked() {
                        // Handle save based on what we're editing
                        if let Some(participant_id) = chat.editing_persona.take() {
                            // Update existing participant's persona
                            let persona = if chat.persona_edit_buffer.trim().is_empty() {
                                None
                            } else {
                                Some(chat.persona_edit_buffer.clone())
                            };
                            if let Some(participant) = chat.tree.get_participant_mut(&participant_id) {
                                participant.set_persona(persona);
                            }
                            chat.persona_edit_buffer.clear();
                        } else if let Some(model) = chat.pending_ai_add.take() {
                            // Add new AI with persona and auto-respond setting
                            let persona = if chat.persona_edit_buffer.trim().is_empty() {
                                None
                            } else {
                                Some(chat.persona_edit_buffer.clone())
                            };
                            let mut participant = Participant::ai_with_persona(&model, persona);
                            participant.set_auto_respond(chat.pending_ai_auto_respond);
                            let participant_id = participant.id.clone();
                            chat.tree.ensure_participant(participant);
                            // Add to current branch
                            if let Some(branch_id) = chat.tree.active_branch {
                                if let Some(branch) = chat.tree.get_branch_mut(branch_id) {
                                    if !branch.participants.contains(&participant_id) {
                                        branch.participants.push(participant_id);
                                    }
                                }
                            }
                            chat.persona_edit_buffer.clear();
                            chat.pending_ai_auto_respond = false;
                        } else if chat.editing_brief {
                            // Save brief for the specified AI participant
                            if let Some(participant_id) = chat.editing_brief_for.take() {
                                if !chat.brief_edit_buffer.trim().is_empty() {
                                    chat.pending_briefs.insert(participant_id, chat.brief_edit_buffer.clone());
                                } else {
                                    // Empty brief = remove pending brief
                                    chat.pending_briefs.remove(&participant_id);
                                }
                            }
                            chat.brief_edit_buffer.clear();
                            chat.editing_brief = false;
                        }
                    }

                    if ui.button("✕ Cancel").clicked() {
                        chat.editing_persona = None;
                        chat.pending_ai_add = None;
                        chat.pending_ai_auto_respond = false;
                        chat.editing_brief = false;
                        chat.editing_brief_for = None;
                        chat.persona_edit_buffer.clear();
                        chat.brief_edit_buffer.clear();
                    }

                    // Show default persona hint for persona editing
                    if chat.editing_persona.is_some() || chat.pending_ai_add.is_some() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(egui::RichText::new("Empty = default (helpful AI assistant)").weak().small());
                        });
                    }
                });
            });
        });
}

/// Load transcript from a JSON file
fn load_transcript(path: &PathBuf) -> Result<ConversationTree, Box<dyn std::error::Error>> {
    let content = fs::read_to_string(path)?;

    // Try to load as tree first (latest format)
    if let Ok(mut tree) = serde_json::from_str::<ConversationTree>(&content) {
        // Backward compatibility: `ai_response_target` was named `current` before; handled via serde alias.
        // Ensure pointers are valid for runtime use.
        tree.ensure_valid_targets();
        println!("✅ Loaded transcript in tree format");
        return Ok(tree);
    }

    // Fall back to old format (linear history array)
    match serde_json::from_str::<Vec<ChatMessage>>(&content) {
        Ok(messages) => {
            println!("✅ Loaded transcript in legacy linear format, converting to tree");
            Ok(ConversationTree::from_history(&messages))
        }
        Err(e) => {
            // Try to provide helpful error message
            Err(format!("Failed to parse transcript file. Expected either:\n\
                        - New format: ConversationTree object\n\
                        - Old format: Array of ChatMessage objects\n\
                        Parse error: {}", e).into())
        }
    }
}

/// Find the latest conversation in the given folder
/// Supports both new format (subfolders with conversation.json) and old format (transcript_*.json files)
fn find_latest_conversation(folder: &PathBuf) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if !folder.exists() {
        return Err(format!("Conversations folder does not exist: {:?}", folder).into());
    }

    let mut latest_file: Option<(PathBuf, std::time::SystemTime)> = None;

    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();

        // Check for new format: subdirectory with conversation.json
        if path.is_dir() {
            let conv_json = path.join("conversation.json");
            if conv_json.exists() {
                if let Ok(metadata) = fs::metadata(&conv_json) {
                    if let Ok(modified) = metadata.modified() {
                        latest_file = match latest_file {
                            None => Some((conv_json, modified)),
                            Some((_, ref latest_time)) if modified > *latest_time => {
                                Some((conv_json, modified))
                            }
                            _ => latest_file,
                        };
                    }
                }
            }
        }

        // Check for old format: transcript_*.json files (backward compatibility)
        if path.is_file()
            && path.extension().and_then(|s| s.to_str()) == Some("json")
            && path.file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.starts_with("transcript_"))
                .unwrap_or(false)
        {
            if let Ok(metadata) = entry.metadata() {
                if let Ok(modified) = metadata.modified() {
                    latest_file = match latest_file {
                        None => Some((path, modified)),
                        Some((_, ref latest_time)) if modified > *latest_time => {
                            Some((path, modified))
                        }
                        _ => latest_file,
                    };
                }
            }
        }
    }

    latest_file
        .map(|(path, _)| path)
        .ok_or_else(|| "No conversation files found in folder".into())
}

/// Get the folder path for a conversation
fn get_conversation_folder(conversations_folder: &PathBuf, conversation_id: &str) -> PathBuf {
    conversations_folder.join(conversation_id)
}

/// Save conversation to its folder (JSON, Markdown, and artifacts)
fn save_conversation(
    tree: &ConversationTree,
    conversations_folder: &PathBuf,
) -> Result<(PathBuf, PathBuf), String> {
    // Get or generate conversation ID
    let conversation_id = tree.conversation_id.clone()
        .unwrap_or_else(|| Utc::now().format("%Y-%m-%d_%H-%M-%S").to_string());

    let conv_folder = get_conversation_folder(conversations_folder, &conversation_id);
    fs::create_dir_all(&conv_folder)
        .map_err(|e| format!("Failed to create conversation folder: {}", e))?;

    let json_path = conv_folder.join("conversation.json");
    let md_path = conv_folder.join("conversation.md");

    // Save JSON (save entire tree) – ensure a valid ai_response_target for backward/forward consistency
    let mut tree_to_save = tree.clone();
    tree_to_save.ensure_valid_targets();
    // Ensure conversation_id is set
    if tree_to_save.conversation_id.is_none() {
        tree_to_save.conversation_id = Some(conversation_id);
    }
    let json_data = serde_json::to_string_pretty(&tree_to_save)
        .map_err(|e| format!("Failed to serialize to JSON: {}", e))?;

    fs::write(&json_path, json_data)
        .map_err(|e| format!("Failed to write JSON file: {}", e))?;

    // Save Markdown (currently viewed path only)
    let history = tree.get_view_path();
    let md_data = format_transcript_as_markdown(&history);
    fs::write(&md_path, md_data).map_err(|e| format!("Failed to write Markdown file: {}", e))?;

    Ok((json_path, md_path))
}

/// Convert chat history to markdown format with clear AI/User sections
fn format_transcript_as_markdown(history: &[ChatMessage]) -> String {
    let mut markdown = String::from("# Chat Transcript\n\n");

    for message in history {
        let header = match &message.author {
            Author::User => "## User\n\n".to_string(),
            Author::RemoteUser(name) => format!("## {} (Remote)\n\n", name),
            Author::Ai(model) => format!("## AI Assistant ({})\n\n", model),
            Author::System => "## System\n\n".to_string(),
        };

        markdown.push_str(&header);
        markdown.push_str(&message.body);
        markdown.push_str("\n\n---\n\n");
    }

    markdown
}

/// Fetch available models from Ollama
async fn fetch_ollama_models() -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
    let client = reqwest::Client::new();
    let resp = client
        .get("http://localhost:11434/api/tags")
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {} – {}", status, body).into());
    }

    let json: Value = resp.json().await?;

    let models = json
        .get("models")
        .and_then(|m| m.as_array())
        .map(|models_array| {
            models_array
                .iter()
                .filter_map(|model| model.get("name").and_then(|n| n.as_str()))
                .map(String::from)
                .collect::<Vec<_>>()
        })
        .ok_or("No models found in Ollama response")?;

    if models.is_empty() {
        return Err("No models found in Ollama response".into());
    }

    Ok(models)
}

/// Default persona for AI participants who don't have a custom persona set
const DEFAULT_AI_PERSONA: &str = "You are a helpful AI assistant.";

/// Formatting instructions that are always included in the system prompt
const SYSTEM_PROMPT_FORMATTING: &str = r#"When providing code or structured output, follow these guidelines:

1. **Code blocks**: Always use fenced code blocks with the language identifier:
   ```python
   # Python code here
   ```
   ```rust
   // Rust code here
   ```

2. **File names**: When providing complete files, include the filename in the code block:
   ```python
   # filename: main.py
   def main():
       pass
   ```

3. **Multiple files**: When providing multiple files, use separate code blocks for each.

4. **Explanations**: Provide clear explanations before and after code blocks.

5. **Structured data**: Use appropriate formats (JSON, YAML, TOML) with proper code blocks.

Be concise, accurate, and helpful."#;

/// Build a complete system prompt from persona (persistent), brief (one-off), and participants
fn build_system_prompt(persona: Option<&str>, brief: Option<&str>, participants_info: Option<&str>) -> String {
    let persona_text = persona.unwrap_or(DEFAULT_AI_PERSONA);
    let mut prompt = format!("{}\n\n{}", persona_text, SYSTEM_PROMPT_FORMATTING);

    // Add conversation context if there are multiple participants
    if let Some(participants) = participants_info {
        prompt.push_str("\n\n## Conversation Context\n\n");
        prompt.push_str("This is a multi-participant conversation. ");
        prompt.push_str("Each message in the history is prefixed with the sender's name in brackets, e.g. \"[Alice]: hello\". ");
        prompt.push_str("You should respond directly without any name prefix.\n\n");
        prompt.push_str("Participants:\n");
        prompt.push_str(participants);
    }

    if let Some(brief_text) = brief {
        prompt.push_str("\n\n## Special Instructions for This Response\n\n");
        prompt.push_str(brief_text);
    }

    prompt
}

async fn send_to_ollama(
    history: &[ChatMessage],
    model: &str,
    target_ai_node: usize,
    reply_sender: &tokio::sync::mpsc::UnboundedSender<StreamMessage>,
    persona: Option<&str>,
    brief: Option<&str>,
    local_username: &str,
    participants_info: Option<&str>,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let client = reqwest::Client::new();
    let full_prompt = build_conversation_prompt(history, local_username);
    let system_prompt = build_system_prompt(persona, brief, participants_info);

    let payload = serde_json::json!({
        "model": model,
        "system": system_prompt,
        "prompt": full_prompt,
        "stream": true
    });

    let resp = client
        .post("http://localhost:11434/api/generate")
        .json(&payload)
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {} – {}", status, body).into());
    }

    let mut stream = resp.bytes_stream();
    let mut full_answer = String::new();
    let mut leftover = Vec::<u8>::new();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        leftover.extend_from_slice(&bytes);

        let mut start = 0usize;
        while let Some(pos) = leftover[start..].iter().position(|&b| b == b'\n') {
            let end = start + pos;
            let line = &leftover[start..end];
            start = end + 1;

            if line.is_empty() {
                continue;
            }

            let json: Value = serde_json::from_slice(line).map_err(|e| {
                format!("Failed to parse NDJSON line: {} – {}", e, String::from_utf8_lossy(line))
            })?;

            if let Some(err) = json.get("error").and_then(|e| e.as_str()) {
                return Err(format!("Ollama reported error: {}", err).into());
            }

            if let Some(part) = json.get("response").and_then(|r| r.as_str()) {
                full_answer.push_str(part);
                let _ = reply_sender.send(StreamMessage {
                    target_ai_node,
                    content: ChatMessage::new_ai(part.to_string(), model.to_string()),
                });
            }
        }

        leftover = leftover[start..].to_vec();
    }

    if !leftover.is_empty() {
        let json: Value = serde_json::from_slice(&leftover).map_err(|e| {
            format!("Failed to parse final NDJSON fragment: {} – {}", e, String::from_utf8_lossy(&leftover))
        })?;

        if let Some(err) = json.get("error").and_then(|e| e.as_str()) {
            return Err(format!("Ollama reported error (final fragment): {}", err).into());
        }
        if let Some(part) = json.get("response").and_then(|r| r.as_str()) {
            full_answer.push_str(part);
        }
    }

    let _ = reply_sender.send(StreamMessage {
        target_ai_node,
        content: ChatMessage::new_system("END_OF_STREAM".to_string()),
    });

    Ok(full_answer)
}

/// Check if a model name is a Claude model
fn is_claude_model(model: &str) -> bool {
    model.starts_with("claude-")
}

async fn send_to_claude(
    history: &[ChatMessage],
    model: &str,
    api_key: &str,
    target_ai_node: usize,
    reply_sender: &tokio::sync::mpsc::UnboundedSender<StreamMessage>,
    persona: Option<&str>,
    brief: Option<&str>,
    local_username: &str,
    participants_info: Option<&str>,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let client = reqwest::Client::new();
    let system_prompt = build_system_prompt(persona, brief, participants_info);

    // Build messages array for Claude API
    let mut messages: Vec<serde_json::Value> = Vec::new();

    // Add history messages (history already includes the current user message)
    // Always prefix messages with participant names for consistency
    for msg in history {
        match &msg.author {
            Author::User => {
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": format!("[{}]: {}", local_username, msg.body)
                }));
            }
            Author::RemoteUser(name) => {
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": format!("[{}]: {}", name, msg.body)
                }));
            }
            Author::Ai(ai_model) => {
                messages.push(serde_json::json!({
                    "role": "assistant",
                    "content": format!("[{}]: {}", ai_model, msg.body)
                }));
            }
            Author::System => {
                // System messages in Claude are handled separately
            }
        }
    }

    let payload = serde_json::json!({
        "model": model,
        "max_tokens": 8192,
        "system": system_prompt,
        "messages": messages,
        "stream": true
    });

    let resp = client
        .post("https://api.anthropic.com/v1/messages")
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .json(&payload)
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("Claude API HTTP {} – {}", status, body).into());
    }

    let mut stream = resp.bytes_stream();
    let mut full_answer = String::new();
    let mut leftover = Vec::<u8>::new();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        leftover.extend_from_slice(&bytes);

        let mut start = 0usize;
        while let Some(pos) = leftover[start..].iter().position(|&b| b == b'\n') {
            let end = start + pos;
            let line = &leftover[start..end];
            start = end + 1;

            if line.is_empty() {
                continue;
            }

            // Claude SSE format: "data: {json}" or "event: {type}"
            let line_str = String::from_utf8_lossy(line);
            if !line_str.starts_with("data: ") {
                continue;
            }

            let json_str = &line_str[6..]; // Strip "data: " prefix
            if json_str == "[DONE]" {
                break;
            }

            let json: Value = match serde_json::from_str(json_str) {
                Ok(j) => j,
                Err(_) => continue,
            };

            // Handle different event types
            if let Some(event_type) = json.get("type").and_then(|t| t.as_str()) {
                match event_type {
                    "content_block_delta" => {
                        if let Some(delta) = json.get("delta") {
                            if let Some(text) = delta.get("text").and_then(|t| t.as_str()) {
                                full_answer.push_str(text);
                                let _ = reply_sender.send(StreamMessage {
                                    target_ai_node,
                                    content: ChatMessage::new_ai(text.to_string(), model.to_string()),
                                });
                            }
                        }
                    }
                    "error" => {
                        if let Some(error) = json.get("error") {
                            let error_msg = error.get("message").and_then(|m| m.as_str()).unwrap_or("Unknown error");
                            return Err(format!("Claude API error: {}", error_msg).into());
                        }
                    }
                    _ => {}
                }
            }
        }

        leftover = leftover[start..].to_vec();
    }

    let _ = reply_sender.send(StreamMessage {
        target_ai_node,
        content: ChatMessage::new_system("END_OF_STREAM".to_string()),
    });

    Ok(full_answer)
}

fn build_conversation_prompt(history: &[ChatMessage], local_username: &str) -> String {
    let mut full_prompt = String::new();

    // History already includes the current user message
    // Format messages with [Name]: prefix so AI knows who said what
    for msg in history {
        match &msg.author {
            Author::User => {
                full_prompt.push_str(&format!("[{}]: {}\n", local_username, msg.body));
            }
            Author::RemoteUser(name) => {
                full_prompt.push_str(&format!("[{}]: {}\n", name, msg.body));
            }
            Author::Ai(model) => {
                full_prompt.push_str(&format!("[{}]: {}\n", model, msg.body));
            }
            Author::System => {} // Ignore system messages
        }
    }

    full_prompt
}

fn render_message(ui: &mut egui::Ui, text: &str) {
    let mut cache = CommonMarkCache::default();
    CommonMarkViewer::new().show(ui, &mut cache, text);
}

fn setup_egui_style(mut commands: Commands, mut egui_ctx: EguiContexts, config: Res<Config>) {
    let font_sans = FontData::from_static(include_bytes!(".././assets/fonts/GoogleSansFlex.ttf"));
    let font_mono = FontData::from_static(include_bytes!(".././assets/fonts/GoogleSansCode-Regular.ttf"));
    let font_emoji = FontData::from_static(include_bytes!(".././assets/fonts/Symbola.ttf"));

    let mut fonts = FontDefinitions::default();
    fonts.font_data.clear();

    fonts.font_data.insert("FontSans".to_owned(), Arc::new(font_sans));
    fonts.font_data.insert("FontMono".to_owned(), Arc::new(font_mono));
    fonts.font_data.insert("FontEmoji".to_owned(), Arc::new(font_emoji));

    fonts.families.insert(FontFamily::Proportional, vec!["FontSans".to_owned(), "FontEmoji".to_owned()]);
    fonts.families.insert(FontFamily::Monospace, vec!["FontMono".to_owned(), "FontEmoji".to_owned()]);

    let ctx = egui_ctx.ctx_mut().unwrap();
    ctx.set_fonts(fonts);

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = egui::Color32::from_rgb(30, 30, 40);
    visuals.panel_fill = egui::Color32::from_rgb(20, 20, 30);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(45, 45, 55);
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(55, 55, 70);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(70, 50, 60);
    visuals.override_text_color = Some(egui::Color32::from_rgb(210, 210, 210));

    let body_font = FontId::new(config.font_size, FontFamily::Proportional);
    let mono_font = FontId::new(config.font_size, FontFamily::Monospace);

    let mut style = ctx.style().as_ref().clone();
    style.text_styles.insert(TextStyle::Body, body_font);
    style.text_styles.insert(TextStyle::Monospace, mono_font);
    style.visuals = visuals;

    ctx.set_style(style);
    commands.init_resource::<EguiStyleReady>();
}

/// Recursively delete System‑only nodes that have no children.
fn prune_empty_system_branch(tree: &mut ConversationTree, node_id: usize) {
    // Stop at the root – we never delete the root here (the UI already handles root‑deletion).
    let parent = match tree.nodes.get(&node_id).and_then(|n| n.parent) {
        Some(p) => p,
        None => return,
    };

    // If the node is a System message **and** has no children → safe to delete.
    let should_remove = {
        let node = &tree.nodes[&node_id];
        matches!(node.message.author, Author::System) && node.children.is_empty()
    };

    if should_remove {
        // Remove the node itself.
        tree.nodes.remove(&node_id);

        // Remove the reference from its parent.
        if let Some(pnode) = tree.nodes.get_mut(&parent) {
            pnode.children.retain(|&c| c != node_id);
        }

        // If the parent itself now became a System‑only leaf, keep climbing.
        prune_empty_system_branch(tree, parent)
    }
}

fn startup(mut commands: Commands, _marker: NonSendMarker) {
    let args = Args::parse();

    let config: Config = std::fs::read_to_string("./config.toml")
        .ok()
        .and_then(|toml_str| toml::from_str(&toml_str).ok())
        .unwrap_or_default();

    dbg!(&config);

    // Set window icon
    let (icon_rgba, icon_width, icon_height) = {
        let image = image::open(&config.app_icon)
            .expect("Failed to open icon path")
            .into_rgba8();
        let (width, height) = image.dimensions();
        let rgba = image.into_raw();
        (rgba, width, height)
    };

    let icon = winit::window::Icon::from_rgba(icon_rgba, icon_width, icon_height)
        .expect("Failed to create window icon");

    WINIT_WINDOWS.with_borrow(|winit_windows| {
        for window in winit_windows.windows.values() {
            window.set_window_icon(Some(icon.clone()));
        }
    });

    let rt = Runtime::new().expect("failed to create Tokio runtime");

    // Fetch available models
    let mut available_models = AvailableModels::default();
    let mut all_models: Vec<String> = Vec::new();

    // Add Claude models if API key is configured
    if config.claude_api_key.is_some() {
        let claude_models = vec![
            "claude-sonnet-4-20250514".to_string(),
            "claude-opus-4-20250514".to_string(),
            "claude-3-5-haiku-20241022".to_string(),
        ];
        println!("✅ Claude API key configured, adding {} Claude models", claude_models.len());
        all_models.extend(claude_models);
    }

    // Fetch Ollama models
    match rt.block_on(fetch_ollama_models()) {
        Ok(models) => {
            println!("✅ Found {} models from Ollama: {:?}", models.len(), models);
            all_models.extend(models);
        }
        Err(e) => {
            eprintln!("⚠️ Failed to fetch models from Ollama: {}", e);
            if all_models.is_empty() {
                eprintln!("   Using fallback model list. Make sure Ollama is running or configure Claude API key.");
                all_models.push("qwen3-coder:latest".to_string());
            }
        }
    }

    // Set current model
    let config_model_available = all_models.iter().any(|m| m == &config.model);
    if config_model_available {
        available_models.current_model = config.model.clone();
        println!("✅ Configured model '{}' is available", config.model);
    } else if !all_models.is_empty() {
        available_models.current_model = all_models[0].clone();
        println!("⚠️ Configured model '{}' not found, using first available: '{}'", config.model, all_models[0]);
    }

    available_models.models = all_models;

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    commands.insert_resource(ReplyChannel {
        sender: tx,
        receiver: rx,
        active_streams: std::collections::HashMap::new(),
        first_responder_claimed: std::collections::HashSet::new(),
    });

    let mut chat_state = ChatState::default();

    // Determine which conversation to load
    let conversation_to_load = if args.load_latest {
        match find_latest_conversation(&config.conversations_folder) {
            Ok(path) => {
                println!("Found latest conversation: {:?}", path);
                Some(path)
            }
            Err(e) => {
                eprintln!("Could not find latest conversation: {}", e);
                chat_state.push_system(format!("Could not find latest conversation: {}", e));
                None
            }
        }
    } else {
        args.conversation_file
    };

    // Load conversation if specified
    if let Some(conversation_path) = conversation_to_load {
        match load_transcript(&conversation_path) {
            Ok(mut tree) => {
                // Ensure pointers and view_path are valid; do not override persisted view_position
                tree.ensure_valid_targets();
                // Select the leaf of the currently viewed branch as insertion point after load/start
                if let Some(&leaf) = tree.view_path.last() {
                    tree.ai_response_target = Some(leaf);
                }
                let message_count = tree.get_current_path().len();
                chat_state.tree = tree;
                println!("✅ Loaded conversation tree with {} messages in current path from {:?}", message_count, conversation_path);
            }
            Err(e) => {
                eprintln!("⚠️ Failed to load conversation from {:?}: {}", conversation_path, e);
                chat_state.push_system(format!("⚠️ Failed to load conversation from {:?}: {}", conversation_path, e));
            }
        }
    }

    commands.insert_resource(chat_state);
    commands.insert_resource(available_models);
    commands.insert_resource(config);
    commands.insert_resource(TokioRuntime(rt));
    commands.insert_resource(CanvasState::default());
    commands.insert_resource(NetworkState::default());
    commands.spawn(Camera2d);
}

// Recursive function to render the tree from a given node
fn render_tree_from_node(
    ui: &mut egui::Ui,
    tree: &ConversationTree,
    node_id: usize,
    view_path_ids: &[usize],
    is_streaming: bool,
    depth: usize,
    tab_clicked: &mut Option<(usize, usize)>,
    node_clicked: &mut Option<usize>,
    node_to_delete: &mut Option<usize>,
    pending_scroll_to: &mut Option<usize>,
    node_rects: &mut Vec<(usize, egui::Rect)>,
) {
    let Some(node) = tree.nodes.get(&node_id) else { return };

    let is_on_view_path = view_path_ids.contains(&node_id);
    let is_view_position = view_path_ids.last() == Some(&node_id);
    // Selection (green border) indicates insertion point (ai_response_target), not necessarily the view node
    let is_selected_position = tree.ai_response_target == Some(node_id);

    // Render the message bubble first
    ui.add_space(8.0);

    let (bg_color, align) = match node.message.author {
        Author::Ai(_) => (egui::Color32::from_rgb(35, 45, 55), egui::Align::LEFT),
        Author::User => (egui::Color32::from_rgb(55, 45, 30), egui::Align::RIGHT),
        Author::RemoteUser(_) => (egui::Color32::from_rgb(30, 50, 40), egui::Align::LEFT),
        Author::System => (egui::Color32::from_rgb(35, 45, 55), egui::Align::LEFT),
    };

    ui.horizontal(|ui| {
        let half_width = ui.available_width() / 2.0;

        if align == egui::Align::RIGHT {
            ui.add_space(half_width + 10.0);
        }

        let stroke = if is_selected_position {
            egui::Stroke::new(2.0, egui::Color32::from_rgb(100, 200, 100))
        } else {
            egui::Stroke::new(1.0, egui::Color32::from_gray(60))
        };

        // Render the bubble
        let frame_response = egui::Frame::NONE
            .fill(bg_color)
            .stroke(stroke)
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| {
                ui.set_max_width(half_width - 25.0);

                // Show model name for AI messages
                if let Author::Ai(ref model) = node.message.author {
                    ui.label(egui::RichText::new(format!("Model: {}", model))
                        .small()
                        .italics()
                        .color(egui::Color32::from_gray(150)));
                    ui.add_space(4.0);
                }

                render_message(ui, &node.message.body);
            });

        let bubble_rect = frame_response.response.rect;
        // Track this node's rect for scroll-based view updates
        node_rects.push((node_id, bubble_rect));

        // If this node is the pending scroll target, scroll it into view now
        if let Some(target) = pending_scroll_to.as_ref() {
            if *target == node_id {
                ui.scroll_to_rect(bubble_rect, Some(egui::Align::Center));
                *pending_scroll_to = None;
            }
        }

        // Check if bubble was clicked (but not the delete button area)
        let bubble_response = ui.interact(
            bubble_rect,                     // the area we just drew
            ui.id().with("bubble").with(node_id), // a unique id for this node
            egui::Sense::click(),           // we want click information
        );

        if bubble_response.clicked() {
            *node_clicked = Some(node_id);
        }

        // Visual feedback on hover
        if frame_response.response.hovered() && !is_view_position && !is_streaming {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }

        // Draw delete button on top of the bubble at top-right
        if !is_streaming {
            let delete_button_pos = egui::Pos2::new(
                bubble_rect.max.x - 20.0,
                bubble_rect.min.y + 8.0
            );
            let delete_button_rect = egui::Rect::from_center_size(
                delete_button_pos,
                egui::Vec2::splat(28.0)
            );

            // Check if mouse is over delete button
            let delete_response = ui.interact(
                delete_button_rect,
                ui.id().with("delete").with(node_id),
                egui::Sense::click()
            );

            // Draw delete button
            let button_color = if delete_response.hovered() {
                egui::Color32::from_rgb(240, 100, 100)
            } else {
                egui::Color32::from_rgba_premultiplied(200, 80, 80, 220)
            };

            ui.painter().circle_filled(
                delete_button_pos,
                14.0,
                button_color
            );

            ui.painter().text(
                delete_button_pos,
                egui::Align2::CENTER_CENTER,
                "✕",
                egui::FontId::proportional(16.0),
                egui::Color32::WHITE,
            );

            if delete_response.clicked() {
                *node_to_delete = Some(node_id);
            }

            if delete_response.hovered() {
                egui::Tooltip::always_open(
                    ui.ctx().clone(),
                    ui.layer_id(),
                    ui.id().with("delete_tooltip").with(node_id),
                    egui::PopupAnchor::Pointer,
                ).show(|ui| {
                    if node.parent.is_some() {
                        ui.label("Delete this node and all its children");
                    } else {
                        ui.label("Delete entire conversation (start fresh)");
                    }
                });
            }
        }
    });

    // Get all children
    let children: Vec<(usize, &ConversationNode)> = node.children.iter()
        .filter_map(|&child_id| tree.nodes.get(&child_id).map(|n| (child_id, n)))
        .collect();

    if children.is_empty() {
        ui.add_space(4.0);
        ui.separator();
        return;
    }

    // Determine which child is selected (only when the current node is explicitly on the view path with a next node)
    let selected_child_idx_opt: Option<usize> = if is_on_view_path && depth < view_path_ids.len() - 1 {
        // Find which child is on the view path
        children
            .iter()
            .position(|(child_id, _)| view_path_ids.get(depth + 1) == Some(child_id))
    } else {
        None
    };

    // Show branch tabs only when there is more than one child (actual branching)
    let show_tabs = children.len() > 1;

    if show_tabs {
        ui.add_space(8.0);

        // Create a prominent tab bar
        egui::Frame::new()
            .fill(egui::Color32::from_rgb(40, 40, 50))
            .inner_margin(egui::Margin::symmetric(12, 8))
            .corner_radius(egui::CornerRadius::same(6))
            .stroke(egui::Stroke::new(1.0, egui::Color32::from_gray(70)))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    for (child_idx, (_child_id, child_node)) in children.iter().enumerate() {
                        let is_selected = selected_child_idx_opt.map_or(false, |idx| idx == child_idx);

                        let author_label = match &child_node.message.author {
                            Author::User => "User",
                            Author::RemoteUser(name) => name.as_str(),
                            Author::Ai(model) => model.as_str(),
                            Author::System => "Sys",
                        };
                        let preview = child_node.message.body.chars().take(30).collect::<String>();
                        let tab_label = if children.len() == 1 {
                            format!("[{}] {}...", author_label, preview)
                        } else {
                            format!("[{}] {}...", author_label, preview)
                        };

                        let button = if is_selected {
                            egui::Button::new(egui::RichText::new(&tab_label).strong().size(13.0))
                                .fill(egui::Color32::from_rgb(70, 90, 110))
                                .stroke(egui::Stroke::new(2.0, egui::Color32::from_rgb(100, 140, 180)))
                        } else {
                            egui::Button::new(egui::RichText::new(&tab_label).size(13.0))
                                .fill(egui::Color32::from_rgb(50, 50, 60))
                                .stroke(egui::Stroke::new(1.0, egui::Color32::from_gray(90)))
                        };

                        if ui.add(button).clicked() && !is_selected {
                            *tab_clicked = Some((node_id, child_idx));
                        }
                    }

                    if children.len() > 1 {
                        if let Some(sel) = selected_child_idx_opt {
                            ui.label(egui::RichText::new(
                                format!("  {}/{}", sel + 1, children.len())
                            ).color(egui::Color32::from_rgb(150, 150, 170)).size(12.0));
                        } else {
                            ui.label(egui::RichText::new(
                                format!("  {}/{}", 0, children.len())
                            ).color(egui::Color32::from_rgb(150, 150, 170)).size(12.0));
                        }
                    }
                });
            });
    }

    ui.add_space(4.0);
    ui.separator();

    // Decide which child subtree to render next:
    // 1) Prefer the explicitly selected child along the view path.
    // 2) Otherwise, to keep the screen filled on the current branch, preview the child that leads towards the ai_response_target (if under this ancestor).
    // 3) If none matches and there is exactly one child, preview that single child.
    let mut next_child_idx_opt = selected_child_idx_opt;
    if next_child_idx_opt.is_none() {
        if !children.is_empty() {
            // Try to follow the ai_response_target path if it lies under this ancestor
            if let Some(target_id) = tree.ai_response_target {
                // Find a child that is an ancestor of the target
                if let Some((idx, _)) = children
                    .iter()
                    .enumerate()
                    .find(|(_i, (cid, _))| tree.is_ancestor_of(*cid, target_id))
                {
                    next_child_idx_opt = Some(idx);
                }
            }
            // Fallback: if there is only one child, preview it to keep continuity
            if next_child_idx_opt.is_none() && children.len() == 1 {
                next_child_idx_opt = Some(0);
            }
        }
    }

    if let Some(next_idx) = next_child_idx_opt {
        if let Some((child_id, _)) = children.get(next_idx) {
            render_tree_from_node(ui, tree, *child_id, &view_path_ids, is_streaming, depth + 1, tab_clicked, node_clicked, node_to_delete, pending_scroll_to, node_rects);
        }
    }
}

struct NavIntent { send_requested: bool, up: bool, down: bool, prev: bool, next: bool }
fn read_nav_intent(keyboard_events: &mut MessageReader<KeyboardInput>, keys: &ButtonInput<KeyCode>) -> NavIntent {
    let mut nav = NavIntent { send_requested: false, up: false, down: false, prev: false, next: false };
    for ev in keyboard_events.read() {
        if ev.state == ButtonState::Pressed {
            let ctrl = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
            let super_key = keys.pressed(KeyCode::SuperLeft) || keys.pressed(KeyCode::SuperRight);
            let alt = keys.pressed(KeyCode::AltLeft) || keys.pressed(KeyCode::AltRight);
            match ev.key_code {
                KeyCode::Enter if ctrl || super_key => { nav.send_requested = true; break; }
                KeyCode::ArrowUp if alt => { nav.up = true; }
                KeyCode::ArrowDown if alt => { nav.down = true; }
                KeyCode::ArrowLeft if alt => { nav.prev = true; }
                KeyCode::ArrowRight if alt => { nav.next = true; }
                _ => {}
            }
        }
    }
    nav
}

fn follow_if_watching_branch(tree: &mut ConversationTree, origin_id: usize, target_id: usize) {
    // Narrow rule: follow only when the current view is the origin or a DESCENDANT of the origin.
    // Do NOT follow when the view is an ancestor of the origin (browsing history) or a different branch.
    if let Some(view_id) = tree.view_position {
        let watching_same_branch = view_id == origin_id || tree.is_ancestor_of(origin_id, view_id);
        if watching_same_branch {
            tree.set_view(Some(target_id));
        }
    }
}

/// System to handle network connection attempts
fn handle_network_connections(
    mut commands: Commands,
    mut chat: ResMut<ChatState>,
    runtime: Res<TokioRuntime>,
    pending: Option<ResMut<PendingConnection>>,
    mut network_state: ResMut<NetworkState>,
    network_channel: Option<Res<NetworkChannel>>,
    mut canvas: ResMut<CanvasState>,
) {
    // Handle pending disconnect request
    if chat.pending_disconnect {
        chat.pending_disconnect = false;

        if let Some(ref channel) = network_channel {
            // Collect all local AI models from participants
            let ai_models: Vec<String> = chat.tree.participants.values()
                .filter_map(|p| {
                    if let ParticipantKind::AI { model, .. } = &p.kind {
                        Some(model.clone())
                    } else {
                        None
                    }
                })
                .collect();

            // Send Leaving message with AI models
            let _ = channel.outgoing_tx.send(NetworkMessage::Leaving {
                user_id: network_state.local_user_id.clone(),
                display_name: network_state.local_display_name.clone(),
                ai_models,
            });

            // Add system message about disconnection
            let server = network_state.connected_to.clone().unwrap_or_default();
            let sys_msg = ChatMessage::new_system(format!("📤 Disconnected from {}", server));
            let parent = chat.tree.ai_response_target.or(chat.tree.root);
            chat.tree.add_message(parent, sys_msg);
            canvas.layout_dirty = true;

            // Clear network state
            network_state.connected_to = None;
            network_state.local_user_id.clear();
            network_state.local_display_name.clear();
            network_state.remote_users.clear();
            network_state.remote_user_ai_models.clear();
            network_state.online_users.clear();

            // Remove network channel resource (this will drop the sender, closing the connection)
            commands.remove_resource::<NetworkChannel>();
        }
    }

    // Check if we need to start a new connection
    if let Some((addr, display_name, user_id)) = chat.pending_connect.take() {
        // Only start if not already pending
        if pending.is_none() {
            let (tx, rx) = tokio::sync::oneshot::channel();
            let addr_clone = addr.clone();
            let user_id_clone = user_id.clone();
            let display_name_clone = display_name.clone();

            // Get AI participants from the conversation (not all available models)
            let ai_models: Vec<String> = chat.tree.participants.values()
                .filter_map(|p| {
                    if let ParticipantKind::AI { model, .. } = &p.kind {
                        Some(model.clone())
                    } else {
                        None
                    }
                })
                .collect();

            runtime.0.spawn(async move {
                let result = connect_to_server(&addr_clone, &user_id_clone, &display_name_clone, ai_models).await;
                let _ = tx.send(result.map(|(rx, tx)| (rx, tx, user_id_clone, display_name_clone))
                    .map_err(|e| e.to_string()));
            });

            commands.insert_resource(PendingConnection {
                receiver: rx,
                server_addr: addr,
            });
        }
    }

    // Check for connection results
    if let Some(mut pending_conn) = pending {
        match pending_conn.receiver.try_recv() {
            Ok(Ok((incoming_rx, outgoing_tx, user_id, display_name))) => {
                // Connection succeeded
                println!("Connected to {} as {} ({})", pending_conn.server_addr, display_name, user_id);

                // Update network state
                network_state.connected_to = Some(pending_conn.server_addr.clone());
                network_state.local_user_id = user_id;
                network_state.local_display_name = display_name;
                network_state.online_users.clear();
                network_state.remote_users.clear();

                // Insert the network channel
                commands.insert_resource(NetworkChannel {
                    incoming_rx,
                    outgoing_tx,
                });

                // Close dialog
                chat.show_connect_dialog = false;
                chat.connect_status = None;

                // Remove pending connection resource
                commands.remove_resource::<PendingConnection>();
            }
            Ok(Err(error)) => {
                // Connection failed
                println!("Connection failed: {}", error);
                chat.connect_status = Some(format!("Failed: {}", error));

                // Remove pending connection resource
                commands.remove_resource::<PendingConnection>();
            }
            Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                // Still waiting
            }
            Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                // Task panicked or was cancelled
                chat.connect_status = Some("Connection cancelled".to_string());
                commands.remove_resource::<PendingConnection>();
            }
        }
    }
}

/// System to process incoming network messages
fn process_network_messages(
    mut network_channel: Option<ResMut<NetworkChannel>>,
    mut network_state: ResMut<NetworkState>,
    mut chat: ResMut<ChatState>,
    mut canvas: ResMut<CanvasState>,
) {
    let Some(channel) = network_channel.as_mut() else { return };

    while let Ok(msg) = channel.incoming_rx.try_recv() {
        match msg {
            NetworkMessage::UserList { users } => {
                println!("Received user list: {:?}", users);
                network_state.online_users.clear();

                // Build system message listing all connected users
                let mut user_descriptions: Vec<String> = Vec::new();

                for (user_id, display_name) in users {
                    network_state.remote_users.insert(user_id.clone(), display_name.clone());
                    network_state.online_users.insert(user_id.clone());

                    // Add remote participant to conversation if not already present
                    let participant_id = Participant::remote_user_id(&user_id);
                    if !chat.tree.participants.contains_key(&participant_id) {
                        let server = network_state.connected_to.clone().unwrap_or_default();
                        let participant = Participant::remote_user(&user_id, &display_name, &server);
                        chat.tree.participants.insert(participant_id, participant);
                    }

                    user_descriptions.push(display_name.clone());
                }

                // Just show "Connected" - the existing clients will send MyParticipants with their AI models
                let join_msg = ChatMessage::new_system("📥 Connected".to_string());
                let parent = chat.tree.ai_response_target.or(chat.tree.root);
                chat.tree.add_message(parent, join_msg);
                canvas.layout_dirty = true;
            }
            NetworkMessage::UserJoined { user_id, display_name, ai_models } => {
                println!("User joined: {} ({})", display_name, user_id);
                network_state.remote_users.insert(user_id.clone(), display_name.clone());
                network_state.remote_user_ai_models.insert(user_id.clone(), ai_models.clone());
                network_state.online_users.insert(user_id.clone());

                // Add remote participant
                let participant_id = Participant::remote_user_id(&user_id);
                if !chat.tree.participants.contains_key(&participant_id) {
                    let server = network_state.connected_to.clone().unwrap_or_default();
                    let participant = Participant::remote_user(&user_id, &display_name, &server);
                    chat.tree.participants.insert(participant_id, participant);
                }

                // Send our participants (AI models) so the new client knows about them
                let my_ai_models: Vec<String> = chat.tree.participants.values()
                    .filter_map(|p| {
                        if let ParticipantKind::AI { model, .. } = &p.kind {
                            Some(model.clone())
                        } else {
                            None
                        }
                    })
                    .collect();

                let _ = channel.outgoing_tx.send(NetworkMessage::MyParticipants {
                    user_id: network_state.local_user_id.clone(),
                    display_name: network_state.local_display_name.clone(),
                    ai_models: my_ai_models,
                });

                // Add system message for join (include AI models if any)
                let join_text = if ai_models.is_empty() {
                    format!("📥 {} joined the conversation", display_name)
                } else {
                    format!("📥 {} joined the conversation ({})", display_name, ai_models.join(", "))
                };
                let join_msg = ChatMessage::new_system(join_text);
                let parent = chat.tree.ai_response_target.or(chat.tree.root);
                chat.tree.add_message(parent, join_msg);
                canvas.layout_dirty = true;
            }
            NetworkMessage::UserLeft { user_id, display_name, ai_models } => {
                println!("User left: {} ({})", display_name, user_id);
                network_state.online_users.remove(&user_id);
                // Keep in remote_users so their messages still display

                // Add system message for leave (include AI models if any)
                let leave_text = if ai_models.is_empty() {
                    format!("📤 {} left the conversation", display_name)
                } else {
                    format!("📤 {} left the conversation ({})", display_name, ai_models.join(", "))
                };
                let leave_msg = ChatMessage::new_system(leave_text);
                let parent = chat.tree.ai_response_target.or(chat.tree.root);
                chat.tree.add_message(parent, leave_msg);
                canvas.layout_dirty = true;
            }
            NetworkMessage::ParticipantAdded { user_id, display_name, ai_model } => {
                println!("Participant added by {}: {}", display_name, ai_model);

                // Track the AI model for this remote user
                network_state.remote_user_ai_models
                    .entry(user_id)
                    .or_default()
                    .push(ai_model.clone());

                // Add system message announcing the new AI participant
                let msg_text = format!("🤖 {} added {}", display_name, ai_model);
                let sys_msg = ChatMessage::new_system(msg_text);
                let parent = chat.tree.ai_response_target.or(chat.tree.root);
                chat.tree.add_message(parent, sys_msg);
                canvas.layout_dirty = true;
            }
            NetworkMessage::MyParticipants { user_id, display_name, ai_models } => {
                println!("Received participants from {}: {:?}", display_name, ai_models);

                // Track all AI models for this remote user
                network_state.remote_user_ai_models
                    .entry(user_id.clone())
                    .or_default()
                    .extend(ai_models.clone());

                // Add system message showing this user and their AI models
                let msg_text = if ai_models.is_empty() {
                    format!("📥 Already here: {}", display_name)
                } else {
                    format!("📥 Already here: {} ({})", display_name, ai_models.join(", "))
                };
                let sys_msg = ChatMessage::new_system(msg_text);
                let parent = chat.tree.ai_response_target.or(chat.tree.root);
                chat.tree.add_message(parent, sys_msg);
                canvas.layout_dirty = true;
            }
            NetworkMessage::Chat { node_id, from_user, display_name, content, parent, references } => {
                println!("Received chat from {} ({}): {}", display_name, from_user, &content[..content.len().min(50)]);

                // Convert global reference IDs to local IDs first
                let local_refs: Vec<usize> = references.iter()
                    .filter_map(|g| network_state.global_to_local.get(g).copied())
                    .collect();

                // Look up parent's local ID from global ID
                // Fall back to current ai_response_target or root if parent not found
                // But avoid using a reference as fallback parent (that would create duplicates)
                let local_parent = parent
                    .and_then(|g| network_state.global_to_local.get(&g).copied())
                    .or_else(|| {
                        // Fallback to ai_response_target, but only if it's not a reference
                        chat.tree.ai_response_target.filter(|&target| !local_refs.contains(&target))
                    })
                    .or(chat.tree.root);

                println!("  -> Adding under local parent: {:?}, refs: {:?}", local_parent, local_refs);

                // Determine author
                let author = if from_user.starts_with("ai_") {
                    // AI message from remote client - include sender for attribution
                    let model = from_user.strip_prefix("ai_").unwrap_or(&from_user);
                    Author::Ai(format!("{}:{}", display_name, model))
                } else {
                    // Remote human user
                    Author::RemoteUser(display_name.clone())
                };

                // Create message
                let msg = ChatMessage { author, body: content };

                // Add to tree with references
                let local_id = chat.tree.add_message_with_refs(local_parent, msg, local_refs);

                // Register global→local mapping
                network_state.global_to_local.insert(node_id.clone(), local_id);
                network_state.local_to_global.insert(local_id, node_id);

                // Update global_id on the node
                if let Some(node) = chat.tree.nodes.get_mut(&local_id) {
                    node.global_id = Some(network_state.local_to_global.get(&local_id).unwrap().clone());
                }

                // Update view to show the new message
                chat.tree.set_view(Some(local_id));
                chat.tree.view_path = chat.tree.get_path_ids_to(Some(local_id));
                chat.tree.set_ai_response_target(Some(local_id));

                // Mark layout as needing refresh
                canvas.layout_dirty = true;

                println!("  -> Added as node {}", local_id);

                // Queue auto-respond triggers for local AIs
                let auto_triggers: Vec<(usize, String, usize)> = {
                    let mut triggers = Vec::new();
                    if let Some(node) = chat.tree.nodes.get(&local_id) {
                        let msg_author = node.message.author.clone();
                        println!("  -> Auto-respond check: node branch = {:?}", node.branch);
                        if let Some(branch_id) = node.branch {
                            if let Some(branch) = chat.tree.get_branch(branch_id) {
                                println!("  -> Branch {} has {} participants: {:?}", branch_id, branch.participants.len(), branch.participants);
                                for participant_id in &branch.participants {
                                    if let Some(participant) = chat.tree.get_participant(participant_id) {
                                        if let ParticipantKind::AI { model, auto_respond, .. } = &participant.kind {
                                            println!("  -> AI participant '{}': auto_respond={}", model, auto_respond);
                                            if *auto_respond {
                                                // Don't auto-respond to own message (for remote AI messages)
                                                if msg_author != Author::Ai(model.clone()) {
                                                    println!("  -> Triggering auto-respond for '{}'", model);
                                                    triggers.push((
                                                        local_id,
                                                        model.clone(),
                                                        branch_id,
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                println!("  -> Branch {} not found!", branch_id);
                            }
                        } else {
                            println!("  -> Node has no branch!");
                        }
                    }
                    triggers
                };
                println!("  -> Queued {} auto-responses", auto_triggers.len());
                chat.pending_auto_responses.extend(auto_triggers);
            }
            NetworkMessage::Ping => {
                // Could send Pong back, but for now just ignore
            }
            NetworkMessage::Pong => {
                // Keepalive response, ignore
            }
            _ => {}
        }
    }
}

fn apply_ai_replies(
    mut chat: ResMut<ChatState>,
    mut channel: ResMut<ReplyChannel>,
    config: Res<Config>,
    mut network_state: ResMut<NetworkState>,
    network_channel: Option<ResMut<NetworkChannel>>,
) {
    while let Ok(stream_msg) = channel.receiver.try_recv() {
        let target_ai_node = stream_msg.target_ai_node;
        let message = stream_msg.content;

        match message.author {
            Author::Ai(ref _model) => {
                // Route to the correct AI node using target_ai_node
                if let Some(node) = chat.tree.nodes.get_mut(&target_ai_node) {
                    if node.message.body == "...thinking..." {
                        node.message.body = message.body.clone();
                    } else {
                        node.message.body.push_str(&message.body);
                    }
                    // Follow behavior if watching this branch
                    if let Some(stream) = channel.active_streams.get(&target_ai_node) {
                        follow_if_watching_branch(&mut chat.tree, stream.origin_node, target_ai_node);
                    }
                }
            }

            Author::System if message.body == "END_OF_STREAM" => {
                // Extract and save artifacts from the completed AI response
                if let Some(conversation_id) = &chat.tree.conversation_id {
                    if let Some(node) = chat.tree.nodes.get(&target_ai_node) {
                        let saved_files = extract_and_save_artifacts(
                            &node.message.body,
                            &config.conversations_folder,
                            conversation_id,
                        );
                        // Update the node with artifact filenames
                        if !saved_files.is_empty() {
                            if let Some(node) = chat.tree.nodes.get_mut(&target_ai_node) {
                                node.artifacts = saved_files;
                            }
                        }
                    }
                }

                // Get origin_node before removing the stream
                let origin_node = channel.active_streams.get(&target_ai_node)
                    .map(|s| s.origin_node);

                // Remove this stream from active streams
                channel.active_streams.remove(&target_ai_node);

                // First AI to complete for this parent gets selected for viewing and input
                if let Some(parent_id) = origin_node {
                    if !channel.first_responder_claimed.contains(&parent_id) {
                        channel.first_responder_claimed.insert(parent_id);
                        chat.tree.set_view(Some(target_ai_node));
                        chat.tree.view_path = chat.tree.get_path_ids_to(Some(target_ai_node));
                        // Move input bubble to this AI node (next message will be its child)
                        chat.tree.set_ai_response_target(Some(target_ai_node));
                    }

                    // Clean up first_responder_claimed when no more streams reference this parent
                    let parent_still_has_streams = channel.active_streams.values()
                        .any(|s| s.origin_node == parent_id);
                    if !parent_still_has_streams {
                        channel.first_responder_claimed.remove(&parent_id);
                    }
                }

                // Broadcast completed AI response to network
                if let Some(ref net_channel) = network_channel {
                    // Extract all needed values first to avoid borrow issues
                    let broadcast_info: Option<(Option<GlobalNodeId>, String, String, Option<usize>)> =
                        chat.tree.nodes.get(&target_ai_node).map(|node| {
                            let existing_global_id = node.global_id.clone();
                            let from_user = match &node.message.author {
                                Author::Ai(m) => format!("ai_{}", m),
                                _ => "ai_unknown".to_string(),
                            };
                            let content = node.message.body.clone();
                            let parent = node.parent;
                            (existing_global_id, from_user, content, parent)
                        });

                    if let Some((existing_global_id, from_user, content, parent)) = broadcast_info {
                        // Get or create global ID
                        let global_id = if let Some(gid) = existing_global_id {
                            gid
                        } else {
                            let gid = GlobalNodeId::new(&from_user);
                            // Store mapping
                            network_state.global_to_local.insert(gid.clone(), target_ai_node);
                            network_state.local_to_global.insert(target_ai_node, gid.clone());
                            // Update node
                            if let Some(node) = chat.tree.nodes.get_mut(&target_ai_node) {
                                node.global_id = Some(gid.clone());
                            }
                            gid
                        };

                        // Get parent's global ID
                        let parent_global = parent.and_then(|p| network_state.local_to_global.get(&p).cloned());

                        // Send the completed response (display_name is local user who triggered this AI)
                        let _ = net_channel.outgoing_tx.send(NetworkMessage::Chat {
                            node_id: global_id,
                            from_user,
                            display_name: network_state.local_display_name.clone(),
                            content,
                            parent: parent_global,
                            references: vec![],
                        });
                    }
                }

                // Queue auto-respond triggers for other AIs in the branch
                let auto_triggers: Vec<(usize, String, usize)> = {
                    let mut triggers = Vec::new();
                    if let Some(node) = chat.tree.nodes.get(&target_ai_node) {
                        let completed_author = node.message.author.clone();

                        // Get all auto-respond AIs in this branch (excluding the one that just finished)
                        if let Some(branch_id) = node.branch {
                            if let Some(branch) = chat.tree.get_branch(branch_id) {
                                for participant_id in &branch.participants {
                                    if let Some(participant) = chat.tree.get_participant(participant_id) {
                                        if let ParticipantKind::AI { model, auto_respond: true, .. } = &participant.kind {
                                            // Don't auto-respond to own message
                                            if completed_author != Author::Ai(model.clone()) {
                                                triggers.push((
                                                    target_ai_node,
                                                    model.clone(),
                                                    branch_id,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    triggers
                };
                chat.pending_auto_responses.extend(auto_triggers);
            }

            _ => {
                // System or other messages: add under current without moving view
                chat.push_message(message);
            }
        }
    }
}

fn save_conversation_on_exit(
    mut exit_events: MessageReader<AppExit>,
    chat: Res<ChatState>,
    config: Res<Config>,
    network_state: Res<NetworkState>,
    network_channel: Option<Res<NetworkChannel>>,
) {
    if exit_events.read().next().is_none() {
        return;
    }

    // Send Leaving message if connected
    if network_state.connected_to.is_some() {
        if let Some(ref channel) = network_channel {
            let ai_models: Vec<String> = chat.tree.participants.values()
                .filter_map(|p| {
                    if let ParticipantKind::AI { model, .. } = &p.kind {
                        Some(model.clone())
                    } else {
                        None
                    }
                })
                .collect();

            let _ = channel.outgoing_tx.send(NetworkMessage::Leaving {
                user_id: network_state.local_user_id.clone(),
                display_name: network_state.local_display_name.clone(),
                ai_models,
            });
            println!("📤 Disconnected from server");
        }
    }

    // Save conversation
    if config.auto_save_on_exit {
        match save_conversation(&chat.tree, &config.conversations_folder) {
            Ok((json_path, md_path)) => {
                println!("✅ Conversation saved to:");
                println!("  JSON: {:?}", json_path);
                println!("  Markdown: {:?}", md_path);
            }
            Err(e) => {
                eprintln!("⚠️ Failed to save conversation: {}", e);
            }
        }
    }
}

/// System that checks for Ctrl+C and triggers app exit
fn check_ctrl_c(mut exit: MessageWriter<AppExit>) {
    if CTRL_C_PRESSED.load(Ordering::Relaxed) {
        exit.write(AppExit::Success);
    }
}

fn main() {
    // Set up Ctrl+C handler
    ctrlc::set_handler(|| {
        CTRL_C_PRESSED.store(true, Ordering::Relaxed);
    }).expect("Error setting Ctrl+C handler");

    let args = Args::parse();

    // If --server is specified, run as a message routing server
    if let Some(addr) = args.server_addr {
        println!("Starting server on {}", addr);
        let rt = Runtime::new().expect("failed to create Tokio runtime");
        if let Err(e) = rt.block_on(run_server(&addr)) {
            eprintln!("Server error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    // Normal client mode - start Bevy app
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Brain Chat".to_string(),
                        resolution: (800u32, 600u32).into(),
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin::default()),
        )
        .add_plugins(EguiPlugin::default())
        .add_systems(Startup, startup)
        .add_systems(Update, (check_ctrl_c, handle_network_connections, process_network_messages, apply_ai_replies))
        .add_systems(Last, save_conversation_on_exit)
        .add_systems(EguiPrimaryContextPass, (
            canvas_mindmap_ui,
            setup_egui_style.run_if(not(resource_exists::<EguiStyleReady>))
        ))
        .run();
}
