use std::{fs, sync::Arc, path::PathBuf, collections::HashSet};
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

// TODO Show lines from node to child nodes represented as small bubbles instead of "buttons" without any connection (like a flowchart, actual tree), selecting a branch "zooms in"/shrinks the previous branch down to branch bubble size
// TODO Delete should only delete the selected node, the children should be connected to the deleted node's parent. To delete the whole branch, Command+Click the delete button.
// TODO Refactor -> break up the huge functions into smaller functions that separate UI from behavior, remove unused functions etc., rename functions,  fields, structures; should we use a different data structure for the tree, like a DAG?
// TODO Cleanup: Add documentation. ...

// TODO Start Ollama if it is not running yet
// TODO If the configured AI model is not available, ask if it should be pulled from Ollama
// TODO Add AI selection option "From Library" -> opens list of available models from Ollama's library, can be filtered by name/date/etc., user can select one or more for download
// TODO Allow multiple concurrent requests in different branches

// TODO Use Bevy UI instead of egui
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

// TODO Load transcript (-> show list of conversations). Folders for topics (-> summarize each conversation in topic as basis for new conversations in that topic)
// TODO Only send the last X messages if history is too large for model (cut first messages, summarize the first messages (ask another model instance to summarize), remove things that have been changed later)
// TODO Options for "thinking"/"web search"/MCP etc.
// TODO !commands -> !quit, !stop (stop request), !save, !load, !set_model, !summarize (show summary in separate window, copy to clipboard and save buttons), !search, !agent (side project -> create compiler agent that let's the AI test code it has generated), !learn (read all files in folder -> codebase, topic, research) ...

// TODO Support file input (read file, add file info and content to message, summarize large files)
// TODO Support image recognition (image file input, show image in separate window and thumbnail/small version in chat)
// TODO Support image generation (show output in separate window and thumbnail in chat)
// TODO Support 3D model generation (show output in separate window and thumbnail in chat)
// TODO Support Makers: game generation, 3D model generation, sound generation, music generation, electronics (schematics, PCB layouts), product design (casing/hulls, textures/etchings, materials), ...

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
    transcript_folder: PathBuf,
    auto_save_on_exit: bool,
    app_icon: String,
    font_size: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "qwen3-coder:latest".into(),
            transcript_folder: ".".into(),
            auto_save_on_exit: false,
            app_icon: "./app_icon.png".into(),
            font_size: 14.0,
        }
    }
}

#[derive(Resource)]
pub struct TokioRuntime(pub Runtime);

#[derive(Resource)]
struct ReplyChannel {
    sender: tokio::sync::mpsc::UnboundedSender<ChatMessage>,
    receiver: tokio::sync::mpsc::UnboundedReceiver<ChatMessage>,
    current_task: Option<tokio::task::AbortHandle>,
    origin_node: Option<usize>,
    ai_node: Option<usize>,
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
}

impl ConversationTree {
    fn new() -> Self {
        Self {
            nodes: std::collections::HashMap::new(),
            root: None,
            ai_response_target: None,
            next_id: 0,
            view_path: Vec::new(),
            view_position: None,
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
            let mut valid = true;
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
    Ai(String),  // The String is the model name
    User,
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
                    _ => Err(de::Error::unknown_variant(value, &["Ai", "User", "System"])),
                }
            }

            fn visit_map<M>(self, mut map: M) -> Result<Author, M::Error>
            where
                M: MapAccess<'de>,
            {
                // New format: {"Ai": "model-name"} or {"User": null} etc.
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
                    "System" => {
                        let _: Option<()> = map.next_value()?;
                        Ok(Author::System)
                    }
                    _ => Err(de::Error::unknown_variant(&key, &["Ai", "User", "System"])),
                }
            }
        }

        deserializer.deserialize_any(AuthorVisitor)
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
    /// Indicates if we are currently receiving an AI response.
    is_streaming_ai_response: bool,
    /// Height of the input area (user-resizable)
    input_area_height: f32,
    /// Selected branch index when navigating
    selected_branch: usize,
    /// Node we want to scroll to (runtime only)
    #[allow(dead_code)]
    pending_scroll_to: Option<usize>,
}

impl ChatState {
    fn push_message(&mut self, msg: ChatMessage) {
        // Default to inserting under the current AI response target
        let parent = self.tree.ai_response_target;
        self.tree.add_message(parent, msg);
        self.selected_branch = 0;
    }

    fn push_ai(&mut self, text: impl Into<String>, model: String) {
        let parent = self.tree.ai_response_target;
        self.tree.add_message(parent, ChatMessage::new_ai(text.into(), model));
        self.selected_branch = 0;
    }

    fn push_user(&mut self, text: impl Into<String>) {
        let parent = self.tree.ai_response_target;
        self.tree.add_message(parent, ChatMessage::new_user(text.into()));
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

    /// Get the current conversation history (path from root to view position)
    fn get_history(&self) -> Vec<ChatMessage> {
        self.tree.get_view_path()
    }

    /// Stop the current request and move the last message back to input
    fn stop_current_request(&mut self) -> bool {
        if !self.is_streaming_ai_response { return false; }
        self.is_streaming_ai_response = false;

        use std::collections::HashSet;
        let mut deleted: HashSet<usize> = HashSet::new();
        let mut fallback_parent: Option<usize> = None;

        // Remove the AI node if the current insertion point is an AI message
        if let Some(current_id) = self.tree.ai_response_target {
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

        // If the new current (parent) is a User node, remove it and move text back to input
        if let Some(tid) = self.tree.ai_response_target {
            if let Some(node) = self.tree.nodes.get(&tid) {
                if node.message.author == Author::User {
                    // Move message text back to input buffer
                    self.input = node.message.body.clone();
                    self.caret = self.input.len();

                    fallback_parent = node.parent.or(fallback_parent);
                    if let Some(parent) = node.parent {
                        if let Some(parent_node) = self.tree.nodes.get_mut(&parent) {
                            parent_node.children.retain(|&id| id != tid);
                        }
                    } else {
                        // Deleting root user => clear root in repair
                        self.tree.root = None;
                    }
                    self.tree.nodes.remove(&tid);
                    deleted.insert(tid);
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
            is_streaming_ai_response: false,
            input_area_height: 120.0,
            selected_branch: 0,
            pending_scroll_to: None,
        }
    }
}

#[derive(Resource, Default)]
struct EguiStyleReady;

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

/// Find the latest JSON transcript file in the given folder
fn find_latest_transcript(folder: &PathBuf) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if !folder.exists() {
        return Err(format!("Transcript folder does not exist: {:?}", folder).into());
    }

    let mut latest_file: Option<(PathBuf, std::time::SystemTime)> = None;

    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();

        // Only consider .json files that start with "transcript_"
        // TODO Should we ignore the file name? The user might have renamed some conversations.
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
        .ok_or_else(|| "No transcript files found in folder".into())
}

/// Save transcript to both JSON and Markdown formats
fn save_transcript(
    tree: &ConversationTree,
    transcript_folder: &PathBuf,
    filename_prefix: &str,
) -> Result<(PathBuf, PathBuf), String> {
    fs::create_dir_all(transcript_folder)
        .map_err(|e| format!("Failed to create transcript folder: {}", e))?;

    let json_path = transcript_folder.join(format!("{}.json", filename_prefix));
    let md_path = transcript_folder.join(format!("{}.md", filename_prefix));

    // Save JSON (save entire tree) – ensure a valid ai_response_target for backward/forward consistency
    let mut tree_to_save = tree.clone();
    tree_to_save.ensure_valid_targets();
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

async fn send_to_ollama(
    history: &[ChatMessage],
    prompt: &str,
    model: &str,
    reply_sender: &tokio::sync::mpsc::UnboundedSender<ChatMessage>,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let client = reqwest::Client::new();
    let full_prompt = build_conversation_prompt(history, prompt);

    let payload = serde_json::json!({
        "model": model,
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
                let _ = reply_sender.send(ChatMessage::new_ai(part.to_string(), model.to_string()));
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

    let _ = reply_sender.send(ChatMessage::new_system("END_OF_STREAM".to_string()));

    Ok(full_answer)
}

fn build_conversation_prompt(history: &[ChatMessage], current_prompt: &str) -> String {
    let mut full_prompt = String::new();

    for msg in history {
        match msg.author {
            Author::User => full_prompt.push_str(&format!("User: {}\n", msg.body)),
            Author::Ai(_) => full_prompt.push_str(&format!("Assistant: {}\n", msg.body)),
            Author::System => {} // Ignore system messages
        }
    }

    // Add the current user prompt
    full_prompt.push_str(&format!("User: {}\n", current_prompt));

    full_prompt
}

fn render_message(ui: &mut egui::Ui, text: &str) {
    let mut cache = CommonMarkCache::default();
    CommonMarkViewer::new().show(ui, &mut cache, text);
}

fn setup_egui_style(mut commands: Commands, mut egui_ctx: EguiContexts, config: Res<Config>) {
    let noto_sans = FontData::from_static(include_bytes!(".././assets/fonts/NotoSans-Regular.ttf"));
    let noto_mono = FontData::from_static(include_bytes!(".././assets/fonts/NotoSansMono-Regular.ttf"));
    let noto_emoji = FontData::from_static(include_bytes!(".././assets/fonts/NotoEmoji-Regular.ttf"));

    let mut fonts = FontDefinitions::default();
    fonts.font_data.clear();

    fonts.font_data.insert("NotoSans".to_owned(), Arc::new(noto_sans));
    fonts.font_data.insert("NotoMono".to_owned(), Arc::new(noto_mono));
    fonts.font_data.insert("NotoEmoji".to_owned(), Arc::new(noto_emoji));

    fonts.families.insert(FontFamily::Proportional, vec!["NotoSans".to_owned(), "NotoEmoji".to_owned()]);
    fonts.families.insert(FontFamily::Monospace, vec!["NotoMono".to_owned(), "NotoEmoji".to_owned()]);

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
    match rt.block_on(fetch_ollama_models()) {
        Ok(models) => {
            println!("✅ Found {} models from Ollama: {:?}", models.len(), models);

            let config_model_available = models.iter().any(|m| m == &config.model);
            if config_model_available {
                available_models.current_model = config.model.clone();
                println!("✅ Configured model '{}' is available", config.model);
            } else {
                available_models.current_model = models[0].clone();
                println!("⚠️ Configured model '{}' not found, using first available: '{}'", config.model, models[0]);
            }

            available_models.models = models;
        }
        Err(e) => {
            eprintln!("⚠️ Failed to fetch models from Ollama: {}", e);
            eprintln!("   Using fallback model list. Make sure Ollama is running.");
            available_models.current_model = config.model.clone();
        }
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    commands.insert_resource(ReplyChannel { sender: tx, receiver: rx, current_task: None, origin_node: None, ai_node: None });

    let mut chat_state = ChatState::default();

    // Determine which conversation to load
    let conversation_to_load = if args.load_latest {
        match find_latest_transcript(&config.transcript_folder) {
            Ok(path) => {
                println!("📂 Found latest transcript: {:?}", path);
                Some(path)
            }
            Err(e) => {
                eprintln!("⚠️ Could not find latest transcript: {}", e);
                chat_state.push_system(format!("⚠️ Could not find latest transcript: {}", e));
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

                        let author_label = match child_node.message.author {
                            Author::User => "User",
                            Author::Ai(ref model) => model,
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

fn render_nav_info(ui: &mut egui::Ui, chat: &ChatState) {
    ui.horizontal(|ui| {
        ui.label("Tree:");
        if chat.tree.can_view_move_up() {
            ui.label("Alt+Up/Down: Navigate tree");
        } else {
            ui.label("(Root node)");
        }
        let children_count = chat.tree.view_children_count();
        if children_count > 0 {
            ui.label(format!("| {} branches below", children_count));
            ui.label("| Alt+Left/Right: Switch branches");
        }
        if let Some((index, total)) = chat.tree.get_view_sibling_info() {
            ui.label(format!("| Branch {}/{}", index + 1, total));
        }
        if chat.tree.view_position != chat.tree.ai_response_target {
            ui.label("| [Viewing history]");
        }
    });
}

fn egui_chat_ui(
    mut egui_ctx: EguiContexts,
    mut chat: ResMut<ChatState>,
    config: Res<Config>,
    mut available_models: ResMut<AvailableModels>,
    mut keyboard_events: MessageReader<KeyboardInput>,
    keys: Res<ButtonInput<KeyCode>>, 
    runtime: Res<TokioRuntime>,
    mut channel: ResMut<ReplyChannel>,
) {
    let nav = read_nav_intent(&mut keyboard_events, &keys);

    // Handle tree navigation (now operates on view position)
    if nav.up {
        if chat.tree.move_view_to_parent() { chat.selected_branch = 0; chat.pending_scroll_to = chat.tree.view_position; }
    }
    if nav.down {
        let children_count = chat.tree.view_children_count();
        if children_count > 0 { let selected = chat.selected_branch.min(children_count - 1); if chat.tree.move_view_to_child(selected) { chat.pending_scroll_to = chat.tree.view_position; } }
    }
    if nav.prev { if chat.tree.move_view_to_previous_sibling() { chat.pending_scroll_to = chat.tree.view_position; } }
    if nav.next { if chat.tree.move_view_to_next_sibling() { chat.pending_scroll_to = chat.tree.view_position; } }

    let ctx = match egui_ctx.ctx_mut() {
        Ok(c) => c,
        Err(_) => return,
    };

    egui::CentralPanel::default().show(ctx, |ui| {
        let total_height = ui.available_height();
        let min_chat_height = 100.0;
        let min_edit_height = 60.0;
        let button_area_height = 60.0;
        let resize_handle_height = 8.0;
        let spacing = 20.0;

        let max_edit_height = total_height
            - button_area_height
            - min_chat_height
            - resize_handle_height
            - spacing;
        chat.input_area_height = chat.input_area_height.clamp(min_edit_height, max_edit_height);

        ui.vertical(|ui| {
            let chat_height = total_height
                - button_area_height
                - chat.input_area_height
                - resize_handle_height
                - spacing;
            let mut send_requested = nav.send_requested;

            // Navigation info bar
            ui.horizontal(|ui| {
                ui.label("Tree:");

                if chat.tree.can_view_move_up() {
                    ui.label("Alt+Up/Down: Navigate tree");
                } else {
                    ui.label("(Root node)");
                }

                let children_count = chat.tree.view_children_count();
                if children_count > 0 {
                    ui.label(format!("| {} branches below", children_count));
                    ui.label("| Alt+Left/Right: Switch branches");
                }

                if let Some((index, total)) = chat.tree.get_view_sibling_info() {
                    ui.label(format!("| Branch {}/{}", index + 1, total));
                }

                // Show if we're viewing a different position than current
                if chat.tree.view_position != chat.tree.ai_response_target {
                    ui.label("| [Viewing history]");
                }
            });

            ui.separator();

            egui::ScrollArea::both()
                .auto_shrink([false; 2])
                .max_height(chat_height.max(min_chat_height))
                .max_width(ui.available_width())
                .show(ui, |ui| {
                    // Collect on-screen node rectangles to update view_position based on scroll
                    let mut node_rects: Vec<(usize, egui::Rect)> = Vec::new();

                    // If history is empty, show a welcome message
                    if chat.tree.root.is_none() {
                        ui.label("No messages yet. Type a message and press Cmd/Ctrl+Enter to start.");
                        return;
                    }

                    // Track if any tab was clicked or node was clicked
                    let mut tab_clicked: Option<(usize, usize)> = None; // (parent_node_id, child_index)
                    let mut node_clicked: Option<usize> = None; // node_id to set as view position
                    let mut node_to_delete: Option<usize> = None; // node_id to delete

                    // Use the persistent view_path as the authoritative render path
                    // Auto-extend the path by repeatedly appending the FIRST child until a leaf
                    {
                        let mut extended = false;
                        loop {
                            let next = chat.tree.view_path.last().and_then(|last_id| {
                                chat.tree.nodes.get(last_id).and_then(|n| n.children.first().copied())
                            });
                            if let Some(child) = next {
                                chat.tree.view_path.push(child);
                                extended = true;
                            } else { break; }
                        }
                        if extended { ui.ctx().request_repaint(); }
                    }

                    let view_path_ids: Vec<usize> = chat.tree.view_path.clone();

                    // Start rendering from root
                    if let Some(&root_id) = view_path_ids.first() {
                        // Take pending scroll to avoid borrow conflict and pass it down the renderer
                        let mut pending = chat.pending_scroll_to.take();
                        render_tree_from_node(ui, &chat.tree, root_id, &view_path_ids, chat.is_streaming_ai_response, 0, &mut tab_clicked, &mut node_clicked, &mut node_to_delete, &mut pending, &mut node_rects);
                        // Return any remaining pending scroll target
                        chat.pending_scroll_to = pending;
                    }

                    // Handle node click first (higher priority than tab click)
                    if let Some(clicked_node_id) = node_clicked {
                        // Selecting a node sets both the insertion point and the current view, and scrolls to it.
                        chat.tree.view_position = Some(clicked_node_id);
                        chat.tree.ai_response_target = Some(clicked_node_id);
                        chat.pending_scroll_to = Some(clicked_node_id);
                        ui.ctx().request_repaint();
                    }
                    // Handle tab click (only if no node was clicked)
                    else if let Some((parent_id, child_idx)) = tab_clicked {
                        // Update viewed branch to the chosen child and its leaf; also set insertion point and scroll
                        if let Some(parent_node) = chat.tree.nodes.get(&parent_id) {
                            if let Some(&child_id) = parent_node.children.get(child_idx) {
                                let leaf_id = chat.tree.find_leaf_from(child_id);
                                // Rewrite view_path to the path from root to leaf
                                chat.tree.view_path = chat.tree.get_path_ids_to(Some(leaf_id));
                                // Center on the leaf and make it the insertion point (single-action)
                                chat.tree.view_position = Some(leaf_id);
                                chat.tree.ai_response_target = Some(leaf_id);
                                chat.pending_scroll_to = Some(leaf_id);
                                ui.ctx().request_repaint();
                            }
                        }
                    }

                    // Passive scroll-based view update: pick the node closest to viewport center
                    if !node_rects.is_empty() {
                        let viewport = ui.clip_rect();
                        let center_y = viewport.center().y;
                        let mut best: Option<(usize, f32)> = None;
                        for (id, rect) in &node_rects {
                            // consider only nodes that are at least partly visible
                            if rect.intersects(viewport) {
                                let d = (rect.center().y - center_y).abs();
                                match best {
                                    None => best = Some((*id, d)),
                                    Some((_bid, bd)) if d < bd => best = Some((*id, d)),
                                    _ => {}
                                }
                            }
                        }
                        if let Some((best_id, _)) = best {
                            if chat.tree.view_position != Some(best_id) {
                                chat.tree.view_position = Some(best_id);
                            }
                        }
                    }

                    // Handle node deletion
                    if let Some(delete_id) = node_to_delete {
                        // Create backup before deleting
                        let timestamp = Utc::now().format("%Y-%m-%d_%H-%M-%S").to_string();
                        let backup_prefix = format!("backup_before_delete_{}", timestamp);

                        match save_transcript(&chat.tree, &config.transcript_folder, &backup_prefix) {
                            Ok((json_path, _)) => {
                                println!("✅ Created backup before deletion: {:?}", json_path);
                            }
                            Err(e) => {
                                eprintln!("⚠️ Failed to create backup before deletion: {}", e);
                                // Continue with deletion anyway
                            }
                        }

                        if let Some(node) = chat.tree.nodes.get(&delete_id) {
                            if let Some(parent_id) = node.parent {
                                // Remove this node from parent's children list
                                if let Some(parent_node) = chat.tree.nodes.get_mut(&parent_id) {
                                    parent_node.children.retain(|&id| id != delete_id);
                                }

                                // Recursively collect all descendant nodes to delete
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

                                let num_removed = to_remove.len();

                                // Track deletions in a set for consistent repairs
                                let deleted_set: HashSet<usize> = to_remove.iter().copied().collect();

                                // Remove all collected nodes
                                for id in &to_remove {
                                    chat.tree.nodes.remove(id);
                                }

                                // If an active stream targets deleted nodes, abort and clear streaming state
                                if channel.origin_node.map_or(false, |id| deleted_set.contains(&id))
                                    || channel.ai_node.map_or(false, |id| deleted_set.contains(&id)) {
                                    if let Some(task_handle) = &channel.current_task { task_handle.abort(); }
                                    channel.current_task = None;
                                    channel.origin_node = None;
                                    channel.ai_node = None;
                                    chat.is_streaming_ai_response = false;
                                }

                                // Prune empty branches (system-only parents etc.)
                                prune_empty_system_branch(&mut chat.tree, parent_id);

                                // Repair pointers and view_path consistently
                                chat.tree.repair_after_deletions(&deleted_set, Some(parent_id));

                                println!("🗑️ Deleted {} node(s). Backup: backup_before_delete_{}", num_removed, timestamp);
                            } else {
                                // Deleting root node - clear everything
                                chat.tree.nodes.clear();
                                chat.tree.root = None;
                                chat.tree.ai_response_target = None;
                                chat.tree.view_position = None;
                                chat.tree.view_path.clear();

                                println!("🗑️ Deleted entire conversation tree. Backup: backup_before_delete_{}", timestamp);
                            }
                        }
                    }

                });

            ui.add_space(8.0);
            ui.separator();

            // Resize handle
            let resize_response = ui.allocate_response(
                egui::Vec2::new(ui.available_width(), resize_handle_height),
                egui::Sense::drag(),
            );

            ui.painter().rect_filled(
                resize_response.rect,
                egui::CornerRadius::same(2),
                egui::Color32::from_gray(100),
            );

            if resize_response.dragged() {
                chat.input_area_height -= resize_response.drag_delta().y;
            }

            if resize_response.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
            }

            let mut changed = false;
            let input_area_height = chat.input_area_height;

            ui.allocate_ui_with_layout(
                egui::Vec2::new(ui.available_width(), input_area_height),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    egui::ScrollArea::both()
                        .auto_shrink([false; 2])
                        .max_height(input_area_height)
                        .max_width(ui.available_width())
                        .show(ui, |ui| {
                            let response = egui::TextEdit::multiline(&mut chat.input)
                                .desired_width(ui.available_width())
                                .desired_rows((input_area_height / config.font_size) as usize)
                                .hint_text("Type... (Enter = newline, Cmd/Ctrl+Enter = send, Alt+arrows = navigate tree)")
                                .show(ui);

                            if response.response.changed() {
                                changed = true;
                            }

                            if let Some(range) = response.cursor_range {
                                chat.caret = range.primary.index;
                            }
                        });
                },
            );

            // Buttons
            ui.horizontal(|ui| {
                egui::ComboBox::from_label("")
                    .selected_text(&available_models.current_model)
                    .show_ui(ui, |ui| {
                        for model in &available_models.models.clone() {
                            ui.selectable_value(&mut available_models.current_model, model.clone(), model);
                        }
                    });

                if ui.button("Send").clicked() {
                    send_requested = true;
                }

                if chat.is_streaming_ai_response && ui.button("Stop").clicked() {
                    if let Some(task_handle) = &channel.current_task {
                        task_handle.abort();
                    }
                    channel.origin_node = None;
                    channel.ai_node = None;
                    chat.stop_current_request();
                }

                if ui.button("Save").clicked() {
                    let date_time = Utc::now().format("%Y-%m-%d_%H-%M-%S").to_string();
                    let filename_prefix = format!("transcript_{}", date_time);

                    match save_transcript(&chat.tree, &config.transcript_folder, &filename_prefix) {
                        Ok((json_path, md_path)) => {
                            chat.push_system(format!("Saved to:\n  JSON: {:?}\n  Markdown: {:?}", json_path, md_path));
                        }
                        Err(e) => {
                            chat.push_system(format!("Failed to save: {}", e));
                        }
                    }
                }
            });

            if changed {
                ui.ctx().request_repaint();
            }

            if send_requested && !chat.is_streaming_ai_response {
                let user_msg = chat.input.trim().to_owned();
                if !user_msg.is_empty() {
                    // Validate: insertion point must be on the current viewed branch (view_path)
                    // Allow sending on a brand-new tree (no root yet): the first User node becomes the root.
                    if chat.tree.root.is_some() {
                        let target_ok = match chat.tree.ai_response_target {
                            Some(tid) => chat.tree.view_path.contains(&tid),
                            None => false,
                        };
                        if !target_ok {
                            chat.push_system("Cannot send: insertion point is not on the current viewed branch. Switch branch first.".to_string());
                            ui.ctx().request_repaint();
                            return;
                        }
                    }

                    // Insert the user message as a child under the explicit AI response target
                    let parent_for_user = chat.tree.ai_response_target;
                    let user_node_id = chat.tree.add_message(parent_for_user, ChatMessage::new_user(user_msg.clone()));

                    // The new user node becomes the insertion point for the AI reply
                    chat.tree.set_ai_response_target(Some(user_node_id));

                    // Abort any existing stream if it targets the same origin (defensive)
                    if let Some(prev_origin) = channel.origin_node {
                        if prev_origin == user_node_id {
                            if let Some(handle) = channel.current_task.take() {
                                handle.abort();
                            }
                        }
                    }

                    // Create a "thinking" AI node immediately under the user node
                    let model = available_models.current_model.clone();
                    let ai_node_id = chat.tree.add_message(Some(user_node_id), ChatMessage::new_ai("...thinking...".to_string(), model.clone()));

                    // Update viewed path to the AI node and center on it (follow-on-send)
                    chat.tree.view_path = chat.tree.get_path_ids_to(Some(ai_node_id));
                    chat.tree.set_view(Some(ai_node_id));
                    chat.pending_scroll_to = Some(ai_node_id);

                    // Streaming bookkeeping
                    channel.origin_node = Some(user_node_id);
                    channel.ai_node = Some(ai_node_id);
                    chat.is_streaming_ai_response = true;

                    // Make the AI node the current insertion point during streaming (Stop relies on this)
                    chat.tree.set_ai_response_target(Some(ai_node_id));

                    // Ensure the UI reflects the newly inserted nodes immediately
                    ui.ctx().request_repaint();

                    let rt = Res::<'_, TokioRuntime>::clone(&runtime);
                    let reply_sender = channel.sender.clone();
                    let model = available_models.current_model.clone();
                    // Build history from the origin branch path (not the potentially different current view)
                    let history = chat.tree.get_path_to(Some(user_node_id));
                    let message = chat.tree.nodes.get(&user_node_id).map(|n| n.message.body.clone()).unwrap_or_default();

                    chat.is_streaming_ai_response = true;

                    let task = rt.0.spawn(async move {
                        match send_to_ollama(&history, &message, &model, &reply_sender).await {
                            Ok(_) => {}
                            Err(e) => {
                                let _ = reply_sender.send(ChatMessage::new_system(format!("Request error: {}", e)));
                            }
                        }
                    });

                    channel.current_task = Some(task.abort_handle());
                }

                chat.input.clear();
            }
        });
    });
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

fn apply_ai_replies(mut chat: ResMut<ChatState>, mut channel: ResMut<ReplyChannel>) {
    while let Ok(message) = channel.receiver.try_recv() {
        match message.author {
            Author::Ai(ref model) => {
                // If we already have an AI node for the current stream, append to it
                if let Some(ai_id) = channel.ai_node {
                    if let Some(node) = chat.tree.nodes.get_mut(&ai_id) {
                        if node.message.body == "...thinking..." {
                            node.message.body = message.body.clone();
                        } else {
                            node.message.body.push_str(&message.body);
                        }
                        // Follow behavior
                        if let Some(origin_id) = channel.origin_node {
                            follow_if_watching_branch(&mut chat.tree, origin_id, ai_id);
                        }
                        continue;
                    }
                }

                // Otherwise, create a new AI node strictly under the origin node
                if let Some(origin) = channel.origin_node {
                    let new_ai_id = chat.tree.add_message(Some(origin), ChatMessage::new_ai(message.body.clone(), model.clone()));
                    channel.ai_node = Some(new_ai_id);
                    // Follow behavior: if currently watching this branch, scroll to the new answer
                    follow_if_watching_branch(&mut chat.tree, origin, new_ai_id);
                } else {
                    // Should not happen during an active stream; log as system message
                    chat.push_message(ChatMessage::new_system("⚠️ Lost origin during streaming; dropping AI chunk".to_string()));
                }
            }

            Author::System if message.body == "END_OF_STREAM" => {
                chat.is_streaming_ai_response = false;
                channel.current_task = None;
                channel.origin_node = None;
                channel.ai_node = None;
            }

            _ => {
                // System or other messages: add under current without moving view
                chat.push_message(message);
            }
        }
    }
}

fn save_transcript_on_exit(
    mut exit_events: MessageReader<AppExit>,
    chat: Res<ChatState>,
    config: Res<Config>,
) {
    if !config.auto_save_on_exit {
        return;
    }

    if exit_events.read().next().is_some() {
        let timestamp = Utc::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let filename_prefix = format!("transcript_{}", timestamp);

        match save_transcript(&chat.tree, &config.transcript_folder, &filename_prefix) {
            Ok((json_path, md_path)) => {
                println!("✅ Transcript saved to:");
                println!("  JSON: {:?}", json_path);
                println!("  Markdown: {:?}", md_path);
            }
            Err(e) => {
                eprintln!("⚠️ Failed to save transcript: {}", e);
            }
        }
    }
}

fn main() {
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
        .add_systems(Update, apply_ai_replies)
        .add_systems(Last, save_transcript_on_exit)
        .add_systems(EguiPrimaryContextPass, (
            egui_chat_ui,
            setup_egui_style.run_if(not(resource_exists::<EguiStyleReady>))
        ))
        .run();
}
