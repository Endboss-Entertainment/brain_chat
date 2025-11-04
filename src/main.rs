use std::{fs, sync::Arc, path::PathBuf};
use bevy::{
    app::{App, AppExit, Last, Startup, Update},
    input::{keyboard::{KeyCode, KeyboardInput}, ButtonInput, ButtonState},
    prelude::*,
    tasks::futures_lite::StreamExt,
    window::{Window, WindowPlugin},
    winit::WinitWindows,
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

// TODO Start Ollama if it is not running yet
// TODO Cleanup: Add documentation. ...
// TODO Highlight thinking by changing background color or put an outline on the bubble
// TODO Make "think" sections distinguishable from the actual responses (darker background). Make it configurable (hide_think_sections, darken_think_sections in configuration)
// TODO Don't allow sending message while the AI is thinking/responding?
// TODO Save the model with the message in the history and show it in the chat window for each message
// TODO If the configured AI model is not available, ask if it should be pulled from Ollama

// TODO Layout: 3 columns like in logo (center shows the text, with lines/bubbles from the left and right, similar to 3-way merge)
// TODO App icon (dock icon for Mac)
// TODO Configure font families
// TODO Markdown in Edit widget

// TODO Load transcript (-> show list of conversations). Folders for topics (-> summarize each conversation in topic as basis for new conversations in that topic)
// TODO Only send the last X messages if history is too large for model (cut first messages, summarize the first messages (ask another model instance to summarize), remove things that have been changed later)
// TODO Options for "thinking"/"web search"/MCP etc.
// TODO !commands -> !quit, !stop (stop request), !save, !load, !set_model, !summarize (show summary in separate window, copy to clipboard and save buttons), !search, !agent (side project -> create compiler agent that let's the AI test code it has generated), !learn (read all files in folder -> codebase, topic, research) ...

// TODO Support image recognition (image file input, show image in separate window and thumbnail/small version in chat)
// TODO Support image generation (show output in separate window and thumbnail in chat)
// TODO Support 3D model generation (show output in separate window and thumbnail in chat)
// TODO Support Makers: game generation, 3D print generation, sound generation, music generation, electronics (schematics, PCB layouts, casing, hulls), ...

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
}

/// One line of the conversation.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct ChatMessage {
    author: Author,
    body: String,
}

impl ChatMessage {
    fn new(author: Author, body: String) -> Self {
        Self { author, body }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
enum Author {
    Ai,
    User,
    System // for error messages
}

/// Chat state – shared between UI and the async task
#[derive(Resource, Clone)]
struct ChatState {
    /// Full conversation
    history: Vec<ChatMessage>,
    /// The text the user is currently typing.
    input: String,
    /// Caret position for the text‑edit widget.
    caret: usize,
    /// Indicates if we are currently receiving an AI response.
    is_streaming_ai_response: bool,
    /// Height of the input area (user-resizable)
    input_area_height: f32,
}

impl ChatState {
    fn push_message(&mut self, msg: ChatMessage) {
        self.history.push(msg);
    }

    fn push_ai(&mut self, text: impl Into<String>) {
        self.history.push(ChatMessage::new(Author::Ai, text.into()));
    }

    fn push_user(&mut self, text: impl Into<String>) {
        self.history.push(ChatMessage::new(Author::User, text.into()));
    }

    fn push_system(&mut self, text: impl Into<String>) {
        self.history.push(ChatMessage::new(Author::System, text.into()));
    }

    /// Stop the current request and move the last message back to input
    fn stop_current_request(&mut self) -> bool {
        if !self.is_streaming_ai_response {
            return false;
        }

        self.is_streaming_ai_response = false;

        // Remove the last AI message if it exists (partial response)
        if matches!(self.history.last(), Some(msg) if msg.author == Author::Ai) {
            self.history.pop();
        }

        // Remove the last user message and put it back in input
        if matches!(self.history.last(), Some(msg) if msg.author == Author::User) {
            let user_msg = self.history.pop().unwrap();
            self.input = user_msg.body;
            self.caret = self.input.len();
            return true;
        }

        false
    }
}

impl Default for ChatState {
    fn default() -> Self {
        Self {
            history: Vec::new(),
            input: String::new(),
            caret: 0,
            is_streaming_ai_response: false,
            input_area_height: 120.0,
        }
    }
}

#[derive(Resource, Default)]
struct EguiStyleReady;

/// Load transcript from a JSON file
fn load_transcript(path: &PathBuf) -> Result<Vec<ChatMessage>, Box<dyn std::error::Error>> {
    let content = fs::read_to_string(path)?;
    let messages: Vec<ChatMessage> = serde_json::from_str(&content)?;
    Ok(messages)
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
    history: &[ChatMessage],
    transcript_folder: &PathBuf,
    filename_prefix: &str,
) -> Result<(PathBuf, PathBuf), String> {
    fs::create_dir_all(transcript_folder)
        .map_err(|e| format!("Failed to create transcript folder: {}", e))?;

    let json_path = transcript_folder.join(format!("{}.json", filename_prefix));
    let md_path = transcript_folder.join(format!("{}.md", filename_prefix));

    // Save JSON
    let json_data = serde_json::to_string_pretty(history)
        .map_err(|e| format!("Failed to serialize to JSON: {}", e))?;

    fs::write(&json_path, json_data)
        .map_err(|e| format!("Failed to write JSON file: {}", e))?;

    // Save Markdown
    let md_data = format_transcript_as_markdown(history);
    fs::write(&md_path, md_data).map_err(|e| format!("Failed to write Markdown file: {}", e))?;

    Ok((json_path, md_path))
}

/// Convert chat history to markdown format with clear AI/User sections
fn format_transcript_as_markdown(history: &[ChatMessage]) -> String {
    let mut markdown = String::from("# Chat Transcript\n\n");

    for message in history {
        let header = match message.author {
            Author::User => "## User\n\n",
            Author::Ai => "## AI Assistant\n\n",
            Author::System => "## System\n\n",
        };

        markdown.push_str(header);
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
                let _ = reply_sender.send(ChatMessage::new(Author::Ai, part.to_string()));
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

    let _ = reply_sender.send(ChatMessage::new(Author::System, "END_OF_STREAM".to_string()));

    Ok(full_answer)
}

fn build_conversation_prompt(history: &[ChatMessage], current_prompt: &str) -> String {
    let mut full_prompt = String::new();

    for msg in history {
        match msg.author {
            Author::User => full_prompt.push_str(&format!("User: {}\n", msg.body)),
            Author::Ai => full_prompt.push_str(&format!("Assistant: {}\n", msg.body)),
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

fn startup(mut commands: Commands, winit_windows: NonSend<WinitWindows>) {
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

    for window in winit_windows.windows.values() {
        window.set_window_icon(Some(icon.clone()));
    }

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
    commands.insert_resource(ReplyChannel { sender: tx, receiver: rx, current_task: None });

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
            Ok(messages) => {
                chat_state.history = messages;
                println!("✅ Loaded {} messages from {:?}", chat_state.history.len(), conversation_path);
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

fn egui_chat_ui(
    mut egui_ctx: EguiContexts,
    mut chat: ResMut<ChatState>,
    config: Res<Config>,
    mut available_models: ResMut<AvailableModels>,
    mut keyboard_events: EventReader<KeyboardInput>,
    keys: Res<ButtonInput<KeyCode>>,
    runtime: Res<TokioRuntime>,
    mut channel: ResMut<ReplyChannel>,
) {
    let mut send_requested = false;
    for ev in keyboard_events.read() {
        if ev.state == ButtonState::Pressed && ev.key_code == KeyCode::Enter {
            let ctrl = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
            let super_key = keys.pressed(KeyCode::SuperLeft) || keys.pressed(KeyCode::SuperRight);
            if ctrl || super_key {
                send_requested = true;
                break;
            }
        }
    }

    let ctx = match egui_ctx.ctx_mut() {
        Ok(c) => c,
        Err(_) => return,
    };

    egui::CentralPanel::default().show(ctx, |ui| {
        let total_height = ui.available_height();
        let min_chat_height = 100.0;
        let min_edit_height = 60.0;
        let button_area_height = 20.0;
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

            egui::ScrollArea::both()
                .auto_shrink([false; 2])
                .max_height(chat_height.max(min_chat_height))
                .max_width(ui.available_width())
                .show(ui, |ui| {
                    let mut history = chat.history.clone();
                    if chat.is_streaming_ai_response {
                        if let Some(last_message) = history.last_mut() {
                            if last_message.author != Author::Ai {
                                history.push(ChatMessage::new(Author::Ai, String::from("...thinking...")));
                            } else {
                                last_message.body += "\n\n…thinking…";
                            }
                        }
                    }

                    for (i, message) in history.iter().enumerate() {
                        if i > 0 {
                            ui.add_space(8.0);
                            ui.separator();
                        }

                        let (bg_color, align) = match message.author {
                            Author::Ai => (egui::Color32::from_rgb(35, 45, 55), egui::Align::LEFT),
                            Author::User => (egui::Color32::from_rgb(55, 45, 30), egui::Align::RIGHT),
                            Author::System => (egui::Color32::from_rgb(35, 45, 55), egui::Align::LEFT),
                        };

                        ui.horizontal(|ui| {
                            let half_width = ui.available_width() / 2.0;

                            if align == egui::Align::RIGHT {
                                ui.add_space(half_width + 10.0);
                            }

                            egui::Frame::NONE
                                .fill(bg_color)
                                .stroke(egui::Stroke::new(1.0, egui::Color32::from_gray(60)))
                                .corner_radius(egui::CornerRadius::same(6))
                                .inner_margin(egui::Margin::same(8))
                                .show(ui, |ui| {
                                    ui.set_max_width(half_width - 25.0);
                                    render_message(ui, &message.body);
                                });
                        });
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
                                .hint_text("Type… (Enter = newline, Cmd/Ctrl+Enter = send)")
                                .show(ui);

                            if response.response.changed() {
                                changed = true;
                            }

                            // Keep our caret in sync with what Egui reports.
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
                    chat.stop_current_request();
                }

                if ui.button("Save").clicked() {
                    let date_time = Utc::now().format("%Y-%m-%d_%H-%M-%S").to_string();
                    let filename_prefix = format!("transcript_{}", date_time);

                    match save_transcript(&chat.history, &config.transcript_folder, &filename_prefix) {
                        Ok((json_path, md_path)) => {
                            chat.push_system(format!("✅ Saved to:\n  JSON: {:?}\n  Markdown: {:?}", json_path, md_path));
                        }
                        Err(e) => {
                            chat.push_system(format!("⚠️ Failed to save: {}", e));
                        }
                    }
                }
            });

            if changed {
                ui.ctx().request_repaint();
            }

            if send_requested {
                let user_msg = chat.input.trim().to_owned();
                if !user_msg.is_empty() {
                    let rt = Res::<'_, TokioRuntime>::clone(&runtime);
                    let reply_sender = channel.sender.clone();
                    let model = available_models.current_model.clone();
                    let history = chat.history.clone();
                    let message = user_msg.clone();

                    chat.is_streaming_ai_response = true;

                    let task = rt.0.spawn(async move {
                        match send_to_ollama(&history, &message, &model, &reply_sender).await {
                            Ok(_reply) => {
                                // We already have sent the chunks, nothing to do here.
                            }
                            Err(e) => {
                                let _ = reply_sender.send(ChatMessage::new(Author::System, format!("⚠️ Request error: {}", e)));
                            }
                        }
                    });

                    channel.current_task = Some(task.abort_handle());
                    chat.push_user(user_msg);
                }

                chat.input.clear();
                chat.caret = 0;
            }
        });
    });
}

fn apply_ai_replies(mut chat: ResMut<ChatState>, mut channel: ResMut<ReplyChannel>) {
    while let Ok(message) = channel.receiver.try_recv() {
        // If the line comes from AI we *append* to the last AI line; otherwise we just push a new line.
        if message.author == Author::Ai {
            // Either create a new entry or append to the previous one.
            if let Some(prev) = chat.history.last_mut() {
                if prev.author == Author::Ai {
                    prev.body.push_str(&message.body);
                } else {
                    chat.push_message(message);
                }
            } else {
                chat.push_message(message);
            }
        } else if message.author == Author::System && message.body == "END_OF_STREAM" {
            chat.is_streaming_ai_response = false;
            channel.current_task = None;
        }
        else {
            // Non‑AI messages (e.g. error) just get pushed.
            chat.push_message(message);
        }
    }
}

fn save_transcript_on_exit(
    mut exit_events: EventReader<AppExit>,
    chat: Res<ChatState>,
    config: Res<Config>,
) {
    if !config.auto_save_on_exit {
        return;
    }

    if exit_events.read().next().is_some() {
        let timestamp = Utc::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let filename_prefix = format!("transcript_{}", timestamp);

        match save_transcript(&chat.history, &config.transcript_folder, &filename_prefix) {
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
                        resolution: (800., 600.).into(),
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
