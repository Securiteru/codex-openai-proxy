use anyhow::{bail, Context, Result};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use warp::{Filter, Reply};
use reqwest::Client;
use uuid::Uuid;
use std::collections::HashMap;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Port to listen on
    #[arg(short, long, default_value = "8080")]
    port: u16,

    /// Path to Codex auth.json file
    #[arg(long, default_value = "~/.codex/auth.json")]
    auth_path: String,
}

/// Chat Completions API format (what CLINE sends)
#[derive(Deserialize, Debug)]
struct ChatCompletionsRequest {
    model: String,
    messages: Vec<ChatMessage>,
    #[allow(dead_code)]
    temperature: Option<f32>,
    #[allow(dead_code)]
    max_tokens: Option<i32>,
    stream: Option<bool>,
    reasoning: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
}

#[derive(Deserialize, Debug)]
struct ChatMessage {
    role: String,
    content: Option<Value>, // Can be string or array
    tool_calls: Option<Vec<Value>>,
    tool_call_id: Option<String>,
}

/// Chat Completions API response format (what CLINE expects)
#[derive(Serialize, Debug)]
struct ChatCompletionsResponse {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<Choice>,
    usage: Option<Usage>,
}

#[derive(Serialize, Debug)]
struct Choice {
    index: i32,
    message: ChatResponseMessage,
    finish_reason: Option<String>,
}

#[derive(Serialize, Debug)]
struct ChatResponseMessage {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Serialize, Debug)]
struct Usage {
    prompt_tokens: i32,
    completion_tokens: i32,
    total_tokens: i32,
}

#[derive(Serialize, Debug, Clone)]
struct ToolCall {
    id: String,
    #[serde(rename = "type")]
    tool_type: String,
    function: ToolCallFunction,
}

#[derive(Serialize, Debug, Clone)]
struct ToolCallFunction {
    name: String,
    arguments: String,
}

/// Codex Responses API format (what we send to ChatGPT backend)
#[derive(Serialize, Debug)]
struct ResponsesApiRequest {
    model: String,
    instructions: String,
    input: Vec<ResponseItem>,
    tools: Vec<Value>,
    tool_choice: Value,
    parallel_tool_calls: bool,
    reasoning: Option<Value>,
    store: bool,
    stream: bool,
    include: Vec<String>,
}

#[derive(Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseItem {
    Message {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        role: String,
        content: Vec<ContentItem>,
    },
}

#[derive(Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentItem {
    InputText { text: String },
    OutputText { text: String },
}

/// Codex auth.json structure
#[derive(Deserialize, Debug, Clone)]
struct AuthData {
    #[serde(rename = "OPENAI_API_KEY")]
    api_key: Option<String>,
    tokens: Option<TokenData>,
}

#[derive(Deserialize, Debug, Clone)]
struct TokenData {
    access_token: String,
    account_id: String,
    #[allow(dead_code)]
    refresh_token: Option<String>,
}

struct ProxyServer {
    client: Client,
    auth_data: AuthData,
}

impl ProxyServer {
    async fn new(auth_path: &str) -> Result<Self> {
        let auth_path = if auth_path.starts_with("~/") {
            let home = std::env::var("HOME").context("HOME environment variable not set")?;
            auth_path.replace("~", &home)
        } else {
            auth_path.to_string()
        };

        let auth_content = tokio::fs::read_to_string(&auth_path)
            .await
            .context("Failed to read auth.json")?;

        let mut auth_data: AuthData = serde_json::from_str(&auth_content)
            .context("Failed to parse auth.json")?;

        if auth_data.api_key.is_none() {
            if let Ok(env_key) = std::env::var("OPENAI_API_KEY") {
                let trimmed = env_key.trim();
                if !trimmed.is_empty() {
                    auth_data.api_key = Some(trimmed.to_string());
                }
            }
        }

        // Create client with browser-like configuration
        let client = Client::builder()
            .user_agent("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
            .build()
            .context("Failed to create HTTP client")?;

        Ok(Self {
            client,
            auth_data,
        })
    }

    fn convert_chat_to_responses(&self, chat_req: ChatCompletionsRequest) -> ResponsesApiRequest {
        let ChatCompletionsRequest {
            model,
            messages,
            temperature: _,
            max_tokens: _,
            stream: _stream,
            reasoning,
            tools,
            tool_choice,
        } = chat_req;

        // Convert messages to ResponseItems, and map system messages to instructions.
        let mut input = Vec::new();
        let mut system_messages = Vec::new();

        for msg in messages {
            let normalized_role = normalize_role(&msg.role);
            let mut content_text = content_to_text(&msg.content);
            if content_text.is_empty() {
                if let Some(tool_calls) = msg.tool_calls.as_deref() {
                    content_text = tool_calls_to_text(tool_calls);
                }
            }
            if msg.role.trim().eq_ignore_ascii_case("tool") {
                if let Some(tool_call_id) = msg.tool_call_id.as_deref() {
                    if content_text.is_empty() {
                        content_text = format!("Tool result for {}.", tool_call_id);
                    } else {
                        content_text = format!("Tool result for {}: {}", tool_call_id, content_text);
                    }
                }
            }
            if content_text.is_empty() {
                continue;
            }

            if normalized_role == "system" || normalized_role == "developer" {
                system_messages.push(content_text);
                continue;
            }

            input.push(ResponseItem::Message {
                id: None,
                role: normalized_role.clone(),
                content: vec![content_item_for_role(&normalized_role, content_text)],
            });
        }

        let instructions = if system_messages.is_empty() {
            "You are a helpful AI assistant. Provide clear, accurate, and concise responses to user questions and requests.".to_string()
        } else {
            system_messages.join("\n\n")
        };

        let tool_choice = normalize_tool_choice(tool_choice);
        let tools = normalize_tools(tools.unwrap_or_default());

        ResponsesApiRequest {
            model,
            instructions,
            input,
            tools,
            tool_choice,
            parallel_tool_calls: false,
            reasoning,
            store: false,
            stream: true,
            include: vec![],
        }
    }


    async fn proxy_request(&self, chat_req: ChatCompletionsRequest) -> Result<ChatCompletionsResponse> {
        // Convert to Responses API format
        let responses_req = self.convert_chat_to_responses(chat_req);
        let accept_header = "text/event-stream";
        let use_openai = self.should_use_openai(&responses_req);
        let mut request_builder = if use_openai {
            let api_key = self
                .auth_data
                .api_key
                .as_ref()
                .context("OPENAI_API_KEY not configured")?;
            self.client
                .post("https://api.openai.com/v1/responses")
                .header("Content-Type", "application/json")
                .header("Accept", accept_header)
                .header("Authorization", format!("Bearer {}", api_key))
                .header("OpenAI-Beta", "responses=experimental")
        } else {
            self.client
                .post("https://chatgpt.com/backend-api/codex/responses")
                .header("Content-Type", "application/json")
                .header("Accept", accept_header)
                .header("Accept-Language", "en-US,en;q=0.9")
                .header("Accept-Encoding", "gzip, deflate, br")
                .header("Referer", "https://chatgpt.com/")
                .header("Origin", "https://chatgpt.com")
                .header("Sec-Fetch-Dest", "empty")
                .header("Sec-Fetch-Mode", "cors")
                .header("Sec-Fetch-Site", "same-origin")
                .header("Cache-Control", "no-cache")
                .header("Pragma", "no-cache")
                .header("DNT", "1")
                .header("OpenAI-Beta", "responses=experimental")
                .header("originator", "codex_cli_rs")
        };

        if use_openai {
            // OpenAI API uses only the API key; no session headers required.
        } else {
            let tokens = self
                .auth_data
                .tokens
                .as_ref()
                .context("ChatGPT access token not configured")?;
            request_builder = request_builder.header("Authorization", format!("Bearer {}", tokens.access_token));
            request_builder = request_builder.header("chatgpt-account-id", &tokens.account_id);

            let session_id = Uuid::new_v4();
            request_builder = request_builder.header("session_id", session_id.to_string());
        }

        // Send request
        let response = request_builder
            .json(&responses_req)
            .send()
            .await
            .context("Failed to send request to ChatGPT backend")?;

        let status = response.status();
        let response_text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "ChatGPT backend error ({}): {}",
                status,
                response_text
            );
        }

        let mut backend_result = parse_responses_body(&response_text)
            .context("Failed to parse ChatGPT backend response")?;
        if backend_result.content.is_empty() && backend_result.tool_calls.is_empty() {
            backend_result.content = "No response content received from backend.".to_string();
        }

        let tool_calls = if backend_result.tool_calls.is_empty() {
            None
        } else {
            Some(backend_result.tool_calls)
        };
        let finish_reason = if tool_calls.is_some() {
            Some("tool_calls".to_string())
        } else {
            Some("stop".to_string())
        };

        // Create Chat Completions response
        let chat_res = ChatCompletionsResponse {
            id: format!("chatcmpl-{}", Uuid::new_v4()),
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp(),
            model: responses_req.model.clone(),
            choices: vec![Choice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant".to_string(),
                    content: backend_result.content,
                    tool_calls,
                },
                finish_reason,
            }],
            usage: None,
        };
        
        Ok(chat_res)
    }

    fn should_use_openai(&self, responses_req: &ResponsesApiRequest) -> bool {
        if self.auth_data.tokens.is_none() && self.auth_data.api_key.is_some() {
            return true;
        }

        responses_req.reasoning.is_some() && self.auth_data.api_key.is_some()
    }
}

fn content_to_text(content: &Option<Value>) -> String {
    let Some(content) = content.as_ref() else {
        return String::new();
    };

    match content {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| {
                if let Some(obj) = v.as_object() {
                    obj.get("text")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string())
                } else {
                    v.as_str().map(|s| s.to_string())
                }
            })
            .collect::<Vec<String>>()
            .join(" "),
        Value::Object(obj) => obj
            .get("text")
            .and_then(|t| t.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| content.to_string()),
        Value::Null => String::new(),
        _ => content.to_string(),
    }
}

fn content_item_for_role(role: &str, text: String) -> ContentItem {
    let role = role.trim();
    if role.eq_ignore_ascii_case("assistant") || role.eq_ignore_ascii_case("tool") {
        ContentItem::OutputText { text }
    } else {
        ContentItem::InputText { text }
    }
}

fn normalize_role(role: &str) -> String {
    let role = role.trim().to_ascii_lowercase();
    match role.as_str() {
        "system" => "system".to_string(),
        "developer" => "developer".to_string(),
        "assistant" => "assistant".to_string(),
        "user" => "user".to_string(),
        "tool" | "function" | "tool_result" | "tool_response" => "user".to_string(),
        _ => "user".to_string(),
    }
}

fn tool_calls_to_text(tool_calls: &[Value]) -> String {
    let mut lines = Vec::new();
    for call in tool_calls {
        let name = call
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| call.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()))
            .unwrap_or("unknown");
        let args = call
            .get("arguments")
            .or_else(|| call.get("function").and_then(|f| f.get("arguments")))
            .map(|v| v.to_string())
            .unwrap_or_else(|| "{}".to_string());
        lines.push(format!("Tool call: {} {}", name, args));
    }
    lines.join("\n")
}

fn normalize_tool_choice(choice: Option<Value>) -> Value {
    match choice {
        Some(Value::String(choice)) if !choice.trim().is_empty() => Value::String(choice),
        Some(Value::Object(obj)) => {
            if let Some(Value::String(kind)) = obj.get("type") {
                if kind == "function" {
                    if let Some(Value::String(name)) = obj.get("name") {
                        return json!({ "type": "function", "name": name });
                    }
                    if let Some(Value::Object(function)) = obj.get("function") {
                        if let Some(Value::String(name)) = function.get("name") {
                            return json!({ "type": "function", "name": name });
                        }
                    }
                }
            }
            Value::String("auto".to_string())
        }
        _ => Value::String("auto".to_string()),
    }
}

fn normalize_tools(tools: Vec<Value>) -> Vec<Value> {
    let mut normalized = Vec::new();

    for tool in tools {
        let Value::Object(obj) = tool else {
            continue;
        };

        let tool_type = obj.get("type").and_then(|v| v.as_str());
        if tool_type != Some("function") {
            normalized.push(Value::Object(obj));
            continue;
        }

        if obj.get("name").and_then(|v| v.as_str()).is_some() {
            normalized.push(Value::Object(obj));
            continue;
        }

        if let Some(Value::Object(function)) = obj.get("function") {
            let name = function.get("name").and_then(|v| v.as_str());
            if let Some(name) = name {
                let mut normalized_tool = serde_json::Map::new();
                normalized_tool.insert("type".to_string(), Value::String("function".to_string()));
                normalized_tool.insert("name".to_string(), Value::String(name.to_string()));
                if let Some(description) = function.get("description") {
                    normalized_tool.insert("description".to_string(), description.clone());
                }
                if let Some(parameters) = function.get("parameters") {
                    normalized_tool.insert("parameters".to_string(), parameters.clone());
                }
                if let Some(strict) = function.get("strict") {
                    normalized_tool.insert("strict".to_string(), strict.clone());
                }
                normalized.push(Value::Object(normalized_tool));
            }
        }
    }

    normalized
}

fn fallback_models_response() -> Value {
    json!({
        "object": "list",
        "data": [
            {
                "id": "gpt-5.2-codex",
                "object": "model",
                "created": 1687882411,
                "owned_by": "openai"
            },
            {
                "id": "gpt-5.1-codex-max",
                "object": "model",
                "created": 1687882411,
                "owned_by": "openai"
            },
            {
                "id": "gpt-5.2",
                "object": "model",
                "created": 1687882411,
                "owned_by": "openai"
            },
            {
                "id": "gpt-5.1-codex-mini",
                "object": "model",
                "created": 1687882411,
                "owned_by": "openai"
            }
        ]
    })
}

#[derive(Default, Debug)]
struct BackendResult {
    content: String,
    tool_calls: Vec<ToolCall>,
}

fn parse_responses_body(body: &str) -> Result<BackendResult> {
    if body.lines().any(|line| line.trim_start().starts_with("data: ")) {
        parse_sse_body(body)
    } else {
        parse_json_body(body)
    }
}

fn parse_sse_body(body: &str) -> Result<BackendResult> {
    let mut result = BackendResult::default();
    let mut saw_delta = false;
    let mut tool_calls = Vec::new();
    let mut tool_call_index = HashMap::new();

    for line in body.lines() {
        let line = line.trim_start();
        if !line.starts_with("data: ") {
            continue;
        }

        let json_data = line[6..].trim();
        if json_data == "[DONE]" {
            break;
        }

        let event: Value = match serde_json::from_str(json_data) {
            Ok(event) => event,
            Err(_) => continue,
        };

        if let Some(error) = event.get("error") {
            let message = error
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown backend error");
            bail!("ChatGPT backend error: {}", message);
        }

        if let Some(event_type) = event.get("type").and_then(|v| v.as_str()) {
            match event_type {
                "response.output_text.delta" => {
                    if let Some(delta) = event.get("delta").and_then(|v| v.as_str()) {
                        result.content.push_str(delta);
                        saw_delta = true;
                    }
                }
                "response.output_item.added" | "response.output_item.done" => {
                    if let Some(item) = event.get("item") {
                        if !saw_delta {
                            if let Some(text) = extract_text_from_output_item(item) {
                                result.content.push_str(&text);
                            }
                        }
                        merge_tool_calls(
                            &mut tool_calls,
                            &mut tool_call_index,
                            extract_tool_calls_from_output_item(item),
                        );
                    }
                }
                _ => {}
            }
            continue;
        }

        if let Some(delta) = event.get("delta").and_then(|v| v.as_str()) {
            result.content.push_str(delta);
            saw_delta = true;
            continue;
        }

        if saw_delta {
            continue;
        }

        if let Some(text) = event.get("text").and_then(|v| v.as_str()) {
            result.content.push_str(text);
            continue;
        }

        if let Some(item) = event.get("item") {
            if let Some(text) = extract_text_from_output_item(item) {
                result.content.push_str(&text);
            }
            merge_tool_calls(
                &mut tool_calls,
                &mut tool_call_index,
                extract_tool_calls_from_output_item(item),
            );
        }

        if let Some(delta) = event.get("delta") {
            if let Some(tool_calls_array) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                merge_tool_calls(
                    &mut tool_calls,
                    &mut tool_call_index,
                    extract_tool_calls_from_array(tool_calls_array),
                );
            }
        }

        if let Some(tool_calls_array) = event.get("tool_calls").and_then(|v| v.as_array()) {
            merge_tool_calls(
                &mut tool_calls,
                &mut tool_call_index,
                extract_tool_calls_from_array(tool_calls_array),
            );
        }
    }

    if !tool_calls.is_empty() {
        result.tool_calls = tool_calls
            .into_iter()
            .filter(|call| !call.function.name.is_empty())
            .collect();
    }

    Ok(result)
}

fn parse_json_body(body: &str) -> Result<BackendResult> {
    let response: Value = serde_json::from_str(body).context("Failed to parse backend JSON")?;
    Ok(extract_backend_result_from_response(&response))
}

fn extract_backend_result_from_response(response: &Value) -> BackendResult {
    let mut result = BackendResult::default();

    if let Some(text) = response.get("output_text").and_then(|v| v.as_str()) {
        result.content.push_str(text);
    }

    if let Some(inner_response) = response.get("response") {
        if let Some(text) = inner_response.get("output_text").and_then(|v| v.as_str()) {
            result.content.push_str(text);
        }

        if let Some(content_arr) = inner_response.get("content").and_then(|v| v.as_array()) {
            result.content.push_str(&extract_text_from_content_array(content_arr));
            result.tool_calls.extend(extract_tool_calls_from_array(content_arr));
        }

        if let Some(output_items) = inner_response.get("output").and_then(|v| v.as_array()) {
            for item in output_items {
                if let Some(text) = extract_text_from_output_item(item) {
                    result.content.push_str(&text);
                }
                result.tool_calls.extend(extract_tool_calls_from_output_item(item));
            }
        }
    }

    if let Some(content_arr) = response.get("content").and_then(|v| v.as_array()) {
        result.content.push_str(&extract_text_from_content_array(content_arr));
        result.tool_calls.extend(extract_tool_calls_from_array(content_arr));
    }

    if let Some(output_items) = response.get("output").and_then(|v| v.as_array()) {
        for item in output_items {
            if let Some(text) = extract_text_from_output_item(item) {
                result.content.push_str(&text);
            }
            result.tool_calls.extend(extract_tool_calls_from_output_item(item));
        }
    }

    if let Some(tool_calls) = response.get("tool_calls").and_then(|v| v.as_array()) {
        result.tool_calls.extend(extract_tool_calls_from_array(tool_calls));
    }

    if !result.tool_calls.is_empty() {
        result.tool_calls = result
            .tool_calls
            .into_iter()
            .filter(|call| !call.function.name.is_empty())
            .collect();
    }

    result
}

fn extract_text_from_content_array(content_arr: &[Value]) -> String {
    let mut collected = String::new();
    for content in content_arr {
        if let Some(kind) = content.get("type").and_then(|v| v.as_str()) {
            if kind != "output_text" && kind != "text" {
                continue;
            }
        }
        if let Some(text) = content.get("text").and_then(|v| v.as_str()) {
            collected.push_str(text);
        }
    }
    collected
}

fn extract_text_from_output_item(item: &Value) -> Option<String> {
    let content_arr = item.get("content").and_then(|v| v.as_array())?;
    let mut collected = String::new();
    for content in content_arr {
        if let Some(kind) = content.get("type").and_then(|v| v.as_str()) {
            if kind != "output_text" && kind != "text" {
                continue;
            }
        }
        if let Some(text) = content.get("text").and_then(|v| v.as_str()) {
            collected.push_str(text);
        }
    }

    if collected.is_empty() {
        None
    } else {
        Some(collected)
    }
}

fn extract_tool_calls_from_output_item(item: &Value) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    if let Some(call) = parse_tool_call_item(item) {
        calls.push(call);
    }

    if let Some(tool_calls) = item.get("tool_calls").and_then(|v| v.as_array()) {
        calls.extend(extract_tool_calls_from_array(tool_calls));
    }

    if let Some(content_arr) = item.get("content").and_then(|v| v.as_array()) {
        calls.extend(extract_tool_calls_from_array(content_arr));
    }

    calls
}

fn extract_tool_calls_from_array(items: &[Value]) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    for item in items {
        if let Some(call) = parse_tool_call_item(item) {
            calls.push(call);
        }
    }
    calls
}

fn merge_tool_calls(
    target: &mut Vec<ToolCall>,
    index: &mut HashMap<String, usize>,
    calls: Vec<ToolCall>,
) {
    for call in calls {
        if let Some(existing_index) = index.get(&call.id).copied() {
            let existing = &mut target[existing_index];
            if existing.function.name.is_empty() && !call.function.name.is_empty() {
                existing.function.name = call.function.name.clone();
            }
            if call.function.arguments.len() > existing.function.arguments.len() {
                existing.function.arguments = call.function.arguments.clone();
            }
        } else {
            index.insert(call.id.clone(), target.len());
            target.push(call);
        }
    }
}

fn parse_tool_call_item(item: &Value) -> Option<ToolCall> {
    let item_type = item.get("type").and_then(|v| v.as_str());
    let looks_like_tool_call = matches!(item_type, Some("tool_call" | "function_call"))
        || item
            .get("function")
            .and_then(|f| f.get("name").or_else(|| f.get("arguments")))
            .is_some();
    if !looks_like_tool_call {
        return None;
    }

    let name = item
        .get("name")
        .and_then(|v| v.as_str())
        .or_else(|| item.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()))
        .or_else(|| item.get("tool").and_then(|f| f.get("name")).and_then(|v| v.as_str()))
        .map(|s| s.to_string())
        .unwrap_or_default();

    let args_value = item
        .get("arguments")
        .or_else(|| item.get("input"))
        .or_else(|| item.get("parameters"))
        .or_else(|| item.get("function").and_then(|f| f.get("arguments")));
    let arguments = match args_value {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(_)) | Some(Value::Array(_)) => args_value.unwrap().to_string(),
        _ => "{}".to_string(),
    };

    let id = item
        .get("id")
        .or_else(|| item.get("call_id"))
        .or_else(|| item.get("tool_call_id"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| item.get("index").and_then(|v| v.as_i64()).map(|i| format!("call_index_{}", i)))
        .unwrap_or_else(|| format!("call_{}", Uuid::new_v4()));

    Some(ToolCall {
        id,
        tool_type: "function".to_string(),
        function: ToolCallFunction {
            name,
            arguments,
        },
    })
}

fn build_sse_response(response: &ChatCompletionsResponse) -> warp::reply::Response {
    let chunk_id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();
    let model = response.model.as_str();
    let content = response
        .choices
        .first()
        .map(|choice| choice.message.content.as_str())
        .unwrap_or_default();
    let tool_calls = response
        .choices
        .first()
        .and_then(|choice| choice.message.tool_calls.as_ref());
    let has_tool_calls = tool_calls.is_some();

    let mut chunks = Vec::new();
    chunks.push(json!({
        "id": &chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant" },
            "finish_reason": null
        }]
    }));

    if let Some(tool_calls) = tool_calls {
        let tool_calls_delta = tool_calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                json!({
                    "index": index,
                    "id": call.id.as_str(),
                    "type": call.tool_type.as_str(),
                    "function": {
                        "name": call.function.name.as_str(),
                        "arguments": call.function.arguments.as_str()
                    }
                })
            })
            .collect::<Vec<_>>();
        chunks.push(json!({
            "id": &chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "tool_calls": tool_calls_delta },
                "finish_reason": null
            }]
        }));
    }

    if !content.is_empty() {
        chunks.push(json!({
            "id": &chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "content": content },
                "finish_reason": null
            }]
        }));
    }

    let finish_reason = if has_tool_calls { "tool_calls" } else { "stop" };
    chunks.push(json!({
        "id": &chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish_reason
        }]
    }));

    let mut sse_body = String::new();
    for chunk in chunks {
        sse_body.push_str("data: ");
        sse_body.push_str(&chunk.to_string());
        sse_body.push_str("\n\n");
    }
    sse_body.push_str("data: [DONE]\n\n");

    let reply = warp::reply::with_header(sse_body, "content-type", "text/event-stream");
    let reply = warp::reply::with_header(reply, "cache-control", "no-cache");
    let reply = warp::reply::with_header(reply, "connection", "keep-alive");
    let reply = warp::reply::with_header(reply, "access-control-allow-origin", "*");
    reply.into_response()
}

// Enhanced logging function
fn log_request(method: &warp::http::Method, path: &str, headers: &warp::http::HeaderMap) {
    let timestamp = chrono::Utc::now().format("%Y-%m-%d %H:%M:%S%.3f UTC");
    
    println!("\n🔍 === INTERCEPTED REQUEST ===");
    println!("⏰ Timestamp: {}", timestamp);
    println!("📥 Method: {}", method);
    println!("📍 Path: {}", path);
    
    // Log all headers with special attention to problematic ones
    println!("\n📋 Headers ({} total):", headers.len());
    for (name, value) in headers.iter() {
        let header_name = name.as_str().to_lowercase();
        let value_str = match value.to_str() {
            Ok(v) => v,
            Err(_) => "[INVALID UTF-8]"
        };
        
        // Highlight potential CLINE-specific headers
        if header_name.contains("user-agent") || header_name.contains("client") || header_name.contains("cline") {
            println!("  🎯 {}: {}", name, value_str);
        } else if header_name == "authorization" {
            println!("  🔐 {}: {}***", name, &value_str[..std::cmp::min(20, value_str.len())]);
        } else {
            println!("  📄 {}: {}", name, value_str);
        }
    }
    
    // Check for VS Code specific patterns
    let user_agent = headers.get("user-agent")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("none");
    
    if user_agent.to_lowercase().contains("vscode") {
        println!("🎯 DETECTED: VS Code client!");
    }
    if user_agent.to_lowercase().contains("cline") {
        println!("🎯 DETECTED: CLINE extension!");
    }
    
    println!("🔍 === END INTERCEPT ===\n");
}

// Removed catch_all_handler - using inline closure to avoid body consumption conflicts

#[tokio::main]
async fn main() -> Result<()> {
    env_logger::init();
    let args = Args::parse();

    println!("Initializing Codex OpenAI Proxy...");
    
    let proxy = ProxyServer::new(&args.auth_path).await?;
    println!("✓ Loaded authentication from {}", args.auth_path);

    // Health check endpoint (removed unused variable warning)
    let _health = warp::path("health")
        .and(warp::get())
        .map(|| {
            println!("💚 Health check requested");
            warp::reply::json(&json!({
                "status": "ok",
                "service": "codex-openai-proxy"
            }))
        });

    // Multiple endpoints for CLINE compatibility
    let proxy_filter = warp::any().map(move || proxy.clone());
    
    let _chat_completions_v1 = warp::path!("v1" / "chat" / "completions")
        .and(warp::post())
        .and(warp::header::headers_cloned())
        .and(warp::body::json())
        .and(proxy_filter.clone())
        .and_then(handle_chat_completions);
        
    let _chat_completions_direct = warp::path("chat")
        .and(warp::path("completions"))
        .and(warp::path::end())
        .and(warp::post())
        .and(warp::header::headers_cloned())
        .and(warp::body::json())
        .and(proxy_filter.clone())
        .and_then(handle_chat_completions);

    // Models endpoints
    let _models_v1 = warp::path!("v1" / "models")
        .and(warp::get())
        .and(warp::header::headers_cloned())
        .and_then(handle_models);
        
    let _models_direct = warp::path("models")
        .and(warp::get())
        .and(warp::header::headers_cloned())
        .and_then(handle_models);

    // CORS headers - allow all headers to fix CLINE issues
    let cors = warp::cors()
        .allow_any_origin()
        .allow_headers(vec!["authorization", "content-type", "accept", "accept-encoding", "x-stainless-arch", "x-stainless-lang", "x-stainless-os", "x-stainless-package-version", "x-stainless-retry-count", "x-stainless-runtime", "x-stainless-runtime-version", "x-stainless-timeout"])
        .allow_methods(vec!["GET", "POST", "PUT", "DELETE", "OPTIONS"]);

    // BULLETPROOF SOLUTION - Single universal handler (removed old catch_all)
    let universal_handler = warp::any()
        .and(warp::method())
        .and(warp::path::full())
        .and(warp::header::headers_cloned())
        .and(warp::body::bytes())
        .and(proxy_filter.clone())
        .and_then(universal_request_handler);

    let routes = universal_handler
        .with(cors)
        .with(warp::log("codex_proxy"));

    println!("🚀 Codex OpenAI Proxy listening on http://0.0.0.0:{}", args.port);
    println!("   Health check: http://localhost:{}/health", args.port);
    println!("   Chat endpoint: http://localhost:{}/v1/chat/completions", args.port);
    println!("\n   Configure CLINE with:");
    println!("   Base URL: http://localhost:{}", args.port);
    println!("   Model: gpt-5");
    println!("   Models: gpt-5.2-codex, gpt-5.1-codex-max, gpt-5.2, gpt-5.1-codex-mini");
    println!("   API Key: (any value)");

    warp::serve(routes)
        .run(([0, 0, 0, 0], args.port))
        .await;

    Ok(())
}

// Universal handler that routes based on path and method
async fn universal_request_handler(
    method: warp::http::Method,
    path: warp::path::FullPath,
    headers: warp::http::HeaderMap,
    body: bytes::Bytes,
    proxy: ProxyServer,
) -> Result<impl warp::Reply, warp::Rejection> {
    let path_str = path.as_str();
    
    log_request(&method, path_str, &headers);
    
    match (method.as_str(), path_str) {
        ("GET", "/health") => {
            println!("💚 Health check requested");
            Ok(warp::reply::json(&json!({
                "status": "ok",
                "service": "codex-openai-proxy"
            })).into_response())
        },
        ("GET", "/models") | ("GET", "/v1/models") => {
            println!("📋 === MATCHED MODELS REQUEST ===");
            println!("📋 === END MATCHED ===\n");

            Ok(warp::reply::json(&fallback_models_response()).into_response())
        },
        ("POST", "/chat/completions") | ("POST", "/v1/chat/completions") => {
            println!("🔥 === MATCHED CHAT COMPLETIONS ===");
            
            // LOG EXACT CLINE REQUEST FOR CURL REPLICATION
            println!("\n📋 === CLINE REQUEST DETAILS FOR CURL ===");
            println!("Method: POST");
            println!("Path: {}", path_str);
            println!("Body size: {} bytes", body.len());
            
            // Log all headers in curl format
            println!("\nHeaders for curl:");
            for (name, value) in headers.iter() {
                if let Ok(value_str) = value.to_str() {
                    if name.as_str().to_lowercase() == "authorization" {
                        println!("  -H \"{}: {}***\"", name, &value_str[..std::cmp::min(20, value_str.len())]);
                    } else if name.as_str().to_lowercase().starts_with("x-forwarded") {
                        println!("  # Skip: -H \"{}: {}\"", name, value_str);
                    } else {
                        println!("  -H \"{}: {}\"", name, value_str);
                    }
                }
            }
            
            // Log body (truncated for readability)
            println!("\nBody (first 1000 chars):");
            if let Ok(body_str) = std::str::from_utf8(&body) {
                let truncated = if body_str.len() > 1000 {
                    format!("{}... [TRUNCATED]", &body_str[..1000])
                } else {
                    body_str.to_string()
                };
                println!("{}", truncated);
                
                // Generate curl command
                println!("\n🚀 CURL COMMAND TO REPLICATE:");
                println!("curl -X POST http://localhost:8888{} \\", path_str);
                for (name, value) in headers.iter() {
                    if let Ok(value_str) = value.to_str() {
                        if !name.as_str().to_lowercase().starts_with("x-forwarded") 
                           && name.as_str().to_lowercase() != "host" {
                            if name.as_str().to_lowercase() == "authorization" {
                                println!("  -H \"{}: test-key\" \\", name);
                            } else {
                                println!("  -H \"{}: {}\" \\", name, value_str);
                            }
                        }
                    }
                }
                println!("  -d '{}'", body_str.chars().take(500).collect::<String>());
            }
            println!("📋 === END CLINE REQUEST DETAILS ===\n");
            
            // Parse JSON from bytes
            let chat_req: ChatCompletionsRequest = match serde_json::from_slice(&body) {
                Ok(req) => req,
                Err(e) => {
                    println!("❌ JSON parse error: {}", e);
                    return Ok(warp::reply::with_status(
                        "Invalid JSON",
                        warp::http::StatusCode::BAD_REQUEST
                    ).into_response());
                }
            };
            
            println!("   Model: {}", chat_req.model);
            println!("   Messages: {} items", chat_req.messages.len());
            for (i, msg) in chat_req.messages.iter().enumerate() {
                let content_preview = match &msg.content {
                    Some(Value::String(s)) => s.chars().take(50).collect::<String>(),
                    Some(Value::Array(arr)) => format!("[array with {} items]", arr.len()),
                    Some(Value::Null) | None => "[empty]".to_string(),
                    Some(value) => {
                        format!("[{}]", value.to_string().chars().take(50).collect::<String>())
                    }
                };
                println!("   [{}] {}: {}", i, msg.role, content_preview);
            }
            println!("🔥 === END MATCHED ===\n");

            let stream_requested = chat_req.stream.unwrap_or(false);
            match proxy.proxy_request(chat_req).await {
                Ok(response) => {
                    if stream_requested {
                        println!("🔄 STREAMING: sending SSE response");
                        Ok(build_sse_response(&response).into_response())
                    } else {
                        let reply = warp::reply::json(&response);
                        let reply = warp::reply::with_header(reply, "content-type", "application/json");
                        let reply = warp::reply::with_header(reply, "access-control-allow-origin", "*");
                        Ok(reply.into_response())
                    }
                },
                Err(e) => {
                    eprintln!("Proxy error: {:#}", e);
                    let reply = warp::reply::json(&json!({
                        "error": {
                            "message": format!("Proxy error: {}", e),
                            "type": "proxy_error",
                            "code": "internal_error"
                        }
                    }));
                    let reply = warp::reply::with_header(reply, "content-type", "application/json");
                    let reply = warp::reply::with_header(reply, "access-control-allow-origin", "*");
                    Ok(reply.into_response())
                }
            }
        },
        _ => {
            println!("❌ UNMATCHED: {} {}", method, path_str);
            Ok(warp::reply::with_status(
                "Not found",
                warp::http::StatusCode::NOT_FOUND
            ).into_response())
        }
    }
}

async fn handle_models(
    headers: warp::http::HeaderMap,
) -> Result<impl warp::Reply, warp::Rejection> {
    log_request(&warp::http::Method::GET, "/models", &headers);
    
    println!("📋 === MATCHED MODELS REQUEST ===");
    println!("📋 === END MATCHED ===\n");
    
    Ok(warp::reply::json(&fallback_models_response()))
}

async fn handle_chat_completions(
    headers: warp::http::HeaderMap,
    req: ChatCompletionsRequest,
    proxy: ProxyServer,
) -> Result<impl warp::Reply, warp::Rejection> {
    // Enhanced logging for successful matches
    log_request(&warp::http::Method::POST, "/chat/completions", &headers);
    
    println!("🔥 === MATCHED CHAT COMPLETIONS ===");
    println!("   Model: {}", req.model);
    println!("   Messages: {} items", req.messages.len());
    println!("🔥 === END MATCHED ===\n");
    
    match proxy.proxy_request(req).await {
        Ok(response) => Ok(warp::reply::json(&response)),
        Err(e) => {
            eprintln!("Proxy error: {:#}", e);
            Ok(warp::reply::json(&json!({
                "error": {
                    "message": format!("Proxy error: {}", e),
                    "type": "proxy_error",
                    "code": "internal_error"
                }
            })))
        }
    }
}

// Make ProxyServer cloneable for warp filters
impl Clone for ProxyServer {
    fn clone(&self) -> Self {
        Self {
            client: self.client.clone(),
            auth_data: self.auth_data.clone(),
        }
    }
}
