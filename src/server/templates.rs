use super::openai_types::ChatMessage;
use crate::config::TokenizerKind;

/// 构建 Chat Completions 的 prompt 文本。
///
/// - [`TokenizerKind::HuggingFace`]：应用 Qwen2 的 chat template（`<|im_start|>`），
///   与 HF 模型词表对齐；其他模型需按需扩展。
/// - [`TokenizerKind::Simple`]：保持简单的 `role: content` 文本拼接（默认/测试）。
pub(super) fn build_chat_prompt(kind: &TokenizerKind, messages: &[ChatMessage]) -> String {
    match kind {
        TokenizerKind::HuggingFace => qwen2_chat_prompt(messages),
        TokenizerKind::Simple => messages
            .iter()
            .map(|message| format!("{}: {}", message.role, message.content))
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// Qwen2 系模型的 chat template：
///
/// - 有 system 消息时以 `<|im_start|>system\n{content}<|im_end|>` 开头；
/// - 每个 user/assistant 消息为 `<|im_start|>{role}\n{content}<|im_end|>`；
/// - 最后追加 `<|im_start|>assistant`，提示模型开始回复。
pub(super) fn qwen2_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut parts = Vec::with_capacity(messages.len() + 1);
    for (i, message) in messages.iter().enumerate() {
        // 仅第一条 system 消息按 system 特殊处理；后续重复按普通消息（防御）。
        if i == 0 && message.role == "system" {
            parts.push(format!("<|im_start|>system\n{}<|im_end|>", message.content));
        } else {
            parts.push(format!(
                "<|im_start|>{}\n{}<|im_end|>",
                message.role, message.content
            ));
        }
    }
    // Qwen2 模板在 assistant 引导后带一个换行；仓库的 llama.cpp 对齐 oracle
    // （tests/tiny_llm_text_e2e.rs）同样以 "<|im_start|>assistant\n" 结尾。
    parts.push("<|im_start|>assistant\n".to_string());
    parts.join("\n")
}
