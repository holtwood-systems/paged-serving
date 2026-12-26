//! HTTP 服务层
//!
//! 提供 OpenAI 兼容的最小服务接口、健康检查与指标暴露。
//!
//! # 并发模型
//!
//! [`crate::InferenceEngine`] 由唯一的后台任务（"引擎循环"）独占持有，HTTP handler
//! 不持锁、也不在 async 运行时上执行同步推理：
//!
//! - handler 通过 mpsc 通道提交请求，并等待该请求的专属事件流；
//! - 引擎循环在每一步之间清空提交队列，使调度器能看到并发请求、
//!   组成真正的 continuous batching 批次；
//! - 流式响应随 token 生成逐片段推送；文本片段由 tokenizer 在可安全追加时产生。

mod admission;
mod http_api;
mod openai_types;
mod sse;
mod templates;
#[cfg(test)]
mod tests;

pub use http_api::{
    create_router, create_router_with_engine, create_router_with_engine_and_shutdown,
};
