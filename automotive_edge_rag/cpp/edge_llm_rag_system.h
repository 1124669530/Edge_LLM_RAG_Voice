#pragma once

#include <Python.h>
#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <memory>
#include <filesystem>

#include <unordered_map>
#include <atomic>
#include "query_classifier.h"
#include "ZmqServer.h"
#include "ZmqClient.h"

namespace fs = std::filesystem;

namespace py = pybind11;

namespace edge_llm_rag
{
    // 接收用户文本问题，根据问题类型进行分类，调用RAG模型和LLM模型进行推理，最后将结果返回给用户
    class EdgeLLMRAGSystem
    {
    public:
        // 构造函数和析构函数
        // 在 C++ 里嵌入 Python 检索器，并在系统启动时一次性加载 RAG 检索模型与向量库，为后续查询处理做好准备
        explicit EdgeLLMRAGSystem();
        ~EdgeLLMRAGSystem();


        // 完成查询分类器创建、缓存重置和系统就绪标记
        bool initialize();
        
        // 处理用户查询的核心函数，根据查询类型调用不同的响应函数，并使用缓存优化性能
        std::string process_query(const std::string &query,
                                  const std::string &user_id = "",
                                  const std::string &context = "");

        // 分类查询，返回查询类型和相关信息
        QueryClassification classify_query(const std::string &query);

        // RAG模型响应函数，结合检索结果生成回答
        std::string rag_only_response(const std::string &query, bool preload = false);

        // LLM模型响应函数，直接生成回答
        std::string llm_only_response(const std::string &query);

        // 混合响应函数，根据查询类型和内容决定使用RAG、LLM还是两者结合的方式生成回答
        std::string hybrid_response(const std::string &query);

        // 清理缓存，释放内存
        bool cleanup_cache();

    private:
        bool is_initialized_;

        py::object searcher;
        py::scoped_interpreter guard{};

        zmq_component::ZmqClient tts_client_{"tcp://localhost:7777"};
        zmq_component::ZmqClient llm_client_{"tcp://localhost:8899"};

        std::unique_ptr<QueryClassifier>
            query_classifier_;

        std::unordered_map<std::string, std::string> query_cache_;

        bool add_to_cache(const std::string &query, const std::string &response);
        std::string get_from_cache(const std::string &query);
        bool is_cache_valid(const std::string &query);

        void rag_message_worker(const std::string &rag_text);
        bool preload_common_queries();
    };

} // namespace edge_llm_rag