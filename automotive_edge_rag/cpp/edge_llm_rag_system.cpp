#pragma once
#include "edge_llm_rag_system.h"
#include "query_classifier.h"
#include <iostream>
#include <chrono>
#include <thread>
#include <random>
#include <iomanip>
#include <regex>
#include <cwchar>
#include <cstdlib>
#include <codecvt>

namespace edge_llm_rag
{
    // 在C++当中嵌入调用Python解释器，使用pybind11库来实现C++和Python的交互，而非HTTP 进程等
    EdgeLLMRAGSystem::EdgeLLMRAGSystem()
        :  is_initialized_(false)       // 标记系统为未初始化
    {
        // 在C++嵌入的Python解释器里，导入Python的内置模块sys
        // py::module_ 来自 pybind11，说明是通过 pybind11 embed 模式 在 C++ 中直接调用 Python
        // 相当于Python中的import sys；
        py::module_ sys = py::module_::import("sys");
        
        // sys.path是Python导入模块时会去查询的路径列表
        py::list path = sys.attr("path");
        
        // 将叫“python”的目录添加到sys.path中，这样Python才能找到我们写的Python模块
        path.append("python");

        // 导入 Python 模块 vehicle_vector_search，并创建 VehicleVectorSearch 类的实例
        // 相当于 Python 中的 from vehicle_vector_search import VehicleVectorSearch; 
        py::module_ mod = py::module_::import("vehicle_vector_search");
        
        // 相当于Python中 searcher = VehicleVectorSearch("vector_db")创建了一个 Python 对象实例，并保存到成员变量 searcher 中，这个对象是 VehicleVectorSearch 类的实例，构造函数参数是 "vector_db"
        searcher = mod.attr("VehicleVectorSearch")("vector_db");

        // 模型不是每次查询都加载，而是在系统初始化时加载一次，后续查询直接使用已经加载的模型，这样可以大幅提升响应速度
        std::cout << "Loading model once..." << std::endl;

        // 记录加载模型的开始时间，方便后续优化
        auto load_t0 = std::chrono::high_resolution_clock::now();

        // _FILE_ 是一个预定义的宏，表示当前源文件的路径，通过 std::filesystem 获取当前 cpp 文件所在目录，例如：/home/fengjie/git_Cpp_project/Edge_LLM_RAG_Voice-master/automotive_edge_rag/cpp/edge_llm_rag_system.cpp
        // fs::absolute(__FILE__)表示转成绝对路径  
        // .parent_path() 获取当前 cpp 文件所在目录，例如：/home/fengjie/git_Cpp_project/Edge_LLM_RAG_Voice-master/automotive_edge_rag/cpp
        fs::path cpp_dir = fs::absolute(__FILE__).parent_path();

        // 拼接模型的目录文件路径 /home/fengjie/git_Cpp_project/Edge_LLM_RAG_Voice-master/automotive_edge_rag/models
        fs::path model_path = cpp_dir.parent_path() / "models";

        // 将模型路径传递给 Python 的 VehicleVectorSearch 类的 load_model 方法，加载模型
        // 模型是RAG检索相关的embedding模型
        searcher.attr("load_model")(model_path.string());
        // searcher.attr("load_model")();

        // 记录加载模型的结束时间，并计算加载时间，打印出来
        auto load_t1 = std::chrono::high_resolution_clock::now();
        // 计算加载时间，单位是毫秒
        double load_ms = std::chrono::duration<double, std::milli>(load_t1 - load_t0).count();
        std::cout << "Model loaded (" << std::fixed << std::setprecision(2) << load_ms << " ms)" << std::endl;

        // 获取当前检索器的一些统计信息
        // 相当于Python中 stats = searcher.get_statistics()
        py::object stats = searcher.attr("get_statistics")();

        // 打印知识库有多少文档被建了索引 以及embedding的维度是多少
        std::cout << "Stats: total_documents=" << stats["total_documents"].cast<int>()
                  << ", embedding_dimension=" << stats["embedding_dimension"].cast<int>()
                  << std::endl;
    }

    EdgeLLMRAGSystem::~EdgeLLMRAGSystem()
    {
        
    }

    bool EdgeLLMRAGSystem::initialize()
    {
        try
        {
            // 动态创建一个QueryClassifier对象
            // 相当于query_classifier_ = std::unique_ptr<QueryClassifier>(new QueryClassifier());
            query_classifier_ = std::make_unique<QueryClassifier>();

            // 内部缓存表清空
            query_cache_.clear();

            is_initialized_ = true;
            std::cout << "系统初始化成功" << std::endl;
            return true;
        }
        catch (const std::exception &e)
        {
            std::cerr << "系统初始化失败: " << e.what() << std::endl;
            return false;
        }
    }

    std::string EdgeLLMRAGSystem::process_query(const std::string &query,
                                                const std::string &user_id,
                                                const std::string &context)
    {
        if (!is_initialized_)
        {
            return "系统未初始化";
        }

        std::string cached_response = get_from_cache(query);
        
        // 如果缓存里有这个查询的回答，就直接返回缓存的回答，避免重复计算，提高响应速度
        if (!cached_response.empty())
        {
            return cached_response;
        }

        // 分类查询
        auto classification = classify_query(query);

        std::string response;
        switch (classification.query_type)
        {
        case QueryClassification::EMERGENCY_QUERY:
            std::cout << "===============================" << std::endl;
            std::cout << "紧急查询 detected, using RAG only response." << std::endl;
            std::cout << "===============================" << std::endl;
            response = rag_only_response(query);
            break;
        case QueryClassification::FACTUAL_QUERY:
            std::cout << "===============================" << std::endl;
            std::cout << "事实性查询 detected, using RAG only response." << std::endl;
            std::cout << "===============================" << std::endl;
            response = rag_only_response(query);
            break;
        case QueryClassification::COMPLEX_QUERY:
            std::cout << "===============================" << std::endl;
            std::cout << "复杂查询 detected, using hybrid response." << std::endl;
            std::cout << "===============================" << std::endl;

            response = hybrid_response(query);
            break;
        case QueryClassification::CREATIVE_QUERY:
            std::cout << "===============================" << std::endl;
            std::cout << "创意查询 detected, using LLM only response." << std::endl;
            std::cout << "===============================" << std::endl;
            response = llm_only_response(query);
            break;
        default:
            std::cout << "===============================" << std::endl;
            std::cout << "未知查询类型, using adaptive response." << std::endl;
            std::cout << "===============================" << std::endl;
            response = hybrid_response(query);
        }

        add_to_cache(query, response);

        return response;
    }

    QueryClassification EdgeLLMRAGSystem::classify_query(const std::string &query)
    {
        if (!query_classifier_)
        {
            return QueryClassification{QueryClassification::UNKNOWN_QUERY, 0.0f, "分类器未初始化", false};
        }

        return query_classifier_->classify_query(query);
    }

    // 把 RAG 得到的长文本按标点切片，然后分段发送给 TTS 模块播报
    // 如果一次性给TTS，可能会因为文本过长而导致TTS处理缓慢或者失败，所以这里把文本切成小段，逐段发送给TTS，提升响应速度和稳定性
    // 切分策略：按照中文标点和英文标点切分 前两段跳过 后面段落逐段发送给TTS 每发送一段就等待TTS返回响应
    void EdgeLLMRAGSystem::rag_message_worker(const std::string &rag_text)
    {
        // 定义一个正则表达式，匹配中文的句号、问号、感叹号、分号、冒号、换行符，以及英文的问号、感叹号、分号、逗号、顿号和竖线等标点符号，作为切分文本的依据
        // 采用宽字符，中文标点如果直接用普通 std::string 按字节切，很容易把 UTF-8 多字节字符切坏了，所以用 std::wstring 和 std::wregex 来处理宽字符，确保中文标点能正确识别和切分
        /*
            原始的rag_text是string，里面装的是UTF-8编码的中文文本，UTF-8的一个中文字符通常不是1个字节
            比如“你”在UTF-8里面不是一个单独字节，是一串字节，如果按照逐个字节去切分会出现问题
            普通字符串是const char*  宽字符串类型是const wchar_t*
            \表示转义符，\n表示换行，不是两个字符\和n，而是一个换行符
            第一个\表示转义开始，第二个\表示真正的反斜杠字符
            []表示字符集合，正则里 \s表示空白字符 \?表示字面量问号 \!表示字面量感叹号 \；表示字面量分号 \，表示字面量逗号 \|表示字面量竖线
            想匹配真正的字符 ?，就不能直接写 ?，而要写成
        */
        // 匹配以下任意一种分隔符：中文句号、问号、叹号、分号、冒号、换行，或者“英文问号+空白”，或者“英文叹号+空白”，或者全角分号、全角逗号、顿号、竖线
        static const std::wregex wide_delimiter(
            L"([。！？；：\n]|\\?\\s|\\!\\s|\\；|\\，|\\、|\\|)");
        
        // 定义了一个结尾标记
        const std::wstring END_MARKER = L"END";

        // 将输入的 RAG 文本从 UTF-8 转换成宽字符的 std::wstring，方便使用 std::wregex 来切分文本
        std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;

        // from_bytes是把UTF-8编码的字符串转换成宽字符串，得到一个std::wstring类型的文本
        // 然后在末尾加上END_MARKER，这样即使最后一段文本没有标点符号结尾，也能通过这个特殊标记被切分出来
        std::wstring wide_text = converter.from_bytes(rag_text) + END_MARKER;

        // 使用 std::wsregex_iterator 来遍历文本中的所有匹配到的标点位置，进行切分
        // it指向第一个匹配到的分隔符，依次指向文本中匹配到的标点符号位置。
        std::wsregex_iterator it(wide_text.begin(), wide_text.end(), wide_delimiter);
        // end是结束迭代器
        std::wsregex_iterator end;

        // 跳过前两个分割点，当前回答文本是：章节: 空调系统 | 子章节: 温度调节 | 您可以通过中控屏或语音指令将空调设置为22度
        int skip_counter = 0;
        size_t last_pos = 0;


        while (it != end && skip_counter < 2)
        {
            // it->position()是当前匹配到的分隔符在文本中的位置
            // it->length()是分隔符的长度，如果匹配的是 ? ，长度可能是 2;匹配的是单个符号 |、。，长度通常是 1
            last_pos = it->position() + it->length();
            // 跳转到下一个匹配项
            ++it;
            // 计数器增加，直到跳过前两个分隔符
            ++skip_counter;
        }

        // 真正按照分隔符切断并发送
        while (it != end)
        {
            // 上一段结束后的起点
            size_t seg_start = last_pos;
            // 当前分隔符起始位置
            size_t seg_end = it->position();

            last_pos = seg_end + it->length();
            // 取出当前句子的正文
            std::wstring wide_segment = wide_text.substr(seg_start, seg_end - seg_start);
            
            // 对每个切出来的片段进行首尾空白清理，找到第一个不是空格、tab、换行、回车的位置
            wide_segment.erase(0, wide_segment.find_first_not_of(L" \t\n\r"));
            // 找到最后一个不是空格、tab、换行、回车的位置，保留到这个位置，删除后面的空白
            wide_segment.erase(wide_segment.find_last_not_of(L" \t\n\r") + 1);

            // 非空发给TTS模块进行语音合成，如果这一段文本是空的，就不发了，避免TTS处理无效请求
            if (!wide_segment.empty())
            {
                // converter.to_bytes(wide_segment) 把宽字符串重新转回 UTF-8 字符串
                auto response1 = tts_client_.request(converter.to_bytes(wide_segment));
                // 打印TTS模块的响应，方便调试和优化
                std::cout << "[tts -> RAG] received: " << response1 << std::endl;
                // queue.push_text(converter.to_bytes(wide_segment));
            }
            ++it;
        }

        // 最后一个分隔符之后的尾巴，之前是每次遇到一个分隔符，就取“上一个边界到当前分隔符之间”的内容
        if (last_pos < wide_text.length())
        {
            std::wstring last_segment = wide_text.substr(last_pos);
            if (!last_segment.empty())
            {
                auto response1 = tts_client_.request(converter.to_bytes(last_segment));
                std::cout << "[tts -> RAG] received: " << response1 << std::endl;
                // queue.push_text(converter.to_bytes(last_segment));
            }
        }
    }

    // 只走 RAG 检索，不走 LLM 生成，直接把检索到的知识文本作为回答返回，适合FAQ类标准问答 操作说明类问答
    std::string EdgeLLMRAGSystem::rag_only_response(const std::string &query, bool preload)
    {
        // 记录检索的开始时间
        auto t0 = std::chrono::high_resolution_clock::now();
        // 调用 Python 的 search 方法进行检索,
        // 相当于 Python 中的 results = searcher.search(query, 1, 0.5)，参数是查询文本、返回结果数量（最相关的一条）、相似度阈值(相似度高于0.5才会返回结果)
        py::object results = searcher.attr("search")(query, 1, 0.5);
        // 记录检索的结束时间
        auto t1 = std::chrono::high_resolution_clock::now();

        // 计算检索时间，单位是毫秒
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 打印查询文本和检索时间
        std::cout << "\nQuery: '" << query << "'\n";
        std::cout
            << "elapsed: " << std::fixed << std::setprecision(2) << ms << " ms\n";

        // 打印检索结果，如果没有结果则返回 "No results"
        if (py::len(results) == 0)
        {
            std::cout << "  No results" << std::endl;
            return "No results !!!";
        }

        std::string answer;
        for (const auto &item : results)
        {
            // 当前命中文档和query的相似度分数，范围0-1，越高表示越相关，例如：0.85
            double sim = item["similarity"].cast<double>();

            // RAG结果的正文，直接用来作为最终的answer返回给用户
            std::string text = item["text"].cast<std::string>();
            answer = item["text"].cast<std::string>();

            // 文档所在的章节信息，例如：发动机/故障诊断
            std::string section = item["section"].cast<std::string>();
            std::string subsection = item["subsection"].cast<std::string>();

            // 打印检索到的文档的相似度、章节信息和文本内容的前100个字符，方便调试和优化
            std::cout << "  sim=" << std::fixed << std::setprecision(4) << sim
                      << ", section=" << section
                      << (subsection.empty() ? "" : ("/" + subsection))
                      << ", text=" << text.substr(0, 100) << "...\n";
        }

        // 除了返回答案，还把答案发给TTS模块进行语音合成
        if (!preload)
        {
            rag_message_worker(answer);
        }
        
        // 先拿到 RAG 检索结果 answer，再把 query + RAG答案 一起送给 LLM，让 LLM 在 RAG 基础上生成更自然的回答，实现检索增强生成
        // std::string llm_query = query + "<rag>" + answer;
        // std::string llm_part = llm_only_response(llm_query);
        return answer;
    }

    std::string EdgeLLMRAGSystem::llm_only_response(const std::string &query)
    {
        // 直接把查询文本发给 LLM 模块，让 LLM 生成回答，适合开放式问答、创意类问答
        auto response = llm_client_.request(query);
        std::cout << "[tts -> RAG] received: " << response << std::endl;
        return response;
    }

    std::string EdgeLLMRAGSystem::hybrid_response(const std::string &query)
    {
        // 结合RAG和LLM的响应
        std::string rag_part = rag_only_response(query,true);
        if (rag_part.find("No results") != std::string::npos){
            return llm_only_response(query);
        }
        std::string llm_query = query + "<rag>" + rag_part;
        std::string llm_part = llm_only_response(llm_query);

        return llm_part;
    }

    bool EdgeLLMRAGSystem::add_to_cache(const std::string &query, const std::string &response)
    {
        if (query_cache_.size() >= 100)
        { // 限制缓存大小
            query_cache_.clear();
        }

        query_cache_[query] = response;
        return true;
    }

    // 去查询缓存query_cache_里找有没有这个query的回答，如果有就返回，没有就返回空字符串
    // key是用户的查询文本，value是系统生成的回答文本
    std::string EdgeLLMRAGSystem::get_from_cache(const std::string &query)
    {
        auto it = query_cache_.find(query);
        if (it != query_cache_.end())
        {
            return it->second;
        }
        return "";
    }

    bool EdgeLLMRAGSystem::is_cache_valid(const std::string &query)
    {
        return query_cache_.find(query) != query_cache_.end();
    }

    // 系统启动时，提前把常见的RAG查询的答案预加载到缓存里
    bool EdgeLLMRAGSystem::preload_common_queries()
    {
        // 预加载常用查询
        std::vector<std::string> common_queries = {
            "发动机故障",
            "制动系统",
            "空调不制冷",
            "保养周期"};

        for (const auto &query : common_queries)
        {
            if (query_cache_.find(query) == query_cache_.end())
            {
                // 没有，执行一次 RAG 检索，并把结果放到缓存里
                add_to_cache(query, rag_only_response(query, true));
            }
        }

        return true;
    }

} // namespace edge_llm_rag