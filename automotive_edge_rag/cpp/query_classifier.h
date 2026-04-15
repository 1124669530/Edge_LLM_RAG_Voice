#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace edge_llm_rag
{
    // 把用户的问题抽象成一组可以计算、可以判定的特征
    // 查询特征结构体，包含关键词、紧急程度、复杂度、事实性、创造性等特征
    struct QueryFeatures
    {
        // 从query中提取的关键词列表，例如：["发动机", "故障"]
        std::vector<std::string> keywords;
        // 紧急程度得分，范围0-1，越高表示越紧急，例如：0.8
        float urgency_score;               
        // 复杂度得分，范围0-1，越高表示问题越复杂，例如：0.6
        float complexity_score;            
        // 事实性得分，范围0-1，越高表示问题越事实性，例如：0.9
        float factual_score;               
        // 创造性得分，范围0-1，越高表示问题越需要创造性思维，例如：0.2
        float creative_score;
        // 查询的长度              
        int query_length;     
        // 是否包含疑问词，例如：是否、什么、怎么等           
        bool contains_question_words;      
        // 是否包含紧急相关的词，例如：紧急、马上、立刻等
        bool contains_emergency_words;     
        // 是否包含技术相关的词，例如：发动机、制动系统、空调等
        bool contains_technical_words;   
    };

    struct QueryClassification
    {
        enum QueryType
        {
            FACTUAL_QUERY,   // 事实性查询，主要是需要【RAG检索】相关知识库来回答的问题，例如：“我的车发动机有问题，怎么办？”
            COMPLEX_QUERY,   // 复杂查询，既需要【RAG检索相关知识库又需要LLM的推理能力】来回答的问题，例如：“我的车发动机有问题，怎么办？我该如何排查？”
            CREATIVE_QUERY,  // 创意查询，主要是需要【LLM的创造性思维】来回答的问题，例如：“如果我的车发动机有问题，我该如何排查？请给我一个详细的步骤说明。”
            EMERGENCY_QUERY, // 紧急查询，用户表达了紧急情况，需要【优先使用RAG】来快速检索相关知识库并给出直接的解决方案，例如：“我的车发动机冒烟了，怎么办？”
            UNKNOWN_QUERY   // 未知查询，无法分类的问题，默认使用【混合响应】策略来处理，例如：“我的车有问题，怎么办？”
        };

        QueryType query_type;
        // 分类置信度，范围0-1，越高表示分类结果越可靠，例如：0.85
        float confidence;
        // 分类结果的解释说明，例如：“该查询包含紧急相关的词汇，且紧急程度得分较高，因此被分类为紧急查询。”
        std::string reasoning;
        // 是否需要优先响应，例如：紧急查询可能需要优先响应，值为true
        bool requires_immediate_response;
    };


    // 基于规则/关键词/启发式评分的轻量分类器
    // 多级响应策略，把用户问题做特征分析，归类成不同类型的查询，根据查询类型和特征选择使用RAG、LLM还是两者结合的方式来生成回答
    class QueryClassifier
    {
    public:  
        explicit QueryClassifier();

        // 从用户查询中提取特征，例如：关键词、紧急程度、复杂度、事实性、创造性等
        QueryFeatures analyze_query_features(const std::string &query);

        // 根据提取的特征进行查询分类，例如：紧急查询、复杂查询、事实性查询、创意查询等
        QueryClassification classify_query(const std::string &query);

        // 辅助函数：提取关键词、确定领域、计算得分、检测特定词汇等
        std::vector<std::string> extract_keywords(const std::string &query);

        // 根据关键词确定查询领域，例如：发动机、制动系统、空调等
        // std::string determine_domain(const std::string &query,
        //                              const std::vector<std::string> &keywords);

    private:
        // 预定义的关键词字典，用于提取关键词和计算特征得分，例如：{"emergency": ["紧急", "马上", "立刻"], "technical": ["发动机", "制动系统", "空调"], ...}
        std::unordered_map<std::string, std::vector<std::string>> keyword_dict_;

        // 初始化关键词字典，定义不同类别的关键词列表
        void initialize_keyword_dictionary();

        // 内部各种打分函数
        float calculate_urgency_score(const std::vector<std::string> &keywords);
        float calculate_complexity_score(const std::string &query,
                                         const std::vector<std::string> &keywords);
        float calculate_factual_score(const std::vector<std::string> &keywords);
        float calculate_creative_score(const std::vector<std::string> &keywords);
        bool detect_question_words(const std::string &query);
        bool detect_emergency_words(const std::string &query);
        bool detect_technical_words(const std::string &query);

    };

  
} // namespace edge_llm_rag