// Copyright (c) 2024 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <string.h>
#include <unistd.h>
#include <string>
#include "rkllm.h"
#include <fstream>
#include <iostream>
#include <csignal>
#include <vector>
#include <set>
#include "ZmqServer.h"
#include "ZmqClient.h"
#include <cwchar>
#include <locale>
#include <clocale>
#include <cstdlib>
#include <codecvt>

using namespace std;
LLMHandle llmHandle = nullptr;

// 在 8899 端口启动服务端（等待别人发请求），在 7777 端口创建客户端（用来发请求给 TTS 模块）
zmq_component::ZmqServer server("tcp://*:8899");
zmq_component::ZmqClient client("tcp://localhost:7777");

std::wstring buffer_;

// 定义一个包含了中文标点和换行等分隔符的集合，用于在模型生成文本时进行切分，达到边生成边发送的效果
// '。'是普通字符字面量，类型接近char，不适合直接表示中文字符，需要使用宽字符字面量L'。'，类型是wchar_t，可以正确表示中文字符
static const std::set<wchar_t> split_chars = {
    L'：',
    L'，',
    L'。',
    L'\n',
    L'；',
    L'！',
    L'？'};

bool is_valid_utf8_continuation(uint8_t c)
{
    // 判断一个字节 c 是否是 UTF-8 多字节字符的后续字节
    return (c & 0xC0) == 0x80;
}

// 过滤掉输入字符串中的空白符、特殊符号和中文标点
std::wstring extract_after_think(const std::wstring &input)
{
    // 定义要过滤的字符（宽字符版本）
    const std::wstring punct = L" \t\n\r*#@$%^&，。：、；！？【】（）“”‘’";

    // 过滤处理
    std::wstring filtered;
    for (wchar_t c : input)
    {
        if (punct.find(c) == std::wstring::npos)
        {
            filtered += c;
        }
    }

    return filtered;
}

std::wstring utf8_to_wstring(const std::string &str)
{
    std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
    return converter.from_bytes(str);
}

std::string wstring_to_utf8(const std::wstring &str)
{
    std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
    return converter.to_bytes(str);
}
void exit_handler(int signal)
{
    if (llmHandle != nullptr)
    {
        {
            cout << "程序即将退出" << endl;
            LLMHandle _tmp = llmHandle;
            llmHandle = nullptr;
            rkllm_destroy(_tmp);
        }
    }
    exit(signal);
}

void send_response(const std::wstring &text)
{
    std::string response_str = wstring_to_utf8(extract_after_think(text));
    auto response = client.request(response_str);
    std::cout << "[tts -> llm] received : " << response << std::endl;
}


// result 表示模型当前返回的结果，userdata 是用户自定义的指针，可以用来传递上下文信息，state 表示当前 LLM 调用的状态（正常运行、等待、完成、错误）
// 这个 callback 负责接收 RKLLM 的流式输出，并把大模型回答按照标点拆分后实时发送给 TTS，实现“边生成、边合成、边播报”的效果
void callback(RKLLMResult *result, void *userdata, LLMCallState state)
{
    // 当 state 是 RKLLM_RUN_FINISH 时，表示模型已经完成了本次推理调用，
    // 所有的文本都已经生成完毕，可以进行一些收尾工作，比如清理缓存、发送结束标志等
    if (state == RKLLM_RUN_FINISH)
    {
        // 判断缓存区里是否还有要发送给 TTS 的文本
        if (!buffer_.empty())
        {
            // extract_after_think(buffer_) 过滤掉输入字符串中的空白符、特殊符号和中文标点，转换 UTF-8 string 发送给 TTS 模块进行最后的语音合成
            std::string response_str = wstring_to_utf8(extract_after_think(buffer_)) + " END";
            auto response = client.request(response_str);
            std::cout << "[tts -> llm] received: " << response << std::endl;
            buffer_.clear();
        }
        else
        {
            // 如果缓存区为空，直接发送结束标志
            auto response = client.request("END");
            // 打印TTS返回的响应
            std::cout << "[tts -> llm] received: " << response << std::endl;
        }

        printf("\n");
    }
    // 模型推理出错，打印错误信息
    else if (state == RKLLM_RUN_ERROR)
    {
        printf("\\run error\n");
    }
    
    // 模型正在生成文本
    else if (state == RKLLM_RUN_NORMAL)
    {
        /* ================================================================================================================
        若使用GET_LAST_HIDDEN_LAYER功能,callback接口会回传内存指针:last_hidden_layer,token数量:num_tokens与隐藏层大小:embd_size
        通过这三个参数可以取得last_hidden_layer中的数据
        注:需要在当前callback中获取,若未及时获取,下一次callback会将该指针释放
        ===============================================================================================================*/
        if (result->last_hidden_layer.embd_size != 0 && result->last_hidden_layer.num_tokens != 0)
        {
            // 计算last_hidden_layer数据的字节大小，embd_size是每个token的隐藏层向量维度，num_tokens是当前生成的token数量，乘以sizeof(float)得到总字节数
            int data_size = result->last_hidden_layer.embd_size * result->last_hidden_layer.num_tokens * sizeof(float);
            printf("\ndata_size:%d", data_size);
            // 创建二进制文件，用来保存隐藏层数据，文件名为last_hidden_layer.bin，使用std::ios::binary模式写入二进制数据
            std::ofstream outFile("last_hidden_layer.bin", std::ios::binary);

            // 把隐藏层数据写入文件，result->last_hidden_layer.hidden_states是一个指向float数组的指针，包含了当前生成的token的隐藏层向量数据，写入之前先把指针转换成const char*类型，方便ofstream处理二进制数据
            if (outFile.is_open())
            {
                outFile.write(reinterpret_cast<const char *>(result->last_hidden_layer.hidden_states), data_size);
                outFile.close();
                std::cout << "Data saved to output.bin successfully!" << std::endl;
            }
            else
            {
                std::cerr << "Failed to open the file for writing!" << std::endl;
            }
        }

        // 把 LLM 当前生成出的文本打印到终端
        printf("%s", result->text);

        // std::wstring wide_text = utf8_to_wstring(result->text);
        // buffer_ += wide_text;

        // if (split_chars.count(wide_text))
        // {
        //     std::cout << "split_chars"<< wstring_to_utf8(wide_text)<<std::endl;
        //     if (!buffer_.empty())
        //     {
        //         auto response = client.request(wstring_to_utf8(buffer_));
        //         std::cout << "Client received: " << response << std::endl;

        //         buffer_.clear();
        //     }
        // }

        // 模型的输出可能为中文，result->text 是 UTF-8 字符串，如果直接按 char 遍历，中文会被拆成多个字节
        std::wstring wide_text = utf8_to_wstring(result->text);


        // 遍历当前生成出来的每个字符，并追加到全局缓存 buffer_ 中
        for (wchar_t c : wide_text)
        {
            buffer_ += c;

            // 遇到分隔符进行发送，分隔符包括中文标点和换行等，split_chars 是一个包含了这些分隔符的集合，如果当前字符 c 是分隔符，就把之前缓存的文本发送给 TTS 模块进行语音合成，然后清空缓存
            if (split_chars.count(c))
            {
                if (!buffer_.empty())
                {
                    send_response(buffer_);
                    buffer_.clear();
                }
            }
        }
    }
}

// RKLLM 大模型推理模块的初始化函数
void Init(const string &model_path)
{
    // 先创建一份默认配置，避免所有字段都手动填写
    RKLLMParam param = rkllm_createDefaultParam();
    // 设置模型文件路径，模型文件需要事先转换成 RKLLM 支持的格式，并放在指定位置
    param.model_path = model_path.c_str();

    // 表示每次生成 token 时，只从概率最高的 1 个候选 token 中选
    param.top_k = 1;
    // 表示生成 token 时，概率累积达到 0.95 的候选 token 集合中选
    param.top_p = 0.95;
    // temperature 越低，输出越保守、稳定;temperature 越高，输出越随机、多样
    param.temperature = 0.8;
    // repeat_penalty > 1.0 会惩罚重复的 token，降低它们被选中的概率，鼓励模型生成更多样化的文本
    // 避免出现复读问题：模型反复生成同样的内容，导致输出冗长、无意义
    param.repeat_penalty = 1.1;
    // 频率惩罚。某个词出现次数越多，后面再出现的概率越低
    param.frequency_penalty = 0.0;
    // 存在惩罚。某个词在输入中出现过，后面再出现的概率越低
    param.presence_penalty = 0.0;

    // 模型最多生成 100 个新 token
    param.max_new_tokens = 100;
    // 模型最大上下文长度是 256 token,模型上下文（输入的prompt + 模型生成的文本）超过这个长度时，模型会丢弃最早的部分上下文，保留后面最新的 256 token 进行推理
    param.max_context_len = 256;
    // 输出时跳过特殊符号
    param.skip_special_token = true;
    
    // 使用默认的运行域 / 调度域
    param.extend_param.base_domain_id = 0;
    // 开启从 flash 读取词向量功能，节省内存占用，适合大模型和资源受限的场景
    param.extend_param.embed_flash = 1;
    // 启用 2 个 CPU 核心进行推理计算，提升性能
    param.extend_param.enabled_cpus_num = 2;
    // CPU 0 和 CPU 2 可用，CPU 1 和 CPU 3 不可用
    param.extend_param.enabled_cpus_mask = CPU0 | CPU2;

    // 把param类的配置加载给RKLLM推理引擎，并注册回调函数callback，推理过程中模型生成的文本会通过callback回传给用户进行处理
    int ret = rkllm_init(&llmHandle, &param, callback);
    if (ret == 0)
    {
        printf("rkllm init success\n");
    }
    else
    {
        printf("rkllm init failed\n");
        exit_handler(-1);
    }
}

// 将RAG检索得到的知识内容rag_context填入prompt模版，生成最终给大模型的提示词
std::string build_prompt_with_rag(const std::string &rag_context)
{
    const std::string PLACEHOLDER = "{rag_context}";
    std::string prompt =
        "你是一款智能座舱AI助手：\n"
        "1. 使用口语化表达\n"
        "# 知识检索规范\n"
        "回答必须基于：\n"
        "{rag_context}"; // 预留占位符

    // 查找占位符位置
    size_t pos = prompt.find(PLACEHOLDER);
    if (pos != std::string::npos)
    {
        // 把 {rag_context} 替换成真正的 RAG 检索内容
        prompt.replace(pos, PLACEHOLDER.length(), rag_context);
    }
    return prompt;
}

// 按照<rag>标签把用户查询文本分成两部分，前半部分是用户的原始查询文本，后半部分是 RAG 检索到的相关知识内容
/*
    llm_query = 空调不制冷怎么办<rag>空调不制冷时，请检查A/C开关、温度设置和空调滤芯
    返回值 {"空调不制冷怎么办", "空调不制冷时，请检查A/C开关、温度设置和空调滤芯"}
*/
std::pair<std::string, std::string> split_rag_tag(const std::string &llm_query)
{
    const std::string TAG = "<rag>";
    size_t tag_pos = llm_query.find(TAG);

    if (tag_pos == std::string::npos)
    {
        return {llm_query, ""};
    }

    return {
        llm_query.substr(0, tag_pos),
        llm_query.substr(tag_pos + TAG.length())};
}


// LLM 模块的主循环，负责不断接收语音识别结果并调用大模型推理接口进行处理
void receive_asr_data_and_process()
{
    // 创建 RKLLM 推理参数，并清零
    RKLLMInferParam rkllm_infer_params;
    memset(&rkllm_infer_params, 0, sizeof(RKLLMInferParam));

    // 设置推理模式为文本生成模式
    rkllm_infer_params.mode = RKLLM_INFER_GENERATE;

    // 不保留历史对话，每次用户提问，模型都只看当前这一次输入，不记住上一轮对话的内容，适合单轮问答场景
    // 节约上下文长度，降低端侧推理压力 
    rkllm_infer_params.keep_history = 0;

    // 传给rkllm_run函数的输入参数，包含了用户的查询文本和 RAG 检索到的相关知识内容，模型会根据这个输入进行推理生成回答文本
    RKLLMInput rkllm_input;

    while (true)
    {
        std::string input_str;

        rkllm_input.input_type = RKLLM_INPUT_PROMPT;
        // 设置输入类型为 prompt，然后通过 server.receive() 接收消息
        input_str = server.receive();
        std::cout << "[voice -> llm] received: " << input_str << std::endl;
        server.send("llm sucess reply !!!");

        // 把用户查询文本按照 <rag> 标签分成两部分，前半部分是用户的原始查询文本，后半部分是 RAG 检索到的相关知识内容
        auto [user_query, rag_context] = split_rag_tag(input_str);
        // 把用户问题传给 RKLLM
        rkllm_input.prompt_input = (char *)user_query.c_str();

        // 如果有RAG内容，构造系统的prompt模版，把RAG内容填入模版中，生成最终给大模型的提示词；如果没有RAG内容，就使用一个默认的空模版
        if (!rag_context.empty())
        {
            // 本次问题走了知识库检索，构造一个包含RAG内容的系统提示词，告诉模型要基于这些检索到的知识来回答用户的问题
            std::string system_prompt = build_prompt_with_rag(rag_context);
            // 设置 RKLLM 的聊天模版，系统提示词放在 system_prompt 中，用户输入的查询文本前面加上 <｜User｜> 标签，模型生成的回答文本前面加上 <｜Assistant｜> 标签，并在回答文本后面加上 <think>标签和</think>标签，告诉模型这是思考过程的标志，可以在这两个标签之间输出一些中间思考内容，供用户参考，但不需要播报给用户听
            rkllm_set_chat_template(llmHandle, system_prompt.c_str(), "<｜User｜>", "<｜Assistant｜><think>\n</think>");
        }
        else
        {
            // 本次问题没有走知识库检索，使用一个默认的聊天模版，系统提示词为空，
            // 用户输入的查询文本前面加上 <｜User｜> 标签，模型生成的回答文本前面加上 <｜Assistant｜> 标签，并在回答文本后面加上 <think>标签和</think>标签，告诉模型这是思考过程的标志，可以在这两个标签之间输出一些中间思考内容，供用户参考，但不需要播报给用户听
            rkllm_set_chat_template(llmHandle, "", "<｜User｜>", "<｜Assistant｜><think>\n</think>");
        }
        

        // 若要使用普通推理功能,则配置rkllm_infer_mode为RKLLM_INFER_GENERATE或不配置参数
        rkllm_run(llmHandle, &rkllm_input, &rkllm_infer_params, NULL);
    }
}

// 启动argc 命令行数量 argv 命令行参数数组，argv[0]是程序名称，argv[1]是模型路径
// ./llm_demo ./models/deepseek.rkllm
int main(int argc, char **argv)
{
    // 设置程序的字符编码环境为 UTF-8
    setlocale(LC_ALL, "en_US.UTF-8");

    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " model_path\n";
        return 1;
    }

    // 注册 Ctrl+C 信号处理函数
    // 当用户按下 Ctrl+C 时，程序会调用 exit_handler 函数进行清理和退出
    signal(SIGINT, exit_handler);
    printf("rkllm init start\n");

    // 初始化大模型，加载模型文件，设置推理参数，注册回调函数等
    Init(argv[1]);

    receive_asr_data_and_process();

    rkllm_destroy(llmHandle);

    return 0;
}
