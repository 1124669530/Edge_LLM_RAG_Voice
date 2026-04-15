#pragma once

#include <Python.h>
#include <csignal>

#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include "edge_llm_rag_system.h"
#include "ZmqServer.h"
#include "ZmqClient.h"

using namespace edge_llm_rag;

zmq_component::ZmqServer server;


void process_query(EdgeLLMRAGSystem &system, const std::string &query)
{
    std::cout << "\n 处理查询: " << query << std::endl;

    auto start_time = std::chrono::high_resolution_clock::now();

    // 将用户查询交给 RAG 系统处理，得到系统的回答,并统计回答耗时
    std::string response = system.process_query(query);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    std::cout << "\n系统响应:" << std::endl;
    std::cout << response << std::endl;
    std::cout << "\n响应时间: " << duration.count() << "ms" << std::endl;
}

void exit_handler(int signal)
{
    {
        std::cout << "程序即将退出" << std::endl;
    }
    // 主动终止程序
    exit(signal);
}


// 持续接收语音识别结果（ASR文本），并交给RAG系统处理，形成闭环，模拟车载系统中语音交互的核心流程
void receive_asr_data_and_process(EdgeLLMRAGSystem &system)
{
    while (true)
    {
        std::string input_str;
        // 从server接收文本消息，保存到input_str
        input_str = server.receive();
        std::cout << "[voice -> RAG] received: " << input_str << std::endl;
        server.send("RAG success reply !!!");
        // 
        process_query(system, input_str);
    }
}

int main()
{
    // 注册处理信号函数，当前用户按下 Ctrl+C 时，程序会调用自定义的 exit_handler 函数进行清理和退出
    signal(SIGINT, exit_handler);

    std::cout << "初始化车载边缘LLM+RAG系统..." << std::endl;
    EdgeLLMRAGSystem system;

    // 初始化系统，如果失败则输出错误信息并退出
    if (!system.initialize())
    {
        std::cerr << "系统初始化失败" << std::endl;
        return 1;
    }

    std::cout << "系统初始化成功" << std::endl;

    // 程序进入核心业务流程，程序初始化后开始接收语言识别模块送来的文本，对文本进行处理
    // 触发RAG 大模型推理 TTS输出
    receive_asr_data_and_process(system);

    return 0;
}