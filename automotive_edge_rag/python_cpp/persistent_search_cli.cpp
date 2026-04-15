#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <iostream>
#include <string>
#include <vector>
#include <iomanip>
#include <filesystem>
#include <chrono>

// 用 C++ 写的命令行检索测试程序，通过嵌入 Python 解释器去调用 Python 里的向量检索模块 vehicle_vector_search，完成知识库语义搜索
namespace fs = std::filesystem;

namespace py = pybind11;

struct CliOptions 
{
    // 返回前2个结果
    int top_k = 2;
    // 相似度阈值
    double threshold = 0.5;
    // 一个或者多个查询文本
    std::vector<std::string> queries;
};

// 解析命令行参数，支持 --top_k/-k, --threshold/-t, 以及查询文本
/*
    ./persisten_search_cli --top_k 3 --threshold 0.7 空调怎么开
    负责解析得到：top_k=3, threshold=0.7, queries={"空调怎么开"}
*/
static CliOptions parse_args(int argc, char** argv) 
{
    CliOptions opts;
    // 从 argv[1] 开始遍历参数，./a.out -k 3 hello ;argc=4, argv[0]=./a.out, argv[1]=-k, argv[2]=3, argv[3]=hello
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        // 解析 --top_k 或 -k 参数，并且后面还有一个值可读，那么就把后面的值当作 top_k 的值
        if ((arg == "--top_k" || arg == "-k") && i + 1 < argc) 
        {
            opts.top_k = std::stoi(argv[++i]);
        } 
        // 解析 --threshold 或 -t 参数，并且后面还有一个值可读，那么就把后面的值当作 threshold 的值
        else if ((arg == "--threshold" || arg == "-t") && i + 1 < argc) 
        {
            opts.threshold = std::stod(argv[++i]);
        }
        // 解析 --help 或 -h 参数，显示用法信息并退出
        else if (arg == "--help" || arg == "-h") 
        {
            std::cout << "Usage: " << argv[0] << " [--top_k N] [--threshold T] [query ...]\n";
            std::exit(0);
        } 
        else 
        {
            // 其他参数都当作查询文本，添加到 queries 列表里
            opts.queries.emplace_back(std::move(arg));
        }
    }

    return opts;
}

// argc/argv 是 C/C++ 程序的命令行参数，argc 是参数个数，argv 是参数字符串数组
/*
    ./persistent_search_cli -k 3 -t 0.7 空调怎么开
    argc=5
    argv[0] = "./persistent_search_cli";argv[1] = "-k"; argv[2] = "3";argv[3] = "-t"
    argv[4] = "0.7"; argv[5] = "空调怎么开" 
*/
int main(int argc, char** argv) 
{
    // 初始化 Python 解释器，py::scoped_interpreter 是一个 RAII 类，构造时初始化解释器，析构时自动关闭解释器
    // 在当前 C++ 进程里启动一个 Python 运行环境
    py::scoped_interpreter guard{};

    // 在当前 C++ 进程里启动一个 Python 运行环境
    auto opts = parse_args(argc, argv);

    try 
    {
        // 相当于在 Python 里执行了 
        // import sys; 
        py::module_ sys = py::module_::import("sys");
        // path = sys.path, sys.path 是 Python 查找模块时使用的搜索路径列表。
        py::list path = sys.attr("path");
        // Python 去项目里的 python/ 文件夹中找模块
        path.append("python");

        // 相当于 import vehicle_vector_search
        py::module_ mod = py::module_::import("vehicle_vector_search");
        // 相当于在 Python 里执行了 searcher = VehicleVectorSearch("vector_db")，创建了一个搜索器对象
        // 在模块 vehicle_vector_search 里有一个类 VehicleVectorSearch，构造函数接受一个参数 vector_db，表示向量数据库的路径或者连接信息
        py::object searcher = mod.attr("VehicleVectorSearch")("vector_db");

        // 只加载一次模型
        std::cout << "Loading model once..." << std::endl;
        auto load_t0 = std::chrono::high_resolution_clock::now();

        // __FILE__ 是一个预处理宏，表示当前源文件的路径字符串
        // fs::absolute(__FILE__) 获取当前源文件的绝对路径，.parent_path() 获取父目录，也就是 cpp 文件所在的目录
        fs::path cpp_dir = fs::absolute(__FILE__).parent_path();
        // model_path 是 cpp 文件所在目录的父目录下的 models 目录，也就是项目根目录下的 models 目录
        fs::path model_path = cpp_dir.parent_path() / "models";
        // 调用 Python 对象 searcher 的 load_model 方法，传入模型路径字符串，加载模型
        searcher.attr("load_model")(model_path.string());

        // 计算加载模型的时间，并打印出来
        auto load_t1 = std::chrono::high_resolution_clock::now();
        double load_ms = std::chrono::duration<double, std::milli>(load_t1 - load_t0).count();
        std::cout << "Model loaded (" << std::fixed << std::setprecision(2) << load_ms << " ms)" << std::endl;

        // 获取并打印一些统计信息，比如总文档数和向量维度
        py::object stats = searcher.attr("get_statistics")();
        std::cout << "Stats: total_documents=" << stats["total_documents"].cast<int>()
                  << ", embedding_dimension=" << stats["embedding_dimension"].cast<int>()
                  << std::endl;

        // 给定一个query，就执行一次完整的搜索，并把结果打印出来
        auto do_search = [&](const std::string& query) 
        {
            // 记录搜索开始的时间点
            auto t0 = std::chrono::high_resolution_clock::now();
            // 相当于执行 Python 里的 results = searcher.search(query, top_k=opts.top_k, threshold=opts.threshold)，调用 search 方法进行搜索
            py::object results = searcher.attr("search")(query, opts.top_k, opts.threshold);
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // 打印查询语句、搜索参数和耗时信息
            std::cout << "\nQuery: '" << query << "' (top_k=" << opts.top_k
                      << ", threshold=" << opts.threshold << ")\n";
            std::cout << "⏱  elapsed: " << std::fixed << std::setprecision(2) << ms << " ms\n";

            if (py::len(results) == 0) {
                std::cout << "  No results" << std::endl;
                return;
            }
            // 遍历搜索结果列表，每个结果是一个字典，包含相似度、文本内容、章节信息等字段，把它们打印出来
            for (const auto &item : results) {
                double sim = item["similarity"].cast<double>();
                std::string text = item["text"].cast<std::string>();
                std::string section = item["section"].cast<std::string>();
                std::string subsection = item["subsection"].cast<std::string>();
                std::cout << "  sim=" << std::fixed << std::setprecision(4) << sim
                          << ", section=" << section
                          << (subsection.empty() ? "" : ("/" + subsection))
                          << ", text=" << text.substr(0, 100) << "...\n";
            }
        };

        if (!opts.queries.empty()) 
        {
            // 程序自动将后续的query全部搜一遍
            for (const auto& q : opts.queries) do_search(q);
        }
        else 
        {
            // 没有query参数，就进入交互式模式，用户可以在命令行里输入查询语句，程序会实时返回搜索结果，直到用户输入 quit 或 exit 退出
            std::cout << "\nInteractive mode. Enter query (or 'quit' to exit).\n";
            std::string line;
            while (true) 
            {
                std::cout << "> ";
                // 用户按下回车后，std::getline 从标准输入读取一行文本到 line 变量里，如果读取失败（比如输入流被关闭了），就退出循环
                if (!std::getline(std::cin, line)) break;
                if (line == "quit" || line == "exit") break;
                if (line.empty()) continue;
                do_search(line);
            }
        }

        return 0;
    } catch (const py::error_already_set &e) {
        std::cerr << "Python异常: " << e.what() << std::endl;
        return 1;
    } catch (const std::exception &e) {
        std::cerr << "异常: " << e.what() << std::endl;
        return 1;
    }
}