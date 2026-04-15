#include "TTSModel.h"
#include "MessageQueue.h"
#include "AudioPlayer.h"
#include "TextProcessor.h"
#include "Utils.h"
#include "ZmqServer.h"

#include <thread>
#include <iostream>
#include <atomic>
#include <memory>

zmq_component::ZmqServer server("tcp://*:7777");
zmq_component::ZmqServer status_server("tcp://*:6677");
std::atomic<bool> first_msg(true);

void synthesis_worker(DoubleMessageQueue &queue, TTSModel &model) {
    // utils::set_realtime_priority(pthread_self(), 99);

    while (true) {
        std::string text = queue.pop_text();
        if (text.empty()) break;

        if (text.find("END") != std::string::npos) {
            first_msg = true;
            size_t end_pos = text.find("END");
            text = text.substr(0, end_pos);
        }

        int32_t audio_len = 0;
        if (!text.empty()) {
            std::cout << "[TTS infer] Inferring text: " << text << std::endl;
            int16_t* wavData = model.infer(text, audio_len);
            
            if (wavData && audio_len > 0) {
                auto audio_data = std::make_unique<int16_t[]>(audio_len);
                memcpy(audio_data.get(), wavData, audio_len * sizeof(int16_t));
                queue.push_audio(std::move(audio_data), audio_len, first_msg);
                model.free_data(wavData);
            }
        } else {
            auto empty_audio = std::make_unique<int16_t[]>(0);
            queue.push_audio(std::move(empty_audio), 0, first_msg);
        }
    }
}

void playback_worker(DoubleMessageQueue &queue, AudioPlayer &player) {
    while (true) {
        auto msg = queue.pop_audio();
        if (msg.data == nullptr) break;
        
        player.play(msg.data.get(), msg.length * sizeof(int16_t), 1.0f);
        
        if (msg.is_last) {
            status_server.send("[tts -> voice]play end success");
        }
    }
}

// 这个函数负责把 RAG 模型生成的回答文本切成一句一句的，发给 TTS 模块进行语音合成
int main(int argc, char **argv) 
{
    // 程序至少需要两个参数位置：第一个参数是程序名，第二个参数是 TTS 模型文件的路径，如果没有提供，就打印用法提示并退出
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model_path>" << std::endl;
        return 1;
    }

    try {
        // 创建一个 TTS 模型对象，传入模型文件路径，加载模型，生成声音数据
        TTSModel model(argv[1]);
        // 创建音频播放对象，负责把生成的声音数据发给声卡播放出来
        AudioPlayer player;
        // 创建双消息队列：文本先进入文本队列，合成线程从文本队列取出文本生成音频，音频放入音频队列，播放线程从音频队列取出音频数据进行播放
        DoubleMessageQueue queue;

        // 启动语音合成线程 std::ref表示以引用的方式传递给线程函数
        std::thread synthesis_thread(synthesis_worker, std::ref(queue), std::ref(model));
        // 启动播放线程，从音频队列取出合成的音频数据进行播放
        std::thread playback_thread(playback_worker, std::ref(queue), std::ref(player));

        while (true) {
            
            if (first_msg) 
            {
                // 用来接收某种状态消息，启动消息，同步信号
                std::string req = status_server.receive();
                // 首条消息来自voice模块
                std::cout << "[voice -> tts] received: " << req << std::endl;
            }
            // 首条消息处理完成，关闭首次标记
            first_msg = false;
            // 接收来自LLM的文本
            std::string text = server.receive();
            // server接收的是LLM模块传给TTS的文本，收到后先发一个确认消息给LLM模块，告诉LLM模块文本已经收到，TTS正在处理了
            server.send("Echo: received");
            std::cout << "[llm -> tts] received: " << text << std::endl;

            // TTS 只播给用户听的最终内容，不播模型内部思考内容
            if (!text.empty() && text.find("<think>") == std::string::npos) {
              
                // 将可播报的文本送进队列中
                queue.push_text(text);
            }
        }

        // 清理
        queue.stop();
        // 等待合成线程的退出
        synthesis_thread.join();
        // 等待播放线程的退出
        playback_thread.join();
    } 
    catch (const std::exception &e) 
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}