#ifndef MESSAGE_QUEUE_H
#define MESSAGE_QUEUE_H

#include <queue>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <atomic>
#include <cstdint>

// 双消息队列：一个文本队列和一个音频队列，
// 分别用于存储待合成的文本和待播放的音频数据，使用互斥锁和条件变量进行线程同步
struct AudioMessage {
    std::unique_ptr<int16_t[]> data;
    size_t length;
    bool is_last = false;
};

class DoubleMessageQueue {
public:
    void push_text(const std::string &msg);
    std::string pop_text();
    
    void push_audio(std::unique_ptr<int16_t[]> data, size_t length, bool is_last = false);
    AudioMessage pop_audio();
    
    void stop();

private:
    std::queue<std::string> text_queue_;
    std::mutex text_mutex_;
    // 条件变量用于通知等待文本消息的线程，当有新文本消息加入队列时，唤醒一个等待线程来处理文本消息
    std::condition_variable text_cond_;

    std::queue<AudioMessage> audio_queue_;
    std::mutex audio_mutex_;
    // 条件变量用于通知等待音频消息的线程，当有新音频消息加入队列时，唤醒一个等待线程来处理音频消息
    std::condition_variable audio_cond_;

    std::atomic<bool> stop_{false};
};

#endif // MESSAGE_QUEUE_H