#include "MessageQueue.h"

// 向文本队列放入一条文本消息，通知等待的消费者线程
void DoubleMessageQueue::push_text(const std::string &msg)
{
    {
        // 加锁保护文本队列，确保线程安全
        std::lock_guard<std::mutex> lock(text_mutex_);
        // 把文本消息复制进入队列的尾部
        text_queue_.push(msg);
    }
    // 如果有线程正在等待文本队列来消息，就唤醒
    text_cond_.notify_one();
}

// 从文本队列中取出一条消息
std::string DoubleMessageQueue::pop_text()
{
    // wait内部机制：
    // 先检查条件，条件不满足自动释放锁，线程进入休眠，被唤醒后，在重新加锁，
    // 继续检查条件，如果满足条件就继续执行，否则继续休眠
    std::unique_lock<std::mutex> lock(text_mutex_);
    // 只要文本队列为空，并且还没收到停止信号，就一直睡眠等待
    text_cond_.wait(lock, [this]
                    { return !text_queue_.empty() || stop_; });

    // 收到停止信号，返回空字符串
    if (stop_)
        return "";

    // 取出队的首元素，把队首元素移动柜出来，然后弹出队首元素
    std::string msg = std::move(text_queue_.front());
    text_queue_.pop();
    return msg;
}

// 向音频队列压入一条音频消息，并通知等待的播放器线程
void DoubleMessageQueue::push_audio(
    std::unique_ptr<int16_t[]> data,        // 音频数据通常比较大，如果还用拷贝方式传递会很浪费，所以这里用unique_ptr来传递音频数据的所有权，避免不必要的拷贝
    size_t length,                          // 音频数据的长度，单位是int16_t的数量
    bool is_last)                           // 是否是最后一条消息的标志，默认为false，表示还有后续消息；如果是true，表示这是最后一条消息，播放器线程处理完这条消息后就可以退出了
{
    // 构造一个AudioMessage对象，包含音频数据、长度和是否是最后一条消息的标志
    AudioMessage msg{std::move(data), length, is_last};
    {
        std::lock_guard<std::mutex> lock(audio_mutex_);
        audio_queue_.push(std::move(msg));
    }
    // 唤醒一个等待音频队列的线程，通常就是播放器线程
    audio_cond_.notify_one();
}

// 从音频队列中取出一条音频消息；如果没有消息就阻塞等待
AudioMessage DoubleMessageQueue::pop_audio()
{
    std::unique_lock<std::mutex> lock(audio_mutex_);
    audio_cond_.wait(lock, [this]
                     { return !audio_queue_.empty() || stop_; });

    if (stop_)
        return {nullptr, 0, true};

    // 取出正常消息，移动过后，front()元素还在队列，只是内部资源被搬空，队首的空壳元素还在
    AudioMessage msg = std::move(audio_queue_.front());
    audio_queue_.pop();
    return msg;
}

// 停止消息队列，通知所有等待的线程退出
void DoubleMessageQueue::stop()
{
    {
        std::lock_guard<std::mutex> lock1(text_mutex_);
        std::lock_guard<std::mutex> lock2(audio_mutex_);
        stop_ = true;
    }
    text_cond_.notify_all();
    audio_cond_.notify_all();
}