#include "AudioPlayer.h"
#include <iostream>

AudioPlayer::AudioPlayer()
{
    initialize();
}

AudioPlayer::~AudioPlayer()
{
    cleanup();
}

bool AudioPlayer::initialize()
{
    // 已经初始化 不再重复打开设备
    if (initialized_)
        return true;

    // &pcm
    int err = snd_pcm_open(
        &pcm_handle_,               // 输出参数，返回PCM设备句柄
        "default",                  // PCM设备名称，"default"表示使用默认设备
        SND_PCM_STREAM_PLAYBACK,    // 流类型，这里是播放流
        0);                         // 打开标志位，传入0表示默认阻塞模式

    
    if (err < 0)
    {
        std::cerr << "ALSA Error: Cannot open PCM device: " << snd_strerror(err) << std::endl;
        return false;
    }

    // 更新状态为已初始化
    initialized_ = true;
    return true;
}

// 播放音频数据
void AudioPlayer::play(
    const int16_t *audioData,   // PCM音频首地址
    int audio_len,              // 音频数据长度，单位是int16_t的数量
    float speed)                // 播放速度参数
{
    if (!initialized_ || !pcm_handle_)
        return;

    // 根据播放速度调整采样率，speed > 1.0表示加速，speed < 1.0表示减速
    unsigned int sample_rate = static_cast<unsigned int>(16000 * speed);
    // 配置声卡参数
    int err = snd_pcm_set_params(pcm_handle_,                   // PCM设备句柄
                                 SND_PCM_FORMAT_S16_LE,         // 采样格式，这里是16位小端
                                 SND_PCM_ACCESS_RW_INTERLEAVED, // 交错存储
                                 1,                             // 声道数，这里是单声道
                                 sample_rate,                   // 播放采样率
                                 1,                             // 允许软件调整采样率，如果硬件不支持当前采样率，ALSA会自动调整到最接近的可用采样率
                                 50000);                        // 允许的最大延迟，单位是微秒，这里设置为50ms，表示如果播放缓冲区满了，最多等待50ms再返回错误
    if (err < 0)
    {
        std::cerr << "ALSA Error: Cannot set parameters: " << snd_strerror(err) << std::endl;
        return;
    }

    // 计算写入的帧数，每帧包含一个采样点（16位单声道），所以帧数等于音频长度除以2（因为int16_t占2字节）
    const snd_pcm_uframes_t frames = audio_len / 2;
    
    // 设置重试机制，如果写入失败（例如缓冲区满了），可以尝试重新准备设备并重试写入，最多重试3次
    const int max_retries = 3;
    int retry_count = 0;

    // 写入PCM数据
    while (true)
    {
        // snd_pcm_writei函数用于将音频数据写入PCM设备，参数包括PCM设备句柄、音频数据指针和帧数
        err = snd_pcm_writei(pcm_handle_, audioData, frames);
        
        // 如果写入成功，err返回实际写入的帧数，应该等于frames；如果写入失败，err返回负值错误码
        if (err == -EPIPE)
        {
            if (++retry_count >= max_retries)
                break;
            snd_pcm_prepare(pcm_handle_);
        }
        else if (err < 0)
        {
            break;
        }
        else
        {
            break;
        }
    }

    // 等待播放缓冲区中的剩余数据全部播放完毕
    if (snd_pcm_state(pcm_handle_) == SND_PCM_STATE_RUNNING)
    {
        // 不再继续写入数据，等设备吧缓冲区的内容全部播放完
        snd_pcm_drain(pcm_handle_);
    }
}

// 关闭PCM设备并重置状态
void AudioPlayer::cleanup()
{
    if (pcm_handle_)
    {
        // 释放ALSA设备资源
        snd_pcm_close(pcm_handle_);
        pcm_handle_ = nullptr;
    }
    initialized_ = false;
}