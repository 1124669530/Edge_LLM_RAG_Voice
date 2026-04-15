#include "TTSModel.h"
#include "SynthesizerTrn.h"
#include "utils.h"


// 对底层TTS模型加载接口和推理接口做C++封装
TTSModel::TTSModel(const std::string &model_path)
{
    load_model(model_path);
}

TTSModel::~TTSModel()
{
    if (dataW_)
    {
        tts_free_data(reinterpret_cast<int16_t *>(dataW_));
    }
}

// 模型的路径字符串
bool TTSModel::load_model(const std::string &model_path)
{
    // ttsLoadModel函数需要一个char*类型的字符串路径参数，
    // 而std::string的c_str()方法返回的是一个const char*，
    // 不能直接传给需要char*的函数，所以这里手动复制了一份字符串到一个vector<char>中，
    // 并在末尾添加了一个'\0'作为字符串结束标志，以确保传入的路径是一个合法的C风格字符串。
    std::vector<char> model_path_copy(model_path.begin(), model_path.end());
    model_path_copy.push_back('\0');

    // 把模型文件从磁盘加载到内存中，并把地址写入dataW_，模型大小写入modelSize
    modelSize_ = ttsLoadModel(model_path_copy.data(), &dataW_);
    if (modelSize_ <= 0 || !dataW_)
    {
        return false;
    }
    // 执行TTS推理的对象是SynthesizerTrn类
    // 使用刚刚加载好的模型内存dataW_和模型大小modelSize_进行初始化
    synthesizer_ = std::make_unique<SynthesizerTrn>(dataW_, modelSize_);
    return true;
}

// 将输入文本转换为语音PCM数据
// 输入参数：文本字符串text，输出参数：生成的音频数据长度audio_len
int16_t *TTSModel::infer(const std::string &text, int32_t &audio_len)
{
    // 模型没有加载成功 返回空指针
    if (!synthesizer_)
        return nullptr;
    // 调用SynthesizerTrn对象的infer方法进行文本到语音的推理，
    // 传入文本、说话人ID（这里固定为0）、长度缩放（固定为1.0）和输出参数音频长度，
    // 返回生成的音频数据指针
    return synthesizer_->infer(text, 0, 1.0, audio_len);
}

void TTSModel::free_data(int16_t *data)
{
    // 指向模型数据的原始指针
    tts_free_data(data);
}