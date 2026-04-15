#include "ZmqClient.h"

namespace zmq_component {

    // ZMQ_REQ表示请求端，必须遵循：发一次请求 收一次响应 再发下一次请求；不能连续发两次 也不能收两次
    // 适合同步的RPC风格
    ZmqClient::ZmqClient(const std::string& address) {
        setupSocket(ZMQ_REQ, address);
    }

    // 将传入的string消息封装成ZMQ消息，进行发送
    void ZmqClient::sendRequest(const std::string& message) 
    {
        // 创建一个长度为 message.size() 的 ZMQ 消息对象 request
        zmq::message_t request(message.size());

        // 将 message 的内容复制到 request 中，准备发送
        memcpy(request.data(), message.data(), message.size());
        
        // 发送消息，如果发送失败（例如超时），抛出自定义的 ZmqCommunicationError 异常
        // zmq::send_flags::none 表示默认的发送选项，不使用任何特殊标志
        // 发送后没在ZmqServer.cpp:10接收，
        if (!socket_->send(request, zmq::send_flags::none)) 
        {
            // 发送失败，抛出异常
            throw ZmqCommunicationError("Send timeout");
        }
    }

    // 等待服务端返回结果
    std::string ZmqClient::receiveResponse() 
    {
        // 创建一个 ZMQ 消息对象 reply 用于接收服务端的响应
        zmq::message_t reply;
        // 同步阻塞等待，直到收到回复或者超时失败
        if (!socket_->recv(reply)) 
        {
            throw ZmqCommunicationError("Receive timeout");
        }
        // 将收到的 ZMQ 消息转换成 std::string 返回给调用者
        // 将收到的原始字节按照字符串的形式返回，reply.data() 是一个 void* 指针，指向消息内容的内存地址，reply.size() 是消息的长度
        return {static_cast<char*>(reply.data()), reply.size()};
    }

    // 一站式请求接口，发送请求并等待响应，简化调用流程
    std::string ZmqClient::request(const std::string& message) {
        sendRequest(message);
        return receiveResponse();
    }

} // namespace zmq_component