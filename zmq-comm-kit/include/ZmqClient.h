#pragma once
#include "ZmqInterface.h"

namespace zmq_component {
// 将ZMQ的REQ客户端通信流程封装成一个类，提供发送请求和接收响应的接口，简化上层业务逻辑的调用
class ZmqClient : public ZmqInterface {
public:
    // 创建客户端对象，指定连接的服务地址
    explicit ZmqClient(const std::string& address = "tcp://localhost:6666");
    // 发送请求，
    void sendRequest(const std::string& message);
    std::string receiveResponse();
    std::string request(const std::string& message);
};

} // namespace zmq_component