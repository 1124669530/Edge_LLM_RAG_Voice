#include "ZmqInterface.h"

// ZmqInterface.cpp 实现了 ZmqInterface 类的成员函数，负责通用的 ZMQ 初始化和资源管理，提供设置超时的功能
namespace zmq_component {

    // 自定义异常类型，用于表示 ZMQ 通信错误，继承自 std::runtime_error
    // 通信层错误，不是业务逻辑错误
    ZmqCommunicationError::ZmqCommunicationError(const std::string& what)
        : std::runtime_error("ZMQ Error: " + what) {}

    void ZmqInterface::setupSocket(int socket_type, const std::string& address) 
    {
        try {
            // context_是ZMQ 通信组件所依赖的底层消息系统运行环境，参数1表示使用单线程模型
            // 是后续所有socket创建的父环境
            context_ = std::make_unique<zmq::context_t>(1);

            // 在当前的context上创建一个指定类型的socket
            // socket_type可能传入的值：ZMQ_REQ（请求）或者ZMQ_REP（响应）
            // context_ 是智能指针，*context_ 取出里面真正的 zmq::context_t 对象引用
            socket_ = std::make_unique<zmq::socket_t>(*context_, socket_type);

            // 设置发送和接收超时时间，防止阻塞过久
            socket_->set(zmq::sockopt::rcvtimeo, timeout_ms_);
            socket_->set(zmq::sockopt::sndtimeo, timeout_ms_);
            
            // socket_type可能传入的值：ZMQ_REQ（请求）或者ZMQ_REP（响应）
            // 如果是ZMQ_REP，说明这是一个服务端socket，需要绑定到指定地址，等待客户端连接；
            // 如果是ZMQ_REQ，说明这是一个客户端socket，需要主动发起连接到指定地址
            (socket_type == ZMQ_REP) ? socket_->bind(address) 
                                    : socket_->connect(address);
        } 
        catch (const zmq::error_t& e) 
        {
            // 如果底层ZMQ初始化出错，捕获异常并抛出自定义的ZmqCommunicationError，包含错误信息
            throw ZmqCommunicationError(e.what());
        }
    }

    ZmqInterface::~ZmqInterface() {
        // 关闭socket和上下文，释放资源
        if (socket_) socket_->close();
        if (context_) context_->close();
    }

    void ZmqInterface::setTimeout(int milliseconds) 
    {
        // 更新类内部记录的超时时间
        timeout_ms_ = milliseconds;
        // 如果 socket 已经创建，就立刻同步到底层 socket 配置，确保新的超时时间生效
        if (socket_) {
            socket_->set(zmq::sockopt::rcvtimeo, timeout_ms_);
            socket_->set(zmq::sockopt::sndtimeo, timeout_ms_);
        }
    }

} // namespace zmq_component