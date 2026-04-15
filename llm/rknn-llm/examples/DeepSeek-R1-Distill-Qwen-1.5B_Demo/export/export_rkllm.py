# 导入RKLLM的Python接口库，并设置环境变量指定使用的GPU设备
from rkllm.api import RKLLM
import os
# 设置环境变量，指定使用GPU设备0进行模型加载和推理
os.environ['CUDA_VISIBLE_DEVICES']='0'

'''
https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B

Download the DeepSeek R1 model from the above url.
'''

modelpath = '/path/to/DeepSeek-R1-Distill-Qwen-1.5B'
llm = RKLLM()

# 把 HuggingFace 格式的模型加载进 RKLLM 工具
ret = llm.load_huggingface(model=modelpath,
                            model_lora = None,      # 如果有 LoRA 权重文件，可以通过这个参数加载进来，进行权重融合；如果没有，就设置为 None
                            device='cuda',          # 指定加载到 GPU 上进行推理
                            dtype="float32",        # 指定加载的权重数据类型，支持 float32、float16、int8 等，具体要看模型文件夹里提供的权重数据类型是什么
                            custom_config=None,     # 如果模型有自定义的配置文件，可以通过这个参数加载进来；如果没有，就设置为 None，RKLLM 会自动从模型文件夹里寻找默认的配置文件
                            load_weight=True)       # 是否加载权重文件，如果只是想测试模型文件夹里的配置文件是否正确，可以先设置为 False，只加载配置文件，不加载权重文件；如果要进行推理，就需要设置为 True，同时加载配置文件和权重文件


# ret = llm.load_gguf(model = modelpath)
if ret != 0:
    print('Load model failed!')
    exit(ret)

# 量化时需要一些典型输入样本，让 RKLLM 统计中间激活分布，从而更合理地把浮点模型压缩成 INT8 / INT4 等格式
dataset = "./data_quant.json"
# 
qparams = None # Use extra_qparams
# 目标芯片平台是 RK3588，RKLLM 会根据这个参数自动选择适合 RK3588 的量化算法和优化策略
target_platform = "RK3588"
# 优化等级，数值越高越激进
optimization_level = 1
# 量化后的数据类型，W8A8 表示权重和激活都量化到 8 位，W4A8 表示权重量化到 4 位，激活量化到 8 位；
# 具体要看模型文件夹里提供的权重数据类型是什么，以及 RKLLM 工具支持哪些量化格式
quantized_dtype = "W8A8"
# 量化算法，normal 表示普通的对称量化，advanced 表示使用 RKLLM 的高级量化算法，能更好地保留模型精度，但量化过程会更慢一些；
# W8A8 / W8A8_GX 推荐 normal
# W4A16 / W4A16_GX 推荐 grq
quantized_algorithm = "normal"
# 使用 3 个 NPU 核心进行推理，RKLLM 会根据这个参数自动把模型切分成多个部分，分布在 3 个 NPU 核心上进行并行推理，从而加速推理速度；具体要看 RK3588 上的 NPU 核心数量和性能来设置，一般来说，核心数量越多，推理速度越快，但也会占用更多的系统资源
num_npu_core = 3


# 构建RKLLM模型，进行量化和优化，准备导出成 RKLLM 格式的模型文件；
# 如果不需要量化，可以把 do_quantization 设置为 False，同时把 optimization_level 设置为 0，表示不进行优化
ret = llm.build(do_quantization=True, optimization_level=optimization_level, quantized_dtype=quantized_dtype,
                quantized_algorithm=quantized_algorithm, target_platform=target_platform, num_npu_core=num_npu_core, extra_qparams=qparams, dataset=dataset, hybrid_rate=0, max_context=4096)
if ret != 0:
    print('Build model failed!')
    exit(ret)

# 导出 .rkllm 模型文件，这个文件包含了量化和优化后的模型权重，以及模型的配置参数，后续可以直接把这个 .rkllm 文件部署到 RK3588 设备上进行推理
ret = llm.export_rkllm(f"./{os.path.basename(modelpath)}_{quantized_dtype}_{target_platform}.rkllm")
if ret != 0:
    print('Export model failed!')
    exit(ret)
