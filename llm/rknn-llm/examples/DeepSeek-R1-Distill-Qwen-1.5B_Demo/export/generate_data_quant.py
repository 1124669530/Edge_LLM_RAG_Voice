
# 加载 HuggingFace 模型，准备一批输入问题，让模型生成回答 生成 data_quant.json 量化校准数据集。
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import argparse
import json

# 创建命令行解析器
ap = argparse.ArgumentParser()
# 指定 HuggingFace 模型目录的命令行参数，用户在运行这个脚本时需要通过 --model-dir 参数提供模型目录的路径
ap.add_argument("-m", "--model-dir", help="Path to model directory cloned from HF Hub")
# 指定输出文件，默认保存为：./data_quant.json
ap.add_argument("-o", "--output-file", help="Path to save calibration file", default='./data_quant.json')
# 指定是否使用聊天模版，默认使用
ap.add_argument('--apply_chat_template', help="Whether to use the chat template or not.", default=True)
# 生成文本的最大长度，默认是128，可以根据需要调整这个值，数值越大，模型生成的回答就越长，但也会增加推理时间和计算资源的消耗
ap.add_argument('--max_new_tokens', default=128)
# 生成文本的随机程度，默认是0.6，数值越大，生成的文本就越随机和多样化，数值越小，生成的文本就越确定和保守；一般来说，0.6-0.8 是比较常用的温度设置，可以根据具体的应用场景和需求来调整这个值
ap.add_argument('--temperature', default=0.6)
# 重复惩罚系数，默认是1.1，数值越大，模型在生成文本时就越倾向于避免重复使用相同的词语或短语，从而生成的文本就越多样化；数值越小，模型在生成文本时就越倾向于重复使用相同的词语或短语，从而生成的文本就越保守；一般来说，1.0-1.5 是比较常用的重复惩罚系数设置，可以根据具体的应用场景和需求来调整这个值
ap.add_argument('--repetition_penalty', default=1.1)
# 解析命令行参数
args = ap.parse_args()

# 只有直接运行这个 Python 文件时，下面代码才会执行
if __name__ == '__main__':
    
    # 检查是否有可用的 GPU，如果没有，就使用 CPU 进行模型加载和推理；如果有，就使用 GPU 来加速模型加载和推理
    if not torch.cuda.is_available():
        dev = 'cpu'
    else:            
        dev = 'cuda'

    # 从 HuggingFace 模型目录加载分词器，并把模型移动到指定的设备上（GPU 或 CPU），
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    # 加载因果语言模型，也就是用于文本生成的大模型 同时把模型设置为评估模式，这样在生成文本时就不会计算梯度，从而节省计算资源和加速推理速度
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, trust_remote_code=True)
    # 把模型放到 CPU/GPU 上，并切换到推理模式
    model = model.to(dev)
    model = model.eval()
    
    ## 请根据模型特点与使用场景准备用于量化的校准样本。
    # 准备了一批输入文本，有选择题、代码题、翻译题、推理题、中文写作题等，让模型跑一遍典型输入，生成用于量化校验的数据
    input_text = [
        '在农业生产中被当作极其重要的劳动对象发挥作用，最主要的不可替代的基本生产资料是\nA. 农业生产工具\nB. 土地\nC. 劳动力\nD. 资金',
        '下列行为如满足规定条件，应认定为伪造货币罪的是\nA. 将英镑揭层一分为二\nB. 铸造珍稀古钱币\nC. 临摹欧元收藏\nD. 用黄金铸造流通的纪念金币',
        '设是 $f(x)$ 偶函数， $\varphi(x)$ 是奇函数， 则下列函数(假设都有意义)中是奇函数的是 ( ).\nA. $f[f(x)]$\nB. $\varphi[\varphi(x)]$\nC. $\varphi[f(x)]$\nD. $f[\varphi(x)]$',
        'def fizz_buzz(n: int): """Return the number of times the digit 7 appears in integers less than n which are divisible by 11 or 13. >>> fizz_buzz(50) 0 >>> fizz_buzz(78) 2 >>> fizz_buzz(79) 3 """'
        '已知 ${ }_s p_{10}=0.4$， 且 $\mu_x=0.01+b x， x \geqslant 0$， 则 $b$ 等于 $(\quad$ 。\nA. -0.05\nB. -0.014\nC. -0.005\nD. 0.014',
        "Imagine you are participating in a race with a group of people. If you have just overtaken the second person, what's your current position? Where is the person you just overtook?",
        "你是一个手机内负责日程管理的智能助手，你要基于用户给定的目标日程信息，综合考虑日程库的行程，联想一些可以体现人文关怀，实用，并且可以给用户带来惊喜的子日程提醒。",
        "给定以下Python代码，请改写它，使用列表解析来完成相同的功能。\n\nsquares = []\n\nfor i in range(10):     \n\n    squares.append(i**2)\n\nprint(squares)",
        "Some people got on a bus at the terminal. At the first bus stop, half of the people got down and 4 more people got in. Then at the second bus stop, 6 people got down and 8 more got in. If there were a total of 25 people heading to the third stop, how many people got on the bus at the terminal?",
        "下列句子中存在歧义的一句是（）A：上级要求我们按时完成任务B：老师满意地朝他看了一眼C：我看见你那年才十岁D：她的一句话说得大家都笑了",
        "What is the coefficient of $x^2y^6$ in the expansion of $\left(\frac{3}{5}x-\frac{y}{2}\right)^8$? Express your answer as a common fraction.",
        "I love Woudenberg Koffiemok Trots op Goedkoop I love Woudenberg Koffiemok Trots op Een te gekke koffiemok die je niet mag missen als je in Woudenberg woont. Productcode: 29979 - bbweb",
        "Aussie Speedo Guy is a Bisexual Aussie Guy who loves speedos. » Indoor Pool TwinksAussieSpeedoGuy.org: AussieSpeedoGuy.org Members Blog No User Responded in \" Indoor Pool Twinks \"",
        "在城市夜晚的霓虹灯下，车水马龙，您能为此创作七言绝句吗？关键词：夜晚，霓虹。",
        "以下是关于经济学的单项选择题，请从A、B、C、D中选择正确答案对应的选项。\n题目：当长期均衡时，完全竞争企业总是\nA. 经济利润大于零\nB. 正常利润为零\nC. 经济利润小于零\nD. 经济利润为零\n答案是: ",
        '下列句中，“是”充当前置宾语的一句是\nA. 如有不由此者，在執者去，衆以焉殃，是謂小康。\nB. 子曰：敏而好學，不下恥問，是以謂之文也。\nC. 是乃其所以千萬臣而無數者也。\nD. 鑄名器，藏寶財，固民之殄病是待。',
        'def is_multiply_prime(a): """Write a function that returns true if the given number is the multiplication of 3 prime numbers and false otherwise. Knowing that (a) is less then 100. Example: is_multiply_prime(30) == True 30 = 2 * 3 * 5 """',
        "What is the theory of general relativity?\n General relativity is a theory of gravitation developed by Albert Einstein. It describes gravity not as a force, but as a curvature of spacetime caused by mass and energy.",
        "Human: 请提取以下句子中的关健词信息，用JSON返回：句子：'我现在想感受一下不同的文化背景，看一部外国喜剧电影。'。",
        '《坛经》，是历史上除佛经外，唯一被尊称为“经”的佛教典籍。此书作者是\nA. 六祖慧能\nB. 南天竺菩提达摩\nC. 释迦牟尼\nD. 五祖宏忍',
        "把这句话翻译成英文: RK3588是新一代高端处理器，具有高算力、低功耗、超强多媒体、丰富数据接口等特点",
        "把这句话翻译成中文: Knowledge can be acquired from many sources. These include books, teachers and practical experience, and each has its own advantages. The knowledge we gain from books and formal education enables us to learn about things that we have no opportunity to experience in daily life. We can also develop our analytical skills and learn how to view and interpret the world around us in different ways."
    ]
    
    # 设置生成参数
    # max_new_tokens 表示模型在生成回答时，最多可以生成多少个新的 token；
    # top_k 表示在每一步生成时，模型会从概率最高的 k 个 token 中进行采样，这样可以增加生成文本的多样性；
    # temperature 表示生成文本的随机程度，数值越大，生成的文本就越随机和多样化，数值越小，生成的文本就越确定和保守；
    # do_sample=True 表示在生成文本时使用采样的方法，而不是贪心搜索，这样可以增加生成文本的多样性；
    # repetition_penalty 表示重复惩罚系数，数值越大，模型在生成文本时就越倾向于避免重复使用相同的词语或短语，从而生成的文本就越多样化；数值越小，模型在生成文本时就越倾向于重复使用相同的词语或短语，从而生成的文本就越保守
    gen_kwargs = {"max_new_tokens": args.max_new_tokens, "top_k":1, "temperature": args.temperature, "do_sample": True, "repetition_penalty": args.repetition_penalty}
    calidata = []

    # 遍历输入文本列表，对每个输入文本进行处理，生成模型的回答，并把输入文本和生成的回答保存到 calidata 列表中，最后把 calidata 列表保存到指定的输出文件中，格式为 JSON
    for idx, inp in enumerate(input_text):
        # 去掉问题前后的空格和换行
        question = inp.strip()
        # 如果启用聊天模版，把问题封装成chat模式
        if args.apply_chat_template:
            datas = [{"role":"user","content":question}]
            # 把输入文本封装成聊天模版的格式，messages 是一个列表，包含了用户输入的文本，以及系统提示词和模型生成的回答文本等信息，这些信息会被模型用来生成回答文本；
            # tokenize=False 表示不对输入文本进行分词处理，add_generation_prompt=True 表示在输入文本后面加上一个特殊的生成提示符，告诉模型从这里开始生成回答文本；
            # return_tensors="pt" 表示把输入文本转换成 PyTorch 的张量格式，这样就可以直接放到 GPU 上进行推理
            messages = tokenizer.apply_chat_template(datas, tokenize=False, add_generation_prompt=True, return_tensors="pt")
        # 不启用聊天模版，直接把问题作为输入
        else:
            messages = f"{question}"
        
        try:
            # 把文本转成 token，并放到 CPU/GPU 上
            inputs = tokenizer(messages, return_tensors='pt').to(dev)
            # 让模型生成回答，生成的回答是一个 token 的序列，把这个 token 序列解码成文本，并去掉特殊的 token，这样就得到了模型生成的回答文本
            outputs = model.generate(**inputs, **gen_kwargs)
            # 把模型输出的token解码成字符串
            result = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 打印生成的回答文本，以及回答文本的长度，这样可以检查模型是否正确地生成了回答，并且回答的长度是否符合预期
            print(result, len(result))
            # 把输入文本和生成的回答保存到 calidata 列表中，输入文本是 messages，生成的回答是 result 去掉输入文本部分之后的内容，这样就得到了模型真正生成的回答文本
            calidata.append({"input":messages, "target":result[len(messages):]})
        except:
            calidata.append({"input":messages, "target":''})

    # 把所有校准数据保存到 JSON 文件，每条数据包含输入文本和模型生成的回答文本，这些数据可以用来进行模型量化时的校准，从而更合理地把浮点模型压缩成 INT8 / INT4 等格式
    with open(args.output_file, 'w') as f:
        json.dump(calidata, f)
