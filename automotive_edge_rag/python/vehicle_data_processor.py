#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import pickle
import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VehicleDataProcessor:
    # 类的构造函数，初始化模型名称和相关属性
    def __init__(self, model_name):
        # 保存模型的名称
        self.model_name = model_name
        # 初始化模型和数据相关属性
        self.model = None
        # 存储生成的文本向量
        self.embeddings = None
        # 存储原始文本数据
        self.texts = []
        # 存储文本的元数据，如章节信息等
        self.metadata = []
        
        # 存储向量数据库文件路径
        os.makedirs("vector_db", exist_ok=True)
        # 存储处理后的数据文件路径
        os.makedirs("processed_data", exist_ok=True)
        
    def load_model(self):
        try:
            logger.info(f"正在加载模型: {self.model_name}")
            # 使用 SentenceTransformer 加载指定的模型
            # 用于把文本转成稠密向量
            self.model = SentenceTransformer(self.model_name)
            logger.info("模型加载成功")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    # 读取原始车辆手册数据，并将其解析成结构化的文本片段
    # file_path: 输入文件路径，返回一个包含章节、子章节和内容的列表
    # -> List[Dict[str, Any]] 表示返回一个列表，列表中的每个元素都是一个字典，字典包含字符串键和任意类型的值
    # 例如: [{'section': '发动机', 'subsection': '故障诊断', 'content': '如果发动机无法启动...', 'type': 'subsection'}, ...]
    def load_vehicle_data(self, file_path: str) -> List[Dict[str, Any]]:
        logger.info(f"正在加载数据文件: {file_path}")
        
        # content是将整个txt文件读出来的原始字符串
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 调用内部解析函数将，原始文本解析成结构化的章节和内容
        # 返回的sections是一个列表，每个元素都是一个字典，包含章节、子章节、内容和类型等信息
        # 类型是 List[Dict[str, Any]]
        """
        sections = [
            {"section": "发动机系统", "content": "发动机由..."},
            {"section": "制动系统", "content": "制动系统包括..."}
        ]
        """
        sections = self._parse_vehicle_manual(content)
        return sections

    # 将解析后的文本数据准备成适合生成向量的格式 
    # 输入是一个字符串，也就是txt的原始内容，输出是一个列表，每个元素都是一个字典，包含章节、子章节、内容和类型等信息
    # _下划线表示是一个内部私有函数
    def _parse_vehicle_manual(self, content: str) -> List[Dict[str, Any]]:
        sections = []
        # 将大字符串按照换行符切开，编程一个字符串列表
        lines = content.split('\n')
        # 主章节标题
        current_section = None
        # 子章节标题
        current_subsection = None
        # 当前章节或者子章节下的正文内容
        current_content = []
        
        # 遍历每一行文本，检测章节标题和子章节标题，并将内容组织成结构化的格式
        for line in lines:
            # 把每一行前后的空格、制表符、换行残留去掉
            line = line.strip()
            # 这行是空字符串，跳过
            if not line:
                continue
            # 检测主章节标题 (##)
            if line.startswith('## '):
                # 如果当前已经在处理某个章节了，现在又遇到了新的 ##，
                # 说明前一个章节已经结束了，应该先把前一个章节保存进 sections
                if current_section:
                    sections.append({
                        'section': current_section,
                        'subsection': current_subsection,
                        'content': '\n'.join(current_content),
                        'type': 'section'
                    })
                
                # 更新标题文字，并重置子章节和内容
                current_section = line[3:]
                current_subsection = None
                current_content = []
                
            # 当前行以 ### 开头，就认为这是一个子章节标题
            elif line.startswith('### '):
                # 如果当前已经处于某个子章节中，而且这个子章节已经积累了正文，
                # 那么现在遇到新的 ###，就说明前一个子章节结束了，要先保存
                if current_subsection and current_content:
                    sections.append({
                        'section': current_section,
                        'subsection': current_subsection,
                        'content': '\n'.join(current_content),
                        'type': 'subsection'
                    })
                
                # 设置新的子章节名
                current_subsection = line[4:]
                current_content = []
                
            else:
                current_content.append(line)
        
        # 最后一个章节或子章节后面通常不会再有新的标题了，所以循环结束时，最后一块内容还留在缓存里，必须手动补保存一次
        if current_section and current_content:
            sections.append({
                'section': current_section,
                'subsection': current_subsection,
                'content': '\n'.join(current_content),
                'type': 'subsection' if current_subsection else 'section'
            })
        
        logger.info(f"解析完成，共生成 {len(sections)} 个文本片段")

        """
        [
            {
                "section": "发动机系统",
                "subsection": "常见故障",
                "content": "发动机负责整车动力输出。\n发动机异常时应检查油路。",
                "type": "section"
            },
            {
                "section": "发动机系统",
                "subsection": "常见故障",
                "content": "发动机抖动可能由火花塞老化引起。\n动力不足可能由进气系统堵塞引起。",
                "type": "subsection"
            }
        ]
        """
        return sections
    
    def prepare_texts_for_embedding(self, data: List[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]]]:
        # 送去做向量编码的字符串列表
        texts = []
        # 和每段文本一一对应的附加信息
        metadata = []
        
        # 同时拿到当前元素的下标和当前元素本身，i是下标，item是当前元素
        for i, item in enumerate(data):
            text_parts = []
            if item['section']:
                text_parts.append(f"章节: {item['section']}")
            if item['subsection']:
                text_parts.append(f"子章节: {item['subsection']}")
            if item['content']:
                text_parts.append(item['content'])
            # 把 text_parts 中的内容用 " | " 连接起来，形成一个完整字符串
            # 例如: "章节: 发动机系统 | 子章节: 常见故障 | 发动机抖动可能由火花塞老化引起。"
            text = " | ".join(text_parts)
            texts.append(text)
            
            meta = {
                'id': i,
                'section': item['section'],
                'subsection': item['subsection'],
                'type': item['type'],
                'content_length': len(item['content'])
            }
            """
            [
                {
                    "id": 0,
                    "section": "发动机系统",
                    "subsection": "常见故障",
                    "type": "subsection",
                    "content_length": 18
                },
                {
                    "id": 1,
                    "section": "制动系统",
                    "subsection": "维护保养",
                    "type": "subsection",
                    "content_length": 14
                }
            ]
            """
            metadata.append(meta)
        
        return texts, metadata
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        # 
        if self.model is None:
            self.load_model()
        # 检查模型是否已经加载
        logger.info(f"正在为 {len(texts)} 个文本生成向量...")
        # 将每一段文本都映射成一个稠密向量
        """
        texts = [
            "章节: 发动机系统 | 子章节: 常见故障 | 发动机抖动可能由火花塞老化引起。",
            "章节: 制动系统 | 制动系统负责减速和停车。"
        ]
        """
        # 第二个参数表示显示进度条
        embeddings = self.model.encode(texts, show_progress_bar=True)
        # embeddings.shape == (2, 384)
        logger.info(f"向量生成完成，形状: {embeddings.shape}")
        
        return embeddings
    
    def save_vector_database(self, embeddings: np.ndarray, texts: List[str], metadata: List[Dict[str, Any]]):
        # 定义向量保存的路径，.npy表示numpy生成的二进制格式
        vector_file = "vector_db/vehicle_embeddings.npy"
        # 用 numpy 的保存函数把向量矩阵写入磁盘
        np.save(vector_file, embeddings)
        logger.info(f"向量数据已保存到: {vector_file}")
        
        # 定义一个 pickle 文件路径，用来保存文本和元数据的原始信息
        data_file = "vector_db/vehicle_data.pkl"
        # 把文本和元数据打包成一个字典，保存到 pickle 文件中
        data = {
            'texts': texts,
            'metadata': metadata,
            'model_name': self.model_name
        }
        with open(data_file, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"文本和元数据已保存到: {data_file}")
        
        json_file = "vector_db/vehicle_data.json"
        json_data = {
            'texts': texts,
            'metadata': metadata,
            'model_name': self.model_name,
            'embedding_shape': embeddings.shape
        }
        # 保证中文以正常汉字形式保存，而不是unicode编码，并且格式化输出
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        logger.info(f"JSON格式数据已保存到: {json_file}")
    
    def create_search_index(self, embeddings: np.ndarray, texts: List[str], metadata: List[Dict[str, Any]]):

        # 计算向量相似度矩阵（可选，用于快速检索）
        similarity_matrix = cosine_similarity(embeddings)
        
        # 保存相似度矩阵
        similarity_file = "vector_db/similarity_matrix.npy"
        np.save(similarity_file, similarity_matrix)
        logger.info(f"相似度矩阵已保存到: {similarity_file}")
        
        # 创建索引信息
        index_info = {
            'total_documents': len(texts),
            'embedding_dimension': embeddings.shape[1],
            'model_name': self.model_name,
            'created_at': str(np.datetime64('now'))
        }
        
        index_file = "vector_db/index_info.json"
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_info, f, ensure_ascii=False, indent=2)
        logger.info(f"索引信息已保存到: {index_file}")
    
    # 主函数，负责整个数据处理的流程，包括加载数据、准备文本、生成向量、保存数据库和创建索引
    def process_vehicle_data(self, input_file: str):
        logger.info("开始处理车载数据...")
        
        # 1. 加载数据
        data = self.load_vehicle_data(input_file)
        
        # 2. 准备文本
        texts, metadata = self.prepare_texts_for_embedding(data)
        
        # 3. 生成向量
        embeddings = self.generate_embeddings(texts)
        
        # 4. 保存向量数据库
        self.save_vector_database(embeddings, texts, metadata)
        
        # 5. 创建搜索索引
        self.create_search_index(embeddings, texts, metadata)
        
        logger.info("车载数据处理完成！")
        
        # 输出统计信息
        logger.info(f"处理统计:")
        logger.info(f"  - 文本片段数量: {len(texts)}")
        logger.info(f"  - 向量维度: {embeddings.shape[1]}")
        logger.info(f"  - 章节数量: {len(set(m['section'] for m in metadata if m['section']))}")
        logger.info(f"  - 子章节数量: {len(set(m['subsection'] for m in metadata if m['subsection']))}")


def main():
    """主函数"""
    # 创建处理器
    processor = VehicleDataProcessor()
    
    # 处理数据
    input_file = "vehicle_manual_data.txt"
    processor.process_vehicle_data(input_file)


if __name__ == "__main__":
    main() 
