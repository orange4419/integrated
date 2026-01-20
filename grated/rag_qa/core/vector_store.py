"""
vector_store是EDURAG的核心模块，封装了Milvus向量数据库的交互逻辑，包括向量的存储、检索等操作。
负责将文档转化为向量存储到数据库中，同时提供根据查询向量检索相似文档的功能。
"""
# 导入必要的库
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection
import os.path
import sys
import hashlib
import  torch.cuda
from sentence_transformers import CrossEncoder
from base.config import get_config
from base.logger import get_logger
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import MilvusClient, DataType, WeightedRanker, AnnSearchRequest
from rag_qa.core.document_processor import process_documents
from langchain_core.documents import Document

config = get_config()

# 获取当前文件所在的目录
current_dir = os.path.abspath(os.path.dirname(__file__))
# 获取项目主路径
rag_qa_path = os.path.abspath(os.path.dirname(current_dir))
print(rag_qa_path)

# 向量数据库操作的工具类
class VectorStore:
    def __init__(self, collection_name= config.MILVUS_COLLECTION_NAME,
                 host= config.MILVUS_HOST,
                 port= config.MILVUS_PORT,
                 database_name= config.MILVUS_DATABASE_NAME):
        """
        初始化Milvus数据库的交互操作
        :param collection_name:
        """
        # 1: 初始化向量数据库配置
        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.database_name = database_name

        # 2：初始化工具模块
        self.logger = get_logger()
        self.config = config

        # 3: 检查cuda设备是否可用
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"当前设备为：{self.device}")

        # 4：初始化重排模型
        remark_model_path = os.path.join(rag_qa_path, "models", "bge-reranker-large")
        self.logger.info(f"重排模型路径为：{remark_model_path}")
        self.reranker = CrossEncoder(
            remark_model_path, device=self.device,
            tokenizer_kwargs= {
                "padding": "longest", # 批量处理时自动填充到最大长度
                "truncation": True,   # 超过最大长度时截断
                "max_length": 512,    # 最大长度
                "return_tensors": "pt" # 返回pt格式的张量
            },
        )

        # 5： 初始化BGE-M3嵌入模型（使用float16精度和cuda）
        bge_m3_model_path = os.path.join(rag_qa_path, "models", "bge-m3")
        # 初始化BGE-M3嵌入函数实例
        # bge_m3_model_path: BGE-M3模型文件路径
        # device: 指定模型运行的设备（如CPU或GPU）
        # use_fp16: 是否使用半精度浮点数格式以节省内存和提升计算速度
        self.embedding_function = BGEM3EmbeddingFunction(
            model_name=bge_m3_model_path, device=self.device, use_fp16=False
        )
        # 打印向量维度，返回一个字典，包含三个键值对，分别是：{'dense': 1024, 'colbert_vecs': 1024, 'sparse': 250002}
        # dense：1024表示稠密向量的维度，
        # colbert_vecs：1024表示ColBERT向量的维度，表示每个token被编码成的向量维度（1024），
        #    在混合检索中colbert_vecs提供了介于稠密全局表示和词汇表示之间的细粒度匹配能力，能够提升检索的准确度和相关性
        # sparse：250002表示稀疏向量的维度，稀疏向量词汇表的大小
        print(f"embedding_function: {self.embedding_function.dim}")

        # 获取稠密向量的维度
        self.dense_dim = self.embedding_function.dim['dense']
        print(f"dense_dim: {self.dense_dim}")

        # 6：初始化milvus客户端
        self.client = MilvusClient(
            uri=f"http://{self.host}:{self.port}",
            db_name=self.database_name,
        )

        # 7: 创建向量集合
        self._create_collection()
        self.logger.info(f"Milvus连接成功")

    def _create_collection(self):
        """
        创建向量集合
        思路：
         1：判断向量集合是否存在
            1.1：如果不存在，则创建向量集合
                1.1.1：定义集合字段，包含id，向量字段，文本字段
                1.1.2：定义向量索引信息
                1.1.3：创建向量集合，指定字段schema
            1.2：如果存在，则直接返回
        :return:
        """
        if not self.client.has_collection(self.collection_name):
            self.logger.info(f"向量集合 {self.collection_name} 不存在，正在创建...")
            # 创建集合的schema，禁用自动id，启动动态字段
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 添加id列。作为主键（varchar类型）
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, max_length=100, is_primary=True)
            # 添加文本字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            # 添加稠密向量字段，FLOAT_VECTOR 类型，维度由嵌入函数指定
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            # 添加稀疏向量字段，SPARSE_FLOAT_VECTOR 类型
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            # 添加父块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加父块内容字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            # 添加学科类别字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            # 添加时间戳字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            # 准备索引字段信息
            # 用于创建索引参数对象，后续添加索引时会使用到该对象
            index_params = self.client.prepare_index_params()

            # 为稠密向量字段添加IVF_FLAT索引
            index_params.add_index(
                field_name="dense_vector",  # 稠密向量字段名称
                index_name="dense_index",  # 索引名称
                index_type="IVF_FLAT",  # 倒排文件索引
                metric_type="IP",  # 内积相似度
                params={"nlist": 1024}  # 聚类中心数量
            )

            # 为稀疏向量字段添加SPARSE_INVERTED_INDEX索引
            index_params.add_index(
                field_name="sparse_vector",  # 稀疏向量字段名称
                index_name="sparse_index",  # 索引名称
                index_type="SPARSE_INVERTED_INDEX",  # 稀疏倒排索引
                metric_type="IP",  # 内积相似度
                params={"drop_ratio_build": 0.2}  # 构建时丢弃比例
            )
            # 创建向量集合
            self.client.create_collection(self.collection_name, schema=schema, index_params=index_params)
            self.logger.info(f"向量集合 {self.collection_name} 已创建...")
        else:
            self.logger.info(f"集合 {self.collection_name} 已存在")

    def add_documents(self, documents: list[Document]):
        """
        添加文档到向量集合
        :param documents: 文档列表
        :return:
        """
        # 将分块后的文档转换成向量写入到milvus集合中
        # 获取文档内容
        documents_content = [doc.page_content for doc in documents]
        # 将获取到的文档内容进行嵌入转换向量化（稠密+稀疏）
        embeddings = self.embedding_function(documents_content)
        print(f"embeddings: {embeddings}")

        # 准备存储到向量数据的集合列表
        vectors = []

        # 遍历每个文档块
        for index, doc in enumerate(documents):
            # 找到文档块的内容。生成唯一的id(md5哈希)
            content = doc.page_content.encode("utf-8") # 将文本块内容编码成utf-8格式
            id = hashlib.md5(content).hexdigest() # 计算文档块内容的md5哈希值
            print(f"稠密向量id: {id}， 稠密向量：{embeddings["dense"][index]}, 数量为:{len(embeddings["dense"][index])}")

            # 处理稀疏向量，将其转换成字典格式，并添加到向量列表中
            sparse_vector = {}

            """
                示例数据：
                    # 原始稀疏矩阵（3个文档，词汇表大小为5）
                    # 文档1：[0, 0.5, 0, 0.3, 0]
                    # 文档2：[0.2, 0, 0, 0, 0.7]
                    # 文档3：[0, 0, 0.4, 0, 0]
                    
                    # embedding["sparse"].indices = [1, 3, 0, 4, 2]非零元素列索引
                    # embedding["sparse"].data = [0.5, 0.3, 0.2, 0.7, 0.4]非零元素列索引
                    
                    # 当index=1时
                    embedding["sparse"][[index], :] # 提取第二个文档的稀疏矩阵
                    结果：只包含[0.2, 0, 0, 0, 0.7]的稀疏矩阵
            """
            sparse_matrix =  embeddings["sparse"][[index], :]
            # 获取稀疏矩阵中非零元素的列索引位置
            indices = sparse_matrix.indices
            print(f"sparse_matrix.indices: {indices}")
            # 获取稀疏矩阵中非零元素对应的数值
            value = sparse_matrix.data
            print(f"sparse_matrix.data: {value}")

            # 根据非零元素的索引和值构建稀疏向量矩阵
            for token_id, value in zip(indices, value):
                sparse_vector[token_id] = value

            self.logger.info(f"稀疏向量id: {id}， 稀疏向量：{sparse_vector}, 数量为:{len(sparse_vector)}")

            # 构建向量对象
            vectors.append(
                {
                    "id": id, # 文档块的id
                    "text": doc.page_content, # 文档块的内容
                    "dense_vector": embeddings["dense"][index], # 文档块的稠密向量
                    "sparse_vector": sparse_vector, # 文档块的稀疏向量
                    "parent_id": doc.metadata["parent_id"], # 文档块的父块id
                    "parent_content": doc.metadata["parent_content"], # 文档块的父块内容
                    "source": doc.metadata["source"],  # 学科类别
                    "timestamp": doc.metadata["timestamp"] # 文档块的时间戳
                }
            )

        # 向向量集合插入数据
        if vectors:
            self.client.upsert(collection_name=self.collection_name, data=vectors)
            self.logger.info(f"向量集合 {self.collection_name} 已添加{len(vectors)}条数据...")
        else :
            self.logger.warning(f"向量集合 {self.collection_name} 无数据...")

    def hybrid_search_with_rerank(self, query: str, top_k: int = config.RETRIEVAL_K, source_filter=None):
        """
        混合搜索并进行rerank
        :param query: 查询字符串
        :param top_k: 返回的文档数量
        :param source_filter: 来源筛选器
        :return:  rerank后的文档列表
        """
        # 将查询的文本字符串转换成向量表示（一定需要跟写入操作使用的模型保持一致）
        query_embedding = self.embedding_function([query])

        # 获取查询到的文本的稠密向量表示
        query_dense_vector = query_embedding["dense"][0]
        print(f"查询文本的稠密向量表示: {query_dense_vector}, 数量为:{len(query_dense_vector)}")

        # 定义处理查询的稀疏向量矩阵
        spare_query_vector = {}
        # 获取查询文本的稀疏向量表示
        query_sparse_vector = query_embedding["sparse"][[0], :]
        # 获取稀疏向量的非零元素索引
        query_sparse_indices = query_sparse_vector.indices
        print(f"查询文本的稀疏向量表示: {query_sparse_indices}")
        # 获取稀疏向量的非零元素值
        query_sparse_values = query_sparse_vector.data
        print(f"查询文本的稀疏向量表示: {query_sparse_values}")

        # 构建稀疏向量矩阵表示
        for token_id, value in zip(query_sparse_indices, query_sparse_values):
            spare_query_vector[token_id] = value

        # 构建数据来源过滤表达式（有）
        source_filter_expression = f'source=="{source_filter}"' if source_filter else None

        # 构建稠密向量查询请求
        dense_query = AnnSearchRequest(
            data=[query_dense_vector], # 查询的稠密向量表示
            anns_field="dense_vector", # 要查询的向量字段名(稠密)
            param={
                "metric_type": "IP", # 向量距离度量方式
                "params": {'nprobe': 10} # 索引搜索参数
            },
            limit=top_k, # 返回的文档数量
            expr=source_filter_expression # 来源过滤器
        )
        # 构建稀疏向量查询请求
        sparse_query = AnnSearchRequest(
            data=[spare_query_vector], # 查询的稀疏向量表示
            anns_field="sparse_vector", # 要查询的向量字段名(稀疏)
            param={
                "metric_type": "IP", # 向量距离度量方式
                "params": { } # 索引搜索参数
            },
            limit=top_k, # 返回的文档数量
            expr=source_filter_expression # 来源过滤器
        )

        # 创建混合权重排序器（稠密：1.0， 稀疏：0.7）
        ranker = WeightedRanker(1.0, 0.7)
        results = self.client.hybrid_search(
            collection_name=self.collection_name, # 向量集合名称
            reqs=[dense_query, sparse_query], # 稠密向量查询请求和稀疏向量查询请求
            ranker=ranker, # 混合权重排序器
            limit=top_k, # 搜索结果数量
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"] # 返回的字段
        )[0]
        # self.logger.info(f"混合搜索结果: {results}")

        # 将搜索结果（列表）数据转换成document对象(转换的目的是为了后续方便进行父块去重)
        sub_chunks = [self._doc_from_hit(hit['entity']) for hit in results]
        # self.logger.info(f"转换后的搜索结果: {sub_chunks}")

        # 获取唯一的父块（去重）
        parent_docs = self._get_unique_parent_docs(sub_chunks)
        # self.logger.info(f"唯一的父块（去重）: {parent_docs}")

        # 当有多个父块时，进行重排序
        if parent_docs and len(parent_docs) > 1:
            # 按时间戳对父块进行排序
            # 创建问题答案
            query_doc_pairs = [(query, doc.page_content) for doc in parent_docs]
            # 使用reranker模型对父文档进行重排序预测
            # 参数: parent_docs - 需要重排序的文档列表
            # 返回值: 重排序后的文档列表或相关性分数
            scores = self.reranker.predict(query_doc_pairs)
            # self.logger.info(f"rerank后的文档排序分数: {scores}")

            # 根据得分最高的文档排序，返回排序后文档列表
            # 创建分数和文档对
            score_doc_pairs = list(zip(scores, parent_docs))

            # 按照分数进行从高到低排序
            sorted_score_doc_pairs = sorted(score_doc_pairs, key=lambda x: x[0], reverse=True)
            # self.logger.info(f"rerank后的文档排序结果: {sorted_score_doc_pairs}")

            # 提取排序后的文档列表
            sorted_parent_docs = [doc for _, doc in sorted_score_doc_pairs]
            # self.logger.info(f"rerank后的文档排序结果: {sorted_parent_docs}")
            randed_parent_docs = sorted_parent_docs
        else:
            randed_parent_docs = parent_docs

        # 返回前M个结果
        return randed_parent_docs[:config.CANDIDATE_M]

    def _get_unique_parent_docs(self, sub_chunks):
        """
        获取唯一的父块（去重）
        :param sub_chunks: 搜索结果（Document）数据
        :return: 唯一的父块（去重）
        """
        # 初始化集合，用于存储已经处理的父块内容
        parent_contents = set()

        # 初始化列表，存储唯一的父块
        unique_parent_docs = []

        # 遍历所有字块
        for chunk in sub_chunks:
            # 获取字块的父块内容
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            # 检查父块内容是否为空且未重复
            if parent_content and parent_content not in parent_contents:
                # 创建新的documemt对象，包含父块内容和元数据
                unique_parent_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                # 将父块内容添加到去重集合中
                parent_contents.add(parent_content)

        # 返回去重后的父块文档列表
        return unique_parent_docs

    def _doc_from_hit(self, hit):
        """
        将搜索结果（列表）数据转换成document对象(转换的目的是为了后续方便进行父块去重)
        :param hit: 搜索结果（列表）数据
        :return: document对象
        """
        return Document(
            page_content=hit["text"], # 文档块的内容
            metadata={
                "source": hit["source"], # 文档块的来源
                "parent_id": hit["parent_id"], # 文档块的父块id
                "parent_content": hit["parent_content"], # 文档块的父块内容
                "timestamp": hit["timestamp"] # 文档块的时间戳
            }
        )

if __name__ == '__main__':
    vector_store = VectorStore()
    # 处理文档并添加到向量集合中
    # documents = process_documents(directory_path="D:\\code\\integrated_qa_system\\rag_qa\\data\\ai_data")
    # vector_store.add_documents(documents)

    vector_store.hybrid_search_with_rerank(query="线性回归应用")

