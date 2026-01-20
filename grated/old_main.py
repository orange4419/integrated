"""
需求：融合mysql_qa和rag_qa的整体流程

"""

# 导入mysql系统组件，用于数据库操作和搜索
from mysql_qa.db.mysql_client import MysqlClient
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search
# 导入rag系统组件，用于生成答案
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
# 导入配置文件和日志操作组件
from base.config import get_config
from base.logger import get_logger
# 导入OpenAI客户端，用于调用DashScope API
from openai import OpenAI
# 导入时间库，用来记录处理时间
import time

# 初始化配置文件和日志操作组件
logger = get_logger()
config = get_config()

class IntegratedQASystem:
    """
    集成问答系统类，整合mysql_qa和rag_qa的功能
    """
    def __init__(self):
        # 初始化mysql客户端，用于数据库操作
        self.mysql_client = MysqlClient()

        # 初始化redis客户端，用于缓存操作
        self.redis_client = RedisClient()

        # 初始化bm25搜索，结合mysql和redis实现mysql_qa的搜索功能
        self.bm25_search = BM25Search(self.mysql_client, self.redis_client)

        try:
            # 初始化openapi客户端，连接DashScope API
            self.openai_client = OpenAI(
                api_key=config.DASHSCOPE_API_KEY,
                base_url=config.DASHSCOPE_BASE_URL
            )
        except Exception as e:
            # 如果连接失败，记录错误日志
            logger.error(f"DashScope API 连接失败: {e}")
            # 抛出异常，结束程序
            raise e

        # 初始化向量数据库，用于rag_qa的答案生成
        self.vector_store = VectorStore()

        # 初始化rag系统，用于生成答案
        self.rag_system = RAGSystem(self.vector_store, self.call_dashscope)

        logger.info("初始化集成问答系统成功")

    def call_dashscope(self, prompt:str):
        """
        调用大语言模型，根据输入提示生成文本
        :param prompt: 输入提示
        :return: 大语言模型生成的文本
        """
        response = self.openai_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": "你是一个有用的助手。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
        )

        # 从模型响应中提取生成的文本
        genrated_text = response.choices[0].message.content
        print(genrated_text)
        return genrated_text

    def query(self, query:str, source_filter:str=None):
        """
        根据用户输入的问题和来源（学科名字），查询答案
        1：执行BM25搜索，获取相关答案信息
        2：如果查询到相关答案，输出答案内容
        3：如果未查询到相关答案，使用rag系统生成答案
        :param query: 用户输入的问题
        :param source_filter: 用户输入的来源（学科名字）
        :return: 答案内容
        """
        # 记录查询开始时间
        start_time = time.time()

        # 记录查询时间到日志
        logger.info(f"查询处理开始时间：{start_time}，查询内容：{query}，来源过滤：{source_filter}")

        # 1：执行BM25搜索，获取相关答案信息
        answer, need_rag = self.bm25_search.search(query, threshold=0.85)
        if answer:
            # 2：如果查询到相关答案，输出答案内容
            # 计算结束时间
            processing_time = time.time() - start_time
            logger.info(f"查询处理耗时：{processing_time:.2f}秒，查询内容：{query}，来源过滤：{source_filter}，查询到相关答案")
            return answer
        elif need_rag:
            logger.info("未查询到相关答案，使用rag系统生成答案")
            # 3：如果未查询到相关答案，使用rag系统生成答案
            answer = self.rag_system.generate_answer(query, source_filter)
            # 计算结束时间
            processing_time = time.time() - start_time
            logger.info(f"查询处理耗时：{processing_time:.2f}秒，查询内容：{query}，来源过滤：{source_filter}，使用rag系统生成答案")
            return answer
        else:
            logger.info("未查询到相关答案，也未使用rag系统生成答案")
            return "未查询到相关答案，也未使用rag系统生成答案"

def main():
    # 定义主函数，提供命令行交互界面
    qa_system = IntegratedQASystem()  # 初始化问答系统
    try:
        # 打印欢迎信息
        print("\n欢迎使用集成问答系统！")
        # 打印支持的学科类别
        print(f"支持的来源: {config.VALID_SOURCES}")
        # 提示用户输入查询或退出
        print("输入查询进行问答，输入 'exit' 退出。")
        while True:
            # 获取用户输入的查询
            query = input("\n输入查询: ").strip()
            if query.lower() == "exit":
                # 如果用户输入 exit，记录退出日志
                logger.info("退出系统")
                # 打印退出信息
                print("再见！")
                # 退出循环
                break
            # 获取用户输入的学科过滤
            source_filter = input(f"输入来源过滤 ({'/'.join(config.VALID_SOURCES)}) (按 Enter 跳过): ").strip()
            if source_filter and source_filter not in config.VALID_SOURCES:
                # 如果学科过滤无效，记录警告日志
                logger.warning(f"无效来源 '{source_filter}'，忽略过滤")
                # 打印无效信息，忽略过滤
                print(f"无效来源 '{source_filter}'，继续无过滤。")
                source_filter = None
            # 执行查询，获取答案
            answer = qa_system.query(query, source_filter)
            # 打印答案
            print(f"\n答案: {answer}")
    except Exception as e:
        # 记录系统错误日志
        logger.error(f"系统错误: {e}")
        # 打印错误信息
        print(f"发生错误: {e}")
    finally:
        # 无论是否发生错误，关闭 MySQL 连接
        qa_system.mysql_client.close()

if __name__ == '__main__':
    main()
