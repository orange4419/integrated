"""
需求：融合mysql_qa和rag_qa的整体流程

新增功能：
    1：用户提问问题的时候，需要将历史对话信息作为上下文，一起发送给DashScope API。
        思路：
          1.1: 需要有一个地方存储历史对话信息。（使用mysql实现，最多存储最近五轮对话记录，长记忆存储）
          1.2：在每次用户提问后，将用户问题和助手回答添加到历史对话中。
          1.3：每次开启一个新的会话时，需要清空历史对话信息。
    2：流式输出答案
"""

# 导入mysql系统组件，用于数据库操作和搜索
from mysql_qa.db.mysql_client import MysqlClient
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search
# 导入rag系统组件，用于生成答案
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.new_rag_system import RAGSystem
# 导入配置文件和日志操作组件
from base.config import get_config
from base.logger import get_logger
# 导入OpenAI客户端，用于调用DashScope API
from openai import OpenAI
# 导入时间库，用来记录处理时间
import time
import uuid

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
        
        # 初始化日志组件，用于记录系统运行信息，用于记录系统运行信息
        self.logger = logger
        self.config = config
        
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

        # 初始化对话历史表
        self.init_conversation_table()

        logger.info("初始化集成问答系统成功")


    # 在mysql中创建一个对话表，用于保存用户和助手的会话信息，添加索引优化查询效率
    def init_conversation_table(self):
        try:
            """
            初始化对话表
            """
            self.mysql_client.cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversation (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    session_id VARCHAR(255),
                    question TEXT,
                    answer TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_session_id (session_id)
                )
            """)

            # 提交数据库事务
            self.mysql_client.conn.commit()
            logger.info("成功创建表: conversation")
        except Exception as e:
            # 如果创建表失败，记录错误日志
            logger.error(f"创建表失败: {e}")
            # 抛出异常，结束程序
            raise e

    # 根据session_id获取对话信息(获取最近5条对话)
    def _fetch_question_answer(self, session_id:str):
        """
        根据session_id获取对话信息
        :param session_id
        :return: 对话信息列表，每个元素为一个元组 (question, answer)
        """
        try:
            # 执行SQL查询，根据session_id获取对话信息
            self.mysql_client.cursor.execute("""
                SELECT question, answer FROM conversation WHERE session_id = %s ORDER BY timestamp desc limit %s
            """, (session_id, 5))

            # 获取查询结果
            results = self.mysql_client.cursor.fetchall()
            # 将获取到的对话历史记录转换成字典列表格式
            conversation_history = [{"question": q, "answer": a} for q, a in results]
            logger.info(f"获取最近5条对话信息成功，session_id: {session_id}，结果：{conversation_history}")
            return conversation_history
        except Exception as e:
            # 如果查询失败，记录错误日志
            logger.error(f"根据session_id查询对话信息失败: {e}")
            # 抛出异常，结束程序
            raise e

    def update_session_history(self, session_id:str, question:str, answer:str):
        """
        更新会话历史记录
        :param session_id: 会话ID
        :param question: 用户输入的问题
        :param answer: 模型生成的答案
        :return: None
        """
        try:
            print(f"session_id:{session_id}, question:{question}, answer:{answer}")
            # 执行SQL插入操作，将对话记录插入到数据库中
            self.mysql_client.cursor.execute("""
                INSERT INTO conversation (session_id, question, answer) VALUES (%s, %s, %s)
            """, (session_id, question, answer))

            # 删除超过五轮的对话记录
            self.mysql_client.cursor.execute("""
                DELETE FROM conversation WHERE session_id = %s AND id NOT IN (
                    SELECT id FROM (
                        SELECT id FROM conversation WHERE session_id = %s ORDER BY timestamp DESC LIMIT 5
                    ) AS sub
                )
            """, (session_id, session_id))

            # 提交数据库事务
            self.mysql_client.conn.commit()
            logger.info(f"成功插入对话记录，session_id: {session_id}，问题: {question}，答案: {answer}")
        except Exception as e:
            # 如果插入失败，记录错误日志
            logger.error(f"插入对话记录失败: {e}")
            # 抛出异常，结束程序
            raise e

    def get_session_history(self, session_id):
        # 调用_fetch_recent_history函数获取对话历史
        history = self._fetch_question_answer(session_id)
        return history
    
    def clear_session_history(self, session_id: str) -> bool:
        """清除指定会话历史"""
        try:
            # 删除指定 session_id 的所有对话记录
            self.mysql_client.cursor.execute("""
                DELETE FROM conversation
                WHERE session_id = %s
            """, (session_id,))
            # 提交事务
            self.mysql_client.conn.commit()
            # 记录清除成功的日志
            logger.info(f"会话 {session_id} 历史已清除")
            # 返回 True 表示成功
            return True
        except Exception as e:
            # 记录清除失败的错误日志
            logger.error(f"清除会话历史失败: {e}")
            # 回滚事务
            self.mysql_client.conn.rollback()
            # 返回 False 表示失败
            return False

    def call_dashscope(self, prompt:str):
        """
        调用大语言模型，根据输入提示生成文本
        :param prompt: 输入提示
        :return: 大语言模型生成的文本
        """
        try:
            response = self.openai_client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5, # 温度参数，控制生成文本的随机性，0.5是一个常用值
                timeout=30, # 请求超时时间，单位为秒
                stream=True # 是否启用流式返回，默认为False
            )

            # 遍历流式输出的每个chunk
            for chunk in response:
                # print(chunk)
                # 从chunk中提取生成的文本
                if chunk.choices and chunk.choices[0].delta.content:
                    # 获取当前chunk的内容
                    content = chunk.choices[0].delta.content
                    # 逐token返回，供前端实时展示
                    yield content
        except Exception as e:
            logger.error(f"大语言模型调用失败，错误信息为 {e}")

    def query(self, query:str, source_filter:str=None, session_id:str=None):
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
        logger.info(f"会话ID: {session_id}")
        # 记录查询时间到日志
        logger.info(f"查询处理开始时间：{start_time}，查询内容：{query}，来源过滤：{source_filter}")

        # 1：执行BM25搜索，获取相关答案信息
        answer, need_rag = self.bm25_search.search(query, threshold=0.85)
        if answer:
            # 2：如果查询到相关答案，输出答案内容
            logger.info(f"查询到相关答案，答案内容：{answer}")
            if session_id:
                # 更新会话历史记录
                self.update_session_history(session_id, query, answer)
            # 计算结束时间
            processing_time = time.time() - start_time
            logger.info(f"查询处理耗时：{processing_time:.2f}秒，查询内容：{query}，来源过滤：{source_filter}，查询到相关答案")
            # return answer
            yield answer, True
        elif need_rag:
            logger.info("未查询到相关答案，使用rag系统生成答案")

            # 获取最近5条对话信息
            conversation_history = self._fetch_question_answer(session_id) if session_id else []

            # 3：如果未查询到相关答案，使用rag系统生成答案
            # answer = self.rag_system.generate_answer(query, source_filter, conversation_history)
            # 初始化收集完整答案的字符串，用来存储完整答案
            collected_answer = ""
            for token in self.rag_system.generate_answer(query, source_filter, conversation_history):
                # 累加生成的每个token到完整答案字符串
                collected_answer += token
                # 实时返回当前生成的答案，标记为不完整
                yield token, False

            if session_id:
                # 4：更新会话历史记录
                self.update_session_history(session_id, query, answer)

            # 计算结束时间
            processing_time = time.time() - start_time
            logger.info(f"查询处理耗时：{processing_time:.2f}秒，查询内容：{query}，来源过滤：{source_filter}，使用rag系统生成答案")
            # return answer
            yield "", True
        else:
            logger.info("未查询到相关答案，也未使用rag系统生成答案")
            # return "未查询到相关答案，也未使用rag系统生成答案"
            yield "未查询到相关答案，也未使用rag系统生成答案", True

def main():
    # 定义主函数，提供命令行交互界面
    qa_system = IntegratedQASystem()  # 初始化问答系统
    # qa_system.update_session_history("6321b49b-d4ef-4bc2-b598-b7b4f1639d03", "关联子查询的执行顺序是什么", "关联子查询的执行顺序是先执行子查询，再执行主查询。")
    # exit(0)
    # 创建会话ID
    session_id = uuid.uuid4()
    logger.info(f"创建会话ID: {session_id}")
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
            # # 执行查询，获取答案
            # answer = qa_system.query(query, source_filter, session_id)
            # # 打印答案
            # print(f"\n答案: {answer}")
            # 初始化最终答案的字符串
            answer = ""
            # 迭代query方法的生成器
            for token, is_complete in qa_system.query(query, source_filter, session_id):
                if token:
                    # 当token非空时打印 token
                    # 打印token到标准输出，不换行并立即刷新输出缓冲区
                    # 参数token：要打印的内容
                    # 参数end：打印结束后的分隔符，默认为换行符
                    # 参数flush：是否立即刷新输出缓冲区，默认为False
                    print(token, end="", flush=True)
                    # 累加答案
                    answer+=token
                if is_complete:
                    # 当is_complete为True时，打印换行符
                    print()
                    logger.info(f"会话ID: {session_id}，查询结束，最终答案内容：{answer}")
                    # 退出循环
                    break
    except Exception as e:
        # 记录系统错误日志
        logger.error(f"系统错误: {e}")
        # 打印错误信息
        print(f"发生错误: {e}")
    # finally:
        # 无论是否发生错误，关闭 MySQL 连接
        # qa_system.mysql_client.close()

if __name__ == '__main__':
    main()
