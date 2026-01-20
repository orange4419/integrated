"""
将整个mysql_qa的逻辑进行封装，包括数据库连接、缓存操作、搜索引擎等。
"""
# 0: 导入日志模块
import time

from base.logger import get_logger
from db.mysql_client import MysqlClient
from cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search

logger = get_logger()

# 定义Mysql_qa的 主类
class MysqlQASystem(object):
    """
    Mysql_qa系统类
    """
    def __init__(self):
        """
        初始化Mysql_qa系统
        """
        # 1: 初始化数据库连接
        self.mysql_client = MysqlClient()
        # 2: 初始化缓存连接
        self.redis_client = RedisClient()
        # 3: 初始化搜索引擎
        self.bm25_search = BM25Search()
        # 4: 创建日志记录器
        self.logger = logger

    def query(self, query):
        """
        查询接口
        :param query: 用户输入的查询语句
        :return: 最匹配的答案
        """
        # 定义查询入口请求的开始时间
        start_time = time.time()

        # 记录查询开始时间信息
        self.logger.info("查询开始，查询语句：{}".format(query))

        # 执行bm25搜索
        answer, is_rag_qa = self.bm25_search.search(query)
        if answer:
            # 缓存中存在答案，则直接返回答案
            self.logger.info("Mysql返回的答案，查询语句：{}，最匹配答案：{}".format(query, answer))
        else:
            self.logger.info("没有在Mysql中找到答案，查询语句：{}".format(query))
            answer = "Mysql没有答案"

        end_time = time.time()
        # 记录查询结束时间信息
        self.logger.info("查询结束，查询语句：{}，耗时：{}秒".format(query, end_time - start_time))
        return answer

def main():
    # 初始化 MySQL 系统
    mysql_system = MysqlQASystem()
    try:
        # 打印欢迎信息
        print("\n欢迎使用 MySQL 问答系统！")
        print("输入查询进行问答，输入 'exit' 退出。")
        while True:
            # 获取用户输入
            query = input("\n输入查询: ").strip()
            if query.lower() == "exit":
                # 记录退出日志
                logger.info("退出 MySQL 系统")
                # 打印退出信息
                print("再见！")
                break
            # 执行查询
            answer = mysql_system.query(query)
            # 打印答案
            print(f"\n答案: {answer}")
    except Exception as e:
        # 记录系统错误
        logger.error(f"系统错误: {e}")
        # 打印错误信息
        print(f"发生错误: {e}")
    finally:
        # 关闭 MySQL 连接
        mysql_system.mysql_client.close()

if __name__ == "__main__":
    # 运行主程序
    main()
