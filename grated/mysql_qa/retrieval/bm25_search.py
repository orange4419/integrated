"""
实现一个bm25检索器的工具类，用于对文本进行检索，以供后续mysql_qa使用
思路：
    1: 加载，数据准备部分，基于mysql、redis中的数据，以及bm25算法类，完成数据的加载和算法的初始化
      1.1: 判断redis中是否有数据（问题列表）
      1.2：如果没有数据，则从mysql中查询问题列表，并将其写入redis中
      1.3：如果有数据，则直接从redis中读取问题列表
      1.4：将问题列表中的每个问题进行分词操作
      1.5：使用分词后的问题列表初始化bm25算法类
    2：实现搜索方法，基于bm25算法，返回最匹配的答案
      2.1：根据用户的query查询redis中的答案
      2.2：如果有匹配到的问题，直接返回redis中存储的答案（完整匹配）
      2.3：如果没有匹配到问题，则对用户的查询进行分词操作
      2.4：使用bm25算法，计算查询与每个问题的相似度得分
      2.5: 基于softmax归一化，将得分转换成概率分布
      2.6：判断概率最高的问题得分是否大于0.85
        2.6.1：如果大于0.85
            2.6.1.1: 根据相似度最高的问题再次查找redis中对应的答案
            2.6.1.2: 如果匹配到了数据，则返回答案
            2.6.1.3: 如果redis中没有对应的答案，则从mysql中查询，并将其写入redis中
            2.6.1.4：将查询到的数据写入到redis中
        2.6.2：如果概率最高的问题得分小于0.85，则返回空字符串-》执行rag_qa流程
"""
# 0：导入日志模块
import jieba
from rank_bm25 import BM25L
from tensorflow.lite.python.schema_py_generated import np

from base.config import get_config
from base.logger import get_logger
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MysqlClient

# 1：配置日志记录器
logger = get_logger()

class BM25Search:
    """
    BM25搜索引擎类

    该类使用jieba进行中文分词，利用BM25算法实现文档检索功能
    """
    def __init__(self, mysql_client: MysqlClient = None, redis_client: RedisClient = None):

        # 初始化日志和配置信息
        self.config = get_config()
        self.logger = get_logger()

        # 初始化redis客户端和mysql客户端
        self.redis_client = redis_client if redis_client else RedisClient()
        self.mysql_client = mysql_client if mysql_client else MysqlClient()

        # 初始化bm25算法
        self.bm25 = None

        # 初始化原始问题列表
        self.original_questions = None

        # 1: 加载，数据准备部分，基于mysql、redis中的数据，以及bm25算法类，完成数据的加载和算法的初始化
        self.load_data()
        logger.info("初始化BM25搜索引擎成功")

    def load_data(self):
        # 定义所有问题列表的redis的key
        question_key = "qa_original_question_list"
        tokenized_key = "qa_tokenized_question_list"

        # 1.1: 判断redis中是否有数据（问题列表）
        self.original_questions = self.redis_client.get_data(question_key)
        self.tokenized_questions = self.redis_client.get_data(tokenized_key)

        # 1.2：如果没有数据，则从mysql中查询问题列表，并将其写入redis中
        if not self.original_questions or not self.tokenized_questions:
            self.logger.info("redis中没有问题列表数据，开始从mysql中加载数据...")
            all_questions = self.mysql_client.fetch_all_questions()
            # 对获取到的mysql的问题列表进行分词操作
            questions = [question[0] for question in all_questions]
            print(questions)
            # 存储的是没有分词的原始问题列表
            self.original_questions = questions
            self.tokenized_questions = [jieba.lcut(question) for question in questions]
            # 将原始问题列表写入到redis中
            self.redis_client.set_data(question_key, self.original_questions)
            # 将分词后的问题列表写入redis中
            self.redis_client.set_data(tokenized_key, self.tokenized_questions)

        # 1.3：如果有数据，则直接从redis中读取问题列表
        # 1.4：将问题列表中的每个问题进行分词操作
        # 1.5：使用分词后的问题列表初始化bm25算法类
        self.bm25 = BM25L(self.tokenized_questions)

    def softmax(self, scores):
        """
        对得分进行softmax归一化处理
        :param scores: 待处理的得分列表
        :return: 归一化后的得分列表
        """
        # 计算得分的指数
        exp_scores = np.exp(scores - np.max(scores))
        # 计算得分的概率分布
        prob_dist = exp_scores / np.sum(exp_scores)
        # 返回归一化后的得分列表
        return prob_dist

    def search(self, query, threshold=0.85):
        """
        对查询语句进行检索

        :param query: 用户输入的查询语句
        :return: 最相关的文档内容和得分
        """
        # 检查用户输入是否为空
        if not query.strip():
            logger.warning("用户输入为空，请重新输入...")
            return None, False

        # 2.1：根据用户的query查询redis中的答案
        cache_answer = self.redis_client.get_answer(query)

        # 2.2：如果有匹配到的问题，直接返回redis中存储的答案（完整匹配）
        if cache_answer:
            self.logger.info("已经在缓存中找到答案，查询语句：{}，最匹配答案：{}".format(query, cache_answer))
            return cache_answer, False

        # 2.3：如果没有匹配到问题，则对用户的查询进行分词操作
        query_tokens = jieba.lcut(query)

        # 2.4：使用bm25算法，计算查询与每个问题的相似度得分
        scores = self.bm25.get_scores(query_tokens)

        # 2.5: 基于softmax归一化，将得分转换成概率分布
        softmax_scores = self.softmax(scores)

        # 找到得分最高的索引和对应的分数
        max_index = np.argmax(softmax_scores)
        max_score = softmax_scores[max_index]
        print(max_index, max_score)
        # 2.6：判断概率最高的问题得分是否大于0.85
        if max_score > threshold:
            #   2.6.1：如果大于0.85
            #     2.6.1.1: 根据相似度最高的问题再次查找redis中对应的答案
            # 得到与原始问题最匹配的其他的问题
            other_question = self.original_questions[max_index]
            cache_answer = self.redis_client.get_answer(other_question)
            # print(cache_answer)
            #     2.6.1.2: 如果匹配到了数据，则返回答案
            if cache_answer:
                self.logger.info("已经在缓存中找到答案，查询语句：{}，最匹配答案：{}".format(other_question, cache_answer))
                return cache_answer, False
            else:
                self.logger.info("没有在缓存中找到答案，查询语句：{}".format(other_question))
                # 2.6.1.3: 如果redis中没有对应的答案，则从mysql中查询，并将其写入redis中
                cache_answer = self.mysql_client.fetch_answer(other_question)
                self.redis_client.set_answer(other_question, cache_answer)
                return cache_answer, False

        #   2.6.2：如果概率最高的问题得分小于0.85，则返回空字符串-》执行rag_qa流程
        self.logger.info("概率最高的问题得分小于0.85，查询语句：{}".format(query))
        return None, True

if __name__ == '__main__':
    bm25_search = BM25Search()
    bm25_search.search("windows如何安装redis?")