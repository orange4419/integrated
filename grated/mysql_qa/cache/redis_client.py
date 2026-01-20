from urllib.parse import quote, unquote

import redis
import json

from redis import RedisError

from base.config import get_config
from base.logger import get_logger

class RedisClient(object):
    """
    Redis的客户端类，用于链接和操作redis数据库的读写操作
    """
    def __init__(self):
        """
        1：初始化redis客户端链接对象
        """
        self.config = get_config()
        self.logger = get_logger()
        # 测试连接
        try:
            # 初始化Redis客户端链接对象
            self.redis_client = redis.StrictRedis(
                host=self.config.REDIS_HOST,
                port=self.config.REDIS_PORT,
                password=self.config.REDIS_PASSWORD,
                db=self.config.REDIS_DB,
                encoding='utf-8',
                charset='utf-8',
                decode_responses=True  # 自动将字节转换为字符串
            )
            self.logger.info("成功连接到Redis数据库")
        except RedisError as e:
            self.logger.error(f"连接Redis数据库失败,{e}")
            raise

    def set_data(self, key, value):
        """
        2：实现写入数据的通用方法（添加或者覆盖）
        :param key: 数据的键
        :param value: 数据的值
        :return: None
        """
        try:
            # 将数据写入到redis数据库中，如果键已存在，则覆盖旧值，否则添加新键值对
            self.redis_client.set(key, json.dumps(value))
            self.logger.info(f"成功写入数据到Redis: key={key}, value={value}")
        except RedisError as e:
            self.logger.error(f"写入数据到Redis失败: {e}")
            raise

    def get_data(self, key):
        """
        3：实现读取数据的通用方法（根据键获取值）
        :param key: 数据的键
        :return: 数据的值（如果键不存在，则返回None）
        """
        try:
            # 从redis数据库中根据键获取对应的值
            value = self.redis_client.get(key)
            return json.loads(value) if value else None
        except RedisError as e:
            self.logger.error(f"从Redis读取数据失败: {e}")
            raise

    def get_answer(self, question):
        """
        4：实现获取答案的方法
        :param question: 用户输入的问题
        :return: 获取到的答案（如果问题不存在，则返回None）
        """
        # 获取问题对应的答案
        answer = self.redis_client.get(self.safe_key(question))
        if answer:
            self.logger.info(f"成功获取答案: {answer}")
            return answer
        else:
            self.logger.warning(f"无法获取答案，请检查问题: {question}")
            return None

    def set_answer(self, key, value, expire_time=None):
        """
        2：实现写入数据的通用方法（添加或者覆盖）
        :param key: 数据的键
        :param value: 数据的值
        :param expire: 过期时间（单位：秒），如果为None则永不过期
        :return: None
        """
        try:
            # 将数据写入到redis数据库中，如果键已存在，则覆盖旧值，否则添加新键值对
            if expire_time:
                self.redis_client.setex(self.safe_key(key), expire_time, value)
                self.logger.info(f"成功写入数据到Redis: key={key}, value={value}, expire_time={expire_time}")
            else:
                self.redis_client.set(self.safe_key(key), value)
                self.logger.info(f"成功写入数据到Redis: key={key}, value={value}")
        except RedisError as e:
            self.logger.error(f"写入数据到Redis失败: {e}")
            raise

    def safe_key(self,key):
        """将key中的特殊字符编码"""
        return quote(key, safe='')  # 编码所有特殊字符

    def decode_key(self, encoded_key):
        """解码key"""
        return unquote(encoded_key)
