"""
需求：实现基于mysql数据库交互的工具类
实现：
    1：创建数据库连接和游标
    2：实现创建表的操作
    3：实现从csv文件读取数据写入mysql的操作
    4：实现查询问题列表的方法
    5：实现查询问题答案的方法
"""
# 导包
import pymysql
import pandas as pd
from base.config import get_config
from base.logger import get_logger

# 创建mysql数据库操作客户端的工具类
class MysqlClient(object):
    def __init__(self):
        """
        1：创建数据库连接和游标
        """
        # 获取配置信息
        self.config = get_config()
        self.logger = get_logger()
        try:
            # 创建数据库连接
            self.conn = pymysql.connect(
                host=self.config.MYSQL_HOST,
                port=self.config.MYSQL_PORT,
                user=self.config.MYSQL_USER,
                password=self.config.MYSQL_PASSWORD,
                database=self.config.MYSQL_DATABASE,
                charset="utf8"
            )

            # 创建游标，用于执行sql语句和获取查询结果
            self.cursor = self.conn.cursor()
            self.logger.info("成功连接到mysql数据库")
        except Exception as e:
            self.logger.error(f"连接mysql数据库失败,{e}")
            raise

    def create_table(self):
        """
        2：实现创建表操作
        功能：创建表
         - 执行sql语句创建数据库表
        """
        try:
            # 创建sql语句
            sql = """
                  CREATE TABLE IF NOT EXISTS jpkb (
                     id INT AUTO_INCREMENT PRIMARY KEY,
                     subject_name varchar(20),
                     question varchar(1000),
                     answer varchar(1000)
                  )
                  """
            # 执行sql语句
            self.cursor.execute(sql)
            # 提交事务
            self.conn.commit()
            self.logger.info(f"成功创建表: jpkb")
        except Exception as e:
            # 回滚事务
            self.conn.rollback()
            self.logger.error(f"创建表失败: {e}")
            raise

    def insert_data(self, csv_file):
        """
        3：实现从csv文件读取数据写入mysql的操作
        功能：从csv文件读取数据写入mysql
         - 读取csv文件
         - 插入数据
        """
        try:
            # 读取csv文件
            df = pd.read_csv(csv_file)
            # 遍历每一行数据，将数据写入到数据库中
            for _, row  in df.iterrows():
                # 学科名称
                subject_name = row["学科名称"]
                # 问题
                question = row["问题"]
                # 答案
                answer = row["答案"]
                # 构造sql插入语句，将数据写入到jpkb表中
                insert_sql = """
                    INSERT INTO jpkb (subject_name, question, answer)
                    VALUES (%s, %s, %s)
                """
                self.cursor.execute(insert_sql, (subject_name, question, answer))
            # 提交事务
            self.conn.commit()
            self.logger.info(f"成功将数据写入到数据库中")
        except Exception as e:
            # 回滚事务
            self.conn.rollback()
            self.logger.error(f"插入数据失败: {e}")
            raise

    def fetch_all_questions(self):
        """
        4：实现查询问题列表的方法
        功能：查询问题列表
         - 执行sql查询语句
         - 获取查询结果
        """
        try:
            # 执行sql查询语句
            self.cursor.execute("SELECT question FROM jpkb")
            # 获取查询结果
            questions = self.cursor.fetchall()
            # 关闭游标
            self.cursor.close()
            # 返回查询结果
            return questions
        except Exception as e:
            self.logger.error(f"查询问题列表失败: {e}")
            raise

    def fetch_answer(self, question):
        """
        5：实现查询问题答案的方法
        功能：查询问题答案
         - 执行sql查询语句
         - 获取查询结果
        """
        try:
            # 执行sql查询语句
            self.cursor.execute("SELECT answer FROM jpkb WHERE question = %s", (question,))
            # 获取查询结果
            answer = self.cursor.fetchone()
            # 获取查询结果中的答案
            if answer:
                answer = answer[0]
            # 获取查询结果中的答案
            return answer
        except Exception as e:
            self.logger.error(f"查询问题答案失败: {e}")
            raise

    def close(self):
        """
        6：实现关闭数据库连接的方法
        功能：关闭数据库连接
         - 关闭游标
         - 关闭数据库连接
        """
        try:
            # 关闭游标
            self.cursor.close()
            # 关闭数据库连接
            self.conn.close()
            self.logger.info("成功关闭数据库连接")
        except Exception as e:
            self.logger.error(f"关闭数据库连接失败: {e}")
            raise

if __name__ == '__main__':
    mysql_client = MysqlClient()
    # mysql_client.create_table()
    # mysql_client.insert_data("D:\code\integrated_qa_system\mysql_qa\data\JP学科知识问答.csv")
    # print(mysql_client.fetch_all_questions())
    print(mysql_client.fetch_answer("为什么isalnum函数会通过中文"))
