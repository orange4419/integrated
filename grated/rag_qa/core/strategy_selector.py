"""
检索策略功能，根据用户输入的问题（专业咨询）的前提下
   调用大语言模型进行策略选择
"""

# 导包
import os, sys
from langchain_core.prompts import PromptTemplate
from openai import OpenAI
from base.logger import get_logger
from base.config import get_config

# 检索策略实现类
class StrategySelector:
    def __init__(self):
        # 初始化日志和配置工具类
        self.logger = get_logger()
        self.config = get_config()

        # 初始化OpeanAI大语言模型客户端
        self.client = OpenAI(
            api_key=self.config.DASHSCOPE_API_KEY,
            base_url=self.config.DASHSCOPE_BASE_URL
        )

        # 获取策略选择提示模板
        self.strategy_prompt_template =  self._get_strategy_prompt_template()

        self.logger.info("初始化检索策略成功")

    def _get_strategy_prompt_template(self):
        """
        获取策略选择提示模板
        """
        # 定义私有方法，获取策略选择 Prompt 模板
        return PromptTemplate(
            template="""
                    你是一个智能助手，负责分析用户查询 {query}，并从以下四种检索增强策略中选择一个最适合的策略，直接返回策略名称，不需要解释过程。

                    以下是几种检索增强策略及其适用场景：

                    1.  **直接检索：**
                        * 描述：对用户查询直接进行检索，不进行任何增强处理。
                        * 适用场景：适用于查询意图明确，需要从知识库中检索**特定信息**的问题，例如：
                            * 示例：
                                * 查询：AI 学科学费是多少？
                                * 策略：直接检索
                            * 查询：JAVA的课程大纲是什么？
                                * 策略：直接检索
                    2.  **假设问题检索（HyDE）：**
                        * 描述：使用 LLM 生成一个假设的答案，然后基于假设答案进行检索。
                        * 适用场景：适用于查询较为抽象，直接检索效果不佳的问题，例如：
                            * 示例：
                                * 查询：人工智能在教育领域的应用有哪些？
                                * 策略：假设问题检索
                    3.  **子查询检索：**
                        * 描述：将复杂的用户查询拆分为多个简单的子查询，分别检索并合并结果。
                        * 适用场景：适用于查询涉及多个实体或方面，需要分别检索不同信息的问题，例如：
                            * 示例：
                                * 查询：比较 Milvus 和 Zilliz Cloud 的优缺点。
                                * 策略：子查询检索
                    4.  **回溯问题检索：**
                        * 描述：将复杂的用户查询转化为更基础、更易于检索的问题，然后进行检索。
                        * 适用场景：适用于查询较为复杂，需要简化后才能有效检索的问题，例如：
                            * 示例：
                                * 查询：我有一个包含 100 亿条记录的数据集，想把它存储到 Milvus 中进行查询。可以吗？
                                * 策略：回溯问题检索

                    根据用户查询 {query}，直接返回最适合的策略名称，例如 "直接检索"。不要输出任何分析过程或其他内容。
                    """
            ,
            input_variables=["query"],
        )

    def call_dashscope(self, prompt:str):
        """
        调用大语言模型，根据输入提示生成文本
        :param prompt: 输入提示
        :return: 大语言模型生成的文本
        """
        response = self.client.chat.completions.create(
            model=self.config.LLM_MODEL,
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

    def select_strategy(self, query:str):
        """
        根据用户查询选择最适合的检索策略
        :param query: 用户查询
        :return: 最适合的检索策略名称
        """
        # 格式化策略选择提示模板
        result = self.call_dashscope(self.strategy_prompt_template.format(query=query))
        self.logger.info(f"用户查询 {query} 最适合的检索策略为：{result}")
        return result

if __name__ == '__main__':
    strategy_selector = StrategySelector()
    # result = strategy_selector.select_strategy("我有一个包含100亿条记录的数据集，想把它存储到Milvus数据中查询，可以吗?")
    # result = strategy_selector.select_strategy("人工智能在教育领域的应用有哪些?")

    result = strategy_selector.call_dashscope("""
        你是一个智能助手，帮助用户回答问题。  
            如果提供了上下文，请基于上下文回答；如果没有上下文，请直接根据你的知识回答。  
            如果答案来源于检索到的文档，请在回答中说明。

            上下文:   
            问题: 2025年12月12日上海天气怎么样?  

            如果无法回答，请回复：“信息不足，无法回答，请联系人工客服，电话：12345678。”  
            回答:  
    """)
    print(result)
