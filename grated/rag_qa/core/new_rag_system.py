"""
rag_system定义了RAGSystem类，整合了系统的各个模块，完成从查询输入到答案生成的完整流程
通过查询分类选择处理路径，利用检索策略优化文档检索，并结合上下文生成最终答案

功能概述：
    1：分类决策，通过大语言模型区分通用知识还是专业领域的问题
    2：上下文构建，动态构建整合相关文档片段，构建上下文信息
    3：智能查询处理，根据查询内容自动的选择检索策略（直接检索、子查询、回溯问题等）
    4：答案生成，检索向量或者大模型返回给用户内容进行润色
实现思路：
    1：初始化配置，集成向量数据库，语言模型，查询分类器和策略选择器
    2：多策略检索，实现四种检索策略（直接检索、子查询、回溯问题、混合策略）的具体逻辑
    3：查询分类，预判问题类型决定处理流程
    4：上下文构建，文档去重，筛选和格式化
    5：答案生成，利用上下文和查询结果生成最终答案
"""
# 导包
import time

from openai import OpenAI

from base.config import get_config
from base.logger import get_logger
from rag_qa.core.query_classifier import QueryClassifier # 导入查询分类器
from rag_qa.core.vector_store import VectorStore # 导入向量数据库
from rag_qa.core.strategy_selector import StrategySelector # 导入策略选择器
from rag_qa.core.prompts import RAGPrompts # 导入RAG系统提示模板

config = get_config()
logger = get_logger()

class RAGSystem:
    def __init__(self, vector_store:VectorStore, llm):
        # 初始化日志和配置工具类
        self.logger = logger
        self.config = config

        # 初始化向量数据
        self.vector_store = vector_store

        # 初始化语言模型
        self.llm = llm

        # 初始化提示词模板
        self.prompts = RAGPrompts.rag_prompt()

        # 初始化查询分类器
        self.query_classifier = QueryClassifier()

        # 初始化策略选择器
        self.strategy_selector = StrategySelector()

    def generate_answer(self, query:str, source_filter:str = None, conversation_history:list = None):
        """
        端对端处理用户查询请求并生成答案
        实现思路：
            1：使用用户意图识别模型判断查询问题的类型（通用知识或专业领域）
            2：通用知识，直接调用LLM生成答案
            3：专业领域，根据查询类型选择合适的检索策略（直接检索、子查询、回溯问题、混合策略）
                3.1：根据查询内容自动选择检索策略（直接检索、子查询、回溯问题、混合策略）
                3.2：利用检索策略优化文档检索，整合相关文档
                3.3：构建上下文信息，包含查询，文档和历史消息
                3.4：调用LLM生成专业咨询答案
        :param query: 用户输入的查询问题
        :param source_filter: 可选参数，用于筛选特定来源的文档
        :return: 生成的答案字符串
        """

        # 记录查询开始时间（为了后续更好的优化，将每次查询的消耗时间记录下来作为优化参考）
        start_time = time.time()
        self.logger.info(f"用户查询 {query} 开始，源筛选器为 {source_filter}")

        # 验证对话历史
        if conversation_history is not None and not isinstance(conversation_history, list):
            self.logger.warning(f"对话历史参数错误，请传入列表类型参数，当前传入参数为 {conversation_history}")
            conversation_history = []
        elif conversation_history:
            conversation_history = conversation_history[-5 :] # 获取最近5条对话

        # 构造历史的上下文字符串
        history_context = ''
        if conversation_history:
            history_context = "\n".join([f"Q：{message['question']}\n A: {message['answer']}" for message in conversation_history])
            self.logger.info(f"用户查询对话历史为：{history_context}")

        # 1：使用用户意图识别模型判断查询问题的类型（通用知识或专业领域）
        query_type = self.query_classifier.predict_query(query)
        self.logger.info(f"用户查询 {query} 类型为 {query_type}")

        # 2：通用知识，直接调用LLM生成答案
        if query_type == "通用知识":
            self.logger.info(f"用户查询 {query} 为通用知识，直接调用LLM生成答案")
            # 格式化提示词模版
            prompt_input = self.prompts.format(
                context="",
                question=query,
                history=history_context,
                phone=self.config.CUSTOMER_SERVICE_PHONE
            )
            self.logger.info(f"用户查询 {query} 通用知识提示词为: {prompt_input}")
            try:
                # 调用LLM生成答案
                # answer = self.llm(prompt_input)
                # self.logger.info(f"用户查询 {query} 通用知识答案为 {answer}")
                # 遍历LLM模型生成的token序列并逐个返回
                # 通过调用self.llm(prompt_input)获取模型响应的token迭代器
                # 将每个token依次yield返回给调用者
                for token in self.llm(prompt_input):
                    yield token

            except Exception as e:
                self.logger.error(f"用户查询 {query} 通用知识答案生成失败，错误信息为 {e}")
                yield f"抱歉，我无法回答您的问题，请联系人工客服，电话：{self.config.CUSTOMER_SERVICE_PHONE}"

            # 记录查询结束时间
            end_time = time.time()
            self.logger.info(f"用户查询 {query} 通用知识答案生成耗时 {end_time - start_time} 秒")
        else:
            # 3：专业领域，根据查询类型选择合适的检索策略（直接检索、子查询、回溯问题、混合策略）
            self.logger.info(f"用户查询 {query} 为专业知识，根据查询类型选择合适的检索策略")

            # 3.1：根据查询内容自动选择检索策略（直接检索、子查询、回溯问题、混合策略）
            strategy = self.strategy_selector.select_strategy(query)
            self.logger.info(f"选择检索策略：{strategy}, 查询内容：{query}")

            # 3.2：利用检索策略优化文档检索，整合相关文档
            context_chunks = self.retrieve_and_merge(query, source_filter=source_filter, strategy=strategy)

            # 判断是否检索到相关文档（如果有则整合上下文）
            if context_chunks:
                # 获取到多个文档块的内容，
                context = "\n\n".join([doc.page_content for doc in context_chunks])
                self.logger.info(f"检索到{len(context_chunks)}个文档块，整合上下文：{context}")
            else:
                context = ""
                self.logger.info(f"未检索到相关文档，上下文为空")

            # 3.3：构建上下文信息，包含查询，文档和历史消息
            prompt_input = self.prompts.format(
                context=context,
                question=query,
                history=history_context,
                phone=self.config.CUSTOMER_SERVICE_PHONE
            )
            self.logger.info(f"最终的提示词信息为：{prompt_input}")

            # 3.4：调用LLM生成专业咨询答案
            try:
                # 调用LLM生成答案
                # answer = self.llm(prompt_input)
                # self.logger.info(f"用户查询 {query} 专业知识答案为 {answer}")
                for token in self.llm(prompt_input):
                    yield token
            except Exception as e:
                self.logger.error(f"用户查询 {query} 专业知识答案生成失败，错误信息为 {e}")
                yield f"抱歉，我无法回答您的问题，请联系人工客服：{self.config.CUSTOMER_SERVICE_PHONE}"

            # 记录查询结束时间
            end_time = time.time()
            self.logger.info(f"用户查询 {query} 专业知识答案生成耗时 {end_time - start_time} 秒")

    def retrieve_and_merge(self, query, source_filter:str = None, strategy: str = None):
        """
        动态选择检索策略并整合结果
        实现思路：
            1：未指定策略时通过策略选择器决策
            2：根据策略选择器路由到指定检索策略方法
            3：限制最终上下文文档数量，避免超过模型最大上下文长度限制
        :param source_filter:
        :param strategy:
        :return:
        """

        #  1：未指定策略时通过策略选择器决策
        if not strategy:
            strategy = self.strategy_selector.select_strategy(query)
            self.logger.info(f"未指定策略，根据查询{query}选择的策略是：{strategy}")

        # 2：根据策略选择器路由到指定检索策略方法
        if strategy=="假设问题检索":
            ranked_sub_chunks = self._retrieve_with_hyde(query, source_filter)
        elif strategy == "子查询检索":
            ranked_sub_chunks = self._retrieve_with_subquery(query, source_filter)
        elif strategy == "回溯问题检索":
            ranked_sub_chunks = self._retrieve_with_backtrace(query, source_filter)
        else:
            self.logger.info(f"使用直接查询策略，查询：{query}")
            # 直接从milvus数据库中使用混合检索+重排策略返回文档检索结果
            ranked_sub_chunks = self.vector_store.hybrid_search_with_rerank(
                query=query,
                source_filter=source_filter,
                top_k=self.config.RETRIEVAL_K
            )

        self.logger.info(f"策略：{strategy}，查询：{query}，检索到 {len(ranked_sub_chunks)} 个候选文档")
        final_context_chunks = ranked_sub_chunks[: self.config.CANDIDATE_M]
        self.logger.info(f"最终策略：{strategy}，查询：{query}，最终检索到 {len(final_context_chunks)} 个文档作为上下文")
        return final_context_chunks

    def _retrieve_with_hyde(self, query, source_filter):
        """
        假设问题检索策略
         1：使用假设问题专用提示词模板生成假设答案
         2：基于假设答案进行向量搜索
         3：应用混合检索（语义+关键词）和重排序，返回最终结果
        :param query:
        :param source_filter:
        :return:
        """
        self.logger.info(f"使用假设问题嵌入检索策略，查询：{query}")

        # 获取假设问问题生成的Prompt模板
        hyde_prompt = RAGPrompts.hyde_prompt().format(query=query)

        try:
            # 调用大语言模型生成假设答案，并返回检索结果
            hyde_answer = self.llm(hyde_prompt)
            self.logger.info(f"假设问题嵌入检索生成假设答案：{hyde_answer}")

            # 使用假设答案进行检索，并返回检索结果（检索milvus向量数据库）
            return self.vector_store.hybrid_search_with_rerank(
                query=hyde_answer,
                source_filter=source_filter,
                top_k=self.config.RETRIEVAL_K
            )
        except Exception as e:
            self.logger.error(f"假设问题嵌入检索生成假设答案失败，错误信息为 {e}")
            return []

    def _retrieve_with_subquery(self, query, source_filter):
        """
        子查询检索策略
         1：使用子查询专用提示词模板生成子查询
         2：基于子查询进行向量搜索
         3：应用混合检索（语义+关键词）和重排序，返回最终结果
        :param query:
        :param source_filter:
        :return:
        """
        self.logger.info(f"使用子查询嵌入检索策略，查询：{query}")

        # 获取子查询生成的Prompt模板
        subquery_prompt = RAGPrompts.subquery_prompt().format(query=query)

        try:
            # 调用大预言模型将复杂查询拆解为多个子查询
            subqueries_text = self.llm(subquery_prompt).strip()
            self.logger.info(f"子查询生成：{subqueries_text}")

            """
            AI 的主要优点是什么？  
            AI 的主要缺点是什么？  
            Java 的主要优点是什么？  
            Java 的主要缺点是什么？  
            AI 和 Java 在应用领域上有何不同？  
            AI 和 Java 在性能表现上有何差异？  
            AI 和 Java 在学习和使用难度上有何区别？  
            AI 和 Java 在行业需求和发展趋势上如何比较？
            """

            # 根据换行符，对查询到的结果进行拆分，每个子问题占一行
            # 将子查询文本按照换行符分割，并过滤空行和空白行，生成子查询列表
            # 处理过程：
            # 1：使用split("\n")方法，将子查询文本按照换行符分割
            # 2：使用列表推导式遍历每个字符串
            # 3：对每个非空的字符串调用strip()方法去除首尾空白字符
            # 4：过滤掉出后为空的字符串
            subqueries = [subquery.strip() for subquery in subqueries_text.split("\n") if subquery.strip()]
            if not subqueries:
                self.logger.error(f"子查询生成失败，请检查输入问题：{query}")
                return []

            self.logger.info(f"子查询生成成功，共 {len(subqueries)} 个子查询")

            # 初始化空列表，用来存储所有子查询的检索结果
            all_sub_chunks = []

            # 遍历每个子查询，进行检索，检索的时候只需要检索milvus数据库即可
            for sub_q in subqueries:
                # 使用子查询进行检索，并返回检索结果
                sub_chunks = self.vector_store.hybrid_search_with_rerank(
                    query=sub_q, # 子查询
                    source_filter=source_filter, # 源过滤器
                    top_k=self.config.RETRIEVAL_K # 每个子查询返回的文档数量
                )

                self.logger.info(f"子查询 {sub_q} 检索到 {len(sub_chunks)} 个候选文档")
                # 将当前子查询的检索结果添加到总列表中
                all_sub_chunks.extend(sub_chunks)

            # 基于文档内容去重避免冗余（两个子查询在理论上返回的结果可能是重叠的，不需要多次返回，需要去重操作）
            unique_docs_dict = {doc.page_content: doc for doc in all_sub_chunks} # 字典的key是唯一的，因此有去重的效果
            # 将字典中的为文档列表转换成列表结构
            unique_docs = list(unique_docs_dict.values())
            self.logger.info(f"子查询检索共检索 到 {len(all_sub_chunks)} 个文档，去重后的文档数量为：{len(unique_docs)}")

            # 返回文档列表
            return unique_docs
        except Exception as e:
            self.logger.error(f"子查询生成失败，错误信息为 {e}")
            return []

    def _retrieve_with_backtrace(self, query, source_filter):
        """
        回溯问题检索策略
        :param query:
        :param source_filter:
        :return:
        """
        self.logger.info(f"使用回溯问题嵌入检索策略，查询：{query}")
        # 获取回溯问题生成的Prompt模板
        backtrace_prompt = RAGPrompts.backtracking_prompt().format(query=query)
        try:
            # 调用大语言模型生成回溯问题
            backtrace_question = self.llm(backtrace_prompt).strip()
            self.logger.info(f"回溯问题生成：{backtrace_question}")

            # 使用简化后的问题进行混合检索
            backtrace_chunks = self.vector_store.hybrid_search_with_rerank(
                query=backtrace_question, # 回溯问题
                source_filter=source_filter, # 源过滤器
                top_k=self.config.RETRIEVAL_K # 检索的文档数量
            )

            self.logger.info(f"回溯问题检索共检索到 {len(backtrace_chunks)} 个文档")

            # 返回重排序后的相关文档列表
            return backtrace_chunks
        except Exception as e:
            self.logger.error(f"回溯问题生成失败，错误信息为 {e}")
            return []

if __name__ == '__main__':
    # 初始化向量数据库
    vector_store = VectorStore()
    # # 初始化语言模型
    # llm = StrategySelector().call_dashscope
    # rag_system = RAGSystem(vector_store, llm)
    # # 传递问题生成答案
    # # rag_system.generate_answer("AI学科课程大纲？", source_filter="ai")
    # answer = rag_system.generate_answer("人工智能在教育领域的应用有哪些？", source_filter="ai")
    # # answer = rag_system.generate_answer("比较 AI 和 Java 的优缺点。？", source_filter="ai")
    # # rag_system.generate_answer("上海天气怎么样？", source_filter="ai")
    # # rag_system.generate_answer("我有一个包含100亿条记录的数据集，想把它存储到Milvus数据中查询，可以吗？", source_filter="ai")
    # print(answer)
    def call_dashscope(prompt:str):
        """
        调用大语言模型，根据输入提示生成文本
        :param prompt: 输入提示
        :return: 大语言模型生成的文本
        """
        try:
            client = OpenAI(
                api_key = config.DASHSCOPE_API_KEY,
                base_url= config.DASHSCOPE_BASE_URL
            )
            response = client.chat.completions.create(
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

    rag_system = RAGSystem(vector_store, call_dashscope)
    for value in rag_system.generate_answer("我有一个包含100亿条记录的数据集，想把它存储到Milvus数据中查询，可以吗？", source_filter="ai"):
      print(value)
