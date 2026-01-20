# """
# 评估rag系统的效果性能
#
# rag系统上线之前需要对系统性能进行评估，满足了相关指标才可以上线运行（类似于模型训练完，需要模型评估一样）
# """
# import json
#
# # 导包
# import  pandas as pd
# from datasets import Dataset
# from langchain_community.chat_models import ChatOllama
# from langchain_community.embeddings import OllamaEmbeddings
# from ragas import evaluate
# from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
#
# # 1：加载生成的数据集（json文件）
# with open('rag_evaluate_data.json', 'r', encoding='utf-8') as f:
#     # 将json文件内容加载到data变量中，data为包含了多个数据条目的列表
#     data = json.load(f)
#
# print(f"data->{data}")
#
# # 2：转换威威ragas格式的数据集
# # question：作为 RAG 管道输入的用户查询，输入。
# # answer：从 RAG 管道生成的答案，输出。
# # contexts：从用于回答question外部知识源中检索的上下文。
# # ground_truths：question的基本事实答案。这是唯一人工注释的信息。
# eval_data = {
#     # 问题
#     "question": [item['question'] for item in data],
#     # 答案
#     "answer": [item['answer'] for item in data],
#     # 上下文
#     "contexts": [item['context'] for item in data],
#     # 标准答案
#     "ground_truths": [item['ground_truth'] for item in data]
# }
#
# print(f"eval_data->{eval_data}")
# dataset = Dataset.from_dict(eval_data)
#
# # 3：配置ragas的评估环境
# llm = ChatOllama(model="qwen2.5:7b", base_url="http://127.0.0.1:11434", temperature=0.1)
# embeddings = OllamaEmbeddings(model="mxbai-embed-large", base_url="http://127.0.0.1:11434")
#
# # 4：评估ragas指标
# result = evaluate(
#     # 转换好的数据集
#     dataset=dataset,
#     # 指定使用的评估指标列表
#     metrics= [
#         faithfulness, #  Faithfulness 指标，忠实度，评估答案与上下文是否一致
#         answer_relevancy, # Answer Relevancy 指标，答案相关性，评估答案与问题是否一致
#         context_precision, # Context Precision 指标，上下文准确度，上下文是否只包含了问题相关的信息
#         context_recall # Context Recall 指标，上下文召回度，上下文是否包含了问题的关键信息
#     ],
#     # 模型
#     llm=llm,
#     # 传入配置好的嵌入模型
#     embeddings=embeddings
# )
#
#
# # 5：输出并保存评估结果
# print("RAGAS评估结果：")
# print(result)
#
# # 将评估结果转换成pandas DataFrame，并于保存
# result_df = pd.DataFrame([result])
# result_df.to_csv("ragas_evaluation_results.csv", index=False)


# 评估rag系统的效果性能
# 导包
import pandas as pd
from dotenv import find_dotenv
from flask.cli import load_dotenv
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision, # 跟原来的context_relevancy是一样的，只是版本中的命名不同
    context_recall,
)
from datasets import Dataset
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
import json
load_dotenv(find_dotenv())

# 1：加载生成的数据集（json文件）
with open('rag_evaluate_data.json', 'r', encoding='utf-8') as f:
    # 将json文件内容加载到data变量中，data为包含多个数据条目的列表
    data = json.load(f)

print(f"data->{len(data)}")
# 2：转换为RAGAS格式的数据集
# 创建字典：eval_data,将json数据转换为RAGAS要求的字段格式
eval_data = {
    # 提取每个数据条目的question字段，组成问题列表
    "question": [item["question"] for item in data],
    # 提取每个数据条目的context字段，组成上下文列表
    "contexts": [item["context"] for item in data],
    # 提取每个数据条目的answer字段，组成答案列表
    "answer": [item["answer"] for item in data],
    # 提取每个数据条目的ground_truth字段，组成标准答案列表
    "ground_truth": [item["ground_truth"] for item in data],
}
print(f"eval_data->{eval_data}")
dataset = Dataset.from_dict(eval_data)
print(f"dataset->{dataset}")

# 3：配置RAGAS的评估环境
llm = ChatOllama(model = "qwen2.5:7b", base_url="http://127.0.0.1:11434")
embeddings = OllamaEmbeddings(model="mxbai-embed-large", base_url="http://127.0.0.1:11434")

# 4：评估RAGAS指标
result = evaluate(
    # 传入转换好的数据集
    dataset=dataset,
    # 指定使用的评估指标列表
    metrics = [
        faithfulness,       # 忠实度：答案是否与上下文一致
        answer_relevancy,   # 答案相关性：答案与问题的匹配程度
        context_precision,  # 上下文精确度：上下文是否只包含了问题相关的信息
        context_recall     # 上下文召回：上下文是否包含了问题的关键信息
    ],
    # 传入配置好的llm模型
    llm = llm,
    # 传入配置好的嵌入模型
    embeddings = embeddings
)
# 5：输出并保存评估结果
print("RAGAS评估结果：")
print(result)
# 将评估结果转换为pandas DataFrame，便于保存
result_df = pd.DataFrame([result])
# 将DataFrame保存为CSV文件，文件名为ragas_evaluation_results.csv，不保存索引
result_df.to_csv("ragas_evaluation_results.csv", index=False)