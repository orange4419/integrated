"""
查询分类，根据用户输入的查询，判断查询的类型是通用知识还是专业咨询
"""

# 导包
import json
import os
import torch
import sys
import numpy as np
from base.config import get_config
from base.logger import get_logger
# 导入transformers包中的BertTokenizer和BertForSequenceClassification类
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments # 训练工具和参数配置
# 导入sklearn的线性回归模型的tarin_test_split函数，用于划分训练集和测试集
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

config = get_config()
logger = get_logger()

# 获取当前文件所在的目录
current_dir = os.path.abspath(os.path.dirname(__file__))
# 获取项目主路径
rag_qa_path = os.path.abspath(os.path.dirname(current_dir))
print(rag_qa_path)

class QueryClassifier:
    """
    需求：初始化预训练模型的分词器，预训练的模型，如果在上线阶段，主要是负责加载训练好的模型，
    并对用户输入的查询进行分类。
    实现思路：
        1. 获取bert预训练模型所在的目录
        2. 加载预训练模型的分词器
        3. 设置训练设备为cuda或cpu
        4. 定义标签映射，将标签映射为整数
        5. 加载预训练模型
    """
    def __init__(self, model_path="bert_query_classifier"):
        # 初始化模型保存路径
        self.model_path = os.path.join(rag_qa_path, "savemodel", model_path)
        logger.info(f"模型路径：{self.model_path}")

        # 加载bert分词器（中文预训练模型）
        # 构建预训练模型的完整路径
        bert_tokenizer_path = os.path.join(rag_qa_path, "models", "bert-base-chinese")
        # 加载预训练的分词器
        self.tokenizer = BertTokenizer.from_pretrained(bert_tokenizer_path)

        # 初始化模型变量
        self.model = None

        # 确定运行设备（优先使用GPU，否则使用CPU）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"运行设备：{self.device}")

        # 定义标签映射（文本标签到数字标签的映射）
        self.label_map = {"通用知识": 0, "专业咨询": 1}

        # 加载模型（如果存在）或者初始化新模型
        self.load_model()

    def load_model(self):
        """
        加载预训练模型（如果存在），否则初始化新模型
        """
        if os.path.exists(self.model_path):
            logger.info(f"加载已训练模型：{self.model_path}")
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            # 将模型移动到运行设备
            self.model.to(self.device)
            # 记录加载成功的日志
            logger.info(f"已加载模型到设备：{self.device}，加载已训练模型成功")
        else:
            logger.info(f"未找到已训练模型，初始化新模型")
            bert_path = os.path.join(rag_qa_path, "models", "bert-base-chinese")
            self.model = BertForSequenceClassification.from_pretrained(bert_path,
                                                                       num_labels=2 # 二分类任务
                                                                       )
            # 将模型移动到运行设备
            self.model.to(self.device)
            # 记录加载成功的日志
            logger.info(f"已加载模型到设备：{self.device}，初始化新Bert模型成功")

    """
    需求：实现模型的训练方法，基于处理好的数据集划分出来训练集和测试集，对模型进行训练。
    实现思路：
    1：数据预处理
        1.1：加载数据集
        1.2：将数据集划分为训练集和测试集，比例为8:2，随机种子为42
        1.3：将数据进行数值化
        1.4：将数值化后的数据集转换为PyTorch的Dataset格式
    2：模型训练
        2.1：定义训练参数，包括学习率、批次大小、训练轮数等
        2.2：使用Trainer类进行模型训练
    3：保存训练好的模型
    4：模型评估
        4.1：使用测试集对训练好的模型进行评估
        4.2：输出评估指标，包括准确率、召回率、F1值等
    """
    def train_model(self, data_file="D:\\code\integrated_qa_system\rag_qa\data\classify_data\model_generic_5000.json"):
        """
        训练模型，基于处理好的数据集划分出来训练集和测试集，对模型进行训练。
        """
        # 检查数据集文件是否存在
        if not os.path.exists(data_file):
            logger.error(f"数据集文件不存在：{data_file}")
            raise FileNotFoundError(f"数据集文件不存在：{data_file}")
        # 加载文件数据集
        with open(data_file, "r", encoding="utf-8") as f:
            # 读取json文件中的每一行，将其转换为python字典
            data = [json.loads(line) for line in f.readlines()]

        # 提取查询文本和标签 ，并将标签映射为整数
        texts = [item["query"] for item in data]
        labels = [item["label"] for item in data]

        # 划分训练集和验证集，比例为8:2，随机种子为42
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42 # 随机种子为42
        )

        # 预处理训练模型（分词，填充等）
        train_encodings, train_label_ids = self.process_data(train_texts, train_labels)
        # 预处理验证集模型（分词，填充等）
        val_encodings, val_label_ids = self.process_data(val_texts, val_labels)

        # 创建Pytorch数据集对象
        train_dataset = self.create_dataset(train_encodings, train_label_ids)
        # 创建验证集数据集对象
        val_dataset = self.create_dataset(val_encodings, val_label_ids)

        # 模型训练
        training_args = TrainingArguments(
            output_dir="./bert_results",  # 输出目录，用于保存训练好的模型
            num_train_epochs=3,  # 训练轮数
            per_device_train_batch_size=8,  # 每个设备（GPU/CPU）的训练批次大小
            per_device_eval_batch_size=8,  # 每个设备（GPU/CPU）的评估批次大小
            warmup_steps=20,  # 学习率预热步数
            weight_decay=0.01,  # 权重衰减（L2正则化）
            logging_dir="./bert_logs",  # 日志目录，用于保存训练日志
            logging_steps=10,  # 每10步记录一次日志
            eval_strategy="epoch",  # 每个训练轮次结束后进行评估
            save_strategy="epoch",  # 每个训练轮次结束后保存模型
            load_best_model_at_end=True,  # 训练完成后加载最佳模型
            save_total_limit=1,  # 保存模型数量限制，只保存最新的模型
            metric_for_best_model="eval_loss",  # 用于评估最佳模型的指标
            fp16=False,  # 是否使用半精度训练
        )
        trainer = Trainer(
            model=self.model, # 要训练的模型
            args=training_args,
            train_dataset=train_dataset, # 训练数据集
            eval_dataset=val_dataset, # 验证数据集
            compute_metrics=self.compute_metrics # 计算评估指标的函数
        )

        #开始训练模型
        logger.info("开始训练Bert模型...")
        trainer.train()

        # 保存训练好的模型
        self.save_model()

        logger.info("训练完成，开始评估模型...")

        # 在验证集上评估模型性能
        self.evaluate_model(val_texts, val_label_ids)

    def evaluate_model(self, val_texts, val_labels):
        """
        在验证集上评估模型性能。
        """
        # 预处理文本数据
        encodings = self.tokenizer(
            val_texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        # 创建数据集
        val_dataset = self.create_dataset(encodings, val_labels)
        # 初始化Trainer用于预测
        trainer = Trainer(
            model=self.model, # 要评估的模型
        )
        # 进行预测
        predictions = trainer.predict(val_dataset)
        # 获取预测标签（取logits中最大值的索引作为预测类别）
        predicted_labels = np.argmax(predictions.predictions, axis=-1)
        # 真实标签（已经是数字）
        true_labels = val_labels

        # 记录分类报告（精确率，召回率，F1值等）
        logger.info(classification_report(true_labels, predicted_labels, target_names=["通用知识", "专业咨询"]))
        # 记录混淆矩阵
        logger.info("混淆矩阵：")
        logger.info(confusion_matrix(true_labels, predicted_labels))

    def save_model(self):
        """
        保存训练好的模型。
        """
        # 将训练好的模型权重和配置为文件保存到model_path目录下
        self.model.save_pretrained(self.model_path)
        # 将分词器的相关文件（如词汇表，特殊标记等）保存到model_path目录下
        self.tokenizer.save_pretrained(self.model_path)
        logger.info(f"已保存训练好的模型到：{self.model_path}")

    def compute_metrics(self, eval_pred):
        """
        计算模型评估指标，包括准确率、召回率、F1值等。
        """
        logits, labels = eval_pred # 从评估预测中提取模型输出的logits（未归一化的预测值）和真实标签
        predictions = np.argmax(logits, axis=-1) # 对logits进行argmax操作，得到模型的预测类别索引
        accuracy = (predictions == labels).mean() # 计算准确率，即预测正确的样本数占总样本数的比例
        return {"accuracy": accuracy} # 返回准确率指标

    def create_dataset(self, encodings, label_ids):
        """
        创建Pytorch数据集对象，用于模型训练和评估。
        """
        # 自定义数据集类
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                super().__init__()
                self.encodings = encodings # 分词后的输入编码（包含input_ids、attention_mask、token_type_ids等）
                self.labels = labels # 对应的标签

            def __getitem__(self, idx):
                """
                根据索引idx，返回单个样本
                从encodings中提取指定索引idx个样本的所有特征
                将标签转换为Torch张量并添加到返回的字典中
                :param idx: 样本索引
                :return: 包含输入特征和标签的字典
                """
                item = {key: val[idx] for key, val in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

            def __len__(self):
                # 返回数据集的大小（样本数量）
                return len(self.labels)

        return Dataset(encodings, label_ids)

    """
    需求：实现数据预处理，将查询文本和预测标签转化为模型的输入和输出格式
    实现思路：
        1：接受传入的query数据和分类标签数据
        2：将查询文本数值化，使用预训练模型的tokenizer进行分词和填充，将其转换为模型输入的格式        
        3：将分类标签映射为整数
    """
    def process_data(self, texts, labels):
        """
        对文本数据进行预处理，包括分词、填充等操作。
        """
        encodings = self.tokenizer(
            texts, # 输入文本数据
            padding="max_length", # 填充方式，最大长度填充
            truncation=True, # 截断方式，超出最大长度的文本截断
            max_length=128, # 最大长度
            return_tensors="pt" # 返回张量格式
        )

        # encodings：是一个字典格式，包含：input_ids、attention_mask、token_type_ids等
        # labels：是一个列表，包含每个查询文本对应的分类标签（已经映射为数字）
        # 将文本标签映射为数字标签
        label_ids = [self.label_map[label] for label in labels]

        return encodings, label_ids

    def predict_query(self, query):
        """
        对输入的查询文本进行分类预测。
        """
        # 1：加载模型，并检查模型状态
        if self.model is None:
            logger.error("模型未加载，请先训练模型或加载已训练模型。")
            return "通用知识" # 默认分类

        # 对查询文本进行预处理
        # 对查询语句进行分词和编码（截断/填充到最大长度128）
        encodings= self.tokenizer(
            query,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        # 将编码数据移动到模型所在的设备上
        encoding = {key: val.to(self.device) for key, val in encodings.items()}
        # 不计算梯度，仅进行前向传播
        with torch.no_grad():
            # 调用模型进行前向传播，获取输出logits
            outputs = self.model(**encoding)
            logits = outputs.logits

        # 对logits进行softmax归一化，得到每个类别的概率分布
        probabilities = torch.softmax(logits, dim=-1)
        # 获取概率最高的类别索引作为预测结果
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        # 根据索引从类别映射中获取对应的分类标签
        predicted_label = "专业咨询" if predicted_class == 1 else "通用知识"

        return predicted_label

if __name__ == '__main__':
    query_classifier = QueryClassifier()
    # query_classifier.train_model("D:\\code\\integrated_qa_system\\rag_qa\\data\\classify_data\\model_generic_5000.json")
    # 使用训练好的模型进行查询分类预测
    result = query_classifier.predict_query("上海天气怎么样？") # 通用知识
    # result = query_classifier.predict_query("上海天气怎么样？") # 通用知识
    print(result)