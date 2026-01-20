"""
文档处理器，负责处理文档的加载、解析、分块等操作。
"""

# 0：导包
import os
from datetime import datetime
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import MarkdownTextSplitter, CharacterTextSplitter
from base.config import get_config
from base.logger import get_logger
from rag_qa.edu_document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, OCRIMGLoader
from rag_qa.edu_text_spliter.edu_chinese_recursive_text_splitter import ChineseRecursiveTextSplitter

# from rag_qa.edu_text_spliter import ChineseRecursiveTextSplitter

logger = get_logger()
config = get_config()

# 1：定义支持的文档类型（文件扩展名）
document_loads = {
    # 文本文件使用 TextLoader
    ".txt": TextLoader,
    # PDF文件使用 OCRPDFLoader
    ".pdf": OCRPDFLoader,
    # 文档文件使用 OCRDOCLoader
    ".doc": OCRDOCLoader,
    ".docx": OCRDOCLoader,
    # PPT文件使用 OCRPPTLoader
    ".ppt": OCRPPTLoader,
    ".pptx": OCRPPTLoader,
    # 图片文件使用 OCRIMGLoader
    ".jpg": OCRIMGLoader,
    ".png": OCRIMGLoader,
    ".jpeg": OCRIMGLoader,
    # md 文件使用 UnstructuredMarkdownLoader
    ".md": UnstructuredMarkdownLoader,
}

def load_documents_from_directory(directory_path: str) -> list[dict]:
    """
    从指定目录加载文档。
    :param directory_path: 文档目录路径
    :return: 文档列表
    """
    # 定义文档列表
    documents = []
    # 获取到目前支持的文档类型
    supported_extensions = document_loads.keys()

    # 获取学科名字(定义学科资料的文件目录名为：学科_data)
    subject_name = os.path.basename(directory_path).replace("_data", "")
    logger.info(f"开始加载 {subject_name} 的资料")

    # 1：遍历指定文件夹下的所有的文件
    for root, dirs, files in os.walk(directory_path):
        # 遍历当前目录下的每个文档，只对当前根目录下的文件进行处理（不考虑子目录）
        for file in files:
            # 获取到文件的绝对路径
            file_path = os.path.join(root, file)
            # 获取到文件的后缀扩展名
            file_extension = os.path.splitext(file_path)[1].lower()
            # print(f"当前遍历到的文件：{file_path}，文件扩展名：{file_extension}")
            # 根据文件后缀扩展名判断是否是支持的文件类型
            if file_extension in supported_extensions:
                try:
                    # 根据文件扩展名找到该扩展名对应的文档加载器（然后使用该加载器加载文档）
                    loader_class = document_loads[file_extension]
                    print(f"当前遍历到的文件：{file_path}，文件扩展名：{file_extension}, 加载器：{loader_class}")
                    # 判断当前的文档后缀名称是否是文本文件，文本文件需要指定编码
                    if file_extension == ".txt":
                        # 使用映射到的加载器加载文档
                        loader = loader_class(file_path, encoding="utf-8")
                    else:
                        # 使用映射到的加载器加载文档
                        loader = loader_class(file_path)

                    # 加载文档
                    loader_docs = loader.load()

                    # 为加载到的文档添加元数据信息
                    for doc in loader_docs:
                        doc.metadata["source"] = subject_name
                        doc.metadata["file_path"] = file_path
                        doc.metadata["extension"] = file_extension
                        doc.metadata["timestamp"] = datetime.now().isoformat()

                    # 将加载到的文档添加到文档列表中
                    documents.extend(loader_docs)
                    # print(f"加载了 {len(loader_docs)} 个文档，文档内容如下：{loader_docs}")
                except Exception as e:
                    logger.error(f"加载文件 {file_path} 时出错：{e}")
            else:
                logger.warning(f"不支持的文件类型：{file_path}")
    # 返回加载完成的文档列表及文档内容
    return documents

"""
需求：文档内容加载完毕以后，需要对文档内容进行分块处理
思路：
    1：获取到所有加载完成的文档
    2：初始化文档切分器（ChineseRecursiveTextSplitter）
        2.1：对于makedown格式的文件，使用MarkDownTextSplitter
        2.2：对于其他格式的文件，使用ChineseRecursiveTextSplitter
    3：将每个文档进行切分，切分出来父块和字块
        3.1：将一个文档切分出来多个块chunk（父块和子块）
        3.2：把每一个父块进一步切分为多个子块chunk（子块）
        3.3：给每个子块添加元数据信息（来源文档、文件路径、扩展名、时间戳）等
"""
def process_documents(directory_path: str, parent_chunk_size=config.PARENT_CHUNK_SIZE,
                      child_chunk_size=config.CHILD_CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP):
    # 1：获取到所有加载完成的文档
    documents = load_documents_from_directory(directory_path)
    logger.info(f"加载了 {len(documents)} 个文档")

    # 2：初始化文档切分器（ChineseRecursiveTextSplitter）
    # 2.1：对于makedown格式的文件，使用MarkDownTextSplitter
    markdown_parent_splitter = MarkdownTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    markdown_child_splitter = MarkdownTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)

    # 2.2：对于其他格式的文件，使用ChineseRecursiveTextSplitter
    other_parent_splitter = ChineseRecursiveTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    other_child_splitter = ChineseRecursiveTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)

    # 定义所有字块的列表
    all_chunks = []

    # 3：将每个文档进行切分，切分出来父块和字块
    for idx, doc in enumerate(documents):
        print(f"正在处理文档 {idx + 1}：{doc.metadata['file_path']}")
        # 获取到父文档元数据的扩展名
        extension = doc.metadata["extension"]
        # 判断当前文档的扩展名是否是.md
        is_markdown = (extension == ".md")

        # 如果is_markdown是True，则使用MarkDownTextSplitter进行切分，否则使用CharacterTextSplitter进行切分
        parent_splitter = markdown_parent_splitter if is_markdown else other_parent_splitter
        child_splitter = markdown_child_splitter if is_markdown else other_child_splitter

        logger.info(f"当前文档 {doc.metadata['file_path']} 是Markdown格式：{is_markdown}")

        # 3.1：将一个文档切分出来多个块chunk（父块和子块）
        parent_docs = parent_splitter.split_documents([doc])
        logger.info(f"当前文档 {doc.metadata['file_path']} 切分为 {len(parent_docs)} 个父块")

        # 3.2：把每一个父块进一步切分为多个子块chunk（子块）
        for pidx, parent_doc in enumerate(parent_docs):
            # 生成一个父块唯一id，格式为：doc_{idx}_parent_{pidx}
            parent_id = f"doc_{idx}_parent_{pidx}"
            # 将父块id添加到父块的元数据信息中
            parent_doc.metadata["parent_id"] = parent_id
            # 将父块内容也添加到元数据中
            parent_doc.metadata["parent_content"] = parent_doc.page_content

            # 使用字块分词器将父块内容切分多个字块
            child_docs = child_splitter.split_documents([parent_doc])
            logger.info(f"当前文档 {doc.metadata['file_path']} 的第 {pidx + 1} 个父块 {parent_id} 切分为 {len(child_docs)} 个字块")

            #遍历每个子块，添加元数据信息
            for cidx, child_doc in enumerate(child_docs):
                # 3.3：给每个子块添加元数据信息（来源文档、文件路径、扩展名、时间戳）等
                # 生成一个子块唯一id，格式为：doc_{idx}_parent_{pidx}_child_{cidx}
                child_id = f"doc_{idx}_parent_{pidx}_child_{cidx}"
                # 将父块id添加到字块的元数据信息中
                child_doc.metadata["parent_id"] = parent_id
                # 将子块id添加到子块的元数据信息中
                child_doc.metadata["child_id"] = child_id
                # 将父块内容作为元数据添加到字块
                child_doc.metadata["parent_content"] = parent_doc.page_content
                # 将字块内容添加到字块的列表中
                all_chunks.append(child_doc)

    # 记录字块总数
    logger.info(f"总共切分为 {len(all_chunks)} 个字块")
    # 返回所有字块的列表
    return all_chunks

if __name__ == '__main__':
    print(process_documents(directory_path="D:\\code\\integrated_qa_system\\rag_qa\\data\\ai_data"))
