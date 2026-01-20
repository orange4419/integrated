from typing import Iterator
from edu_ocr import get_ocr
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader


class OCRIMGLoader(BaseLoader):
    """OCR图像文档加载器，用于从图像文件中提取文本内容并转换为Document对象。

    该加载器使用OCR技术识别图像中的文本内容，并将识别结果封装成LangChain的Document格式。
    """

    def __init__(self, img_path: str) -> None:
        """初始化OCR图像加载器。

        Args:
            img_path: 图像文件的路径，用于OCR文本识别。
        """
        self.img_path = img_path

    def lazy_load(self) -> Iterator[Document]:
        """惰性加载图像文件，将OCR识别结果逐个生成Document对象。

        该方法使用生成器模式，按需生成Document对象，适用于处理大量图像文件的场景。
        每个Document包含图像中识别出的全部文本内容和源文件路径元数据。

        Yields:
            Document: 包含OCR识别文本和元数据的文档对象。
        """

        line = self.img2text()
        yield Document(page_content=line, metadata={"source": self.img_path})

    def img2text(self):
        """将图像文件转换为文本内容。

        使用OCR引擎识别图像中的文本内容，并将多行文本合并为单个字符串。

        Returns:
            str: OCR识别出的文本内容，多行文本通过换行符连接。
        """
        resp = ""
        ocr = get_ocr()
        result, _ = ocr(self.img_path)
        if result:
            ocr_result = [line[1] for line in result]
            resp += "\n".join(ocr_result)
        return resp


if __name__ == '__main__':
    img_loader = OCRIMGLoader(img_path='D:\\code\\integrated_qa_system\\rag_qa\\data\\ai_data\\表格.png')
    doc = img_loader.load()
    print(doc)
