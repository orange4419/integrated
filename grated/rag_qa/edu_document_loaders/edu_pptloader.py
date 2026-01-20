from typing import Iterator
from edu_ocr import get_ocr
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from pptx import Presentation
from PIL import Image
import numpy as np
from io import BytesIO
from tqdm import tqdm

class OCRPPTLoader(BaseLoader):
    """一个文档加载器，用于从 PowerPoint 文件中提取文本内容，包括幻灯片内的文本框、表格和图片中的文字（通过 OCR）。

    Attributes:
        filepath (str): 待加载的 PPT 文件路径。
    """

    def __init__(self, filepath: str) -> None:
        """初始化 OCRPPTLoader 实例。

        Args:
            filepath (str): PPT 文件的路径。
        """
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """惰性加载方法，逐个生成包含整个 PPT 内容的 Document 对象。

        Yields:
            Document: 包含 PPT 中所有提取文本及源文件信息的文档对象。
        """
        line = self.ppt2text(self.filepath)
        yield Document(page_content=line, metadata={"source": self.filepath})

    def ppt2text(self, filepath):
        """将 PowerPoint 文件中的文本内容提取出来，支持普通文本、表格以及图片中的文字识别（OCR）。

        Args:
            filepath (str): PPT 文件路径。

        Returns:
            str: 提取后的完整文本内容。
        """

        # 打开指定路径的 PowerPoint 文件
        prs = Presentation(filepath)
        print(f'prs-->{prs}')

        # 获取 OCR 功能的实例
        ocr = get_ocr()

        # 初始化一个空字符串，用于存储提取的文本内容
        resp = ""

        def extract_text(shape):
            """递归地从形状中提取文本内容，包括文本框、表格、图片（OCR）、组合图形等。

            Args:
                shape: 幻灯片中的某个形状对象。
            """
            nonlocal resp

            # 检查形状是否有文本框
            if shape.has_text_frame:
                # 将文本框中的文本添加到resp中，并去掉前后空格
                resp += shape.text.strip() + "\n"

            # 检查形状是否为表格
            if shape.has_table:
                # 遍历表格的每一行
                for row in shape.table.rows:
                    # 遍历每一行中的每个单元格
                    for cell in row.cells:
                        # 遍历单元格中的每个段落
                        for paragraph in cell.text_frame.paragraphs:
                            # 将单元格中的文本添加到resp中，并去掉前后空格
                            resp += paragraph.text.strip() + "\n"

            # 检查形状是否为图片（shape_type == 13）
            if shape.shape_type == 13:  # 13 表示图片
                # 使用 BytesIO 打开图片数据并转换为图像对象
                image = Image.open(BytesIO(shape.image.blob))
                # 使用 OCR 处理图像并获取结果
                result, _ = ocr(np.array(image))
                if result:  # 如果 OCR 有结果
                    # 提取 OCR 结果中的文本行
                    ocr_result = [line[1] for line in result]
                    # 将 OCR 提取的文本添加到resp中，以换行分隔
                    resp += "\n".join(ocr_result)

            # 检查形状是否为组合形状（shape_type == 6）
            elif shape.shape_type == 6:  # 6 表示组合
                # 遍历组合形状中的每个子形状，递归调用extract_text函数
                for child_shape in shape.shapes:
                    extract_text(child_shape)

        # 创建一个进度条，用于显示幻灯片处理进度，初始总数为幻灯片数量
        b_unit = tqdm(total=len(prs.slides), desc="OCRPPTLoader slide index: 1")

        # 遍历所有幻灯片
        for slide_number, slide in enumerate(prs.slides, start=1):
            # 更新进度条描述，显示当前处理的幻灯片索引
            b_unit.set_description("OCRPPTLoader slide index: {}".format(slide_number))
            b_unit.refresh()  # 刷新进度条显示

            # 按照从上到下、从左到右的顺序对形状进行排序遍历
            sorted_shapes = sorted(slide.shapes, key=lambda x: (x.top, x.left))

            for shape in sorted_shapes:
                extract_text(shape)  # 调用extract_text函数提取当前形状的文本内容

            b_unit.update(1)  # 更新进度条，表示处理了一张幻灯片

        return resp  # 返回提取到的所有文本内容


if __name__ == '__main__':
    img_loader = OCRPPTLoader(filepath='EduRAG课堂资料/codes/integrated_qa_system/rag_qa/samples/ocr_01.pptx')
    doc = img_loader.load()
    print(doc)
