from tqdm import tqdm
import time
from PIL import Image
from io import BytesIO
from edu_ocr import *
import numpy as np
ocr = get_ocr()

# # 创建一个进度条
# pbar = tqdm(total=100)
#
# for i in range(10):
#     time.sleep(0.5)  # 模拟某个耗时操作
#     pbar.update(10)  # 更新进度
#     if i == 5:
#         pbar.set_description("更新进度")  # 更新描述
#         # pbar.refresh()  # 刷新显示
#
# pbar.close()
from pptx import Presentation


def ppt2text(filepath):
    """
    从 PowerPoint 文件中提取文本内容，包括幻灯片中的文本框、表格和图片（通过 OCR）内容。

    参数:
        filepath (str): PowerPoint 文件的路径

    返回:
        None: 当前版本直接打印处理过程，未返回最终结果字符串
    """
    # 打开指定路径的 PowerPoint 文件
    prs = Presentation(filepath)
    resp = ''
    for slide_number, slide in enumerate(prs.slides, start=1):
        print(f'slide-->{slide}')
        # 根据形状的位置（top, left）对幻灯片中的元素进行排序，以保证读取顺序符合视觉阅读习惯
        sorted_shapes = sorted(slide.shapes, key=lambda x: (x.top, x.left))
        for a in slide.shapes:
            print(a.top)
            print(a.left)
        print(f'sorted_shapes--》{sorted_shapes}')
        for shape in sorted_shapes:
            print(f'shape--》{shape}')
            print(f'shape--》{shape.has_text_frame}')
            if shape.has_text_frame:
                # 将文本框中的文本添加到resp中，并去掉前后空格
                resp += shape.text.strip() + "\n"
                print(f'resp000--》{resp}')
            if shape.has_table:
                # 遍历表格中的每一行和每一个单元格，提取其中的文本内容
                for row in shape.table.rows:
                    for cell in row.cells:
                        for paragraph in cell.text_frame.paragraphs:
                            resp += paragraph.text.strip() + "\n"
                print(f'resp111--》{resp}')
            if shape.shape_type == 13:  # 13 表示图片
                # 对图片使用OCR识别其文字内容并追加至结果字符串
                image = Image.open(BytesIO(shape.image.blob))
                result, _ = ocr(np.array(image))
                if result:
                    ocr_result = [line[1] for line in result]
                    resp += "\n".join(ocr_result)
                print(f'resp222--》{resp}')
            elif shape.shape_type == 6:  # 6 表示组合
                print(f'da')
        print('*'*80)
