from typing import TYPE_CHECKING
'''
paddleocr：解析图片中的文字，也可以进行表格识别
rapidocr_paddle 和 rapidocr_onnxruntime 两种导入方式
主要区别在于它们所使用的推理引擎和硬件支持
选择哪种方式最合适取决于你的硬件环境和性能需求。
当你有 GPU 且追求速度时：使用 rapidocr_paddle。PaddlePaddle 原生支持在 GPU 上推理 PaddleOCR 模型，速度更快。
当只有 CPU 且需要高效推理时：使用 rapidocr_onnxruntime。它在 CPU 上进行了优化，资源占用较低.
'''

def get_ocr(use_cuda: bool = True) -> "RapidOCR":
    '''
    获取OCR实例函数

    根据是否使用CUDA来选择合适的OCR引擎实现。
    优先尝试使用rapidocr_paddle（支持GPU加速），如果导入失败则回退到rapidocr_onnxruntime（CPU优化版本）。

    Args:
        use_cuda (bool): 是否使用CUDA进行GPU加速，默认为True

    Returns:
        RapidOCR: 返回初始化的OCR实例
    '''
    try:
        from rapidocr_paddle import RapidOCR
        # 尝试使用PaddlePaddle引擎，支持GPU加速
        # det_use_cuda=True：启用检测模型的GPU加速
        # cls_use_cuda=True：启用分类模型的GPU加速
        # rec_use_cuda=True：启用识别模型的GPU加速
        ocr = RapidOCR(det_use_cuda=use_cuda, cls_use_cuda=use_cuda, rec_use_cuda=use_cuda)
    except ImportError:
        # 当PaddlePaddle版本不可用时，回退到ONNX Runtime版本
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    return ocr

