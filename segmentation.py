import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

class TongueSegmenter:
    def __init__(self, model_path='models/unet_tongue.h5'):
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = ['舌尖', '舌中', '舌根', '左舌侧', '右舌侧']
        self.input_size = (256, 256)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))  # 新增对比度增强

    def preprocess(self, image):
        # 新增CLAHE对比度增强
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = self.clahe.apply(l)
        enhanced = cv2.merge((cl, a, b))
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        # 保持原有尺寸调整
        resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_CUBIC)
        return resized.astype(np.float32) / 255.0

    def postprocess(self, mask):
        """后处理得到语义分割结果
        Args:
            mask: 模型输出的概率图 (256, 256, 5)
        Returns:
            {
                'regions': 各区域轮廓坐标,
                'overlay': 可视化叠加图像
            }
        """
        # 获取每个像素的类别预测
        class_map = np.argmax(mask, axis=-1)
        # 生成随机颜色映射
        colors = np.random.randint(0, 255, (5, 3), dtype=np.uint8)
        
        regions = []
        overlay = np.zeros((*self.input_size, 3), dtype=np.uint8)
        
        # 对每个类别提取轮廓
        for idx, name in enumerate(self.class_names):
            # 生成二值掩码
            binary = (class_map == idx).astype(np.uint8) * 255
            # 查找轮廓
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 过滤小区域（面积<100像素）
            valid_contours = [c for c in contours if cv2.contourArea(c) > 100]
            
            if valid_contours:
                regions.append({
                    'name': name,
                    'contours': [c.tolist() for c in valid_contours],
                    'color': colors[idx].tolist()
                })
                # 绘制填充区域（透明度30%）
                cv2.drawContours(overlay, valid_contours, -1, colors[idx].tolist(), -1)
        
        # 叠加原始图像
        overlay = cv2.addWeighted(overlay, 0.3, (class_map[..., None]*50).astype(np.uint8), 0.7, 0)
        
        return {
            'regions': regions,
            'overlay': overlay
        }

    def segment(self, image_path):
        """完整分割流程
        Args:
            image_path: 输入图像路径
        Returns:
            包含各区域掩码和元数据的字典
        """
        # 读取原始图像
        raw_image = cv2.imread(image_path)
        if raw_image is None:
            raise ValueError(f"无法读取图像: {image_path}")
            
        # 预处理
        processed = self.preprocess(raw_image)
        
        # 模型预测（添加批次维度）
        pred = self.model.predict(processed[np.newaxis, ...])[0]
        
        # 后处理
        result = self.postprocess(pred)
        
        # 添加原始尺寸信息
        original_h, original_w = raw_image.shape[:2]
        result['original_size'] = (original_w, original_h)
        
        return result