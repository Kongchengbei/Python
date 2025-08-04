import cv2
import numpy as np

class TongueAnalysisSystem:
    def __init__(self, seg_model_path='models/unet_tongue.h5'):
        self.segmenter = TongueSegmenter(seg_model_path)
        self.extractor = TongueFeatureExtractor()
    
    def _crop_region(self, image_path, region):
        """根据分割结果裁剪区域"""
        raw_image = cv2.imread(image_path)
        scale_x = raw_image.shape[1] / self.segmenter.input_size[0]
        scale_y = raw_image.shape[0] / self.segmenter.input_size[1]
        
        # 创建区域掩码
        mask = np.zeros(raw_image.shape[:2], dtype=np.uint8)
        for contour in region['contours']:
            scaled_contour = np.array(contour) * [scale_x, scale_y]
            cv2.drawContours(mask, [scaled_contour.astype(int)], -1, 255, -1)
        
        # 应用掩码裁剪
        masked = cv2.bitwise_and(raw_image, raw_image, mask=mask)
        y, x = np.where(mask)
        return masked[np.min(y):np.max(y), np.min(x):np.max(x)]
    
    def analyze(self, image_path):
        """完整分析流程"""
        # 图像分割
        seg_result = self.segmenter.segment(image_path)
        
        # 特征提取
        features = {}
        for region in seg_result['regions']:
            region_image = self._crop_region(image_path, region)
            if region_image.size == 0:
                continue
                
            features[region['name']] = {
                'color': self.extractor.extract_color_features(
                    cv2.cvtColor(region_image, cv2.COLOR_BGR2RGB)
                ),
                'area': sum(cv2.contourArea(np.array(c)*0.01) for c in region['contours'])
            }
        
        return {
            'segmentation': seg_result,
            'features': features
        }