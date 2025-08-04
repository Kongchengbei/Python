import cv2
import numpy as np
import skimage.color as color
from sklearn.cluster import KMeans

class TongueFeatureExtractor:
    def __init__(self, dominant_colors=3):
        self.color_spaces = ['RGB', 'HSV', 'LAB']
        self.dominant_colors = dominant_colors
        self.lab_bins = {
            'L': np.linspace(0, 100, 16),
            'A': np.linspace(-128, 127, 16),
            'B': np.linspace(-128, 127, 16)
        }
        
    def extract_color_features(self, region_image):
        """提取舌体/舌苔颜色特征"""
        # 主色调检测
        pixels = region_image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=self.dominant_colors)
        kmeans.fit(pixels)
        
        # 特征计算
        features = {
            'rgb_mean': np.mean(region_image, axis=(0,1)),
            'hsv_std': np.std(cv2.cvtColor(region_image, cv2.COLOR_RGB2HSV), axis=(0,1)),
            'lab_hist': self._compute_histogram(color.rgb2lab(region_image)),
            'dominant_colors': kmeans.cluster_centers_.astype(int).tolist(),
            'color_distribution': np.histogramdd(pixels/255.0, bins=16)[0].astype(int).tolist()
        }
        return features

    def _compute_histogram(self, lab_image):
        """计算LAB空间三维直方图"""
        hist = {}
        for i, channel in enumerate(['L', 'A', 'B']):
            hist[channel] = np.histogram(
                lab_image[:,:,i].clip(self.lab_bins[channel][0], self.lab_bins[channel][-1]),
                bins=self.lab_bins[channel],
                density=True
            )[0].tolist()
        return hist