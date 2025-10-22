import sys
import json
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QComboBox, QLabel, QTextEdit, QPushButton)
from PyQt5.QtCore import Qt
import pyqtgraph as pg
import numpy as np
from feature_extract import extract_all_features


class DataViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.data = None
        self.current_sample = None
        self.init_ui()
        self.load_data()

    def init_ui(self):
        self.setWindowTitle('数据预览 - ARTC Auto Check')
        self.setGeometry(100, 100, 1400, 900)

        # 主窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # ========== 顶部：样本选择 ==========
        top_layout = QHBoxLayout()

        # 样本选择下拉框
        sample_label = QLabel('样本选择:')
        self.sample_combo = QComboBox()
        self.sample_combo.currentIndexChanged.connect(self.on_sample_changed)

        # 导航按钮
        self.prev_btn = QPushButton('◀ [Prev]')
        self.next_btn = QPushButton('[Next] ▶')
        self.prev_btn.clicked.connect(self.prev_sample)
        self.next_btn.clicked.connect(self.next_sample)

        top_layout.addWidget(sample_label)
        top_layout.addWidget(self.sample_combo, 1)
        top_layout.addWidget(self.prev_btn)
        top_layout.addWidget(self.next_btn)
        top_layout.addStretch()

        main_layout.addLayout(top_layout)

        # ========== 中间：曲线显示区 (只显示 static_curve) ==========
        curves_layout = QVBoxLayout()

        # static_curve
        static_layout = QVBoxLayout()
        static_layout.addWidget(QLabel('static_curve'))
        self.static_plot = pg.PlotWidget()
        self.static_plot.setLabel('left', '力 (N)', color='white', size=10)
        self.static_plot.setLabel('bottom', '位移 (mm)', color='white', size=10)
        self.static_plot.showGrid(x=True, y=True, alpha=0.3)
        static_layout.addWidget(self.static_plot)
        curves_layout.addLayout(static_layout)

        main_layout.addLayout(curves_layout, 3)

        # ========== 底部：结果分析 ==========
        main_layout.addWidget(QLabel('结果分析 (Feature Extraction)'))
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(200)
        main_layout.addWidget(self.result_text, 1)

    def load_data(self):
        """加载 feature_data.json"""
        try:
            with open('feature_data.json', 'r', encoding='utf-8') as f:
                self.data = json.load(f)

            # 填充下拉框
            sample_names = list(self.data.keys())
            self.sample_combo.addItems(sample_names)

            if sample_names:
                self.current_sample = sample_names[0]
                self.update_display()
        except Exception as e:
            self.result_text.setText(f'错误: 无法加载数据文件\n{str(e)}')

    def on_sample_changed(self, index):
        """切换样本"""
        if index >= 0:
            self.current_sample = self.sample_combo.currentText()
            self.update_display()

    def prev_sample(self):
        """上一个样本"""
        current_idx = self.sample_combo.currentIndex()
        if current_idx > 0:
            self.sample_combo.setCurrentIndex(current_idx - 1)

    def next_sample(self):
        """下一个样本"""
        current_idx = self.sample_combo.currentIndex()
        if current_idx < self.sample_combo.count() - 1:
            self.sample_combo.setCurrentIndex(current_idx + 1)

    def update_display(self):
        """更新所有显示"""
        if not self.current_sample or not self.data:
            return

        sample_data = self.data[self.current_sample]

        # 清空图表
        self.static_plot.clear()

        # ========== 绘制 static_curve ==========
        if 'static_curve' in sample_data:
            d = sample_data['static_curve']['displacement']
            f = sample_data['static_curve']['force']
            self.static_plot.plot(d, f, pen=pg.mkPen(color='cyan', width=2))

        # ========== 特征提取分析 ==========
        try:
            df = extract_all_features(sample_data)
            result_text = f"样本: {self.current_sample}\n\n"
            result_text += df.to_string(index=False, max_rows=None)
            self.result_text.setText(result_text)
        except Exception as e:
            self.result_text.setText(f'特征提取错误:\n{str(e)}')


def main():
   
    app = QApplication(sys.argv)
    viewer = DataViewer()
    viewer.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    
    main()