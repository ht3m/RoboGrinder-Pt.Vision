"""Lab controls for inspection of one immutable SAM candidate."""
import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QVBoxLayout, QHBoxLayout, QWidget, QDoubleSpinBox, QSpinBox
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from pipelines.cad_registration import register
from ui.cad_views import PALETTE, draw_rims, layers, rim_paths, section, section_breaks
from ui.language import QLabel, QPushButton, QComboBox, language

STAGES = ("输入纹理", "SAM 搜索区", "上表面", "边线候选", "粗配准",
          "精配准残差", "三面分类", "实测截面")
GUIDES = ("检查纹理与深度的对应位置。", "绿线为 SAM，黄线为搜索边界，紫色为无效深度。",
          "蓝色为上表面距离阈值内的点。", "黄：观测边缘　橙：候选直线　白菱形：候选转角。",
          "虚线为 CAD 预测。切换候选比较转角和远端。",
          "蓝到红表示到最近 CAD 面的距离从 0 到 10 mm 或更大。",
          "蓝：上表面　橙：坡口　粉：根部　灰：其他。原色点待定。",
          "点击坡口查看 5 mm 宽截面。灰虚线为 CAD，散点为实测。")


class CadPanel(QWidget):
    def __init__(self, lab, image):
        super().__init__()
        self.lab = lab
        self.image = image
        self.trace = None
        self.section_uv = None
        self.cloud_rgb = None
        self.paths = []
        box = QVBoxLayout(self)
        self.selector = QComboBox()
        self.selector.addItems(STAGES)
        self.selector.setCurrentIndex(7)
        self.selector.currentIndexChanged.connect(self.refresh)
        box.addWidget(QLabel("查看 / 运行到阶段"))
        box.addWidget(self.selector)
        self.choice = QComboBox()
        self.choice.currentIndexChanged.connect(self.change_candidate)
        box.addWidget(self.choice)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(.3,8)
        self.tolerance.setValue(2)
        self.margin = QSpinBox()
        self.margin.setRange(0,60)
        self.margin.setValue(10)
        for name,ctrl in (("平面容差 (mm)",self.tolerance),("搜索扩展 (px)",self.margin)):
            row = QHBoxLayout()
            row.addWidget(QLabel(name))
            row.addWidget(ctrl)
            box.addLayout(row)
            ctrl.valueChanged.connect(self.clear)
        self.run = QPushButton("运行到此阶段")
        self.run.clicked.connect(self.start)
        box.addWidget(self.run)
        self.guide = QLabel()
        self.status = QLabel()
        box.addWidget(self.guide)
        box.addWidget(self.status)
        self.figure = Figure(figsize=(5,2.4),layout="constrained")
        self.chart = FigureCanvasQTAgg(self.figure)
        self.chart.setMaximumHeight(260)
        box.addWidget(self.chart)
        self.image.tool = "section"
        self.image.prompted.connect(lambda event:self.plot_section(event[1]))
        language.changed.connect(self.refresh)
        self.clear()

    def clear(self, *_):
        self.trace = self.section_uv = self.cloud_rgb = None
        self.paths = []
        with QSignalBlocker(self.choice):
            self.choice.clear()
        self.image.clear_image()
        self.refresh()

    def start(self):
        lab = self.lab
        mask = lab._selected_mask()
        if lab.reader is not None or mask is None or not lab.sample.has_depth:
            return
        stage = self.selector.currentIndex()
        choice = max(0,self.choice.currentIndex())
        prior = self.trace
        sample = lab.sample
        tolerance,margin = self.tolerance.value(),self.margin.value()
        self.trace = self.cloud_rgb = None
        self.paths = []
        self.chart.hide()
        self.image.clear_image()
        lab._draw_cloud(False)
        self.status.setText("正在计算 CAD 阶段…")
        lab._read(lambda:register(sample.xyz_aligned_mm,sample.valid_aligned,mask,
                                  stage,tolerance,margin,choice,prior if prior and prior.candidates else None,
                                  sample.normals_aligned,sample.valid_normals_aligned),
                  lambda result:self.ready(result,choice),"CAD")

    def ready(self, result, choice):
        self.trace = result
        with QSignalBlocker(self.choice):
            self.choice.clear()
            for i,pose in enumerate(result.candidates,1):
                self.choice.addItem(f"#{i}   {pose.score:.2f} mm")
            self.choice.setCurrentIndex(min(choice,len(result.candidates)-1))
        self.selector.setCurrentIndex(result.stage)
        self.refresh()
        self.lab.statusBar().showMessage(result.issue or "CAD 阶段计算完成")

    def change_candidate(self, _):
        if self.trace:
            self.trace.stage = min(4,self.trace.stage)
            self.trace.refined = self.trace.labels = self.trace.residual = None
            self.section_uv = None
            self.selector.setCurrentIndex(4)
            self.refresh()

    def refresh(self, *_):
        stage = self.selector.currentIndex()
        self.guide.setText(GUIDES[stage])
        r = self.trace
        self.choice.setVisible(bool(r and r.candidates and stage>=4))
        self.chart.hide()
        self.cloud_rgb = None
        self.paths = []
        if not r or stage>r.stage:
            self.image.clear_image()
            self.status.setText("选择阶段后点击运行。")
            if self.isVisible():
                self.lab._draw_cloud(False)
            return
        lab = self.lab
        mask = lab._selected_mask()
        if mask is None:
            return
        rgb = layers(r,stage,lab.sample,mask,self.tolerance.value())
        self.cloud_rgb = rgb.reshape(-1,3)[lab.cloud_ids]
        if stage>=4:
            pose = r.candidates[self.choice.currentIndex()] if stage==4 else r.refined
            self.paths = rim_paths(lab.sample,pose)
            draw_rims(rgb,self.paths)
        self.image.set_rgb(rgb)
        status = list(filter(None,[r.issue]))
        if stage>=5:
            d = r.residual[mask & np.isfinite(r.residual)]
            if len(d):
                status.append(f"SAM |d| P50 / P95   {np.median(d):.2f} / {np.percentile(d,95):.2f} mm")
            if r.ambiguous:
                status.append("候选接近，沿边位置可能不唯一。")
        if stage>=6:
            counts = np.bincount(r.labels.ravel(),minlength=5)
            status.append(f"Top / Bevel / Root   {counts[1]:,} / {counts[2]:,} / {counts[3]:,}")
        self.status.setText("\n".join(status))
        lab._draw_cloud(False)
        if stage==7:
            if self.section_uv is None:
                ids = np.flatnonzero(r.labels==2)
                if len(ids):
                    v,u = np.unravel_index(ids[len(ids)//2],r.labels.shape)
                    self.section_uv = int(u),int(v)
            if self.section_uv:
                self.plot_section(self.section_uv)

    def plot_section(self, uv):
        if self.selector.currentIndex()==0 and self.lab.sample is not None:
            u,v = uv
            sample = self.lab.sample
            self.image.set_annotations(None,[uv],[],None)
            if sample.valid_aligned[v,u]:
                x,y,z = sample.xyz_aligned_mm[v,u]
                self.status.setText(f"u={u}  v={v}    XYZ = ({x:.1f}, {y:.1f}, {z:.1f}) mm")
            else:
                self.status.setText("该像素深度无效")
            return
        if self.selector.currentIndex()!=7 or not self.trace or self.trace.stage<7:
            return
        self.section_uv = uv
        data = section(self.lab.sample,self.trace,uv)
        self.figure.clear()
        ax = self.figure.subplots()
        ax.plot([-35,0,40,40],[0,0,-40,-50],"--",color="#525860")
        if data is not None:
            x,y,c = data
            ax.scatter(x,y,c=np.where((c==0)[:,None],100,PALETTE[c])/255,s=4)
            for nominal,offset,height in section_breaks(x,y):
                ax.plot(offset,height,"k+")
                ax.annotate(f"{offset-nominal:+.1f} mm",(offset,height),
                            xytext=(2,8),textcoords="offset points",fontsize=8)
        ax.set(xlim=(-35,62),ylim=(-65,15),xlabel="Offset (mm)",ylabel="Height (mm)",
               title=f"u={uv[0]}   v={uv[1]}   N={len(data[0]) if data else 0}",aspect="equal")
        self.chart.show()
        self.chart.draw_idle()
        self.image.set_annotations(None,[uv],[],None)
